"""Operators, quota policies, and the dependency-aware tick scheduler.

Semantics
---------
* A query is a DAG of operators.  Sources emit blocks, transforms consume and
  emit, sinks only consume.
* Every emitted block becomes a segment in the shared staging pool, pinned by
  its producer until a downstream operator *accepts* it.  Only accepted
  (confirmed) segments may be evicted to disk, so a paused downstream leaves
  upstream output unconfirmed and memory-resident: that is the backpressure
  path.
* Emission that needs disk declares ``spill_per_block``; the emission then
  acquires memory and spill quota **atomically** (all or nothing, with
  rollback).  Eviction plans are all-or-nothing too: a plan that cannot make
  the complete request admissible is not executed at all.  No operator is ever
  left holding one half of a resource pair while waiting for the other half.
* Cross-query edges use ``"query/operator"`` in ``Operator.upstream``.  A
  query runs after every query it depends on, and cancellation cascades to
  all transitive dependents, so no survivor can retain a queue whose producer
  was reclaimed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .pool import (
    MemoryPressure,
    NoSuchSegmentError,
    SpillPressure,
    SpilledSegmentError,
    StagingPool,
)

__all__ = [
    "Engine",
    "EngineError",
    "DeadlockError",
    "Operator",
    "Query",
    "Segment",
    "ExecutionReport",
    "FixedPolicy",
    "BoundedBorrowPolicy",
    "check_no_dangling",
]


class EngineError(Exception):
    pass


class DeadlockError(EngineError):
    """Execution stopped because no operator could make progress."""


# ---------------------------------------------------------------------- graph
@dataclass(frozen=True)
class Segment:
    """A produced block, as exposed to query code."""

    sid: str
    qid: str
    producer: str
    index: int
    size: int


@dataclass
class Operator:
    """Static description of one operator (runtime fields are reset by Engine).

    ``upstream`` holds local operator ids and/or ``"query/operator"`` names.
    ``blocks == 0`` marks a sink.  ``spill_per_block > 0`` marks an operator
    that materialises every block on disk; one emission then needs
    ``block_size + workspace`` memory and ``spill_per_block`` spill bytes at
    the same time.  ``pause_ticks[k] = n`` models a slow consumer: after the
    k-th block is consumed, the operator accepts and consumes nothing for the
    next n ticks.
    """

    op_id: str
    qid: str
    blocks: int
    block_size: int
    upstream: Tuple[str, ...] = ()
    spill_per_block: int = 0
    workspace: int = 0
    pause_ticks: Dict[int, int] = field(default_factory=dict)
    # How many accepted-but-unconsumed blocks this operator may hold.  With
    # prefetch == 1 a paused consumer accepts nothing further, so upstream
    # output stays unconfirmed (pure backpressure).  A larger window lets a
    # paused consumer bank confirmed blocks, which the pool may evict.
    prefetch: int = 1

    emitted: int = field(default=0, init=False)
    consumed: int = field(default=0, init=False)
    accepted: int = field(default=0, init=False)
    accepted_by: Dict[str, int] = field(default_factory=dict, init=False)
    paused_until: int = field(default=0, init=False)
    pauses_fired: set = field(default_factory=set, init=False)
    pending_out: List[str] = field(default_factory=list, init=False)
    inbox: deque = field(default_factory=deque, init=False)
    upstream_ops: List["Operator"] = field(default_factory=list, init=False)

    @property
    def is_sink(self) -> bool:
        return self.blocks == 0

    @property
    def needs_disk(self) -> bool:
        return self.spill_per_block > 0

    def qualified(self) -> str:
        return f"{self.qid}/{self.op_id}"

    def is_paused_at(self, tick: int) -> bool:
        return tick < self.paused_until


@dataclass
class Query:
    qid: str
    ops: List[Operator]
    priority: int = 0
    status: str = field(default="pending", init=False)
    done_tick: Optional[int] = field(default=None, init=False)
    cancel_tick: Optional[int] = field(default=None, init=False)

    def op(self, op_id: str) -> Operator:
        for op in self.ops:
            if op.op_id == op_id:
                return op
        raise EngineError(f"query {self.qid!r} has no operator {op_id!r}")


# -------------------------------------------------------------------- policies
@dataclass
class QuotaView:
    """Pool state, real or projected, that a policy may inspect."""

    memory_limit: int
    spill_limit: int
    memory_used: int
    spill_used: int
    charges: Dict[str, Dict[str, int]]
    active: frozenset = frozenset()

    def charge(self, qid: str, kind: str) -> int:
        return self.charges.get(qid, {}).get(kind, 0)

    def free(self, kind: str) -> int:
        if kind == "memory":
            return self.memory_limit - self.memory_used
        return self.spill_limit - self.spill_used


class _Policy:
    def capacity(self, view: QuotaView, qid: str, kind: str, amount: int) -> bool:
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError


@dataclass
class FixedPolicy(_Policy):
    """Each query owns a fixed slice of memory and spill; no borrowing."""

    memory_shares: Dict[str, int]
    spill_shares: Dict[str, int]

    def capacity(self, view: QuotaView, qid: str, kind: str, amount: int) -> bool:
        share = (self.memory_shares if kind == "memory" else self.spill_shares).get(qid, 0)
        return view.charge(qid, kind) + amount <= share and amount <= view.free(kind)

    def describe(self) -> str:
        keys = sorted(set(self.memory_shares) | set(self.spill_shares))
        return "fixed " + ", ".join(
            f"{q}=mem{self.memory_shares.get(q, 0)}/spill{self.spill_shares.get(q, 0)}"
            for q in keys
        )


@dataclass
class BoundedBorrowPolicy(_Policy):
    """Guaranteed floors, borrowable headroom, hard ceilings.

    A request may use idle capacity above other queries' remaining floors, but
    never below a floor and never beyond this query's ceiling.  A query alone
    may use the whole idle pool above its floor.
    """

    memory_floors: Dict[str, int]
    memory_ceilings: Dict[str, int]
    spill_floors: Dict[str, int]
    spill_ceilings: Dict[str, int]

    def capacity(self, view: QuotaView, qid: str, kind: str, amount: int) -> bool:
        floors = self.memory_floors if kind == "memory" else self.spill_floors
        ceilings = self.memory_ceilings if kind == "memory" else self.spill_ceilings
        ceiling = ceilings.get(qid)
        if ceiling is None or view.charge(qid, kind) + amount > ceiling:
            return False
        reserved = sum(
            max(0, floor - view.charge(other, kind))
            for other, floor in floors.items()
            if other != qid and other in view.active
        )
        return amount <= view.free(kind) - reserved

    def describe(self) -> str:
        parts = []
        for q in sorted(self.memory_ceilings):
            parts.append(
                f"{q}=mem[{self.memory_floors.get(q, 0)},"
                f"{self.memory_ceilings[q]}]/spill["
                f"{self.spill_floors.get(q, 0)},"
                f"{self.spill_ceilings.get(q, 0)}]"
            )
        return "bounded-borrow " + ", ".join(parts)


# ---------------------------------------------------------------------- report
@dataclass
class ExecutionReport:
    policy: str
    ticks: int
    completion_order: List[Tuple[str, int]]
    events: List[tuple]
    spills: List[tuple]
    cancellations: List[dict]
    final: Dict[str, object]
    cancellations_requested: List[str] = field(default_factory=list)

    def event_lines(self, kinds: Iterable[str] = ()) -> List[str]:
        wanted = set(kinds)
        lines = []
        for tick, ev in self.events:
            if wanted and ev[0] not in wanted:
                continue
            lines.append("t%-3d | %s" % (tick, " | ".join(str(p) for p in ev)))
        return lines

    def order_text(self) -> str:
        if not self.completion_order:
            return "(none)"
        return " -> ".join(f"{qid}@{tick}" for qid, tick in self.completion_order)

    def cancelled_text(self) -> str:
        return ", ".join(c["requested"] for c in self.cancellations) or "(none)"


# ---------------------------------------------------------------------- engine
class Engine:
    """Deterministic, tick-driven scheduler over one shared staging pool."""

    def __init__(
        self,
        pool: StagingPool,
        queries: Sequence[Query],
        policy: _Policy,
        *,
        tick_limit: int = 500,
        spill_delay: int = 0,
    ):
        if spill_delay < 0:
            raise ValueError("spill_delay must be non-negative")
        self.pool = pool
        self.queries = list(queries)
        self.policy = policy
        self.spill_delay = spill_delay
        self.tick = 0
        self.tick_limit = tick_limit
        self.events: List[tuple] = []
        self.spills: List[tuple] = []
        self._pending_spill: Dict[str, int] = {}
        self.cancellations: List[dict] = []
        self.completion_order: List[Tuple[str, int]] = []
        self.cancellations_requested: List[str] = []
        self._by_qid: Dict[str, Query] = {}
        for q in queries:
            if q.qid in self._by_qid:
                raise EngineError(f"duplicate query id {q.qid!r}")
            if not q.ops:
                raise EngineError(f"query {q.qid!r} has no operators")
            self._by_qid[q.qid] = q
            if q.status != "pending":
                raise EngineError(f"query {q.qid!r} was already executed")
        self._prepare_all()
        self._validate_policy()
        self._validate_query_graph()

    # -------------------------------------------------------------- setup
    def _prepare_all(self) -> None:
        for q in self.queries:
            if "/" in q.qid:
                raise EngineError(f"query id {q.qid!r} may not contain '/'")
            known = {}
            for op in q.ops:
                if op.op_id in known:
                    raise EngineError(f"query {q.qid!r}: duplicate operator {op.op_id!r}")
                if op.op_id == "" or "/" in op.op_id:
                    raise EngineError(f"invalid operator id {op.op_id!r}")
                if op.qid != q.qid:
                    raise EngineError(f"operator {op.op_id!r} carries query id {op.qid!r}")
                known[op.op_id] = op
            for op in q.ops:
                op.emitted = op.consumed = op.accepted = 0
                op.accepted_by = {}
                op.paused_until = 0
                op.pauses_fired = set()
                op.pending_out = []
                op.inbox = deque()
                op.upstream_ops = []
                if min(op.blocks, op.block_size, op.spill_per_block, op.workspace) < 0:
                    raise EngineError(f"negative size in operator {op.op_id!r}")
                if op.prefetch < 1:
                    raise EngineError(f"prefetch must be >= 1 in {op.op_id!r}")
                if op.is_sink and op.spill_per_block:
                    raise EngineError(f"sink {op.op_id!r} cannot emit disk blocks")
                if len(set(op.upstream)) != len(op.upstream):
                    raise EngineError(f"{op.op_id!r} lists an upstream twice")
                for entry in op.upstream:
                    target = self._resolve_upstream(q, known, entry)
                    op.upstream_ops.append(target)
                    op.accepted_by[target.qualified()] = 0
                for key in op.pause_ticks:
                    if not isinstance(key, int) or key < 0:
                        raise EngineError(f"bad pause trigger in {op.op_id!r}")
                if any(v < 1 or not isinstance(v, int) for v in op.pause_ticks.values()):
                    raise EngineError(f"bad pause duration in {op.op_id!r}")
            self._reject_cycles(q)

    def _resolve_upstream(
        self, q: Query, local: Dict[str, "Operator"], entry: str
    ) -> "Operator":
        if "/" not in entry:
            if entry not in local:
                raise EngineError(
                    f"query {q.qid!r}: {entry!r} is not a local operator")
            return local[entry]
        qid, _, op_id = entry.partition("/")
        target_q = self._by_qid.get(qid)
        if target_q is None:
            raise EngineError(
                f"query {q.qid!r}: upstream {entry!r} names unknown query {qid!r}")
        for op in target_q.ops:
            if op.op_id == op_id:
                return op
        raise EngineError(
            f"query {q.qid!r}: upstream {entry!r} names unknown operator")

    def _reject_cycles(self, q: Query) -> None:
        indeg = {op.op_id: len([u for u in op.upstream_ops if u.qid == q.qid])
                 for op in q.ops}
        ready = deque(o for o in indeg if indeg[o] == 0)
        seen = 0
        while ready:
            cur = ready.popleft()
            seen += 1
            for op in q.ops:
                for up in op.upstream_ops:
                    if up.qid == q.qid and up.op_id == cur:
                        indeg[op.op_id] -= 1
                        if indeg[op.op_id] == 0:
                            ready.append(op.op_id)
        if seen != len(q.ops):
            raise EngineError(f"query {q.qid!r} contains a dependency cycle")

    def _validate_query_graph(self) -> None:
        edges: Dict[str, set] = {q.qid: set() for q in self.queries}
        for q in self.queries:
            for op in q.ops:
                for up in op.upstream_ops:
                    if up.qid != q.qid:
                        if up.op_id not in {o.op_id for o in self._by_qid[up.qid].ops}:
                            raise EngineError("stale upstream resolution")
                        edges[q.qid].add(up.qid)
        indeg = {q: len(deps) for q, deps in edges.items()}
        ready = deque(q for q in indeg if indeg[q] == 0)
        seen = 0
        while ready:
            cur = ready.popleft()
            seen += 1
            for q, deps in edges.items():
                if cur in deps:
                    indeg[q] -= 1
                    if indeg[q] == 0:
                        ready.append(q)
        if seen != len(self.queries):
            raise EngineError("queries form a dependency cycle")
        consumed = {up.qualified() for q in self.queries for op in q.ops
                    for up in op.upstream_ops}
        for q in self.queries:
            for op in q.ops:
                if not op.is_sink and op.qualified() not in consumed:
                    raise EngineError(
                        f"output of {op.qualified()!r} is consumed by nobody; "
                        "it would be orphaned")
        for q in self.queries:
            if not any(op.is_sink for op in q.ops):
                raise EngineError(f"query {q.qid!r} has no sink")

    def _validate_policy(self) -> None:
        if isinstance(self.policy, FixedPolicy):
            for q in self.queries:
                if q.qid not in self.policy.memory_shares \
                        or q.qid not in self.policy.spill_shares:
                    raise EngineError(f"no fixed share for query {q.qid!r}")
            if sum(self.policy.memory_shares.values()) > self.pool.memory_limit:
                raise EngineError("fixed memory shares exceed the pool memory limit")
            if sum(self.policy.spill_shares.values()) > self.pool.spill_limit:
                raise EngineError("fixed spill shares exceed the pool spill limit")
        elif isinstance(self.policy, BoundedBorrowPolicy):
            for q in self.queries:
                for kind, floors, ceilings in (
                    ("memory", self.policy.memory_floors, self.policy.memory_ceilings),
                    ("spill", self.policy.spill_floors, self.policy.spill_ceilings),
                ):
                    if q.qid not in ceilings:
                        raise EngineError(f"no {kind} ceiling for query {q.qid!r}")
                    if floors.get(q.qid, 0) > ceilings[q.qid]:
                        raise EngineError(f"{kind} floor > ceiling for {q.qid!r}")
            if sum(self.policy.memory_floors.values()) > self.pool.memory_limit:
                raise EngineError("memory floors exceed the pool memory limit")
            if sum(self.policy.spill_floors.values()) > self.pool.spill_limit:
                raise EngineError("spill floors exceed the pool spill limit")
        else:
            raise EngineError(f"unsupported policy {type(self.policy).__name__}")

    # ------------------------------------------------------------ utilities
    def _log(self, *parts: object) -> None:
        self.events.append((self.tick, tuple(parts)))

    def _view(self) -> QuotaView:
        return QuotaView(
            self.pool.memory_limit, self.pool.spill_limit,
            self.pool.memory_used, self.pool.spill_used,
            {q: dict(v) for q, v in self.pool.per_query.items()},
            frozenset(q.qid for q in self._live_queries()),
        )

    def _can(self, view: QuotaView, qid: str, kind: str, amount: int) -> bool:
        return self.policy.capacity(view, qid, kind, amount)

    def _live_queries(self) -> List[Query]:
        return [q for q in self.queries if q.status in ("pending", "running")]

    def _active_queries(self) -> List[Query]:
        """Live queries that still have work: not caught up, not paused.

        A paused consumer or an exhausted producer is *active* only once it
        has drained; a paused query counts as waiting, never as schedulable
        priority.  This is what stops a stalled consumer from monopolising
        quota it cannot release, which would starve every other query.
        """
        return [q for q in self._live_queries() if self._has_work(q)]

    def _has_work(self, q: Query) -> bool:
        for op in q.ops:
            if op.emitted < op.blocks:
                return True
            if op.inbox:
                return True
            if op.upstream_ops and any(up.pending_out or up.emitted < up.blocks
                                       for up in op.upstream_ops):
                return True
        return False

    def _dead_ops(self) -> set:
        return {
            op.qualified() for q in self.queries if q.status == "cancelled"
            for op in q.ops
        }

    def _cancel_stuck(self) -> None:
        """Force a cancel pass over every still-live query that has a dead
        upstream or a pin from a dead operator, so no live queue can survive
        its producer.  Called when the scheduler can no longer progress."""
        for q in list(self._live_queries()):
            if any(up.qualified() in self._dead_ops() for op in q.ops
                   for up in op.upstream_ops):
                self._force_cancel(q.qid)

    def _force_cancel(self, qid: str) -> None:
        """Cancel a query with no cascade search (its producer is already dead)."""
        q = self._by_qid[qid]
        if q.status not in ("pending", "running"):
            return
        q.status = "cancelled"
        q.cancel_tick = self.tick
        dead_ops = {op.qualified() for op in q.ops}
        report = {
            "tick": self.tick,
            "requested": qid,
            "cascaded": [qid],
            "released": [],
            "kept_reader_refs": [],
            "purged_links": [],
            "forced": True,
        }
        self._release_segments_of(qid, dead_ops, report)
        self._purge_queues(qid, dead_ops, report)
        self.cancellations.append(report)
        self._log("cancel-forced", qid, f"released={len(report['released'])}")

    def _topo(self, q: Query) -> List[Operator]:
        out: List[Operator] = []
        state: Dict[str, int] = {}

        def visit(op: Operator) -> None:
            mark = state.get(op.op_id, 0)
            if mark == 2:
                return
            if mark == 1:  # pragma: no cover - cycles rejected during setup
                raise EngineError(f"cycle at {op.op_id!r}")
            state[op.op_id] = 1
            for up in op.upstream_ops:
                if up.qid == q.qid:
                    visit(up)
            state[op.op_id] = 2
            out.append(op)

        for op in q.ops:
            visit(op)
        return out

    # ---------------------------------------------------------- spill/evict
    def _spillable_for(self, requester_qid: str) -> List:
        candidates = self.pool.spill_candidates()
        if isinstance(self.policy, FixedPolicy):
            # Under fixed shares another query's memory is not in the
            # requester's slice, so only its own segments can help it.
            return [c for c in candidates if c.qid == requester_qid]
        return candidates

    def _plan_eviction(
        self, requester_qid: str, need_memory: int, need_spill: int
    ) -> Optional[List[str]]:
        """All-or-nothing spill plan for a complete emission request.

        Every candidate is simulated against policy and pool limits.  Returns
        None -- leaving no trace -- unless the whole request becomes admissible.
        """
        view = self._view()
        candidates = self._spillable_for(requester_qid)
        chosen: List[str] = []
        for rec in candidates:
            if self._grain_ok(view, requester_qid, need_memory, need_spill):
                break
            if not self._can(view, rec.qid, "spill", rec.mem_held):
                continue
            view.spill_used += rec.mem_held
            view.memory_used -= rec.mem_held
            bucket = view.charges.setdefault(rec.qid, {"memory": 0, "spill": 0})
            bucket["spill"] = bucket.get("spill", 0) + rec.mem_held
            bucket["memory"] = bucket.get("memory", 0) - rec.mem_held
            chosen.append(rec.sid)
        if not self._grain_ok(view, requester_qid, need_memory, need_spill):
            return None
        return chosen

    def _grain_ok(
        self, view: QuotaView, qid: str, need_memory: int, need_spill: int
    ) -> bool:
        """Both halves of one emission must be admissible in the same view."""
        return self._can(view, qid, "memory", need_memory) \
            and self._can(view, qid, "spill", need_spill)

    def _apply_eviction(self, plan: List[str]) -> None:
        for sid in plan:
            rec = self.pool.get(sid)
            try:
                self.pool.reserve_spill(sid, rec.mem_held)
            except SpillPressure:  # pragma: no cover - plan was pre-checked
                continue
            self._pending_spill[sid] = self.tick + self.spill_delay
            self._log("spill-start", rec.qid, sid, f"bytes={rec.mem_held}")
            if self.spill_delay == 0:
                self._commit_spill(sid)

    def _commit_spill(self, sid: str) -> None:
        self._pending_spill.pop(sid, None)
        rec = self.pool.peek(sid)
        if rec is None:  # cancelled while the write was in flight
            return
        self.pool.commit_spill(sid)
        self.spills.append((self.tick, rec.qid, sid, rec.size))
        self._log("spill-commit", rec.qid, sid, f"bytes={rec.size}")

    def _advance_spills(self) -> bool:
        did = False
        for sid, due in list(self._pending_spill.items()):
            if due <= self.tick:
                self._commit_spill(sid)
                did = True
        return did

    def _ensure_memory(self, qid: str, need_memory: int, need_spill: int) -> bool:
        view = self._view()
        if self._grain_ok(view, qid, need_memory, need_spill):
            return True
        plan = self._plan_eviction(qid, need_memory, need_spill)
        if plan is None:
            return False
        self._apply_eviction(plan)
        # With an in-flight write the quota is not free yet; retry next tick.
        return self._grain_ok(self._view(), qid, need_memory, need_spill)

    # -------------------------------------------------------------- emit
    def _next_sid(self, op: Operator) -> str:
        return f"{op.qid}/{op.op_id}#{op.emitted}"

    def _try_emit(self, op: Operator) -> bool:
        if op.is_sink or op.emitted >= op.blocks:
            return False
        if op.is_paused_at(self.tick):
            return False
        if not self._deps_ready(op):
            return False
        need_mem = op.block_size + op.workspace
        need_spill = op.spill_per_block
        if not self._ensure_memory(op.qid, need_mem, need_spill):
            return False
        sid = self._next_sid(op)
        if self.pool.peek(sid) is not None:
            raise EngineError(f"segment id collision: {sid}")
        self.pool.register(sid, op.qid, op.qualified(), op.block_size)
        try:
            self.pool.reserve_memory(sid, need_mem)
            if need_spill:
                self.pool.reserve_spill(sid, need_spill)
                self.pool.commit_spill(sid)
        except (MemoryPressure, SpillPressure) as exc:  # pragma: no cover
            self.pool.abort_spill(sid)
            self.pool.release(sid)
            self._log("rollback", op.qid, op.op_id, str(exc))
            return False
        if not need_spill:
            self.pool.shrink_memory(sid, op.workspace)
        op.emitted += 1
        op.pending_out.append(sid)
        self._log(
            "emit", op.qid, op.op_id, sid,
            f"mem={op.block_size}", f"spill={need_spill}",
            "disk" if need_spill else "mem",
        )
        return True

    def _deps_ready(self, op: Operator) -> bool:
        if not op.upstream_ops:
            return True
        return all(op.accepted_by.get(u.qualified(), 0) > op.emitted
                   for u in op.upstream_ops)

    # ---------------------------------------------------- accept / consume
    def _accept(self, op: Operator) -> bool:
        """Take queued upstream segments into the inbox (this confirms them).

        The read gate is the prefetch window, not the pause flag: a paused
        consumer stops *processing* but keeps filling its window, so blocks
        already pulled become confirmed backlog (evictable) while blocks still
        queued upstream stay unconfirmed and pinned (backpressure).  With
        ``prefetch == 1`` a paused consumer stops the transfer immediately and
        upstream output stays unconfirmed.
        """
        did = False
        for up in op.upstream_ops:
            while up.pending_out and len(op.inbox) < op.prefetch:
                sid = up.pending_out[0]
                rec = self.pool.peek(sid)
                if rec is None:
                    raise NoSuchSegmentError(
                        f"{op.op_id}: upstream queue holds dead segment {sid}")
                up.pending_out.pop(0)
                self.pool.hand_off(sid, op.qualified())
                op.inbox.append(sid)
                op.accepted += 1
                key = up.qualified()
                op.accepted_by[key] = op.accepted_by.get(key, 0) + 1
                self._log("accept", op.qid, op.op_id, sid)
                did = True
        return did

    def _consume_one(self, op: Operator) -> bool:
        if op.is_paused_at(self.tick) or not op.inbox:
            return False
        sid = op.inbox.popleft()
        rec = self.pool.get(sid)
        if rec.spilled and rec.spill_held == 0:
            raise SpilledSegmentError(f"{sid} was spilled after its quota returned")
        op.consumed += 1
        self.pool.finish_reader(sid, op.qualified())
        self._log("consume", op.qid, op.op_id, sid,
                  "disk" if rec.spilled else "mem")
        self._fire_pause(op)
        return True

    def _fire_pause(self, op: Operator) -> None:
        key = op.consumed
        if key in op.pause_ticks and key not in op.pauses_fired:
            op.pauses_fired.add(key)
            op.paused_until = self.tick + op.pause_ticks[key]
            self._log("pause", op.qid, op.op_id, f"until={op.paused_until}",
                      f"after-consumed={key}")

    # ------------------------------------------------------------- tick
    def _run_tick(self) -> bool:
        progress = False
        for q in self._schedule_order():
            if q.status in ("done", "cancelled"):
                continue
            if q.status == "pending":
                q.status = "running"
            topo = self._topo(q)
            # 1. drain: free quota before asking for more (last emit conf'd)
            for op in reversed(topo):
                if self._consume_one(op):
                    progress = True
            # 2. accept confirmed output; a paused downstream stops here
            for op in topo:
                if self._accept(op):
                    progress = True
            # 3. drain again: the just-accepted blocks are consumed immediately
            for op in reversed(topo):
                if self._consume_one(op):
                    progress = True
            # 4. produce: sources first, so no downstream reserves for absent input
            for op in topo:
                if self._try_emit(op):
                    progress = True
        return progress

    def _schedule_order(self) -> List[Query]:
        """Priority order, then topological: consumers after their producers."""
        order = sorted(
            self._active_queries(), key=lambda q: (-q.priority, q.qid)
        )
        deps = {
            q.qid: {up.qid for op in q.ops for up in op.upstream_ops
                    if up.qid != q.qid}
            for q in order
        }
        changed = True
        while changed:
            changed = False
            for i, q in enumerate(order):
                for dep in sorted(deps[q.qid]):
                    idx = next((j for j, o in enumerate(order) if o.qid == dep), None)
                    if idx is not None and idx > i:
                        order.insert(idx, order.pop(i))
                        changed = True
                        break
                if changed:
                    break
        return order

    # ---------------------------------------------------------- completion
    def _op_done(self, op: Operator) -> bool:
        if op.emitted != op.blocks or op.pending_out or op.inbox:
            return False
        for up in op.upstream_ops:
            if op.accepted_by.get(up.qualified(), 0) < up.blocks:
                return False
        return True

    def _query_done(self, q: Query) -> bool:
        if any(not self._op_done(op) for op in q.ops):
            return False
        if any(rec.qid == q.qid for rec in self.pool.live_segments()):
            return False
        return True

    def _check_completion(self) -> None:
        for q in self.queries:
            if q.status == "running" and self._query_done(q):
                q.status = "done"
                q.done_tick = self.tick
                self.completion_order.append((q.qid, self.tick))
                self._log("done", q.qid, q.done_tick)

    # ----------------------------------------------------------- cancellation
    def _dependents(self, qid: str) -> List[str]:
        out = []
        for q in self._live_queries():
            if q.qid == qid:
                continue
            if any(up.qid == qid for op in q.ops for up in op.upstream_ops):
                out.append(q.qid)
        return out

    def cancel_query(self, qid: str) -> dict:
        """Cancel a query and all its transitive dependents, reclaiming segments.

        Every segment produced by a cancelled operator is released outright --
        even if a dependent had already accepted it -- because that dependent
        is cancelled too and its queues are purged.  In-flight spill writes are
        aborted.  Pins a cancelled query held on others' segments are dropped,
        releasing those segments when nobody else holds them.
        """
        q = self._by_qid.get(qid)
        if q is None:
            raise EngineError(f"unknown query {qid!r}")
        if q.status in ("done", "cancelled"):
            raise EngineError(f"query {qid!r} is already {q.status}")
        cascade = self._collect_cascade(qid)
        self.cancellations_requested.append(qid)
        report = {
            "tick": self.tick,
            "requested": qid,
            "cascaded": sorted(cascade),
            "released": [],
            "kept_reader_refs": [],
            "purged_links": [],
        }
        for victim_qid in cascade:
            victim = self._by_qid[victim_qid]
            victim.status = "cancelled"
            victim.cancel_tick = self.tick
            dead_ops = {op.qualified() for op in victim.ops}
            self._release_segments_of(victim_qid, dead_ops, report)
            self._purge_queues(victim_qid, dead_ops, report)
            self._pending_spill = {
                sid: due for sid, due in self._pending_spill.items()
                if self.pool.peek(sid) is not None
            }
        self.cancellations.append(report)
        self._log("cancel", qid, f"scope={sorted(cascade)}",
                  f"released={len(report['released'])}",
                  f"purged={len(report['purged_links'])}")
        return report

    def _collect_cascade(self, qid: str) -> List[str]:
        seen = {qid}
        queue = [qid]
        while queue:
            cur = queue.pop()
            for dep in self._dependents(cur):
                if dep not in seen:
                    seen.add(dep)
                    queue.append(dep)
        return sorted(seen)

    def _release_segments_of(self, qid: str, dead_ops: set, report: dict) -> None:
        released = set(report["released"])
        for rec in list(self.pool.records.values()):
            if rec.released:
                continue
            if rec.qid == qid or rec.producer in dead_ops:
                self.pool.release(rec.sid)
                released.add(rec.sid)
                report["kept_reader_refs"] = [
                    sid for sid in report["kept_reader_refs"] if sid != rec.sid
                ]
                continue
            if any(kind == "r" and op in dead_ops for kind, op in rec.refs):
                rec.refs = {
                    r for r in rec.refs if not (r[0] == "r" and r[1] in dead_ops)
                }
                if not rec.refs:
                    self.pool.release(rec.sid)
                    released.add(rec.sid)
                else:
                    report["kept_reader_refs"].append(rec.sid)
        report["released"] = sorted(released)

    def _purge_queues(self, qid: str, dead_ops: set, report: dict) -> None:
        released = set(report["released"])
        for other in self.queries:
            if other.qid == qid or other.status == "cancelled":
                continue
            # Finished queries are included on purpose: they hold no data, but
            # a leftover upstream edge into the cancelled scope would still be
            # a dangling reference once its producer is gone.
            for op in other.ops:
                kept = deque()
                for sid in op.inbox:
                    if sid in released:
                        report["purged_links"].append((op.qid, op.op_id, sid))
                    else:
                        kept.append(sid)
                op.inbox = kept
                survivors = []
                for up in op.upstream_ops:
                    if up.qualified() in dead_ops or up.qid == qid:
                        for sid in up.pending_out:
                            if sid in released:
                                report["purged_links"].append(
                                    (op.qid, op.op_id, sid))
                        up.pending_out = []
                        op.accepted_by.pop(up.qualified(), None)
                        report["purged_links"].append(
                            (op.qid, op.op_id, f"edge:{up.qualified()}"))
                    else:
                        survivors.append(up)
                op.upstream_ops = survivors
                op.upstream = tuple(
                    u.op_id if u.qid == op.qid else u.qualified()
                    for u in survivors
                )
        victim = self._by_qid[qid]
        # Cancel in topological dependency order so every query that read the
        # victim's output is itself already cancelled and purged.  If the
        # victim is still finished late (e.g. a cycle-free but waiting query
        # was stepped after the cancel), any leftover edge is severed here.
        for dep_qid in self._collect_cascade(qid):
            dep = self._by_qid[dep_qid]
            if dep.status in ("pending", "running"):
                dep.status = "cancelled"
                dep.cancel_tick = self.tick
                self._release_segments_of(
                    dep_qid, {op.qualified() for op in dep.ops}, report)
                self._purge_queues(
                    dep_qid, {op.qualified() for op in dep.ops}, report)
        report["released"] = sorted(set(report["released"]))

    # ------------------------------------------------------------------ run
    def run(self, *, cancel_at: Optional[Dict[str, int]] = None) -> ExecutionReport:
        """Execute until every live query completes or nothing can progress."""
        cancel_at = dict(cancel_at or {})
        for qid in cancel_at:
            if qid not in self._by_qid:
                raise EngineError(f"cancel scheduled for unknown query {qid!r}")
        stalled = False
        self.tick = 0
        while self.tick <= self.tick_limit:
            self._advance_spills()
            for qid, at in cancel_at.items():
                if at == self.tick and self._by_qid[qid].status in ("pending", "running"):
                    self.cancel_query(qid)
            if not self._live_queries():
                break
            if self.tick >= self.tick_limit:
                break
            progress = self._run_tick()
            self._check_completion()
            if not self._live_queries():
                break
            waiting = bool(self._pending_spill) or any(
                op.paused_until > self.tick
                for q in self._live_queries() for op in q.ops
            )
            if not progress and not waiting:
                # A live query whose producer was cancelled cannot restart;
                # cancel it (and its dependents) so no queue outlives its source.
                if self._dead_ops():
                    self._cancel_stuck()
                    if not self._live_queries():
                        break
                    self.tick += 1
                    continue
                self._log("stall", self._stall_note())
                stalled = True
                break
            self.tick += 1
        report = ExecutionReport(
            policy=self.policy.describe(),
            ticks=self.tick,
            completion_order=list(self.completion_order),
            events=self.events,
            spills=self.spills,
            cancellations=list(self.cancellations),
            final=self.pool.snapshot(),
            cancellations_requested=list(self.cancellations_requested),
        )
        if stalled:
            raise DeadlockError(
                f"stalled at tick {self.tick}: {self._stall_note()}") from None
        return report

    def _stall_note(self) -> str:
        ops = []
        for q in self._live_queries():
            for op in q.ops:
                ops.append(
                    f"{op.qualified()}(em={op.emitted}/{op.blocks},"
                    f"co={op.consumed},acc={op.accepted},"
                    f"pu={op.paused_until})")
        segs = [
            f"{r.sid}(q={r.qid},mem={r.mem_held},spill={r.spill_held},"
            f"conf={r.confirmed},refs={r.holders()})"
            for r in self.pool.live_segments()
        ]
        return "ops=[" + ", ".join(ops) + "] segments=[" + ", ".join(segs) + "]"


def check_no_dangling(engine: Engine) -> List[str]:
    """Find dangling references after a run (empty list means clean).

    Checks query state -> segments, segments -> holders, and byte accounting
    against pins.  Cancelled queries and their operators count as dead, so a
    leaked queue item or producer pin pointing at them is reported.
    """
    problems: List[str] = []
    live_ops: Dict[str, Operator] = {}
    for q in engine.queries:
        if q.status == "cancelled":
            continue
        for op in q.ops:
            live_ops[op.qualified()] = op

    for q in engine.queries:
        if q.status == "cancelled":
            continue
        for op in q.ops:
            for sid in op.pending_out:
                rec = engine.pool.peek(sid)
                if rec is None:
                    problems.append(f"{op.qualified()}: pending_out -> dead segment {sid}")
                    continue
                if ("p", op.qualified()) not in rec.refs:
                    problems.append(f"{op.qualified()}: pending_out {sid} lost producer pin")
            for sid in op.inbox:
                rec = engine.pool.peek(sid)
                if rec is None:
                    problems.append(f"{op.qualified()}: inbox -> dead segment {sid}")
                    continue
                if ("r", op.qualified()) not in rec.refs:
                    problems.append(f"{op.qualified()}: inbox {sid} lost reader pin")
            for up in op.upstream_ops:
                if up.qualified() not in live_ops:
                    problems.append(
                        f"{op.qualified()}: upstream edge to dead {up.qualified()}")

    for rec in engine.pool.live_segments():
        if not rec.refs:
            problems.append(f"{rec.sid}: live with no references")
        for kind, op_id in rec.refs:
            owner = live_ops.get(op_id)
            if owner is None:
                problems.append(f"{rec.sid}: {kind}-pin from dead operator {op_id}")
            elif kind == "p" and owner.qid != rec.qid:
                problems.append(f"{rec.sid}: producer pin from another query")
        if rec.spill_pending:
            problems.append(f"{rec.sid}: left with a pending spill")
        if rec.mem_held and not rec.refs:
            problems.append(f"{rec.sid}: {rec.mem_held} memory charged with no refs")

    seg_mem = sum(r.mem_held for r in engine.pool.live_segments())
    scratch_mem = sum(a for _, k, a in engine.pool.reservations.values()
                      if k == "memory")
    seg_spill = sum(r.spill_held for r in engine.pool.live_segments())
    scratch_spill = sum(a for _, k, a in engine.pool.reservations.values()
                        if k == "spill")
    if engine.pool.memory_used != seg_mem + scratch_mem:
        problems.append(
            f"memory accounting mismatch: pool={engine.pool.memory_used} "
            f"pinned={seg_mem} scratch={scratch_mem}")
    if engine.pool.spill_used != seg_spill + scratch_spill:
        problems.append(
            f"spill accounting mismatch: pool={engine.pool.spill_used} "
            f"pinned={seg_spill} scratch={scratch_spill}")
    return problems

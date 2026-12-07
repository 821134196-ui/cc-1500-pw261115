"""Staging pool: shared, bounded memory and spill quota with segment refcounts.

The pool answers only accounting questions -- may a query hold more bytes,
which segments could move to disk, who still references a segment.  Admission
ordering lives in ``engine.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set


class PoolError(Exception):
    """Base class for staging-pool failures."""


class MemoryPressure(PoolError):
    """A memory reservation does not fit."""


class SpillPressure(PoolError):
    """A spill reservation does not fit."""


class SpilledSegmentError(PoolError):
    """A segment was read after its spill quota had already been returned."""


class NoSuchSegmentError(PoolError):
    """A segment id is unknown or no longer live."""


@dataclass
class SegmentRecord:
    sid: str
    qid: str
    producer: str
    size: int
    mem_held: int = 0
    spill_held: int = 0
    spill_pending: bool = False
    spilled: bool = False
    confirmed: bool = False
    # ("p", producer_op) and ("r", reader_op) pins
    refs: Set[tuple] = field(default_factory=set)
    released: bool = False
    created_seq: int = 0

    @property
    def referenced(self) -> bool:
        return bool(self.refs)

    def holders(self) -> List[str]:
        return sorted(f"{kind}:{op}" for kind, op in self.refs)


class StagingPool:
    """A hard-capped budget of memory bytes and spill bytes."""

    def __init__(self, memory_bytes: int, spill_bytes: int):
        if memory_bytes < 0 or spill_bytes < 0:
            raise ValueError("limits must be non-negative")
        self.memory_limit = memory_bytes
        self.spill_limit = spill_bytes
        self.memory_used = 0
        self.spill_used = 0
        self._seq = 0
        self.records: Dict[str, SegmentRecord] = {}
        self.released_ids: Set[str] = set()
        self.per_query: Dict[str, Dict[str, int]] = {}
        # token -> (qid, kind, amount); for operator scratch that is not a segment
        self.reservations: Dict[str, tuple] = {}

    # ---------------------------------------------------------------- charges
    def charge(self, qid: str, kind: str, amount: int) -> None:
        bucket = self.per_query.setdefault(qid, {"memory": 0, "spill": 0})
        bucket[kind] += amount
        if bucket[kind] < 0:  # pragma: no cover
            raise AssertionError(f"negative {kind} charge for {qid}")

    def charges(self, qid: str) -> Dict[str, int]:
        return dict(self.per_query.get(qid, {"memory": 0, "spill": 0}))

    def free_memory(self) -> int:
        return self.memory_limit - self.memory_used

    def free_spill(self) -> int:
        return self.spill_limit - self.spill_used

    # ------------------------------------------------------- segment registry
    def register(self, sid: str, qid: str, producer: str, size: int) -> SegmentRecord:
        if size < 0:
            raise ValueError("segment size must be non-negative")
        existing = self.records.get(sid)
        if existing is not None and not existing.released:
            raise PoolError(f"segment {sid!r} already live")
        self._seq += 1
        rec = SegmentRecord(sid=sid, qid=qid, producer=producer, size=size,
                            created_seq=self._seq)
        rec.refs.add(("p", producer))
        self.records[sid] = rec
        self.released_ids.discard(sid)
        return rec

    def get(self, sid: str) -> SegmentRecord:
        rec = self.records.get(sid)
        if rec is None or rec.released:
            raise NoSuchSegmentError(f"segment {sid!r} is not live")
        return rec

    def peek(self, sid: str) -> Optional[SegmentRecord]:
        rec = self.records.get(sid)
        if rec is None or rec.released:
            return None
        return rec

    def add_reader(self, sid: str, reader_op: str) -> None:
        self.get(sid).refs.add(("r", reader_op))

    def hand_off(self, sid: str, reader_op: str) -> SegmentRecord:
        """Accept a segment: the reader pins it, the producer pin drops.

        This is also the point where the segment becomes confirmed, i.e. the
        only point after which it may be moved to disk.
        """
        rec = self.get(sid)
        rec.refs.add(("r", reader_op))
        rec.refs.discard(("p", rec.producer))
        rec.confirmed = True
        return rec

    def finish_reader(self, sid: str, reader_op: str) -> bool:
        rec = self.get(sid)
        rec.refs.discard(("r", reader_op))
        if not rec.refs:
            self.release(sid)
            return True
        return False

    def release(self, sid: str) -> None:
        rec = self.peek(sid)
        if rec is None:
            return
        if rec.spill_pending:
            self._return(rec, "spill")
            rec.spill_pending = False
        if rec.mem_held:
            self._return(rec, "memory")
        if rec.spill_held:
            self._return(rec, "spill")
        rec.released = True
        rec.refs.clear()
        self.released_ids.add(sid)

    def _return(self, rec: SegmentRecord, kind: str) -> None:
        amount = rec.mem_held if kind == "memory" else rec.spill_held
        if kind == "memory":
            self.memory_used -= amount
            rec.mem_held = 0
        else:
            self.spill_used -= amount
            rec.spill_held = 0
        self.charge(rec.qid, kind, -amount)

    # ------------------------------------------------------------- memory
    def reserve_memory(self, sid: str, amount: int) -> None:
        rec = self.get(sid)
        if amount > self.free_memory():
            raise MemoryPressure(
                f"need {amount} bytes for {sid!r}, only {self.free_memory()} free")
        self.memory_used += amount
        self.charge(rec.qid, "memory", amount)
        rec.mem_held += amount

    def shrink_memory(self, sid: str, amount: int) -> None:
        """Return scratch memory early while keeping the segment's data bytes."""
        rec = self.get(sid)
        amount = min(amount, rec.mem_held)
        self.memory_used -= amount
        rec.mem_held -= amount
        self.charge(rec.qid, "memory", -amount)

    # --------------------------------------------------------------- spill
    def reserve_spill(self, sid: str, amount: int) -> None:
        rec = self.get(sid)
        if rec.spill_pending or rec.spilled:
            raise PoolError(f"{sid!r} is already pending-spill or spilled")
        if amount > self.free_spill():
            raise SpillPressure(
                f"need {amount} bytes for {sid!r}, only {self.free_spill()} free")
        self.spill_used += amount
        self.charge(rec.qid, "spill", amount)
        rec.spill_held += amount
        rec.spill_pending = True

    def abort_spill(self, sid: str) -> None:
        rec = self.peek(sid)
        if rec is None or not rec.spill_pending:
            return
        self._return(rec, "spill")
        rec.spill_pending = False

    def commit_spill(self, sid: str) -> None:
        """The disk write finished: keep the spill bytes, free the memory copy."""
        rec = self.peek(sid)
        if rec is None or not rec.spill_pending:
            return
        rec.spill_pending = False
        rec.spilled = True
        if rec.mem_held:
            self._return(rec, "memory")

    def spill_candidates(self, exclude: Iterable[str] = ()) -> List[SegmentRecord]:
        """Confirmed, memory-resident segments that a spill could evict."""
        ex = set(exclude)
        out = [
            rec for rec in self.records.values()
            if not rec.released and rec.confirmed and not rec.spilled
            and not rec.spill_pending and rec.mem_held > 0 and rec.sid not in ex
        ]
        out.sort(key=lambda r: (-r.mem_held, r.created_seq))
        return out

    # ----------------------------------------------------------- workspaces
    def reserve_workspace(self, token: str, qid: str, kind: str, amount: int) -> bool:
        """Reserve bytes for operator scratch not attached to a segment."""
        if token in self.reservations:
            raise PoolError(f"reservation {token!r} already exists")
        if kind not in ("memory", "spill"):
            raise ValueError(f"unknown reservation kind {kind!r}")
        free = self.free_memory() if kind == "memory" else self.free_spill()
        if amount > free:
            return False
        if kind == "memory":
            self.memory_used += amount
        else:
            self.spill_used += amount
        self.charge(qid, kind, amount)
        self.reservations[token] = (qid, kind, amount)
        return True

    def release_workspace(self, token: str) -> None:
        res = self.reservations.pop(token, None)
        if res is None:
            return
        qid, kind, amount = res
        if kind == "memory":
            self.memory_used -= amount
        else:
            self.spill_used -= amount
        self.charge(qid, kind, -amount)

    # ---------------------------------------------------------- introspection
    def live_segments(self) -> Iterable[SegmentRecord]:
        return (r for r in self.records.values() if not r.released)

    def snapshot(self) -> Dict[str, object]:
        return {
            "memory_limit": self.memory_limit,
            "spill_limit": self.spill_limit,
            "memory_used": self.memory_used,
            "spill_used": self.spill_used,
            "live_segments": sum(1 for r in self.records.values() if not r.released),
            "released_segments": len(self.released_ids),
            "spilled_segments": sum(1 for r in self.records.values() if r.spilled),
            "workspaces": sorted(self.reservations),
            "per_query": {q: dict(v) for q, v in self.per_query.items()},
        }

    def dangling_refs(self) -> List[str]:
        problems = []
        for rec in self.records.values():
            if rec.released and rec.refs:
                problems.append(f"{rec.sid}: released with refs {rec.holders()}")
            if not rec.released and not rec.refs:
                problems.append(f"{rec.sid}: live but unreferenced")
        return problems

    def assert_balanced(self) -> None:
        if self.memory_used != 0:
            raise AssertionError(f"memory leak: {self.memory_used} bytes charged")
        if self.spill_used != 0:
            raise AssertionError(f"spill leak: {self.spill_used} bytes charged")
        if self.reservations:
            raise AssertionError(f"leaked workspaces: {sorted(self.reservations)}")
        bad = self.dangling_refs()
        if bad:
            raise AssertionError("dangling segments: " + "; ".join(bad))

    def assert_clean_end(self) -> None:
        self.assert_balanced()
        live = list(self.live_segments())
        if live:
            raise AssertionError("live segments at end: " + ", ".join(r.sid for r in live))

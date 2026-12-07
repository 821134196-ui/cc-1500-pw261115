"""Ready-made execution graphs used by the tests and the walkthrough.

Each builder returns ``(pool, queries, fixed_policy, borrow_policy)`` so the
same graph can be executed under both quota regimes and compared.
"""

from __future__ import annotations

from typing import List, Tuple

from .engine import (
    BoundedBorrowPolicy,
    Engine,
    ExecutionReport,
    FixedPolicy,
    Operator,
    Query,
    check_no_dangling,
)
from .pool import StagingPool


Build = Tuple[StagingPool, List[Query], FixedPolicy, BoundedBorrowPolicy]


def _fresh(queries: List[Tuple[str, List[Operator]]]) -> List[Query]:
    """Build independent Operator instances so both policies get clean state."""
    built = []
    for qid, spec in queries:
        ops = []
        for op in spec:
            ops.append(
                Operator(
                    op.op_id, op.qid, op.blocks, op.block_size,
                    upstream=op.upstream,
                    spill_per_block=op.spill_per_block,
                    workspace=op.workspace,
                    pause_ticks=dict(op.pause_ticks),
                )
            )
        built.append(Query(qid, ops, priority=0))
    return built


def slow_consumer(
    *, memory: int = 48, spill: int = 32, pause_after: int = 2, pause_len: int = 4,
) -> Build:
    """A disk-writing query beside a query whose sink stalls.

    ``q1`` produces six 8-byte blocks; its sink pauses for ``pause_len`` ticks
    after ``pause_after`` consumed blocks, so q1's remaining output sits
    unconfirmed and pinned in memory.  ``q2`` writes each block to disk and
    must acquire memory and spill quota atomically.
    """

    def spec() -> List[Tuple[str, List[Operator]]]:
        q1_src = Operator("LOAD", "q1", blocks=6, block_size=8)
        q1_sink = Operator("SHOW", "q1", blocks=0, block_size=0,
                           upstream=("LOAD",),
                           pause_ticks={pause_after: pause_len})
        q2_disk = Operator("BUILD", "q2", blocks=4, block_size=8,
                           spill_per_block=8)
        q2_sink = Operator("SCAN", "q2", blocks=0, block_size=0,
                           upstream=("BUILD",))
        return [("q1", [q1_src, q1_sink]), ("q2", [q2_disk, q2_sink])]

    queries = _fresh(spec())
    pool = StagingPool(memory, spill)
    fixed = FixedPolicy(
        {"q1": memory // 2, "q2": memory // 2},
        {"q1": spill // 2, "q2": spill // 2},
    )
    borrow = BoundedBorrowPolicy(
        memory_floors={"q1": 16, "q2": 16},
        memory_ceilings={"q1": memory, "q2": memory},
        spill_floors={"q1": 8, "q2": 8},
        spill_ceilings={"q1": spill, "q2": spill},
    )
    return pool, queries, fixed, borrow


def cancel_midway(*, memory: int = 64, spill: int = 32) -> Build:
    """Cancel a slow-producing query while a dependent and an independent run.

    ``q1`` feeds sink ``SHOW`` (which pauses early) and also feeds ``q3``
    across a query boundary.  Cancelling q1 mid-run must cascade to q3, purge
    every queue item, and return all quota; ``q2`` (disk-writer) must still
    complete.
    """

    def spec() -> List[Tuple[str, List[Operator]]]:
        q1_src = Operator("LOAD", "q1", blocks=8, block_size=8)
        q1_sink = Operator("SHOW", "q1", blocks=0, block_size=0,
                           upstream=("LOAD",), pause_ticks={1: 20})
        q2_disk = Operator("BUILD", "q2", blocks=6, block_size=8,
                           spill_per_block=8)
        q2_sink = Operator("SCAN", "q2", blocks=0, block_size=0,
                           upstream=("BUILD",))
        q3_mirror = Operator("MIRROR", "q3", blocks=10, block_size=8,
                             upstream=("q1/LOAD",), pause_ticks={2: 30},
                             prefetch=2)
        q3_sink = Operator("STORE", "q3", blocks=0, block_size=0,
                           upstream=("MIRROR",))
        return [
            ("q1", [q1_src, q1_sink]),
            ("q2", [q2_disk, q2_sink]),
            ("q3", [q3_mirror, q3_sink]),
        ]

    queries = _fresh(spec())
    pool = StagingPool(memory, spill)
    fixed = FixedPolicy(
        {"q1": 16, "q2": 24, "q3": 24},
        {"q1": 8, "q2": 16, "q3": 8},
    )
    borrow = BoundedBorrowPolicy(
        memory_floors={"q1": 16, "q2": 16, "q3": 16},
        memory_ceilings={"q1": 40, "q2": 64, "q3": 40},
        spill_floors={"q1": 8, "q2": 8, "q3": 8},
        spill_ceilings={"q1": 32, "q2": 32, "q3": 32},
    )
    return pool, queries, fixed, borrow


def quota_contention(
    *, memory: int = 32, spill: int = 24,
) -> Build:
    """Two disk-writing queries competing for a tight memory/spill pair.

    Every emission on either side needs 8 bytes of memory and 8 of spill at
    once, so half-acquired pairs are impossible by construction: whichever
    query is admitted finishes its block before the other can hold anything.
    """

    def spec() -> List[Tuple[str, List[Operator]]]:
        q1_disk = Operator("SORT", "q1", blocks=5, block_size=8,
                           spill_per_block=8, workspace=4)
        q1_sink = Operator("OUT", "q1", blocks=0, block_size=0,
                           upstream=("SORT",), pause_ticks={1: 2})
        q2_disk = Operator("SORT", "q2", blocks=5, block_size=8,
                           spill_per_block=8, workspace=4)
        q2_sink = Operator("OUT", "q2", blocks=0, block_size=0,
                           upstream=("SORT",))
        return [("q1", [q1_disk, q1_sink]), ("q2", [q2_disk, q2_sink])]

    queries = _fresh(spec())
    pool = StagingPool(memory, spill)
    fixed = FixedPolicy(
        {"q1": memory // 2, "q2": memory // 2},
        {"q1": spill // 2, "q2": spill // 2},
    )
    borrow = BoundedBorrowPolicy(
        memory_floors={"q1": 12, "q2": 12},
        memory_ceilings={"q1": memory, "q2": memory},
        spill_floors={"q1": 8, "q2": 8},
        spill_ceilings={"q1": spill, "q2": spill},
    )
    return pool, queries, fixed, borrow


def eviction_backlog(
    *, memory: int = 40, spill: int = 40,
) -> Build:
    """A slow consumer whose confirmed backlog is pushed onto disk.

    ``q1`` emits ten 8-byte blocks but its sink pauses often, so one or more
    blocks sit accepted-but-unconsumed.  ``q2``'s disk writer needs memory
    that q1's backlog occupies; the engine must evict a confirmed q1 block
    (freeing memory, spending spill quota) before q2 can emit -- and the only
    memory q2 is allowed to see is its own slice, so this works even under
    fixed shares.  The default fixed shares are deliberately asymmetric: q1
    owns most of the memory, q2 owns almost all of the spill.
    """

    def spec() -> List[Tuple[str, List[Operator]]]:
        q1_src = Operator("LOAD", "q1", blocks=10, block_size=8)
        q1_sink = Operator("SHOW", "q1", blocks=0, block_size=0,
                           upstream=("LOAD",), pause_ticks={1: 3, 4: 3})
        q2_disk = Operator("BUILD", "q2", blocks=6, block_size=8,
                           spill_per_block=8)
        q2_sink = Operator("SCAN", "q2", blocks=0, block_size=0,
                           upstream=("BUILD",))
        return [("q1", [q1_src, q1_sink]), ("q2", [q2_disk, q2_sink])]

    queries = _fresh(spec())
    pool = StagingPool(memory, spill)
    fixed = FixedPolicy(
        {"q1": 24, "q2": 16}, {"q1": 32, "q2": 8},
    )
    borrow = BoundedBorrowPolicy(
        memory_floors={"q1": 8, "q2": 8},
        memory_ceilings={"q1": memory, "q2": memory},
        spill_floors={"q1": 8, "q2": 8},
        spill_ceilings={"q1": spill, "q2": spill},
    )
    return pool, queries, fixed, borrow

def run_fixed(build: Build, **run_kw) -> ExecutionReport:
    """Run a *fresh* build under the fixed-share policy."""
    pool, queries, fixed, _ = rebuild(build)
    return Engine(pool, queries, fixed).run(**run_kw)


def run_borrow(build: Build, **run_kw) -> ExecutionReport:
    """Run a *fresh* build under the bounded-borrow policy."""
    pool, queries, _, borrow = rebuild(build)
    return Engine(pool, queries, borrow).run(**run_kw)


def rebuild(build: Build) -> Build:
    """Clone a build so the same graph can be executed twice."""
    _, queries, fixed, borrow = build
    clone = _fresh([(q.qid, q.ops) for q in queries])
    pool = StagingPool(build[0].memory_limit, build[0].spill_limit)
    return pool, clone, fixed, borrow


def compare(
    builder,
    **builder_kw,
) -> Tuple[ExecutionReport, ExecutionReport]:
    """Run the same graph under both policies and return both reports."""
    fixed_build = builder(**builder_kw)
    borrow_build = builder(**builder_kw)
    return run_fixed(fixed_build), run_borrow(borrow_build)


def assert_clean(engine: Engine) -> None:
    problems = check_no_dangling(engine)
    if problems:
        raise AssertionError("dangling: " + "; ".join(problems))

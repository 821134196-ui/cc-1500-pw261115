"""exepipe -- parallel execution engine with shared, bounded staging.

Quick start::

    from exepipe import Engine, StagingPool, Query, Operator, FixedPolicy
"""

from .engine import (
    BoundedBorrowPolicy,
    DeadlockError,
    Engine,
    EngineError,
    ExecutionReport,
    FixedPolicy,
    Operator,
    Query,
    Segment,
    check_no_dangling,
)
from .pool import (
    MemoryPressure,
    NoSuchSegmentError,
    PoolError,
    SpillPressure,
    SpilledSegmentError,
    StagingPool,
)

__all__ = [
    "Engine",
    "EngineError",
    "DeadlockError",
    "ExecutionReport",
    "FixedPolicy",
    "BoundedBorrowPolicy",
    "Segment",
    "Operator",
    "Query",
    "StagingPool",
    "PoolError",
    "MemoryPressure",
    "SpillPressure",
    "SpilledSegmentError",
    "NoSuchSegmentError",
    "check_no_dangling",
]

import random

from exepipe import (
    BoundedBorrowPolicy,
    DeadlockError,
    Engine,
    FixedPolicy,
    Operator,
    Query,
    StagingPool,
    check_no_dangling,
)

random.seed(11)
fail = 0
trials = 0


def mk(op_id, qid, blocks, size, up=(), pause=None, pf=1, spill=0):
    return Operator(op_id, qid, blocks, size, upstream=up,
                    spill_per_block=spill, pause_ticks=dict(pause or {}),
                    prefetch=pf)


def clone(queries):
    return [
        Query(q.qid, [
            Operator(o.op_id, o.qid, o.blocks, o.block_size,
                     upstream=o.upstream, spill_per_block=o.spill_per_block,
                     workspace=o.workspace, pause_ticks=dict(o.pause_ticks),
                     prefetch=o.prefetch)
            for o in q.ops
        ])
        for q in queries
    ]


for trial in range(300):
    mem = random.choice([32, 48, 64, 80])
    sp = random.choice([16, 24, 32])
    qs = [
        Query("q1", [
            mk("L", "q1", random.randint(3, 9), 8),
            mk("S", "q1", 0, 0, ("L",),
               pause={random.randint(0, 3): random.randint(1, 10)},
               pf=random.choice([1, 2, 3])),
        ]),
        Query("q2", [
            mk("D", "q2", random.randint(1, 6), 8,
               spill=random.choice([4, 8]),
               pause={random.randint(0, 2): random.randint(1, 5)}, pf=2),
            mk("T", "q2", 0, 0, ("D",)),
        ]),
        Query("q3", [
            mk("M", "q3", random.randint(3, 9), 8, up=("q1/L",),
               pause={random.randint(0, 2): random.randint(1, 8)},
               pf=random.choice([1, 2])),
            mk("C", "q3", 0, 0, ("M",)),
        ]),
    ]
    for pol in ("fixed", "borrow"):
        qq = clone(qs)
        if pol == "fixed":
            policy = FixedPolicy(
                {"q1": mem // 2, "q2": mem // 4, "q3": mem // 4},
                {"q1": sp // 2, "q2": sp // 4, "q3": sp // 4},
            )
        else:
            policy = BoundedBorrowPolicy(
                {"q1": 8, "q2": 8, "q3": 8},
                {"q1": mem, "q2": mem, "q3": mem},
                {"q1": 4, "q2": 4, "q3": 4},
                {"q1": sp, "q2": sp, "q3": sp},
            )
        cancel = {"q1": random.randint(1, 9)} if random.random() < 0.6 else None
        trials += 1
        try:
            eng = Engine(StagingPool(mem, sp), qq, policy, tick_limit=500)
            eng.run(cancel_at=cancel)
        except DeadlockError:
            pass
        d = check_no_dangling(eng)
        if d:
            fail += 1
            print("DANG", trial, pol, d[:3])
print("3-query stress trials:", trials, "failures:", fail)

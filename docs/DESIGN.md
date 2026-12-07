# exepipe — parallel queries over one bounded staging pool

Small, deterministic, tick-driven engine for executing several query DAGs
concurrently while they share one hard-capped pool of memory and spill
(disk) quota. It implements the four behaviours asked for:

1. **Spill quota** — memory and disk are two separate, hard limits.
2. **Dependency-aware scheduling** — a query runs after every query it
   depends on; inside a query, consumers drain before producers emit.
3. **Segment reclamation on cancellation** — a cancel cascades to dependents
   and releases every segment, pin, and in-flight write it owned.
4. **No half-acquired resource pairs** — every emission acquires memory and
   spill atomically; every eviction plan is all-or-nothing.

Run the tests and the walkthrough:

```bash
python3 -m unittest discover -s tests -v
python3 -m exepipe.walkthrough
```

## Concepts

| term | meaning |
| --- | --- |
| **segment** | one block of rows emitted by an operator; the unit of memory and spill accounting |
| **pool** | `StagingPool(memory_bytes, spill_bytes)`; a hard budget shared by all queries |
| **confirmed** | a segment accepted by a downstream operator; only confirmed segments may be evicted |
| **pin** | a `("p", producer)` or `("r", reader)` reference keeping a segment alive |
| **prefetch window** | accepted-but-unconsumed blocks an operator may bank (default 1) |
| **spill** | moving a segment's bytes from memory quota to disk quota; the segment stays readable |

### Why a paused downstream pins upstream memory

An operator accepts an upstream segment (`hand_off`) and then consumes it.
The read gate is the prefetch window, not the pause flag:

* `prefetch == 1` — a paused consumer accepts nothing, so the producer's
  output stays **queued and unconfirmed**: pinned in memory, not evictable.
  This is the "upstream wrote a segment that is not yet confirmed" state.
* `prefetch > 1` — a paused consumer keeps filling its window, so banked
  blocks become **confirmed backlog**, which the pool may evict (freeing
  memory, spending the producer's spill share). This is the "another query
  needs disk to make progress" state.

Both states appear in `slow_consumer` and `cancel_midway`.

### Atomic admission

```
memory + spill  ── one emission ──▶  (both or neither)
```

`_ensure_memory` first checks the full request; on failure `_plan_eviction`
simulates evicting confirmed segments **in a copy** of the quota view and
returns `None` unless the complete request then fits policy and pool limits.
Only a complete plan is applied. With `spill_delay > 0` a write is in flight
for several ticks: quota is held but not yet free, the scheduler counts that
as *waiting* rather than stalling, and a cancellation aborts the pending
write before releasing.

Consequences, both tested:

* an emission never holds memory while waiting for spill (or vice versa);
* two operators cannot each hold half of a pair and wait on each other;
* a rejected plan leaves **zero** trace (no partial eviction, no orphaned
  spill reservation).

### Dependency-aware scheduling

* Queries are ordered by priority then topologically: a query that consumes
  `"query/operator"` output runs after that query.
* Each live query is stepped in four phases per tick: drain consumers,
  accept, drain again, then emit sources-before-transforms. A downstream
  never reserves quota for input that does not exist yet.
* Only **active** queries (work remaining and not merely paused) are
  scheduled, so a stalled consumer cannot monopolise quota it cannot release.

### Cancellation and reclamation

`cancel_query(qid)`:

1. finds the transitive closure of queries reading `qid`'s output and cancels
   all of them (otherwise a live queue would hold a reclaimed producer's
   segments forever);
2. releases every segment produced by a cancelled operator outright, even if
   a dependent had already accepted it (that dependent is cancelled too);
3. drops reader pins a cancelled query held on other queries' segments;
4. purges every surviving operator's inbox, pending queue, and upstream edge
   into the cancelled scope;
5. aborts pending spill writes.

After a run, `check_no_dangling(engine)` verifies both directions — query
state → segments and segments → pins — plus byte accounting, reporting any
pin whose owner is cancelled/done but still holds state.

## Quota policies

`FixedPolicy(memory_shares, spill_shares)` — each query owns a slice; idle
capacity is not transferable. Simple and starvation-free, but a query that is
momentarily idle leaves its slice unused.

`BoundedBorrowPolicy(floors, ceilings...)` — every live query is guaranteed
its floor; idle bytes above other queries' remaining floors may be borrowed,
up to the borrower's ceiling. Floors stop shielding capacity as soon as a
query finishes, so a lone query can use the whole pool.

## Completion orders

Same graph, both policies (`python3 -m exepipe.walkthrough` prints these plus
full event traces). "→" reads "completes before".

| graph | fixed shares | bounded borrow |
| --- | --- | --- |
| slow_consumer (paused sink beside disk writer) | `q2@4 → q1@8`, 1 spill | `q2@4 → q1@8`, 0 spills |
| eviction_backlog (forced backlog) | `q2@6 → q1@12`, 1 spill | `q2@6 → q1@12`, 0 spills |
| quota_contention (two disk writers) | `q2@5 → q1@6` | `q1@5 → q2@5` (tie-break by id) |
| cancel_midway (cancel q1 at tick 5) | `q2@6`; q1→q3 cascade, 2 segments reclaimed | same |

Why the orders differ:

* **Fixed**: q1's 24-byte slice cannot hold its six-block backlog once the
  sink pauses, so it must evict a confirmed block to disk (spending its 32
  bytes of spill) before it can emit the last blocks. q2's 16-byte slice and
  8-byte spill let it finish two blocks before q1.
* **Borrow**: q1 may borrow above q2's floor and its ceiling reaches the
  whole pool, so it never needs to spill; q2 finishes first only because it
  is smaller. In `quota_contention` the two symmetric queries tie at tick 5
  and the priority/id tie-break decides who is recorded first.
* **Cancel**: q1 is cancelled at tick 5, which cascades to its reader q3;
  the independent q2 (disk writer) completes at tick 6. Every queue item,
  producer pin, reader pin, and pending spill is gone; `check_no_dangling`
  reports nothing and the pool ends at 0/0 bytes with 0 live segments.

## Layout

```
exepipe/pool.py        StagingPool, segment pins, reservations, accounting
exepipe/engine.py      Operator/Query, policies, scheduler, cancellation, checks
exepipe/scenarios.py   the four graphs, runnable under either policy
exepipe/walkthrough.py human-readable traces and the order table
tests/test_engine.py   23 unit tests (pool, admission, eviction, cancel, policies)
```

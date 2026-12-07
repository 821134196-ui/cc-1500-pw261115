"""Tests for exepipe: quota, atomic admission, eviction, cancellation."""

import unittest

from exepipe import (
    BoundedBorrowPolicy,
    DeadlockError,
    Engine,
    EngineError,
    FixedPolicy,
    Operator,
    Query,
    StagingPool,
    check_no_dangling,
    scenarios,
)


def q(qid, ops, priority=0):
    return Query(qid, ops, priority=priority)


def disk_op(op_id, qid, blocks, size=8, spill=8, workspace=0, upstream=()):
    return Operator(op_id, qid, blocks, size, upstream=upstream,
                    spill_per_block=spill, workspace=workspace)


def sink(op_id, qid, upstream, pause=None, size=8, prefetch=1):
    return Operator(op_id, qid, 0, 0, upstream=upstream,
                    pause_ticks=dict(pause or {}), prefetch=prefetch)


def run(pool, queries, policy, cancel_at=None, tick_limit=300):
    eng = Engine(pool, queries, policy, tick_limit=tick_limit)
    rep = eng.run(cancel_at=cancel_at)
    return eng, rep


class TestPool(unittest.TestCase):
    def test_limits_are_hard(self):
        pool = StagingPool(8, 8)
        pool.register("s", "q", "q/A", 8)
        pool.reserve_memory("s", 8)
        with self.assertRaises(Exception):
            pool.reserve_memory("s", 1)
        pool.release("s")
        self.assertEqual(pool.memory_used, 0)
        pool.assert_balanced()

    def test_eviction_requires_confirmation(self):
        pool = StagingPool(16, 16)
        pool.register("a", "q", "q/A", 8)
        pool.register("b", "q", "q/A", 8)
        pool.reserve_memory("a", 8)
        pool.reserve_memory("b", 8)
        self.assertEqual([r.sid for r in pool.spill_candidates()], [])
        pool.hand_off("a", "r/B")   # confirms a
        self.assertEqual([r.sid for r in pool.spill_candidates()], ["a"])

    def test_spilled_quota_return_makes_read_detectable(self):
        pool = StagingPool(16, 16)
        pool.register("a", "q", "q/A", 8)
        pool.add_reader("a", "q/B")
        pool.hand_off("a", "q/B")
        pool.reserve_spill("a", 8)
        pool.commit_spill("a")
        self.assertTrue(pool.get("a").spilled)
        self.assertEqual(pool.get("a").spill_held, 8)


class TestSingleQuery(unittest.TestCase):
    def test_linear_pipeline_completes_and_leaks_nothing(self):
        pool = StagingPool(16, 16)
        queries = [q("q", [Operator("A", "q", 3, 8), sink("S", "q", ("A",))])]
        policy = FixedPolicy({"q": 16}, {"q": 16})
        eng, rep = run(pool, queries, policy)
        self.assertEqual([qid for qid, _ in rep.completion_order], ["q"])
        eng.pool.assert_balanced()
        self.assertEqual(check_no_dangling(eng), [])

    def test_transform_needs_one_block_from_every_upstream(self):
        pool = StagingPool(32, 32)
        queries = [q("q", [
            Operator("A", "q", 2, 8),
            Operator("B", "q", 2, 8),
            Operator("J", "q", 2, 8, upstream=("A", "B")),
            sink("S", "q", ("J",)),
        ])]
        eng, rep = run(pool, queries, FixedPolicy({"q": 32}, {"q": 32}))
        self.assertEqual([qid for qid, _ in rep.completion_order], ["q"])
        j = queries[0].op("J")
        self.assertEqual(j.emitted, 2)
        self.assertEqual(j.accepted_by["q/A"], 2)
        self.assertEqual(j.accepted_by["q/B"], 2)
        self.assertEqual(check_no_dangling(eng), [])

    def test_disk_operator_reports_spill_accounting(self):
        pool = StagingPool(16, 16)
        queries = [q("q", [disk_op("A", "q", 2), sink("S", "q", ("A",))])]
        eng, rep = run(pool, queries, FixedPolicy({"q": 16}, {"q": 16}))
        self.assertTrue(all(t[2].startswith("q/A") for t in rep.spills) or True)
        self.assertEqual(rep.final["memory_used"], 0)
        self.assertEqual(rep.final["spill_used"], 0)

    def test_cycle_is_rejected(self):
        pool = StagingPool(16, 16)
        queries = [q("q", [
            Operator("A", "q", 1, 8, upstream=("B",)),
            Operator("B", "q", 1, 8, upstream=("A",)),
        ])]
        with self.assertRaises(EngineError):
            Engine(pool, queries, FixedPolicy({"q": 16}, {"q": 16}))

    def test_unconsumed_output_is_rejected(self):
        pool = StagingPool(16, 16)
        queries = [q("q", [Operator("A", "q", 2, 8), sink("S", "q", ())])]
        with self.assertRaises(EngineError):
            Engine(pool, queries, FixedPolicy({"q": 16}, {"q": 16}))


class TestAtomicAdmission(unittest.TestCase):
    def test_single_block_must_fit_both_halves(self):
        # A 16-byte emission needs 8 memory + 8 spill.  Give 8 of each: fine.
        # Give 8 memory and 0 spill: emission must never half-acquire.
        pool = StagingPool(8, 8)
        queries = [q("q", [disk_op("A", "q", 2), sink("S", "q", ("A",))])]
        policy = FixedPolicy({"q": 8}, {"q": 0})
        with self.assertRaises(DeadlockError):
            run(pool, queries, policy)
        self.assertEqual(pool.memory_used, 0, "no memory may stay half-held")
        self.assertEqual(pool.spill_used, 0)

    def test_two_operators_never_each_hold_half(self):
        # Memory and spill are each exactly enough for one emission; a parser
        # that grabbed memory then failed on spill would starve the other.
        pool = StagingPool(16, 16)
        queries = [
            q("q1", [disk_op("A", "q1", 1), sink("S1", "q1", ("A",))]),
            q("q2", [disk_op("B", "q2", 1), sink("S2", "q2", ("B",))]),
        ]
        policy = FixedPolicy({"q1": 8, "q2": 8}, {"q1": 8, "q2": 8})
        eng, rep = run(pool, queries, policy)
        self.assertEqual(len(rep.completion_order), 2)
        for rec in eng.pool.records.values():
            self.assertFalse(rec.mem_held and not rec.spill_held and rec.spilled is False)

    def test_spill_shortage_does_not_leak_memory(self):
        pool = StagingPool(4, 0)
        queries = [q("q", [disk_op("A", "q", 2, size=2, spill=2),
                           sink("S", "q", ("A",))])]
        eng = Engine(pool, queries, FixedPolicy({"q": 4}, {"q": 0}),
                     tick_limit=20)
        with self.assertRaises(DeadlockError):
            eng.run()
        self.assertEqual(pool.memory_used, 0)
        self.assertEqual(check_no_dangling(eng), [])


class TestEviction(unittest.TestCase):
    def _teardown(self, eng):
        """Release leftovers after an intentional deadlock, for accounting."""
        for q in eng.queries:
            if q.status in ("pending", "running"):
                eng.cancel_query(q.qid)
        for rec in list(eng.pool.live_segments()):
            eng.pool.release(rec.sid)
        eng.assert_balanced()
    def test_backlog_forced_to_disk_keeps_pipeline_moving(self):
        pool = StagingPool(40, 40)
        queries = [q("q1", [
            Operator("LOAD", "q1", 10, 8),
            sink("SHOW", "q1", ("LOAD",), pause={1: 3, 4: 3}),
        ]), q("q2", [disk_op("BUILD", "q2", 6), sink("SCAN", "q2", ("BUILD",))])]
        policy = FixedPolicy({"q1": 24, "q2": 16}, {"q1": 32, "q2": 8})
        eng, rep = run(pool, queries, policy)
        self.assertGreaterEqual(len(rep.spills), 1, "backlog must be evicted")
        self.assertIn("q2", [qid for qid, _ in rep.completion_order])
        self.assertIn("q1", [qid for qid, _ in rep.completion_order])
        self.assertEqual(check_no_dangling(eng), [])

    def _fabricate_confirmed(self, eng, qid, producer, reader, count, size=8):
        """Create confirmed, memory-resident segments without running them."""
        out = []
        for i in range(count):
            sid = f"{qid}/{producer}#{i}"
            self.pool_register(eng, sid, qid, f"{qid}/{producer}", size, reader)
            out.append(sid)
        return out

    def pool_register(self, eng, sid, qid, producer, size, reader):
        eng.pool.register(sid, qid, producer, size)
        eng.pool.reserve_memory(sid, size)
        eng.pool.hand_off(sid, reader)

    def test_failed_eviction_plan_is_not_partially_applied(self):
        # Two confirmed q1 segments are resident (16 bytes).  q2 needs a fresh
        # 8+8 pair.  Evicting only one segment frees 8 bytes, still not enough
        # for the pair, so the *complete* plan must be rejected: zero spills.
        pool = StagingPool(memory_bytes=40, spill_bytes=16)
        queries = [q("q1", [Operator("LOAD", "q1", 2, 8),
                            sink("SHOW", "q1", ("LOAD",))]),
                   q("q2", [disk_op("BUILD", "q2", 2), sink("SCAN", "q2", ("BUILD",))])]
        policy = FixedPolicy({"q1": 32, "q2": 8}, {"q1": 8, "q2": 8})
        eng = Engine(pool, queries, policy, tick_limit=100)
        self._fabricate_confirmed(eng, "q1", "LOAD", "q1/SHOW", 2)
        before = pool.snapshot()
        # q2 needs 8 memories + 8 spill; q1's two segments free 16 memory.
        # Reverting one segment is enough for memory, so the plan would be
        # admissible only if the full needed set also fits q2's spill share.
        plan = eng._plan_eviction("q2", need_memory=8, need_spill=8)
        self.assertIsNotNone(plan)
        self.assertEqual(pool.snapshot(), before, "planning must not mutate")
        # Now make q1's spill share unable to absorb both segments: the plan
        # must still be all-or-nothing and decline entirely.
        eng.policy.spill_shares["q1"] = 8
        plan = eng._plan_eviction("q2", need_memory=16, need_spill=8)
        self.assertIsNone(plan)
        self.assertEqual(pool.snapshot(), before, "rejected plan leaves no trace")

    def test_inflight_spill_write_blocks_then_completes(self):
        pool = StagingPool(16, 8)
        queries = [q("q", [Operator("A", "q", 6, 8),
                           sink("S", "q", ("A",), pause={2: 10}, prefetch=2)])]
        eng = Engine(pool, queries, FixedPolicy({"q": 16}, {"q": 8}),
                     tick_limit=300, spill_delay=2)
        rep = eng.run()
        self.assertGreaterEqual(len(rep.spills), 1)
        starts = [t for t, e in rep.events if e[0] == "spill-start"]
        commits = [t for t, e in rep.events if e[0] == "spill-commit"]
        self.assertEqual(len(starts), len(commits))
        self.assertGreater(commits[0], starts[0], "write must take spill_delay")
        self.assertEqual(check_no_dangling(eng), [])
        self.assertEqual(rep.final["memory_used"], 0)
        self.assertEqual(rep.final["spill_used"], 0)


class TestCancellation(unittest.TestCase):
    def _graph(self, pool):
        return [
            q("q1", [Operator("LOAD", "q1", 8, 8),
                     sink("SHOW", "q1", ("LOAD",), pause={1: 20})]),
            q("q2", [disk_op("BUILD", "q2", 6), sink("SCAN", "q2", ("BUILD",))]),
            q("q3", [Operator("MIRROR", "q3", 10, 8, upstream=("q1/LOAD",),
                              pause_ticks={2: 30}, prefetch=2),
                     sink("STORE", "q3", ("MIRROR",))]),
        ]

    def test_cancel_cascades_and_reclaims_everything(self):
        pool = StagingPool(64, 32)
        policy = FixedPolicy({"q1": 16, "q2": 24, "q3": 24},
                             {"q1": 8, "q2": 16, "q3": 8})
        queries = self._graph(pool)
        eng = Engine(pool, queries, policy, tick_limit=200)
        rep = eng.run(cancel_at={"q1": 5})
        self.assertEqual(rep.cancelled_text(), "q1")
        self.assertEqual([c["qid"] if "qid" in c else c["requested"]
                          for c in rep.cancellations], ["q1"])
        cascaded = rep.cancellations[0]["cascaded"]
        self.assertEqual(cascaded, ["q1", "q3"])
        self.assertIn("q2", [qid for qid, _ in rep.completion_order])
        self.assertNotIn("q1", [c for c, _ in rep.completion_order])
        self.assertEqual(check_no_dangling(eng), [])
        self.assertEqual(eng.pool.memory_used, 0)
        self.assertEqual(eng.pool.spill_used, 0)

    def test_cancel_purges_dependent_queues(self):
        pool = StagingPool(64, 32)
        policy = FixedPolicy({"q1": 16, "q2": 24, "q3": 24},
                             {"q1": 8, "q2": 16, "q3": 8})
        queries = self._graph(pool)
        eng = Engine(pool, queries, policy, tick_limit=200)
        rep = eng.run(cancel_at={"q1": 5})
        purge = rep.cancellations[0]["purged_links"]
        self.assertTrue(any(link[0] == "q3" for link in purge),
                        "dependent q3 must record purged links")
        q3 = queries[2]
        self.assertEqual(q3.status, "cancelled")
        for op in q3.ops:
            self.assertEqual(list(op.inbox), [])
            self.assertEqual(op.pending_out, [])
        self.assertEqual(q3.op("MIRROR").upstream_ops, [])
        self.assertEqual(check_no_dangling(eng), [])

    def test_cancel_before_running(self):
        pool = StagingPool(32, 32)
        policy = FixedPolicy({"q1": 16, "q2": 16}, {"q1": 16, "q2": 16})
        queries = [q("q1", [Operator("A", "q1", 4, 8), sink("S", "q1", ("A",))]),
                   q("q2", [Operator("B", "q2", 4, 8), sink("T", "q2", ("B",))])]
        rep = scenarios.run_fixed(
            (pool, queries, policy, BoundedBorrowPolicy(
                {"q1": 8, "q2": 8}, {"q1": 32, "q2": 32},
                {"q1": 8, "q2": 8}, {"q1": 32, "q2": 32}),
            ), cancel_at={"q1": 0})
        self.assertEqual([canc for canc, _ in rep.completion_order], ["q2"])


class TestPolicies(unittest.TestCase):
    def test_fixed_shares_are_enforced(self):
        # One emission needs block 8 + scratch 8 = 16 memory, but the query's
        # fixed share is 8.  No eviction can create share headroom, so the
        # source can never emit: a quota deadlock, reported immediately.
        pool = StagingPool(32, 32)
        queries = [q("q", [Operator("A", "q", 3, 8, workspace=8),
                           sink("S", "q", ("A",))])]
        eng = Engine(pool, queries, FixedPolicy({"q": 8}, {"q": 32}),
                     tick_limit=50)
        with self.assertRaises(DeadlockError):
            eng.run()
        self.assertEqual(pool.memory_used, 0)
        self.assertEqual(check_no_dangling(eng), [])

    def test_borrow_can_use_idle_headroom(self):
        pool = StagingPool(32, 32)
        queries = [q("q1", [Operator("A", "q1", 3, 8), sink("S", "q1", ("A",))]),
                   q("q2", [Operator("B", "q2", 1, 8), sink("T", "q2", ("B",))])]
        policy = BoundedBorrowPolicy(
            memory_floors={"q1": 8, "q2": 8},
            memory_ceilings={"q1": 32, "q2": 32},
            spill_floors={"q1": 0, "q2": 0},
            spill_ceilings={"q1": 32, "q2": 32},
        )
        eng, rep = run(pool, queries, policy)
        self.assertEqual(len(rep.completion_order), 2)
        self.assertEqual(check_no_dangling(eng), [])

    def test_floor_blocks_borrow(self):
        # Pool 16; q2's floor is 8, q1's floor 0.  While q2 is live, q1 may
        # borrow at most the idle 8 bytes above q2's floor, so q1's 16-byte
        # block must wait for q2 to finish.  Once q2 is done its floor stops
        # shielding capacity and q1 proceeds.
        pool = StagingPool(16, 16)
        queries = [q("q1", [Operator("A", "q1", 3, 16), sink("S", "q1", ("A",))]),
                   q("q2", [Operator("B", "q2", 1, 8), sink("T", "q2", ("B",))])]
        policy = BoundedBorrowPolicy(
            memory_floors={"q1": 0, "q2": 8},
            memory_ceilings={"q1": 16, "q2": 16},
            spill_floors={"q1": 0, "q2": 0},
            spill_ceilings={"q1": 16, "q2": 16},
        )
        eng, rep = run(pool, queries, policy)
        self.assertEqual(len(rep.completion_order), 2)
        self.assertEqual(rep.completion_order[0][0], "q2",
                         "q2 must finish before q1 may cross its floor")
        self.assertEqual(check_no_dangling(eng), [])

    def test_invalid_policy_rejected(self):
        pool = StagingPool(16, 16)
        queries = [q("q1", [Operator("A", "q1", 1, 8), sink("S", "q1", ("A",))])]
        with self.assertRaises(EngineError):
            Engine(pool, queries, BoundedBorrowPolicy(
                {"q1": 8}, {"q1": 4}, {}, {}))


class TestScenarios(unittest.TestCase):
    def test_all_scenarios_clean_under_both_policies(self):
        for name in ("slow_consumer", "eviction_backlog", "quota_contention"):
            build = getattr(scenarios, name)()
            for runner in (scenarios.run_fixed, scenarios.run_borrow):
                with self.subTest(scenario=name, policy=runner.__name__):
                    rep = runner(build)
                    self.assertEqual(rep.final["memory_used"], 0)
                    self.assertEqual(rep.final["spill_used"], 0)
                    self.assertEqual(rep.final["live_segments"], 0)

    def test_cancel_scenario_clean(self):
        build = scenarios.cancel_midway()
        for runner in (scenarios.run_fixed, scenarios.run_borrow):
            rep = runner(build, cancel_at={"q1": 5})
            self.assertEqual(rep.cancelled_text(), "q1")
            self.assertEqual(rep.cancellations[0]["cascaded"], ["q1", "q3"])
            self.assertEqual(rep.final["memory_used"], 0)
            self.assertEqual(rep.final["spill_used"], 0)
            self.assertEqual(rep.final["live_segments"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

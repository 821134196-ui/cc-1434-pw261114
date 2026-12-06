"""Builder end-to-end: cache reuse, eviction-driven recompute, parallelism."""

import os
import sys
import shutil
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.builder import Builder
from cachelease.graph import BuildGraph, BuildRequest, StageSpec
from cachelease.policies import LRUPolicy
from cachelease.store import LayerStore
from cachelease.workload import (
    ConcurrencyTracker,
    container_graph,
    make_stage,
    parallel_fanout_graph,
)


class BuilderEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cl-builder-")
        self.store = LayerStore(os.path.join(self.tmp, "store"), capacity_bytes=64 * 1024)
        self.builder = Builder(self.store, max_workers=4)

    def tearDown(self):
        self.builder.shutdown(wait=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _container_request(self, source, branch="main", revision=1):
        graph = container_graph(
            source,
            variant="test",
            sizes={"base": 300, "deps": 900, "copy_src": 200,
                   "build_app": 1600, "package": 200},
            costs={"base": 2.0, "deps": 12.0, "copy_src": 1.5,
                   "build_app": 20.0, "package": 1.0},
        )
        return BuildRequest(graph=graph, branch=branch, revision=revision)

    def test_full_chain_builds_and_publishes_root(self):
        result = self.builder.run(self._container_request("v1"), timeout=20)
        self.assertEqual(result.status, "succeeded", result.error)
        self.assertEqual(len(result.stages), 5)
        self.assertIsNotNone(result.root_layer_id)
        # Publication reference exists and protects the root.
        pub = self.store.publication("main")
        self.assertIsNotNone(pub)
        self.assertEqual(pub.layer_id, result.root_layer_id)
        self.assertTrue(self.store.has_layer(result.root_layer_id))
        # All stage layers are readable and content-addressed.
        for outcome in result.stages.values():
            data = self.store.read_layer(outcome.layer_id)
            self.assertIn(outcome.key.encode(), data)

    def test_unchanged_upstream_stages_hit_cache_on_second_build(self):
        r1 = self.builder.run(self._container_request("v1", revision=1), timeout=20)
        self.assertTrue(r1.ok, r1.error)
        m1 = self.builder.metrics.snapshot()
        # Same source content, new build id -> every stage key identical.
        r2 = self.builder.run(self._container_request("v1", revision=2), timeout=20)
        self.assertTrue(r2.ok, r2.error)
        self.assertEqual(r2.status, "succeeded")
        for name in r1.stages:
            self.assertEqual(
                r1.stages[name].layer_id, r2.stages[name].layer_id,
                f"layer for {name} should be content-identical",
            )
            self.assertTrue(r2.stages[name].cached, f"{name} should be a cache hit")
        self.assertGreater(self.builder.metrics.stage_hits - m1["stage_hits"], 0)
        self.assertEqual(
            self.builder.metrics.stage_runs - m1["stage_runs"], 0
        )

    def test_source_change_only_rebuilds_downstream_chain(self):
        r1 = self.builder.run(self._container_request("v1", revision=1), timeout=20)
        r2 = self.builder.run(self._container_request("v2", revision=2), timeout=20)
        self.assertTrue(r2.ok, r2.error)
        # base and deps depend only on fixed inputs -> same keys/layers.
        self.assertEqual(r1.stages["base"].layer_id, r2.stages["base"].layer_id)
        self.assertEqual(r1.stages["deps"].layer_id, r2.stages["deps"].layer_id)
        self.assertTrue(r2.stages["base"].cached)
        self.assertTrue(r2.stages["deps"].cached)
        # Source-dependent chain gets new keys and new layers.
        for name in ("copy_src", "build_app", "package"):
            self.assertNotEqual(
                r1.stages[name].key, r2.stages[name].key, name
            )
            self.assertFalse(r2.stages[name].cached, name)
            self.assertNotEqual(
                r1.stages[name].layer_id, r2.stages[name].layer_id, name
            )

    def test_evicted_layers_are_recomputed_with_cost_accounting(self):
        r1 = self.builder.run(self._container_request("v1", revision=1), timeout=20)
        self.assertTrue(r1.ok, r1.error)
        build_app_id = r1.stages["build_app"].layer_id
        # After the build settles only the published package root is referenced;
        # sweep every unreferenced layer (includes base/deps/copy/build_app).
        report = self.store.gc(LRUPolicy(), needed_bytes=10**12)
        self.assertIn(build_app_id, report.victims)
        self.assertIn(r1.stages["build_app"].key, report.evicted_keys)
        # The published root survives the sweep.
        self.assertTrue(self.store.has_layer(r1.root_layer_id))

        before = self.builder.metrics.snapshot()
        r2 = self.builder.run(self._container_request("v1", revision=2), timeout=20)
        self.assertTrue(r2.ok, r2.error)
        delta_runs = self.builder.metrics.stage_runs - before["stage_runs"]
        delta_recompute = self.builder.metrics.recomputes - before["recomputes"]
        delta_cost = self.builder.metrics.recompute_cost - before["recompute_cost"]
        # package root was published/protected -> hit; the other four rerun.
        self.assertEqual(delta_runs, 4)
        self.assertEqual(delta_recompute, 4)
        self.assertAlmostEqual(delta_cost, 2.0 + 12.0 + 1.5 + 20.0, places=6)
        # Deterministic recomputation reproduces identical content ids.
        for name in ("base", "deps", "copy_src", "build_app"):
            self.assertEqual(r1.stages[name].layer_id, r2.stages[name].layer_id)
        self.assertTrue(r2.stages["package"].cached)

    def test_independent_stages_run_in_parallel(self):
        tracker = ConcurrencyTracker()
        graph = parallel_fanout_graph(sleep_seconds=0.25, tracker=tracker)
        req = BuildRequest(graph=graph, branch="parallel", revision=1)
        start = time.monotonic()
        result = self.builder.run(req, timeout=20)
        elapsed = time.monotonic() - start
        self.assertEqual(result.status, "succeeded", result.error)
        snap = tracker.snapshot()
        self.assertGreaterEqual(snap["max_active"], 2, "two slow stages overlapped")
        # Two sequential 0.25s stages would take ~0.5s; parallel finish is well
        # under that (generous bound for CI slowness).
        self.assertLess(elapsed, 0.45, f"stages did not run in parallel: {elapsed:.2f}s")

    def test_cancel_before_start_marks_pending_stages_cancelled(self):
        # Graph whose stages can never run because the build is cancelled first.
        graph = BuildGraph(root="late")
        graph.add(make_stage("a", inputs={"x": 1}, size=64))
        graph.add(make_stage("late", deps=("a",), size=64))
        handle = self.builder.start(
            BuildRequest(graph=graph, branch="m", revision=1, build_id="cancel-early")
        )
        handle.cancel()
        result = handle.wait(timeout=10)
        self.assertEqual(result.status, "cancelled")
        # Every build lease was released.
        self.assertEqual(self.store.reference_count(
            result.stages["a"].layer_id) if result.stages["a"].layer_id else 0, 0)


class BuilderFailureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cl-fail-")
        self.store = LayerStore(os.path.join(self.tmp, "store"))
        self.builder = Builder(self.store, max_workers=2)

    def tearDown(self):
        self.builder.shutdown(wait=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_stage_failure_fails_build_and_skips_downstream(self):
        def boom(ctx):
            raise RuntimeError("step exploded")

        graph = BuildGraph(root="down")
        graph.add(StageSpec(name="bad", fn=boom, inputs={}))
        graph.add(make_stage("down", deps=("bad",), size=64))
        result = self.builder.run(
            BuildRequest(graph=graph, branch="m", revision=1), timeout=15
        )
        self.assertEqual(result.status, "failed")
        self.assertIn("step exploded", result.error)
        self.assertEqual(result.stages["bad"].status, "failed")
        self.assertEqual(result.stages["down"].status, "skipped")
        # No publication happened.
        self.assertIsNone(self.store.publication("m"))
        # Build leases released even on failure.
        self.assertEqual(self.builder.active_build_ids(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)

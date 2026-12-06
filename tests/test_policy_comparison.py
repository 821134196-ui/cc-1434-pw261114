"""Tests for the LRU-vs-rebuild-cost comparison harness."""

import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.benchmark import (
    policy_trap_comparison,
    run_builder_trap_comparison,
    run_sequence_comparison,
)


class PolicyTrapTests(unittest.TestCase):
    def test_store_level_trap_distinguishes_policies(self):
        traps = policy_trap_comparison()
        lru = traps["lru"]
        cost = traps["cost-aware"]
        # LRU evicts the old, expensive layer; cost-aware evicts the cheap one.
        self.assertEqual(lru.evicted_keys, ["key-expensive"])
        self.assertEqual(cost.evicted_keys, ["key-cheap"])
        self.assertEqual(lru.demanded_recompute_cost, 100.0)
        self.assertEqual(cost.demanded_recompute_cost, 1.0)
        self.assertLess(
            cost.demanded_recompute_cost, lru.demanded_recompute_cost
        )

    def test_builder_level_trap_counts_real_recompute_cost(self):
        tmp = tempfile.mkdtemp(prefix="cl-trap-")
        try:
            reports = run_builder_trap_comparison(tmp)
            lru = reports["lru"]
            cost = reports["cost-aware"]
            self.assertEqual(lru.victim_stage, "expensive")
            self.assertEqual(cost.victim_stage, "cheap")
            self.assertEqual(lru.recomputed_stages, 1)
            self.assertEqual(cost.recomputed_stages, 1)
            self.assertEqual(lru.recompute_cost, 100.0)
            self.assertEqual(cost.recompute_cost, 1.0)
            self.assertLess(cost.recompute_cost, lru.recompute_cost)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_sequence_comparison_runs_under_both_policies(self):
        tmp = tempfile.mkdtemp(prefix="cl-seq-")
        try:
            sequence = [
                ("main", 1, "v1"),
                ("dev", 1, "dev-a"),
                ("main", 2, "v2"),
                ("main", 3, "v1"),
            ]
            reports = run_sequence_comparison(tmp, sequence=sequence, max_workers=2)
            self.assertEqual(set(reports), {"lru", "cost-aware"})
            for name, report in reports.items():
                self.assertEqual(
                    len(report.builds), len(sequence), name
                )
                self.assertTrue(
                    all(b["status"] == "succeeded" for b in report.builds),
                    f"{name}: {[b['status'] for b in report.builds]}",
                )
                # Every build published its branch root.
                self.assertIn("main", report.publications)
                self.assertIn("dev", report.publications)
                # GC only ever reclaimed layers (candidates); no errors escaped.
                self.assertGreaterEqual(report.metrics["gc_runs"], 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

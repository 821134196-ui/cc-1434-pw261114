"""The required safety property: cancelling concurrent builds must never cause
GC to delete layers that another live build still holds leases on.

The canonical scenario lives in :mod:`cachelease.scenarios` so the CLI demo
and these tests exercise exactly the same code path.  It is run under *both*
eviction policies because the protection rule is policy-independent.
"""

import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.policies import CostAwarePolicy, LRUPolicy
from cachelease.scenarios import run_cancel_gc_scenario


class CancelGcSafetyTests(unittest.TestCase):
    def _run(self, policy_cls):
        tmp = tempfile.mkdtemp(prefix="cl-cancel-")
        try:
            result = run_cancel_gc_scenario(policy_cls(), root_dir=tmp)
            # --- Build lifecycle ------------------------------------------------
            self.assertEqual(result.a_status, "cancelled", result.trace)
            self.assertEqual(result.b_status, "succeeded", result.trace)

            # --- The core invariant ---------------------------------------------
            # The shared base layer was still leased by build-B (its build pin
            # and slow stage's read lease) at GC time, so it must survive.
            self.assertTrue(
                result.base_survived_after_gc,
                "shared base layer deleted while build-B was still reading it",
            )
            self.assertTrue(
                result.b_side_survived_after_gc,
                "build-B's upstream layer deleted while build-B was running",
            )

            # The cancelled build's exclusive layer lost all references when A
            # settled and is exactly the GC victim.
            self.assertTrue(
                result.a_side_evicted,
                "cancelled build's exclusive layer should be reclaimable",
            )
            self.assertIn(result.a_side_layer_id, result.gc_report.victims)
            self.assertNotIn(result.base_layer_id, result.gc_report.victims)
            self.assertNotIn(result.b_side_layer_id, result.gc_report.victims)

            # Holder audit proves *why*: B owned the surviving references.
            holders = " ".join(result.base_holders_at_gc)
            self.assertIn("build:build-B", holders)
            self.assertIn("read:build-B:slow_b", holders)
            self.assertNotIn("build:build-A", holders)
            self.assertNotIn("read:build-A", holders)

            # --- After B finishes, its published root is still protected ---------
            self.assertIsNotNone(result.b_root_layer_id)
            self.assertEqual(result.b_published_layer_id, result.b_root_layer_id)
            self.assertTrue(result.published_root_survived_after_final_gc)
            return result
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_lru_policy_never_deletes_other_builds_layers(self):
        result = self._run(LRUPolicy)
        self.assertEqual(result.policy, "lru")

    def test_cost_aware_policy_never_deletes_other_builds_layers(self):
        result = self._run(CostAwarePolicy)
        self.assertEqual(result.policy, "cost-aware")


if __name__ == "__main__":
    unittest.main(verbosity=2)

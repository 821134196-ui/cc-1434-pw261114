"""LayerStore reference/lease/GC semantics and eviction policy ordering."""

import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.errors import DiskFullError, StalePublication
from cachelease.policies import CostAwarePolicy, LRUPolicy
from cachelease.store import LayerStore
from cachelease.util import FakeClock


class StoreLeaseGcTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cl-store-")
        self.store = LayerStore(
            os.path.join(self.tmp, "store"),
            capacity_bytes=10 * 1024 * 1024,
            clock=FakeClock(),
            persist=False,
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _put(self, key, content=b"layer-content", cost=1.0, size=None):
        if size is not None:
            content = content + b"x" * max(0, size - len(content))
        return self.store.put_layer(
            content, rebuild_cost=cost, cache_key=key
        ).layer

    def test_content_addressing_and_dedup(self):
        a = self._put("k1", b"same-bytes")
        b = self._put("k2", b"same-bytes")
        self.assertEqual(a.layer_id, b.layer_id)
        self.assertEqual(self.store.lookup_key("k1").layer_id, a.layer_id)
        self.assertEqual(self.store.lookup_key("k2").layer_id, a.layer_id)
        self.assertEqual(self.store.read_layer(a.layer_id), b"same-bytes")

    def test_lease_protects_from_gc_and_release_allows_eviction(self):
        rec = self._put("k", b"protected", size=100)
        lease = self.store.acquire_lease(rec.layer_id, owner="build-1")
        self.assertTrue(self.store.is_protected(rec.layer_id))
        report = self.store.gc(LRUPolicy(), needed_bytes=10**9)
        self.assertEqual(report.victims, [])
        self.assertTrue(self.store.has_layer(rec.layer_id))
        self.assertIn("build-1", self.store.holders(rec.layer_id))

        self.assertTrue(self.store.release_lease(lease.lease_id))
        self.assertFalse(self.store.is_protected(rec.layer_id))
        report = self.store.gc(LRUPolicy(), needed_bytes=10**9)
        self.assertEqual(report.victims, [rec.layer_id])
        self.assertFalse(self.store.has_layer(rec.layer_id))
        self.assertIsNone(self.store.lookup_key("k"))

    def test_release_owner_releases_all_build_leases(self):
        r1 = self._put("k1", b"a", size=64)
        r2 = self._put("k2", b"b", size=64)
        self.store.acquire_lease(r1.layer_id, owner="build-X")
        self.store.acquire_lease(r2.layer_id, owner="build-X")
        self.assertEqual(self.store.reference_count(r1.layer_id), 1)
        n = self.store.release_owner("build-X")
        self.assertEqual(n, 2)
        self.assertEqual(self.store.reference_count(r1.layer_id), 0)
        self.assertEqual(self.store.reference_count(r2.layer_id), 0)

    def test_publication_ref_protects_and_fence(self):
        old = self._put("old", b"old-root", size=64)
        new = self._put("new", b"new-root", size=64)
        prev = self.store.publish("main", old.layer_id, revision=1)
        self.assertIsNone(prev)
        # Revision fence.
        with self.assertRaises(StalePublication):
            self.store.publish("main", new.layer_id, revision=0)
        # Current revision swaps atomically and drops the old pub ref.
        superseded = self.store.publish("main", new.layer_id, revision=2)
        self.assertEqual(superseded.layer_id, old.layer_id)
        report = self.store.gc(LRUPolicy(), needed_bytes=10**9)
        self.assertIn(old.layer_id, report.victims)  # old pub ref gone
        self.assertNotIn(new.layer_id, report.victims)  # current pub protected
        self.assertTrue(self.store.has_layer(new.layer_id))
        self.assertEqual(self.store.publication("main").layer_id, new.layer_id)

    def test_resolve_key_is_atomic_hit_and_leases(self):
        rec = self._put("k", b"data", size=32)
        got, lease = self.store.resolve_key("k", owner="stage-1", kind="read")
        self.assertIsNotNone(got)
        self.assertIsNotNone(lease)
        self.assertEqual(lease.layer_id, rec.layer_id)
        self.assertEqual(self.store.active_leases(rec.layer_id)[0].owner, "stage-1")
        miss, none_lease = self.store.resolve_key("missing", owner="x")
        self.assertIsNone(miss)
        self.assertIsNone(none_lease)

    def test_lru_ordering_with_fake_clock(self):
        clock = self.store._clock
        clock.set(0.0)
        old = self._put("old", b"o" * 100, cost=100.0)
        clock.advance(10.0)
        recent = self._put("recent", b"r" * 100, cost=1.0)
        # Touch recent once more.
        self.store.touch(recent.layer_id)
        report = self.store.gc(LRUPolicy(), needed_bytes=100)
        self.assertEqual(report.victims, [old.layer_id])

    def test_cost_aware_ordering_prefers_cheap_rebuild(self):
        clock = self.store._clock
        clock.set(0.0)
        expensive_old = self._put("expensive", b"e" * 100, cost=100.0)
        clock.advance(10.0)
        cheap_new = self._put("cheap", b"c" * 100, cost=1.0)
        report = self.store.gc(CostAwarePolicy(), needed_bytes=100)
        self.assertEqual(report.victims, [cheap_new.layer_id])
        self.assertTrue(self.store.has_layer(expensive_old.layer_id))

    def test_policy_selects_only_enough_to_meet_need(self):
        records = [
            self._put(f"k{i}", bytes([65 + i]) * 100, cost=float(i))
            for i in range(4)
        ]
        policy = LRUPolicy()
        victims = policy.select(records, needed_bytes=250)
        self.assertEqual(len(victims), 3)  # 100+100+100 >= 250
        self.assertEqual(sum(r.size for r in victims), 300)

    def test_disk_full_when_all_layers_protected(self):
        store = LayerStore(
            os.path.join(self.tmp, "tight"), capacity_bytes=100, persist=False
        )
        rec = store.put_layer(b"x" * 100, cache_key="k1").layer
        lease = store.acquire_lease(rec.layer_id, owner="holder")
        with self.assertRaises(DiskFullError):
            store.put_layer(b"y" * 100, cache_key="k2")
        # Release the pin -> pressure GC reclaims the old layer and write succeeds.
        store.release_lease(lease.lease_id)
        outcome = store.put_layer(b"y" * 100, cache_key="k2")
        self.assertTrue(store.has_layer(outcome.layer.layer_id))
        self.assertFalse(store.has_layer(rec.layer_id))

    def test_pressure_gc_inside_put_uses_default_policy(self):
        store = LayerStore(
            os.path.join(self.tmp, "pressure"),
            capacity_bytes=250,
            default_policy=CostAwarePolicy(),
            clock=FakeClock(),
            persist=False,
        )
        store.put_layer(b"E" * 100, rebuild_cost=100.0, cache_key="kE")
        store._clock.advance(10)
        store.put_layer(b"C" * 100, rebuild_cost=1.0, cache_key="kC")
        # Third 100-byte write forces one victim; cost-aware drops cheap C.
        outcome = store.put_layer(b"N" * 100, rebuild_cost=5.0, cache_key="kN")
        self.assertEqual(len(outcome.gc_reports), 1)
        self.assertIn("kC", outcome.gc_reports[0].evicted_keys)
        self.assertIsNone(store.lookup_key("kC"))
        self.assertIsNotNone(store.lookup_key("kE"))
        self.assertIsNotNone(store.lookup_key("kN"))

    def test_evicted_key_history_records_recompute_candidates(self):
        self._put("k", b"data", size=64)
        self.store.gc(LRUPolicy(), needed_bytes=10**9)
        self.assertIn("k", self.store.evicted_keys)
        # Re-putting the same deterministic layer restores the key.
        self.store.put_layer(b"data", cache_key="k")
        self.assertIsNotNone(self.store.lookup_key("k"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

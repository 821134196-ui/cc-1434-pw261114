"""Same-branch supersession narrative.

A newer build on the same branch publishes a newer revision and makes the old
build's result stale, while the old build's terminal stage is still blocked
inside its read.  The reference rules must:

* keep the old build's layers alive via its active read/build leases even though
  its branch publication has been superseded;
* fence the old build's late publication so it cannot regress the branch pointer;
* reclaim the old layers only after the old build settles and releases leases.
"""

import os
import sys
import shutil
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.builder import Builder
from cachelease.errors import BuildCancelled
from cachelease.graph import BuildGraph, BuildRequest
from cachelease.policies import CostAwarePolicy, LRUPolicy
from cachelease.store import LayerStore
from cachelease.workload import make_stage


def gated_hook(started: threading.Event, proceed: threading.Event | None):
    def hook(ctx):
        started.set()
        while True:
            if ctx.cancel_event.is_set():
                raise BuildCancelled(f"{ctx.stage.name} cancelled")
            if proceed is not None and proceed.wait(0.02):
                return
    return hook


class SupersessionFencingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cl-fence-")
        self.store = LayerStore(os.path.join(self.tmp, "store"), capacity_bytes=1 << 20)
        self.builder = Builder(self.store, max_workers=4)

    def tearDown(self):
        self.builder.shutdown(wait=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _graph(self, source: str, app_hook=None, build_id_suffix=""):
        g = BuildGraph(root="app")
        g.add(make_stage("base", inputs={"base-input": "fixed-base"}, size=256))
        g.add(
            make_stage(
                "src",
                inputs={"source": source},
                deps=("base",),
                size=256,
                cost=4.0,
            )
        )
        g.add(
            make_stage(
                "app",
                inputs={"app-config": "v1"},
                deps=("src",),
                size=256,
                cost=9.0,
                hook=app_hook,
            )
        )
        return g

    def test_new_revision_supersedes_old_draining_build(self):
        old_started = threading.Event()
        old_proceed = threading.Event()

        g_old = self._graph("src-v1", app_hook=gated_hook(old_started, old_proceed))
        h_old = self.builder.start(
            BuildRequest(graph=g_old, branch="main", revision=1, build_id="old-build")
        )
        self.assertTrue(old_started.wait(10), "old app stage never started")

        # Newer build with changed source runs to completion while old app drains.
        g_new = self._graph("src-v2")
        r_new = self.builder.run(
            BuildRequest(graph=g_new, branch="main", revision=2, build_id="new-build"),
            timeout=20,
        )
        self.assertEqual(r_new.status, "succeeded", r_new.error)
        pub = self.store.publication("main")
        self.assertEqual(pub.revision, 2)
        self.assertEqual(pub.layer_id, r_new.root_layer_id)

        # Locate the old build's source layer through the graph key chain.
        base_key = g_old.cache_key_for("base", {})
        src_old_key = g_old.cache_key_for("src", {"base": base_key})
        src_new_key = g_new.cache_key_for("src", {"base": base_key})
        base_id = self.store.lookup_key(base_key).layer_id
        src_old_id = self.store.lookup_key(src_old_key).layer_id
        src_new_id = self.store.lookup_key(src_new_key).layer_id

        # Old app is still reading src_old: read + build leases must protect it.
        holders = self.store.holders(src_old_id)
        self.assertTrue(any("read:old-build:app" in h for h in holders), holders)
        self.assertTrue(any("build:old-build" in h for h in holders), holders)

        # Force a full sweep while the old build is still alive.
        report = self.store.gc(LRUPolicy(), needed_bytes=10**12)
        self.assertNotIn(src_old_id, report.victims)
        self.assertNotIn(base_id, report.victims)
        self.assertTrue(self.store.has_layer(src_old_id))
        self.assertTrue(self.store.has_layer(base_id))
        # The new build's intermediate src layer has no references once the new
        # build settled (only its root is published) -> reclaimable.
        self.assertIn(src_new_id, report.victims)
        self.assertFalse(self.store.has_layer(src_new_id))
        # New published root untouched.
        self.assertTrue(self.store.has_layer(r_new.root_layer_id))

        # Let the old stage finish; its late publication must be fenced.
        old_proceed.set()
        r_old = h_old.wait(timeout=15)
        self.assertEqual(r_old.status, "stale")
        self.assertIsNotNone(r_old.error)
        self.assertIn("revision 1 < current 2", r_old.error)

        # Branch pointer did not regress.
        pub_after = self.store.publication("main")
        self.assertEqual(pub_after.revision, 2)
        self.assertEqual(pub_after.layer_id, r_new.root_layer_id)

        # Old build leases released -> its exclusive layers are now GC-eligible.
        final = self.store.gc(CostAwarePolicy(), needed_bytes=10**12)
        self.assertIn(r_old.root_layer_id, final.victims)
        self.assertFalse(self.store.has_layer(r_old.root_layer_id))
        # The current published result survives every sweep.
        self.assertNotIn(r_new.root_layer_id, final.victims)
        self.assertTrue(self.store.has_layer(r_new.root_layer_id))

        # Publication history records only the accepted (revision-2) publish;
        # the stale old build's publish was refused before a record was appended.
        history = self.builder.publications.history_for("main")
        self.assertEqual(
            [(p.revision, p.build_id) for p in history],
            [(2, "new-build")],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

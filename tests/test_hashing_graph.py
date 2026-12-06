"""Cache-key composition and build-graph validation tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.errors import GraphError
from cachelease.graph import BuildGraph, BuildRequest
from cachelease.hashing import compute_cache_key, fingerprint_value
from cachelease.workload import make_stage


def _dummy(ctx):
    return b"layer"


class FingerprintTests(unittest.TestCase):
    def test_value_types_are_stable_and_distinct(self):
        self.assertEqual(fingerprint_value("abc"), fingerprint_value("abc"))
        self.assertNotEqual(fingerprint_value("abc"), fingerprint_value(b"abc"))
        self.assertNotEqual(fingerprint_value("v1"), fingerprint_value("v2"))
        self.assertNotEqual(fingerprint_value(b"a"), fingerprint_value(b"b"))
        self.assertEqual(
            fingerprint_value({"a": 1, "b": [2, 3]}),
            fingerprint_value({"b": [2, 3], "a": 1}),
        )

    def test_key_includes_stage_name_recipe_inputs_and_upstream(self):
        k1 = compute_cache_key(
            stage_name="app",
            recipe="r1",
            inputs={"src": "v1"},
            upstream_keys={"base": "ck1-base"},
        )
        # Stage name / recipe changes invalidate.
        k_stage = compute_cache_key(
            stage_name="app2", recipe="r1", inputs={"src": "v1"},
            upstream_keys={"base": "ck1-base"},
        )
        k_recipe = compute_cache_key(
            stage_name="app", recipe="r2", inputs={"src": "v1"},
            upstream_keys={"base": "ck1-base"},
        )
        # Input change invalidates.
        k_input = compute_cache_key(
            stage_name="app", recipe="r1", inputs={"src": "v2"},
            upstream_keys={"base": "ck1-base"},
        )
        # Upstream result key change propagates.
        k_up = compute_cache_key(
            stage_name="app", recipe="r1", inputs={"src": "v1"},
            upstream_keys={"base": "ck1-base-CHANGED"},
        )
        self.assertTrue(k1.startswith("ck1:"))
        for other in (k_stage, k_recipe, k_input, k_up):
            self.assertNotEqual(k1, other)

    def test_key_independent_of_mapping_order(self):
        kwargs = dict(stage_name="s", recipe="r")
        a = compute_cache_key(
            **kwargs,
            inputs={"a": 1, "b": 2},
            upstream_keys={"x": "kx", "y": "ky"},
        )
        b = compute_cache_key(
            **kwargs,
            inputs={"b": 2, "a": 1},
            upstream_keys={"y": "ky", "x": "kx"},
        )
        self.assertEqual(a, b)


class GraphTests(unittest.TestCase):
    def _chain(self, source="v1"):
        g = BuildGraph(root="app")
        g.add(make_stage("base", inputs={"base": "img"}))
        g.add(
            make_stage(
                "src", inputs={"source": source}, deps=("base",)
            )
        )
        g.add(make_stage("app", deps=("src",), inputs={"flags": "-O2"}))
        return g

    def test_topological_order_respects_dependencies(self):
        g = self._chain()
        order = g.topological_order()
        self.assertEqual(order, ["base", "src", "app"])

    def test_input_change_propagates_through_upstream_keys(self):
        g1 = self._chain("v1")
        g2 = self._chain("v2")
        base1 = g1.cache_key_for("base", {})
        base2 = g2.cache_key_for("base", {})
        self.assertEqual(base1, base2)  # base inputs unchanged
        src1 = g1.cache_key_for("src", {"base": base1})
        src2 = g2.cache_key_for("src", {"base": base2})
        self.assertNotEqual(src1, src2)  # source input changed
        app1 = g1.cache_key_for("app", {"src": src1})
        app2 = g2.cache_key_for("app", {"src": src2})
        self.assertNotEqual(app1, app2)  # upstream result key propagates
        # The app stage's own inputs are identical; the difference comes solely
        # from the upstream result key.
        self.assertEqual(
            g1.stages["app"].inputs, g2.stages["app"].inputs
        )

    def test_unknown_dependency_rejected(self):
        g = BuildGraph()
        g.add(make_stage("a", deps=("ghost",)))
        with self.assertRaises(GraphError):
            g.validate()

    def test_cycle_rejected(self):
        g = BuildGraph()
        g.add(make_stage("a", deps=("b",)))
        g.add(make_stage("b", deps=("a",)))
        with self.assertRaises(GraphError):
            g.validate()

    def test_duplicate_stage_rejected(self):
        g = BuildGraph()
        g.add(make_stage("a"))
        with self.assertRaises(GraphError):
            g.add(make_stage("a"))

    def test_multiple_sinks_require_explicit_root(self):
        g = BuildGraph()
        g.add(make_stage("a"))
        g.add(make_stage("b"))
        with self.assertRaises(GraphError):
            BuildRequest(graph=g, branch="m")
        g.root = "a"
        req = BuildRequest(graph=g, branch="m")
        self.assertEqual(req.graph.root_name(), "a")

    def test_request_validates_eagerly(self):
        g = BuildGraph()
        g.add(make_stage("a", deps=("missing",)))
        with self.assertRaises(GraphError):
            BuildRequest(graph=g, branch="m")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Smoke tests for the ``python -m cachelease`` command line."""

import contextlib
import io
import json
import os
import sys
import shutil
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cachelease.cli import main


class CliTests(unittest.TestCase):
    def test_demo_lru_exits_zero(self):
        tmp = tempfile.mkdtemp(prefix="cl-cli-demo-")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                rc = main(["demo", "--policy", "lru", "--dir", tmp])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isdir(os.path.join(tmp, "store", "objects")))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_benchmark_exits_zero_and_prints_comparison(self):
        tmp = tempfile.mkdtemp(prefix="cl-cli-bench-")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = main(["benchmark", "--dir", tmp])
            self.assertEqual(rc, 0)
            self.assertIn("Cache reclamation policy comparison", buf.getvalue())
            self.assertIn("cost-aware reclamation incurred lower recompute cost",
                          buf.getvalue())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_benchmark_json(self):
        tmp = tempfile.mkdtemp(prefix="cl-cli-json-")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                rc = main(["benchmark", "--dir", tmp, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertIn("sequence", payload)
            self.assertIn("builder_trap", payload)
            self.assertIn("lru", payload["builder_trap"])
            self.assertIn("cost-aware", payload["builder_trap"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

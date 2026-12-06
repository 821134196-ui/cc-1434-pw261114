"""Command-line interface: ``python -m cachelease demo|benchmark``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .benchmark import (
    comparison_json,
    format_comparison,
    run_builder_trap_comparison,
    run_sequence_comparison,
)
from .policies import CostAwarePolicy, LRUPolicy
from .scenarios import run_cancel_gc_scenario


def _cmd_demo(args: argparse.Namespace) -> int:
    policies = {
        "lru": LRUPolicy(),
        "cost-aware": CostAwarePolicy(),
    }
    names = ["lru", "cost-aware"] if args.policy == "both" else [args.policy]
    all_ok = True
    for name in names:
        print(f"\n{'#' * 78}\n# Cancel + GC safety scenario under {name} policy\n{'#' * 78}")
        root_dir = args.dir
        if root_dir is not None and args.policy == "both":
            root_dir = f"{root_dir.rstrip('/')}-{name}"
        result = run_cancel_gc_scenario(policies[name], root_dir=root_dir)
        for line in result.trace:
            print("  ·", line)
        checks = {
            "build-A cancelled": result.a_status == "cancelled",
            "build-B succeeded": result.b_status == "succeeded",
            "shared base layer survived GC while B ran": result.base_survived_after_gc,
            "cancelled build's exclusive a_side layer reclaimed": result.a_side_evicted,
            "build-B's b_side layer survived": result.b_side_survived_after_gc,
            "B published root survived final GC": result.published_root_survived_after_final_gc,
            "base held by build-B read/build leases": any(
                "build-B" in h for h in result.base_holders_at_gc
            ),
        }
        print("\n  Reference holders on shared base at GC time:")
        for h in result.base_holders_at_gc:
            print("    -", h)
        print("\n  Invariant checks:")
        for label, ok in checks.items():
            all_ok = all_ok and ok
            print(f"    [{'PASS' if ok else 'FAIL'}] {label}")
        print(f"\n  GC report: {result.gc_report.as_dict()}")
        print(f"  store root: {result.root_dir}")
    print("\n" + ("ALL DEMO CHECKS PASSED" if all_ok else "DEMO CHECKS FAILED"))
    return 0 if all_ok else 1


def _cmd_benchmark(args: argparse.Namespace) -> int:
    reports = run_sequence_comparison(args.dir)
    builder_traps = run_builder_trap_comparison(args.dir)
    if args.json:
        payload = {
            "sequence": json.loads(comparison_json(reports)),
            "builder_trap": {
                name: r.as_dict() for name, r in builder_traps.items()
            },
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_comparison(reports))
        print("\nBuilder-level trap (real scheduler + recompute accounting):")
        for name in ("lru", "cost-aware"):
            print("  " + builder_traps[name].detail)
        lru_cost = builder_traps["lru"].recompute_cost
        ca_cost = builder_traps["cost-aware"].recompute_cost
        verdict = (
            "cost-aware reclamation incurred lower recompute cost"
            if ca_cost < lru_cost
            else "no cost advantage observed in this trap"
        )
        print(f"\n  Verdict: {verdict} ({lru_cost:g} vs {ca_cost:g} cost units).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cachelease",
        description="Cache leasing for a parallel container builder",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the concurrent-cancel / GC safety scenario")
    demo.add_argument(
        "--policy", choices=["lru", "cost-aware", "both"], default="both"
    )
    demo.add_argument("--dir", default=None, help="store root directory (default: temp)")
    demo.set_defaults(func=_cmd_demo)

    bench = sub.add_parser("benchmark", help="compare LRU vs rebuild-cost eviction")
    bench.add_argument("--dir", default=None, help="working directory for stores")
    bench.add_argument("--json", action="store_true", help="emit JSON report")
    bench.set_defaults(func=_cmd_benchmark)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

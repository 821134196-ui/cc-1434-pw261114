"""Compare reclamation rules: LRU (recent access) vs rebuild-cost aware.

Two complementary comparisons are provided:

1. :func:`policy_trap_comparison` — a small deterministic scenario where LRU
   discards an expensive-to-rebuild layer because it is old, while cost-aware
   discards a cheap layer.  This gives a sharp, reproducible difference in
   recompute cost (100 vs 1 cost units).

2. :func:`run_sequence_comparison` — the same scripted branch-switch build
   sequence driven through the real :class:`~cachelease.builder.Builder` with
   each policy backing its own store.  It reports cache hits, stage executions,
   recompute counts and total rebuild cost under real pressure-driven GC.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .builder import Builder
from .policies import CostAwarePolicy, EvictionPolicy, LRUPolicy
from .publication import PublicationManager
from .store import LayerStore
from .util import FakeClock
from .workload import container_graph

# ---------------------------------------------------------------------------
# Deterministic policy trap
# ---------------------------------------------------------------------------

TRAP_COSTS = {"key-expensive": 100.0, "key-cheap": 1.0}
TRAP_DEMAND = ("key-expensive", "key-cheap")


@dataclass
class TrapResult:
    policy: str
    evicted_keys: list[str]
    evicted_cost: float
    demanded_recompute_cost: float
    kept_keys: list[str]
    detail: str


def policy_trap(policy: EvictionPolicy) -> TrapResult:
    """Run the crafted LRU-vs-cost decision on one fixed pressure event."""
    clock = FakeClock()
    root = tempfile.mkdtemp(prefix="cachelease-trap-")
    try:
        store = LayerStore(
            root,
            capacity_bytes=10_000,  # no automatic GC during setup
            default_policy=policy,
            clock=clock,
            persist=False,
        )
        # Expensive layer E: created early and never touched again.
        clock.set(0.0)
        store.put_layer(b"E" * 100, rebuild_cost=100.0, cache_key="key-expensive")
        # Cheap layer C: created later and recently read (lease then released).
        clock.advance(10.0)
        store.put_layer(b"C" * 100, rebuild_cost=1.0, cache_key="key-cheap")
        clock.advance(5.0)
        rec, lease = store.resolve_key("key-cheap", owner="warm-reader", kind="read")
        assert rec is not None and lease is not None
        store.release_lease(lease.lease_id)

        # A new 100-byte layer must be written; free 100 bytes via one victim.
        report = store.gc(policy, needed_bytes=100)
        evicted = list(report.evicted_keys)
        evicted_cost = sum(TRAP_COSTS.get(k, 0.0) for k in evicted)
        kept = [k for k in TRAP_DEMAND if k not in evicted]

        # The workload next demands both layers again; the evicted one must be
        # recomputed at its declared rebuild cost.
        demanded_recompute_cost = sum(
            TRAP_COSTS[k] for k in TRAP_DEMAND if k in evicted
        )
        detail = (
            f"policy={policy.name} victim={evicted or 'none'} "
            f"evicted_rebuild_cost={evicted_cost:g} "
            f"future_demand_recompute_cost={demanded_recompute_cost:g} "
            f"kept={kept}"
        )
        return TrapResult(
            policy=policy.name,
            evicted_keys=evicted,
            evicted_cost=evicted_cost,
            demanded_recompute_cost=demanded_recompute_cost,
            kept_keys=kept,
            detail=detail,
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


def policy_trap_comparison() -> dict[str, TrapResult]:
    return {
        "lru": policy_trap(LRUPolicy()),
        "cost-aware": policy_trap(CostAwarePolicy()),
    }


# ---------------------------------------------------------------------------
# Full builder sequence comparison
# ---------------------------------------------------------------------------

# (branch, revision, source_revision).  Revisions grow per branch so the
# publication fence never rejects; source content can revert, which makes the
# content-addressed keys equal to earlier ones (reuse vs recompute under GC).
DEFAULT_SEQUENCE: list[tuple[str, int, str]] = [
    ("main", 1, "src-v1"),
    ("dev", 1, "dev-a"),
    ("main", 2, "src-v2"),
    ("dev", 2, "dev-b"),
    ("main", 3, "src-v1"),   # content reverts to v1
    ("dev", 3, "dev-a"),     # content reverts to dev-a
    ("main", 4, "src-v3"),
    ("dev", 4, "dev-b"),     # dev-b content again
]

# Small layers so a tiny quota forces real reclamation within a short sequence.
SEQUENCE_SIZES = {
    "base": 300,
    "deps": 900,
    "copy_src": 200,
    "build_app": 1600,
    "package": 200,
}
SEQUENCE_COSTS = {
    "base": 2.0,
    "deps": 12.0,
    "copy_src": 1.5,
    "build_app": 20.0,
    "package": 1.0,
}
SEQUENCE_CAPACITY = 5200


@dataclass
class SequenceReport:
    policy: str
    root_dir: str
    metrics: dict[str, Any]
    builds: list[dict[str, Any]] = field(default_factory=list)
    publications: dict[str, dict[str, Any]] = field(default_factory=dict)
    trap: TrapResult | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "root_dir": self.root_dir,
            "metrics": self.metrics,
            "builds": self.builds,
            "publications": self.publications,
            "trap": None
            if self.trap is None
            else {
                "evicted_keys": self.trap.evicted_keys,
                "demanded_recompute_cost": self.trap.demanded_recompute_cost,
            },
        }


def run_sequence_comparison(
    root_dir: str | os.PathLike[str] | None = None,
    *,
    sequence: list[tuple[str, int, str]] | None = None,
    capacity_bytes: int = SEQUENCE_CAPACITY,
    max_workers: int = 4,
) -> dict[str, SequenceReport]:
    """Run the same build sequence under LRU and cost-aware GC."""
    sequence = list(DEFAULT_SEQUENCE if sequence is None else sequence)
    base_dir = Path(root_dir) if root_dir is not None else Path(tempfile.mkdtemp(prefix="cachelease-bench-"))
    base_dir.mkdir(parents=True, exist_ok=True)

    policies: list[EvictionPolicy] = [LRUPolicy(), CostAwarePolicy()]
    reports: dict[str, SequenceReport] = {}
    for policy in policies:
        store_dir = base_dir / f"store-{policy.name}"
        store = LayerStore(
            store_dir,
            capacity_bytes=capacity_bytes,
            default_policy=policy,
        )
        pubs = PublicationManager(store)
        builder = Builder(store, max_workers=max_workers, publication_manager=pubs)
        report = SequenceReport(policy=policy.name, root_dir=str(store_dir), metrics={})
        try:
            for branch, revision, source_rev in sequence:
                before = builder.metrics.snapshot()
                graph = container_graph(
                    source_rev,
                    variant="bench",
                    sizes=SEQUENCE_SIZES,
                    costs=SEQUENCE_COSTS,
                )
                result = builder.run(
                    # BuildRequest is imported lazily to keep module imports tidy
                    _request(graph, branch=branch, revision=revision),
                    timeout=30,
                )
                after = builder.metrics.snapshot()
                delta = {k: round(after[k] - before[k], 3) for k in before}
                report.builds.append(
                    {
                        "branch": branch,
                        "revision": revision,
                        "source": source_rev,
                        "status": result.status,
                        "root_layer_id": result.root_layer_id,
                        "hits_delta": delta["stage_hits"],
                        "runs_delta": delta["stage_runs"],
                        "recomputes_delta": delta["recomputes"],
                        "recompute_cost_delta": round(delta["recompute_cost"], 3),
                        "gc_evicted_delta": delta["layers_evicted"],
                    }
                )
            report.metrics = builder.metrics.snapshot()
            report.publications = {
                branch: {
                    "revision": ref.revision,
                    "layer_id": ref.layer_id,
                }
                for branch, ref in store.publications_snapshot().items()
            }
        finally:
            builder.shutdown(wait=True)
        reports[policy.name] = report

    # Attach the deterministic trap numbers (independent of the sequence).
    traps = policy_trap_comparison()
    reports["lru"].trap = traps["lru"]
    reports["cost-aware"].trap = traps["cost-aware"]
    return reports


def _request(graph, *, branch: str, revision: int):
    from .graph import BuildRequest

    return BuildRequest(graph=graph, branch=branch, revision=revision)


def format_comparison(reports: dict[str, SequenceReport]) -> str:
    """Render a human-readable comparison table."""
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("Cache reclamation policy comparison (same build sequence, same quota)")
    lines.append("=" * 78)
    header = (
        f"{'metric':<28}{'LRU':>18}{'cost-aware':>18}"
    )
    lines.append(header)
    lines.append("-" * 78)

    def row(label: str, key: str, *, fmt: str = "g") -> None:
        a = reports["lru"].metrics.get(key, 0)
        b = reports["cost-aware"].metrics.get(key, 0)
        lines.append(f"{label:<28}{format(a, fmt):>18}{format(b, fmt):>18}")

    row("builds succeeded", "builds_succeeded", fmt="d")
    row("stage cache hits", "stage_hits", fmt="d")
    row("stage executions", "stage_runs", fmt="d")
    row("recomputed stages", "recomputes", fmt="d")
    row("total execution cost", "execution_cost", fmt=".1f")
    row("recompute cost", "recompute_cost", fmt=".1f")
    row("layers evicted", "layers_evicted", fmt="d")
    row("bytes evicted", "bytes_evicted", fmt="d")
    row("GC passes", "gc_runs", fmt="d")
    lines.append("-" * 78)
    lines.append("Deterministic LRU-trap scenario (one pressure event, demand replay):")
    for name in ("lru", "cost-aware"):
        trap = reports[name].trap
        if trap is not None:
            lines.append(f"  [{name:<10}] {trap.detail}")
    lines.append("=" * 78)
    return "\n".join(lines)


def comparison_json(reports: dict[str, SequenceReport]) -> str:
    return json.dumps(
        {name: r.as_dict() for name, r in reports.items()},
        indent=2,
        sort_keys=True,
    )


# ---------------------------------------------------------------------------
# Builder-level trap: real scheduler, real recompute accounting
# ---------------------------------------------------------------------------


@dataclass
class BuilderTrapReport:
    policy: str
    victim_stage: str
    victim_key: str
    recomputed_stages: int
    recompute_cost: float
    stage_runs: int
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "victim_stage": self.victim_stage,
            "victim_key": self.victim_key,
            "recomputed_stages": self.recomputed_stages,
            "recompute_cost": self.recompute_cost,
            "stage_runs": self.stage_runs,
            "detail": self.detail,
        }


def run_builder_trap(policy: EvictionPolicy, root_dir: str | Path | None = None) -> BuilderTrapReport:
    """Scripted branch scenario through the real Builder.

    Two graphs each contain one large intermediate stage (``expensive`` with
    rebuild cost 100, created at t=0 and never re-accessed; ``cheap`` with
    rebuild cost 1, created at t=10 and cache-hit again at t=15) plus a tiny
    published root (so only the big intermediates are GC candidates).  One
    pressure reclaim with a 2000-byte need evicts exactly one intermediate;
    replaying both graphs then forces a real recompute of the evicted stage.
    """
    from .builder import Builder
    from .graph import BuildGraph, BuildRequest
    from .workload import make_stage

    clock = FakeClock()
    root = Path(root_dir) if root_dir is not None else Path(
        tempfile.mkdtemp(prefix="cachelease-btrap-")
    )
    root.mkdir(parents=True, exist_ok=True)
    store = LayerStore(
        root / "store",
        capacity_bytes=100_000,  # pressure is driven by the explicit reclaim
        default_policy=policy,
        clock=clock,
        persist=False,
    )
    builder = Builder(store, max_workers=2)
    try:
        graph_e = BuildGraph(root="root_e")
        graph_e.add(
            make_stage(
                "expensive", inputs={"kind": "expensive"}, cost=100.0, size=2000
            )
        )
        graph_e.add(
            make_stage(
                "root_e",
                inputs={"kind": "root-e"},
                deps=("expensive",),
                cost=1.0,
                size=128,
            )
        )
        graph_c = BuildGraph(root="root_c")
        graph_c.add(
            make_stage("cheap", inputs={"kind": "cheap"}, cost=1.0, size=2000)
        )
        graph_c.add(
            make_stage(
                "root_c",
                inputs={"kind": "root-c"},
                deps=("cheap",),
                cost=1.0,
                size=128,
            )
        )

        expensive_key = graph_e.cache_key_for("expensive", {})
        cheap_key = graph_c.cache_key_for("cheap", {})

        clock.set(0.0)
        r_e1 = builder.run(
            BuildRequest(graph=graph_e, branch="branch-exp", revision=1,
                         build_id="trap-e1"), timeout=15
        )
        if not r_e1.ok:
            raise RuntimeError(f"expensive build failed: {r_e1.error}")

        clock.advance(10.0)
        r_c1 = builder.run(
            BuildRequest(graph=graph_c, branch="branch-cheap", revision=1,
                         build_id="trap-c1"), timeout=15
        )
        if not r_c1.ok:
            raise RuntimeError(f"cheap build failed: {r_c1.error}")

        # Re-access the cheap chain (cache hit -> LRU recency refresh).
        clock.advance(5.0)
        r_c2 = builder.run(
            BuildRequest(graph=graph_c, branch="branch-cheap", revision=1,
                         build_id="trap-c2"), timeout=15
        )
        if not r_c2.ok:
            raise RuntimeError(f"cheap replay build failed: {r_c2.error}")
        if r_c2.stages["cheap"].cached is not True:
            raise RuntimeError("expected cheap stage cache hit on warm replay")

        gc = builder.reclaim(policy, needed_bytes=2000)
        victim_key = gc.evicted_keys[0] if gc.evicted_keys else None
        if victim_key == expensive_key:
            victim_stage = "expensive"
        elif victim_key == cheap_key:
            victim_stage = "cheap"
        else:
            victim_stage = "unexpected"

        before = builder.metrics.snapshot()
        r_e2 = builder.run(
            BuildRequest(graph=graph_e, branch="branch-exp", revision=2,
                         build_id="trap-e2"), timeout=15
        )
        r_c3 = builder.run(
            BuildRequest(graph=graph_c, branch="branch-cheap", revision=2,
                         build_id="trap-c3"), timeout=15
        )
        if not r_e2.ok or not r_c3.ok:
            raise RuntimeError(
                f"replay builds failed: e={r_e2.status}:{r_e2.error} "
                f"c={r_c3.status}:{r_c3.error}"
            )
        after = builder.metrics.snapshot()
        recompute_cost = round(after["recompute_cost"] - before["recompute_cost"], 3)
        recomputed = int(after["recomputes"] - before["recomputes"])
        runs = int(after["stage_runs"] - before["stage_runs"])

        detail = (
            f"policy={policy.name:<10} victim={victim_stage} "
            f"-> replay recomputed {recomputed} stage(s), "
            f"recompute_cost={recompute_cost:g} (stage runs during replay={runs})"
        )
        return BuilderTrapReport(
            policy=policy.name,
            victim_stage=victim_stage,
            victim_key=victim_key or "",
            recomputed_stages=recomputed,
            recompute_cost=recompute_cost,
            stage_runs=runs,
            detail=detail,
        )
    finally:
        builder.shutdown(wait=True)


def run_builder_trap_comparison(
    root_dir: str | Path | None = None,
) -> dict[str, BuilderTrapReport]:
    base = Path(root_dir) if root_dir is not None else Path(
        tempfile.mkdtemp(prefix="cachelease-btrap-all-")
    )
    base.mkdir(parents=True, exist_ok=True)
    return {
        "lru": run_builder_trap(LRUPolicy(), base / "lru"),
        "cost-aware": run_builder_trap(CostAwarePolicy(), base / "cost-aware"),
    }


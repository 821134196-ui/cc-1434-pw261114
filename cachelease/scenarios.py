"""The headline concurrency scenario, shared by tests and the CLI demo.

Two builds share the same ``base`` layer (identical stage inputs -> identical
cache key -> same content-addressed layer).  Each build has a slow terminal
stage that blocks inside a gate *while holding read leases* on its upstream
layers.  Build A is cancelled; after its leases are released a forced GC sweep
runs while build B is still blocked.  The scenario records exactly which layers
survive and which references protected them.
"""

from __future__ import annotations

import threading
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .builder import Builder, BuildResult
from .errors import BuildCancelled
from .graph import BuildGraph, BuildRequest
from .policies import EvictionPolicy
from .store import GCReport, LayerStore
from .workload import make_stage


@dataclass
class CancelScenarioResult:
    policy: str
    root_dir: str
    a_status: str
    b_status: str
    base_layer_id: str
    a_side_layer_id: str
    b_side_layer_id: str | None
    gc_report: GCReport
    base_holders_at_gc: list[str]
    b_side_holders_at_gc: list[str]
    base_survived_after_gc: bool
    a_side_evicted: bool
    b_side_survived_after_gc: bool
    b_root_layer_id: str | None
    b_published_layer_id: str | None
    published_root_survived_after_final_gc: bool
    trace: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "root_dir": self.root_dir,
            "a_status": self.a_status,
            "b_status": self.b_status,
            "base_layer_id": self.base_layer_id,
            "a_side_layer_id": self.a_side_layer_id,
            "b_side_layer_id": self.b_side_layer_id,
            "gc": self.gc_report.as_dict(),
            "base_holders_at_gc": self.base_holders_at_gc,
            "b_side_holders_at_gc": self.b_side_holders_at_gc,
            "base_survived_after_gc": self.base_survived_after_gc,
            "a_side_evicted": self.a_side_evicted,
            "b_side_survived_after_gc": self.b_side_survived_after_gc,
            "b_root_layer_id": self.b_root_layer_id,
            "b_published_layer_id": self.b_published_layer_id,
            "published_root_survived_after_final_gc": self.published_root_survived_after_final_gc,
            "trace": self.trace,
        }


def _gate_hook(started: threading.Event, proceed: threading.Event | None):
    def hook(ctx) -> None:
        started.set()
        while True:
            if ctx.cancel_event.is_set():
                raise BuildCancelled(
                    f"{ctx.stage.name}: cancellation observed while read leases held"
                )
            if proceed is not None and proceed.wait(0.02):
                return
    return hook


def _build_graphs(a_started, a_proceed, b_started, b_proceed) -> tuple[BuildGraph, BuildGraph]:
    # Identical base stage in both graphs -> same cache key -> same layer.
    base_a = make_stage(
        "base", inputs={"shared-base-input": "base-v1"}, size=256, cost=1.0, kind="base"
    )
    base_b = make_stage(
        "base", inputs={"shared-base-input": "base-v1"}, size=256, cost=1.0, kind="base"
    )

    graph_a = BuildGraph(root="slow_a")
    graph_a.add(base_a)
    graph_a.add(
        make_stage(
            "a_side",
            inputs={"owner": "build-A"},
            deps=("base",),
            size=256,
            cost=3.0,
            kind="side",
        )
    )
    graph_a.add(
        make_stage(
            "slow_a",
            inputs={"owner": "build-A-slow"},
            deps=("base", "a_side"),
            size=256,
            cost=8.0,
            kind="terminal",
            hook=_gate_hook(a_started, a_proceed),
        )
    )

    graph_b = BuildGraph(root="slow_b")
    graph_b.add(base_b)
    graph_b.add(
        make_stage(
            "b_side",
            inputs={"owner": "build-B"},
            deps=("base",),
            size=256,
            cost=3.0,
            kind="side",
        )
    )
    graph_b.add(
        make_stage(
            "slow_b",
            inputs={"owner": "build-B-slow"},
            deps=("base", "b_side"),
            size=256,
            cost=8.0,
            kind="terminal",
            hook=_gate_hook(b_started, b_proceed),
        )
    )
    return graph_a, graph_b


def run_cancel_gc_scenario(
    policy: EvictionPolicy,
    *,
    root_dir: str | Path | None = None,
    wait_timeout: float = 15.0,
) -> CancelScenarioResult:
    """Execute the cancellation/GC safety scenario once under ``policy``."""
    root = Path(root_dir) if root_dir is not None else Path(
        tempfile.mkdtemp(prefix="cachelease-cancel-")
    )
    root.mkdir(parents=True, exist_ok=True)
    store = LayerStore(root / "store", capacity_bytes=64 * 1024, default_policy=policy)
    builder = Builder(store, max_workers=4)
    trace: list[str] = []

    a_started = threading.Event()
    b_started = threading.Event()
    b_proceed = threading.Event()
    # A's gate has no proceed event: cancellation is the only way out.
    graph_a, graph_b = _build_graphs(a_started, None, b_started, b_proceed)

    try:
        handle_a = builder.start(
            BuildRequest(graph=graph_a, branch="branch-A", revision=1, build_id="build-A")
        )
        handle_b = builder.start(
            BuildRequest(graph=graph_b, branch="branch-B", revision=1, build_id="build-B")
        )
        trace.append("started build-A and build-B sharing base key")

        if not a_started.wait(wait_timeout):
            raise RuntimeError("build-A slow stage did not start")
        if not b_started.wait(wait_timeout):
            raise RuntimeError("build-B slow stage did not start")
        trace.append("both slow stages are running and holding read leases")

        # Compute the shared base key and B's side-layer key from the graphs.
        base_key = graph_a.cache_key_for("base", {})
        base_rec = store.lookup_key(base_key)
        if base_rec is None:
            raise RuntimeError("shared base layer missing after both builds started")
        base_id = base_rec.layer_id
        b_side_key = graph_b.cache_key_for("b_side", {"base": base_key})
        b_side_rec = store.lookup_key(b_side_key)
        b_side_id = b_side_rec.layer_id if b_side_rec else None

        # --- Cancel A and wait for its leases to be fully released. ---------
        handle_a.cancel()
        result_a: BuildResult = handle_a.wait(wait_timeout)
        trace.append(f"build-A terminated with status={result_a.status}")
        if result_a.status != "cancelled":
            raise RuntimeError(f"expected build-A cancelled, got {result_a.status}")

        a_side_id = result_a.stages["a_side"].layer_id
        assert a_side_id is not None

        base_holders = store.holders(base_id)
        b_side_holders = store.holders(b_side_id) if b_side_id else []
        trace.append(
            f"at GC time base holders={base_holders}; b_side holders={b_side_holders}"
        )

        # --- Forced sweep with a huge need => every unprotected candidate. --
        report = store.gc(policy, needed_bytes=10**12)
        trace.append(
            f"GC({policy.name}) victims={report.victims} protected={report.protected}"
        )

        base_survived = store.has_layer(base_id)
        a_side_evicted = not store.has_layer(a_side_id)
        b_side_survived = bool(b_side_id and store.has_layer(b_side_id))

        # --- Let B finish normally and publish its root. --------------------
        b_proceed.set()
        result_b = handle_b.wait(wait_timeout)
        trace.append(f"build-B terminated with status={result_b.status}")
        if result_b.status != "succeeded":
            raise RuntimeError(
                f"expected build-B succeeded, got {result_b.status}: {result_b.error}"
            )

        b_root_id = result_b.root_layer_id
        pub = store.publication("branch-B")
        b_published_id = pub.layer_id if pub else None

        # Final sweep after B's build leases are released: only the published
        # root must remain hard-protected; the sweep must not remove it.
        final_report = store.gc(policy, needed_bytes=10**12)
        root_survived = bool(b_root_id and store.has_layer(b_root_id))
        trace.append(
            f"final GC victims={final_report.victims}; published root survived={root_survived}"
        )

        return CancelScenarioResult(
            policy=policy.name,
            root_dir=str(root),
            a_status=result_a.status,
            b_status=result_b.status,
            base_layer_id=base_id,
            a_side_layer_id=a_side_id,
            b_side_layer_id=b_side_id,
            gc_report=report,
            base_holders_at_gc=base_holders,
            b_side_holders_at_gc=b_side_holders,
            base_survived_after_gc=base_survived,
            a_side_evicted=a_side_evicted,
            b_side_survived_after_gc=b_side_survived,
            b_root_layer_id=b_root_id,
            b_published_layer_id=b_published_id,
            published_root_survived_after_final_gc=root_survived,
            trace=trace,
        )
    finally:
        builder.shutdown(wait=True)

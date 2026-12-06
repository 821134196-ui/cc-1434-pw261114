"""Deterministic simulated container-build workloads.

Real container builds produce filesystem layers; here each stage returns a
deterministic byte blob that embeds its cache key and is padded to a declared
size.  Stage ``cost`` stands in for rebuild expense (compile steps are expensive,
trivial copy steps are cheap) so the eviction-policy comparison has something
meaningful to optimize.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, Mapping

from .graph import BuildGraph, StageContext, StageSpec
from .errors import BuildCancelled

LAYER_FORMAT = "cachelease-layer/1"


def layer_blob(stage_name: str, cache_key: str, *, size: int = 1024,
               extra: Mapping[str, object] | None = None) -> bytes:
    """Build a deterministic layer payload of at least ``size`` bytes."""
    manifest: dict[str, object] = {
        "format": LAYER_FORMAT,
        "stage": stage_name,
        "cache_key": cache_key,
    }
    if extra:
        manifest.update(extra)
    body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body += b"\n"
    target = max(int(size), len(body))
    if len(body) < target:
        body += b"0" * (target - len(body))
    return body


def make_stage(
    name: str,
    *,
    inputs: Mapping[str, object] | None = None,
    deps: tuple[str, ...] = (),
    recipe: str = "container-step/v1",
    cost: float = 1.0,
    size: int = 1024,
    kind: str = "layer",
    hook: Callable[[StageContext], None] | None = None,
) -> StageSpec:
    """Create a stage whose function emits a deterministic layer blob.

    ``hook`` runs while the stage's read leases are held and may block on test
    gates / observe cancellation.
    """

    def fn(ctx: StageContext) -> bytes:
        if hook is not None:
            hook(ctx)
        return layer_blob(name, ctx.cache_key, size=size)

    return StageSpec(
        name=name,
        fn=fn,
        inputs=dict(inputs or {}),
        deps=deps,
        recipe=recipe,
        cost=cost,
        kind=kind,
    )


def container_graph(
    source_revision: str = "v1",
    *,
    variant: str = "default",
    root: str = "package",
    hooks: Mapping[str, Callable[[StageContext], None]] | None = None,
    sizes: Mapping[str, int] | None = None,
    costs: Mapping[str, float] | None = None,
) -> BuildGraph:
    """A classic container build chain:

    ``base -> deps -> copy_src -> build_app -> package``

    ``base``/``deps`` inputs are independent of the source revision, so they
    stay cache hits across source changes; ``copy_src`` and everything
    downstream get new keys when ``source_revision`` changes.
    """
    hooks = hooks or {}
    sizes = sizes or {}
    costs = costs or {}

    def size_of(name: str, default: int) -> int:
        return int(sizes.get(name, default))

    def cost_of(name: str, default: float) -> float:
        return float(costs.get(name, default))

    graph = BuildGraph(root=root)
    graph.add(
        make_stage(
            "base",
            inputs={"base_image": f"registry.example.com/base:{variant}-26.11"},
            kind="base",
            cost=cost_of("base", 2.0),
            size=size_of("base", 2048),
            hook=hooks.get("base"),
        )
    )
    graph.add(
        make_stage(
            "deps",
            inputs={"lockfile": f"requirements-{variant}.lock", "index": "pypi-mirror"},
            deps=("base",),
            kind="install",
            cost=cost_of("deps", 12.0),
            size=size_of("deps", 4096),
            hook=hooks.get("deps"),
        )
    )
    graph.add(
        make_stage(
            "copy_src",
            inputs={"source": f"repo@{source_revision}", "context": "."},
            deps=("deps",),
            kind="copy",
            cost=cost_of("copy_src", 1.5),
            size=size_of("copy_src", 512),
            hook=hooks.get("copy_src"),
        )
    )
    graph.add(
        make_stage(
            "build_app",
            inputs={"flags": "-O2", "toolchain": "gcc-12"},
            deps=("copy_src",),
            kind="build",
            cost=cost_of("build_app", 20.0),
            size=size_of("build_app", 8192),
            hook=hooks.get("build_app"),
        )
    )
    graph.add(
        make_stage(
            "package",
            inputs={"runtime": "runtime:1", "entrypoint": "/app/server"},
            deps=("build_app",),
            kind="package",
            cost=cost_of("package", 1.0),
            size=size_of("package", 1024),
            hook=hooks.get("package"),
        )
    )
    return graph


def parallel_fanout_graph(
    *,
    sleep_seconds: float = 0.2,
    tracker: "ConcurrencyTracker | None" = None,
) -> BuildGraph:
    """Graph with two independent slow branches joined by a final stage."""
    tracker = tracker or ConcurrencyTracker()

    def slow_hook(ctx: StageContext) -> None:
        tracker.enter()
        try:
            # Poll cancellation so the stage is cooperatively abortable.
            deadline = time.monotonic() + sleep_seconds
            while time.monotonic() < deadline:
                if ctx.cancel_event.wait(0.02):
                    raise BuildCancelled(f"{ctx.stage.name} cancelled")
        finally:
            tracker.exit()

    graph = BuildGraph(root="join")
    graph.add(make_stage("base", inputs={"base": "shared"}, size=256, cost=1.0))
    graph.add(
        make_stage(
            "left",
            inputs={"branch": "left"},
            deps=("base",),
            size=512,
            cost=5.0,
            hook=slow_hook,
        )
    )
    graph.add(
        make_stage(
            "right",
            inputs={"branch": "right"},
            deps=("base",),
            size=512,
            cost=5.0,
            hook=slow_hook,
        )
    )
    graph.add(
        make_stage(
            "join",
            inputs={"join": "ok"},
            deps=("left", "right"),
            size=256,
            cost=1.0,
        )
    )
    return graph


class ConcurrencyTracker:
    """Thread-safe active/max-concurrency counter for parallelism tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.enters = 0

    def enter(self) -> None:
        with self._lock:
            self.active += 1
            self.enters += 1
            self.max_active = max(self.max_active, self.active)

    def exit(self) -> None:
        with self._lock:
            self.active -= 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"active": self.active, "max_active": self.max_active, "enters": self.enters}

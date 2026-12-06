"""Build graph: stage specifications, DAG validation and cache-key wiring."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .errors import GraphError
from .hashing import compute_cache_key


@dataclass
class StageContext:
    """Handed to every stage function.

    ``cancel_event`` is the build-wide cooperative cancellation signal; stage
    functions that perform long simulated/real work should poll it and raise
    :class:`~cachelease.errors.BuildCancelled` (or simply return — the builder
    treats a cancelled build's result as cancelled regardless).
    """

    stage: "StageSpec"
    build_id: str
    cache_key: str
    cancel_event: threading.Event
    clock: Callable[[], float] = field(default=lambda: 0.0)

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        from .errors import BuildCancelled

        if self.cancel_event.is_set():
            raise BuildCancelled(
                f"stage {self.stage.name!r} of build {self.build_id} cancelled"
            )


# A stage function receives a StageContext and returns the deterministic layer
# payload (bytes) it produces.  In a real container builder this would run the
# step (e.g. a RUN instruction) and serialize the resulting filesystem layer.
StageFn = Callable[[StageContext], bytes]


@dataclass(frozen=True)
class StageSpec:
    """One build step / container layer in the DAG.

    Attributes
    ----------
    name:
        Unique stage name within a graph.
    fn:
        Stage implementation producing the layer bytes.
    inputs:
        Named stage inputs (file contents, config values, ...).  Values are
        fingerprinted into the cache key; raw ``str``/``bytes``/structured
        values are all accepted.
    deps:
        Names of upstream stages whose *result keys* feed this stage's key.
    recipe:
        Recipe/command identity; bump it when the step definition changes so
        the cache key invalidates even for unchanged inputs.
    cost:
        Estimated (or measured) rebuild cost in abstract units.  This is
        reclamation metadata for :class:`~cachelease.policies.CostAwarePolicy`,
        **not** part of the cache key.
    kind:
        Free-form layer kind (``base``/``copy``/``install``/``build``/...).
    """

    name: str
    fn: StageFn
    inputs: Mapping[str, Any] = field(default_factory=dict)
    deps: tuple[str, ...] = ()
    recipe: str = "container-stage/v1"
    cost: float = 1.0
    kind: str = "layer"

    def __post_init__(self) -> None:
        if not self.name:
            raise GraphError("stage name must not be empty")
        if not callable(self.fn):
            raise GraphError(f"stage {self.name!r} fn must be callable")
        if self.cost < 0:
            raise GraphError(f"stage {self.name!r} cost must be non-negative")


@dataclass
class BuildGraph:
    """A named DAG of :class:`StageSpec` objects."""

    stages: dict[str, StageSpec] = field(default_factory=dict)
    root: str | None = None

    def add(self, stage: StageSpec) -> "BuildGraph":
        if stage.name in self.stages:
            raise GraphError(f"duplicate stage name: {stage.name!r}")
        self.stages[stage.name] = stage
        return self

    def __contains__(self, name: str) -> bool:
        return name in self.stages

    def validate(self) -> list[str]:
        """Validate the DAG and return a deterministic topological order."""
        if not self.stages:
            raise GraphError("build graph has no stages")
        for name, stage in self.stages.items():
            for dep in stage.deps:
                if dep not in self.stages:
                    raise GraphError(
                        f"stage {name!r} depends on unknown stage {dep!r}"
                    )
            if name in stage.deps:
                raise GraphError(f"stage {name!r} depends on itself")

        # Kahn's algorithm; ready nodes are emitted in name order so the order
        # is deterministic and tests can reason about scheduling.
        remaining = set(self.stages)
        done: set[str] = set()
        order: list[str] = []
        while remaining:
            ready = sorted(
                n
                for n in remaining
                if all(d in done for d in self.stages[n].deps)
            )
            if not ready:
                cycle = sorted(remaining)
                raise GraphError(f"dependency cycle among stages: {cycle}")
            for name in ready:
                order.append(name)
                done.add(name)
                remaining.discard(name)
        if self.root is not None and self.root not in self.stages:
            raise GraphError(f"graph root {self.root!r} is not a stage")
        return order

    def topological_order(self) -> list[str]:
        return self.validate()

    def sinks(self) -> list[str]:
        referenced = {dep for stage in self.stages.values() for dep in stage.deps}
        return sorted(name for name in self.stages if name not in referenced)

    def root_name(self) -> str:
        """The stage that gets published as the branch result."""
        if self.root is not None:
            return self.root
        sinks = self.sinks()
        if len(sinks) == 1:
            return sinks[0]
        raise GraphError(
            f"graph has {len(sinks)} sinks {sinks}; set BuildGraph.root explicitly"
        )

    def cache_key_for(
        self, stage_name: str, upstream_keys: Mapping[str, str]
    ) -> str:
        stage = self.stages[stage_name]
        return compute_cache_key(
            stage_name=stage.name,
            recipe=stage.recipe,
            inputs=stage.inputs,
            upstream_keys={d: upstream_keys[d] for d in stage.deps},
        )


@dataclass
class BuildRequest:
    """One build invocation against a graph and a branch."""

    graph: BuildGraph
    branch: str = "main"
    revision: int = 0
    build_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Validate eagerly so callers get GraphError before any thread starts.
        self.graph.validate()
        self.graph.root_name()
        if not self.branch:
            raise GraphError("branch must be non-empty")

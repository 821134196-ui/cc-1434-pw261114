"""Parallel container builder: DAG scheduling, cancellation and lease wiring.

The builder is where the three reference rules meet:

* the scheduler resolves each stage's upstream cache keys *atomically with a
  read lease* for the duration of the stage function;
* every layer a build touches gets a ``build:<build_id>`` lease that pins the
  whole resolved footprint until the build settles;
* a successful build publishes its root through
  :class:`~cachelease.publication.PublicationManager` (adding a publication
  reference), after which the build leases are released.

Scheduling is event-driven (a per-build driver thread plus a shared stage
thread pool): worker threads never block waiting on other stages, so a tight
pool cannot deadlock on a DAG.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from .errors import BuildCancelled, CacheLeaseError, StalePublication
from .graph import BuildRequest, StageContext, StageSpec
from .publication import PublicationManager
from .store import GCReport, LayerStore, Lease


@dataclass
class StageOutcome:
    name: str
    key: str = ""
    layer_id: str | None = None
    cached: bool = False
    status: str = "succeeded"  # succeeded | cancelled | failed | skipped
    duration: float = 0.0
    cost_incurred: float = 0.0
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "key": self.key,
            "layer_id": self.layer_id,
            "cached": self.cached,
            "status": self.status,
            "duration": round(self.duration, 6),
            "cost_incurred": self.cost_incurred,
            "error": self.error,
        }


@dataclass
class BuildResult:
    build_id: str
    branch: str
    revision: int
    status: str  # succeeded | cancelled | failed | stale
    root: str
    root_key: str | None
    root_layer_id: str | None
    stages: dict[str, StageOutcome] = field(default_factory=dict)
    publication: Any = None
    error: str | None = None
    released_leases: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "succeeded"

    def as_dict(self) -> dict[str, Any]:
        return {
            "build_id": self.build_id,
            "branch": self.branch,
            "revision": self.revision,
            "status": self.status,
            "root": self.root,
            "root_key": self.root_key,
            "root_layer_id": self.root_layer_id,
            "error": self.error,
            "released_leases": self.released_leases,
            "stages": {name: o.as_dict() for name, o in self.stages.items()},
            "publication": (
                None
                if self.publication is None
                else {
                    "branch": self.publication.branch,
                    "revision": self.publication.revision,
                    "layer_id": self.publication.layer_id,
                    "superseded": self.publication.superseded_layer_id,
                }
            ),
        }


class BuilderMetrics:
    """Thread-safe cumulative counters for a builder."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.builds_started = 0
        self.builds_succeeded = 0
        self.builds_cancelled = 0
        self.builds_failed = 0
        self.builds_stale = 0
        self.stage_hits = 0
        self.stage_runs = 0
        self.stage_skipped = 0
        self.stage_cancelled = 0
        self.stage_failed = 0
        self.recomputes = 0
        self.execution_cost = 0.0
        self.recompute_cost = 0.0
        self.gc_runs = 0
        self.layers_evicted = 0
        self.bytes_evicted = 0

    def _inc(self, attr: str, amount: int | float = 1) -> None:
        with self._lock:
            setattr(self, attr, getattr(self, attr) + amount)

    def record_build_started(self) -> None:
        self._inc("builds_started")

    def record_build(self, status: str) -> None:
        mapping = {
            "succeeded": "builds_succeeded",
            "cancelled": "builds_cancelled",
            "failed": "builds_failed",
            "stale": "builds_stale",
        }
        self._inc(mapping[status])

    def record_hit(self) -> None:
        self._inc("stage_hits")

    def record_run(self, cost: float, *, recompute: bool) -> None:
        self._inc("stage_runs")
        self._inc("execution_cost", cost)
        if recompute:
            self._inc("recomputes")
            self._inc("recompute_cost", cost)

    def record_skipped(self) -> None:
        self._inc("stage_skipped")

    def record_stage_cancelled(self) -> None:
        self._inc("stage_cancelled")

    def record_stage_failed(self) -> None:
        self._inc("stage_failed")

    def record_gc(self, report: GCReport) -> None:
        with self._lock:
            self.gc_runs += 1
            self.layers_evicted += report.evicted_count
            self.bytes_evicted += report.bytes_freed

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            return {
                key: getattr(self, key)
                for key in (
                    "builds_started",
                    "builds_succeeded",
                    "builds_cancelled",
                    "builds_failed",
                    "builds_stale",
                    "stage_hits",
                    "stage_runs",
                    "stage_skipped",
                    "stage_cancelled",
                    "stage_failed",
                    "recomputes",
                    "execution_cost",
                    "recompute_cost",
                    "gc_runs",
                    "layers_evicted",
                    "bytes_evicted",
                )
            }


class _BuildState:
    """Mutable runtime state of one build (owned by the builder)."""

    def __init__(self, request: BuildRequest, build_id: str, clock: Callable[[], float]):
        self.request = request
        self.build_id = build_id
        self.clock = clock
        self.cancel_event = threading.Event()
        self.done_event = threading.Event()
        self.cond = threading.Condition()
        self.order: list[str] = list(request.graph.topological_order())
        self.outcomes: dict[str, StageOutcome] = {}
        self.terminal: set[str] = set()
        self.scheduled: set[str] = set()
        self.futures: dict[str, Any] = {}
        self.result: BuildResult | None = None
        self.driver_thread: threading.Thread | None = None
        self.started_at = clock()


class BuildHandle:
    """Control surface for a running build."""

    def __init__(self, builder: "Builder", state: _BuildState):
        self._builder = builder
        self._state = state

    @property
    def build_id(self) -> str:
        return self._state.build_id

    @property
    def branch(self) -> str:
        return self._state.request.branch

    @property
    def done(self) -> bool:
        return self._state.done_event.is_set()

    def cancel(self) -> bool:
        """Request cooperative cancellation.

        Returns ``True`` if the build was still active.  Running stage
        functions observe :attr:`StageContext.cancel_event`; not-started
        stages are skipped.  Leases are released as stages and the build
        terminate.
        """
        self._state.cancel_event.set()
        with self._state.cond:
            self._state.cond.notify_all()
        return not self._state.done_event.is_set()

    def wait(self, timeout: float | None = None) -> BuildResult:
        if not self._state.done_event.wait(timeout):
            raise TimeoutError(
                f"build {self._state.build_id} did not finish within {timeout}s"
            )
        assert self._state.result is not None
        return self._state.result

    def result(self) -> BuildResult | None:
        return self._state.result

    def cancel_event(self) -> threading.Event:
        return self._state.cancel_event


class Builder:
    """Runs :class:`BuildRequest` objects against a :class:`LayerStore`."""

    def __init__(
        self,
        store: LayerStore,
        *,
        max_workers: int | None = None,
        publication_manager: PublicationManager | None = None,
        clock: Callable[[], float] | None = None,
    ):
        self.store = store
        self._clock = clock or store._clock  # package-internal shared time source
        if max_workers is None:
            import os

            max_workers = min(32, (os.cpu_count() or 4) + 4)
        self.max_workers = int(max_workers)
        self.pool = ThreadPoolExecutor(
            max_workers=self.max_workers, thread_name_prefix="cachelease-stage"
        )
        self.publications = publication_manager or PublicationManager(
            store, clock=self._clock
        )
        self.metrics = BuilderMetrics()
        self._builds: dict[str, _BuildState] = {}
        self._builds_lock = threading.Lock()
        self._build_counter = 0
        self._closed = False

    # ------------------------------------------------------------- build entry

    def start(self, request: BuildRequest) -> BuildHandle:
        if self._closed:
            raise CacheLeaseError("builder is shut down")
        with self._builds_lock:
            self._build_counter += 1
            build_id = request.build_id or (
                f"build-{self._build_counter:04d}-{uuid.uuid4().hex[:6]}"
            )
            if build_id in self._builds:
                raise CacheLeaseError(f"build id already registered: {build_id!r}")
            state = _BuildState(request, build_id, self._clock)
            self._builds[build_id] = state
        self.metrics.record_build_started()
        driver = threading.Thread(
            target=self._drive, args=(state,), name=f"driver-{build_id}", daemon=True
        )
        state.driver_thread = driver
        driver.start()
        return BuildHandle(self, state)

    def run(self, request: BuildRequest, timeout: float | None = None) -> BuildResult:
        return self.start(request).wait(timeout)

    def get_build(self, build_id: str) -> BuildHandle | None:
        state = self._builds.get(build_id)
        return BuildHandle(self, state) if state is not None else None

    def active_build_ids(self) -> list[str]:
        return [bid for bid, b in self._builds.items() if not b.done_event.is_set()]

    def reclaim(
        self, policy=None, *, needed_bytes: int | None = None
    ) -> GCReport:
        report = self.store.gc(policy or self.store.default_policy, needed_bytes=needed_bytes)
        self.metrics.record_gc(report)
        return report

    def shutdown(self, *, wait: bool = True) -> None:
        self._closed = True
        self.pool.shutdown(wait=wait)

    # ------------------------------------------------------------- scheduling

    def _drive(self, b: _BuildState) -> None:
        result: BuildResult | None = None
        try:
            while True:
                finish = False
                with b.cond:
                    self._schedule_locked(b)
                    if len(b.terminal) == len(b.order):
                        result = self._finish_build(b)
                        finish = True
                    else:
                        b.cond.wait(timeout=0.25)
                if finish:
                    assert result is not None
                    b.result = result
                    b.done_event.set()
                    return
        except Exception as exc:  # pragma: no cover - defensive driver guard
            result = self._driver_failure(b, exc)
            b.result = result
            b.done_event.set()

    def _schedule_locked(self, b: _BuildState) -> None:
        graph = b.request.graph
        for name in b.order:
            if name in b.terminal or name in b.scheduled:
                continue
            spec: StageSpec = graph.stages[name]
            dep_states = [b.outcomes[d] for d in spec.deps if d in b.terminal]
            if len(dep_states) < len(spec.deps):
                continue  # upstream stages still running
            if any(o.status != "succeeded" for o in dep_states):
                cancelled_upstream = b.cancel_event.is_set() or any(
                    o.status == "cancelled" for o in dep_states
                )
                outcome = StageOutcome(
                    name=name,
                    status="cancelled" if cancelled_upstream else "skipped",
                    error="upstream stage did not succeed",
                )
                self._mark_terminal_locked(b, outcome)
                self.metrics.record_skipped()
                continue
            if b.cancel_event.is_set():
                outcome = StageOutcome(
                    name=name,
                    status="cancelled",
                    error="build cancelled before stage started",
                )
                self._mark_terminal_locked(b, outcome)
                self.metrics.record_skipped()
                continue
            b.scheduled.add(name)
            self.pool.submit(self._run_stage, b, spec)

    def _mark_terminal(self, b: _BuildState, outcome: StageOutcome) -> None:
        with b.cond:
            self._mark_terminal_locked(b, outcome)
            b.cond.notify_all()

    @staticmethod
    def _mark_terminal_locked(b: _BuildState, outcome: StageOutcome) -> None:
        b.terminal.add(outcome.name)
        b.outcomes[outcome.name] = outcome

    # ------------------------------------------------------------- stage exec

    def _run_stage(self, b: _BuildState, spec: StageSpec) -> None:
        start = self._clock()
        read_leases: list[Lease] = []
        key = ""
        try:
            upstream_keys = {d: b.outcomes[d].key for d in spec.deps}
            key = b.request.graph.cache_key_for(spec.name, upstream_keys)

            ctx = StageContext(
                stage=spec,
                build_id=b.build_id,
                cache_key=key,
                cancel_event=b.cancel_event,
                clock=self._clock,
            )

            # Rule 1: hold read leases on every upstream layer for the whole
            # stage execution; resolution and leasing are atomic in the store.
            for dep in spec.deps:
                dep_key = b.outcomes[dep].key
                rec, lease = self.store.resolve_key(
                    dep_key,
                    owner=f"read:{b.build_id}:{spec.name}",
                    kind="read",
                )
                if rec is None or lease is None:
                    raise CacheLeaseError(
                        f"upstream layer for stage {spec.name!r} dep {dep!r} "
                        f"(key {dep_key}) is missing from the store"
                    )
                read_leases.append(lease)

            # Rule 2 (own output): a cache hit is pinned by a build lease just
            # like a freshly produced layer would be.
            own_rec, _own_lease = self.store.resolve_key(
                key, owner=f"build:{b.build_id}", kind="build-output"
            )
            if own_rec is not None:
                self.metrics.record_hit()
                self._mark_terminal(
                    b,
                    StageOutcome(
                        name=spec.name,
                        key=key,
                        layer_id=own_rec.layer_id,
                        cached=True,
                        status="succeeded",
                        duration=self._clock() - start,
                    ),
                )
                return

            # Cache miss (never built, or its layer was reclaimed): run the
            # stage function and publish the new layer into the store.
            ctx.raise_if_cancelled()
            content = spec.fn(ctx)
            if not isinstance(content, (bytes, bytearray)):
                raise CacheLeaseError(
                    f"stage {spec.name!r} fn must return bytes, got "
                    f"{type(content).__name__}"
                )

            put = self.store.put_layer(
                bytes(content), rebuild_cost=spec.cost, cache_key=key
            )
            for report in put.gc_reports:
                self.metrics.record_gc(report)

            self.store.acquire_lease(
                put.layer.layer_id,
                owner=f"build:{b.build_id}",
                kind="build-output",
            )
            recompute = key in self.store.evicted_keys
            self.metrics.record_run(spec.cost, recompute=recompute)
            self._mark_terminal(
                b,
                StageOutcome(
                    name=spec.name,
                    key=key,
                    layer_id=put.layer.layer_id,
                    cached=False,
                    status="succeeded",
                    duration=self._clock() - start,
                    cost_incurred=spec.cost,
                ),
            )
        except BuildCancelled as exc:
            self.metrics.record_stage_cancelled()
            self._mark_terminal(
                b,
                StageOutcome(
                    name=spec.name,
                    key=key,
                    status="cancelled",
                    duration=self._clock() - start,
                    error=str(exc),
                ),
            )
        except Exception as exc:  # noqa: BLE001 - isolate stage failures
            self.metrics.record_stage_failed()
            self._mark_terminal(
                b,
                StageOutcome(
                    name=spec.name,
                    key=key,
                    status="failed",
                    duration=self._clock() - start,
                    error=f"{type(exc).__name__}: {exc}",
                ),
            )
        finally:
            # The stage is done reading its inputs: release read leases now.
            for lease in read_leases:
                self.store.release_lease(lease.lease_id)

    # ------------------------------------------------------------- finalize

    def _finish_build(self, b: _BuildState) -> BuildResult:
        req = b.request
        root = req.graph.root_name()
        root_outcome = b.outcomes.get(root)

        if b.cancel_event.is_set():
            status = "cancelled"
            error = "build cancelled"
        elif any(o.status == "failed" for o in b.outcomes.values()):
            failed = next(o for o in b.outcomes.values() if o.status == "failed")
            status = "failed"
            error = f"stage {failed.name!r} failed: {failed.error}"
        else:
            status = "succeeded"
            error = None

        publication = None
        if status == "succeeded" and root_outcome is not None and root_outcome.layer_id:
            try:
                publication = self.publications.publish_build(
                    build_id=b.build_id,
                    branch=req.branch,
                    revision=req.revision,
                    layer_id=root_outcome.layer_id,
                )
            except StalePublication as exc:
                status = "stale"
                error = str(exc)
                publication = None

        # Rule 2 cleanup: the build no longer needs its footprint pinned.  On
        # success the root is now protected by the publication ref; every other
        # layer returns to cache-index-only status and becomes GC-eligible.
        released = self.store.release_owner(f"build:{b.build_id}")
        self.metrics.record_build(status)

        return BuildResult(
            build_id=b.build_id,
            branch=req.branch,
            revision=req.revision,
            status=status,
            root=root,
            root_key=root_outcome.key if root_outcome else None,
            root_layer_id=root_outcome.layer_id if root_outcome else None,
            stages=dict(b.outcomes),
            publication=publication,
            error=error,
            released_leases=released,
        )

    def _driver_failure(self, b: _BuildState, exc: Exception) -> BuildResult:
        # Defensive path: a bug in the scheduler must still release the waiters.
        for name in b.order:
            if name not in b.terminal:
                b.outcomes[name] = StageOutcome(
                    name=name, status="failed", error=f"driver error: {exc!r}"
                )
                b.terminal.add(name)
        released = self.store.release_owner(f"build:{b.build_id}")
        self.metrics.record_build("failed")
        return BuildResult(
            build_id=b.build_id,
            branch=b.request.branch,
            revision=b.request.revision,
            status="failed",
            root=b.request.graph.root_name(),
            root_key=None,
            root_layer_id=None,
            stages=dict(b.outcomes),
            error=f"driver failure: {exc!r}",
            released_leases=released,
        )

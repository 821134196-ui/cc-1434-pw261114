"""Content-addressed layer store with leases, publications and reclamation.

The store is the *single authority* for layer lifetime.  The build graph
scheduler, the publication manager and the garbage collector all go through the
reference API defined here, so the protection rules cannot drift apart:

* :meth:`acquire_lease` / :meth:`resolve_key` create lease references;
* :meth:`LayerStore.publish` swaps a branch publication reference (with a
  revision fence);
* :meth:`LayerStore.gc` deletes only layers whose reference set is empty.

The cache-key index is deliberately *not* a reference: it is a lookup hint that
GC rewrites/removes when it evicts a layer.  A missing key therefore means
"recompute", never "the store is broken".
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from .errors import CacheLeaseError, DiskFullError, StalePublication
from .hashing import content_id
from .policies import CostAwarePolicy, EvictionPolicy
from .util import IdGenerator


@dataclass
class Lease:
    """An explicit, owner-scoped reference to one layer."""

    lease_id: str
    layer_id: str
    owner: str
    kind: str
    acquired_at: float
    released: bool = False


@dataclass
class PublicationRef:
    """A named branch pointer to a published root layer."""

    branch: str
    layer_id: str
    revision: int
    published_at: float


@dataclass
class LayerRecord:
    layer_id: str
    size: int
    rebuild_cost: float
    created_at: float
    last_accessed: float
    access_count: int
    path: str

    def to_meta(self) -> dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "size": self.size,
            "rebuild_cost": self.rebuild_cost,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
        }

    @classmethod
    def from_meta(cls, data: Mapping[str, Any], path: str) -> "LayerRecord":
        return cls(
            layer_id=data["layer_id"],
            size=int(data["size"]),
            rebuild_cost=float(data["rebuild_cost"]),
            created_at=float(data["created_at"]),
            last_accessed=float(data["last_accessed"]),
            access_count=int(data.get("access_count", 0)),
            path=path,
        )


@dataclass
class GCReport:
    """Result of one reclamation pass."""

    policy: str
    victims: list[str] = field(default_factory=list)
    evicted_keys: list[str] = field(default_factory=list)
    bytes_freed: int = 0
    candidates: int = 0
    protected: int = 0
    protected_bytes: int = 0
    shortfall: int = 0
    usage_after: int = 0
    capacity_bytes: int = 0

    @property
    def evicted_count(self) -> int:
        return len(self.victims)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "victims": list(self.victims),
            "evicted_keys": list(self.evicted_keys),
            "bytes_freed": self.bytes_freed,
            "candidates": self.candidates,
            "protected": self.protected,
            "protected_bytes": self.protected_bytes,
            "shortfall": self.shortfall,
            "usage_after": self.usage_after,
            "capacity_bytes": self.capacity_bytes,
        }


@dataclass
class PutOutcome:
    layer: LayerRecord
    gc_reports: list[GCReport]


class LayerStore:
    """On-disk content-addressed layer store with a reference registry.

    Parameters
    ----------
    root:
        Directory holding ``objects/`` blob files and ``meta.json``.
    capacity_bytes:
        Quota enforced by pressure-driven GC.  This is a logical quota (the
        tests use tiny values); it models the disk budget rather than relying on
        the filesystem's ENOSPC.
    default_policy:
        Policy used by automatic GC triggered inside :meth:`put_layer`.
    clock:
        Zero-arg time source (inject a :class:`~cachelease.util.FakeClock` in
        tests for deterministic LRU ordering).
    """

    META_NAME = "meta.json"

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        capacity_bytes: int = 64 * 1024 * 1024,
        default_policy: EvictionPolicy | None = None,
        clock: Callable[[], float] | None = None,
        persist: bool = True,
    ):
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.tmp_dir = self.root / "tmp"
        self.meta_path = self.root / self.META_NAME
        self.root.mkdir(parents=True, exist_ok=True)
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.capacity_bytes = int(capacity_bytes)
        self.default_policy: EvictionPolicy = default_policy or CostAwarePolicy()
        self._clock = clock or _default_clock
        self._persist = persist

        self._lock = threading.RLock()
        self._lease_ids = IdGenerator("lease-")

        self._layers: dict[str, LayerRecord] = {}
        self._cache_keys: dict[str, str] = {}
        self._publications: dict[str, PublicationRef] = {}

        # lease registry
        self._leases: dict[str, Lease] = {}
        self._layer_leases: dict[str, set[str]] = {}
        self._owner_leases: dict[str, set[str]] = {}

        # keys that were removed because their layer was evicted (recompute
        # accounting / diagnostics); lives for the process.
        self._evicted_keys: set[str] = set()

        self.stats: dict[str, int] = {
            "gc_runs": 0,
            "layers_evicted": 0,
            "bytes_evicted": 0,
            "layers_written": 0,
        }

        self._load_meta_locked()

    # ------------------------------------------------------------------ basics

    def now(self) -> float:
        return self._clock()

    def object_path(self, layer_id: str) -> Path:
        return self.objects_dir / layer_id[:2] / layer_id

    def usage_bytes(self) -> int:
        with self._lock:
            return sum(rec.size for rec in self._layers.values())

    def layer_count(self) -> int:
        with self._lock:
            return len(self._layers)

    def has_layer(self, layer_id: str) -> bool:
        with self._lock:
            rec = self._layers.get(layer_id)
            return rec is not None and Path(rec.path).exists()

    def get_layer(self, layer_id: str) -> LayerRecord | None:
        with self._lock:
            return self._layers.get(layer_id)

    def list_layers(self) -> list[LayerRecord]:
        with self._lock:
            return sorted(self._layers.values(), key=lambda r: r.layer_id)

    def read_layer(self, layer_id: str, *, verify: bool = True) -> bytes:
        """Read a layer blob; optionally verify its content address."""
        with self._lock:
            rec = self._layers.get(layer_id)
            if rec is None:
                raise CacheLeaseError(f"unknown layer {layer_id}")
            path = Path(rec.path)
        try:
            data = path.read_bytes()
        except FileNotFoundError as exc:
            raise CacheLeaseError(f"layer blob missing on disk: {layer_id}") from exc
        if verify and content_id(data) != layer_id:
            raise CacheLeaseError(f"content hash mismatch for layer {layer_id}")
        return data

    def touch(self, layer_id: str) -> None:
        """Record an access (updates LRU recency and access count)."""
        with self._lock:
            rec = self._layers.get(layer_id)
            if rec is None:
                return
            rec.last_accessed = self.now()
            rec.access_count += 1
            self._save_meta_locked()

    # ------------------------------------------------------------- persistence

    def _load_meta_locked(self) -> None:
        if not self._persist or not self.meta_path.exists():
            return
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # Corrupt metadata must not prevent a fresh store from working;
            # blobs are content-addressed and can be rebuilt.
            meta = {}
        for data in meta.get("layers", []):
            lid = data["layer_id"]
            path = self.object_path(lid)
            if not path.exists():
                continue  # blob gone -> drop the record and any key mappings
            self._layers[lid] = LayerRecord.from_meta(data, str(path))
        for key, lid in meta.get("cache_keys", {}).items():
            if lid in self._layers:
                self._cache_keys[key] = lid
        for branch, pub in meta.get("publications", {}).items():
            lid = pub["layer_id"]
            if lid in self._layers:
                self._publications[branch] = PublicationRef(
                    branch=branch,
                    layer_id=lid,
                    revision=int(pub.get("revision", 0)),
                    published_at=float(pub.get("published_at", 0.0)),
                )

    def _save_meta_locked(self) -> None:
        if not self._persist:
            return
        meta = {
            "version": 1,
            "layers": [rec.to_meta() for rec in self._layers.values()],
            "cache_keys": dict(self._cache_keys),
            "publications": {
                branch: {
                    "layer_id": p.layer_id,
                    "revision": p.revision,
                    "published_at": p.published_at,
                }
                for branch, p in self._publications.items()
            },
        }
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.root), prefix="meta-", suffix=".tmp.json"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.meta_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # ------------------------------------------------------------------ writes

    def put_layer(
        self,
        content: bytes,
        *,
        rebuild_cost: float = 1.0,
        cache_key: str | None = None,
    ) -> PutOutcome:
        """Store a content-addressed layer, registering ``cache_key`` if given.

        If the quota would be exceeded, pressure GC runs with the store's
        default policy first.  Raises :class:`DiskFullError` if even after
        reclaiming every unreferenced layer there is not enough room.
        """
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("layer content must be bytes")
        content = bytes(content)
        lid = content_id(content)
        size = len(content)
        reports: list[GCReport] = []

        with self._lock:
            existing = self._layers.get(lid)
            if existing is not None and Path(existing.path).exists():
                if cache_key is not None:
                    self._cache_keys[cache_key] = lid
                    self._save_meta_locked()
                return PutOutcome(existing, reports)

            used = self.usage_bytes()
            if used + size > self.capacity_bytes:
                needed = used + size - self.capacity_bytes
                report = self.gc(self.default_policy, needed_bytes=needed)
                reports.append(report)
                used = self.usage_bytes()
                if used + size > self.capacity_bytes:
                    raise DiskFullError(
                        needed_bytes=size,
                        available_bytes=max(0, self.capacity_bytes - used),
                        capacity_bytes=self.capacity_bytes,
                    )

            path = self.object_path(lid)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                dir=str(self.tmp_dir), prefix="obj-", suffix=".tmp"
            )
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(content)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

            now = self.now()
            rec = LayerRecord(
                layer_id=lid,
                size=size,
                rebuild_cost=float(rebuild_cost),
                created_at=now,
                last_accessed=now,
                access_count=0,
                path=str(path),
            )
            self._layers[lid] = rec
            if cache_key is not None:
                self._cache_keys[cache_key] = lid
            self.stats["layers_written"] += 1
            self._save_meta_locked()
            return PutOutcome(rec, reports)

    # ------------------------------------------------------------- cache index

    def lookup_key(self, cache_key: str) -> LayerRecord | None:
        """Resolve a cache key to a present layer record, or ``None`` on miss.

        A key whose layer was evicted (index entry removed by GC) is a miss.
        A stale index entry whose blob vanished on disk is also treated as a
        miss and pruned.
        """
        with self._lock:
            lid = self._cache_keys.get(cache_key)
            if lid is None:
                return None
            rec = self._layers.get(lid)
            if rec is None or not Path(rec.path).exists():
                self._cache_keys.pop(cache_key, None)
                return None
            return rec

    def resolve_key(
        self, cache_key: str, owner: str, *, kind: str = "read"
    ) -> tuple[LayerRecord | None, Lease | None]:
        """Atomically resolve a key and, on hit, acquire a lease on the layer.

        The lease and the cache lookup happen under the same lock, so a GC pass
        can never delete the layer between "key found" and "reference taken".
        """
        with self._lock:
            rec = self.lookup_key(cache_key)
            if rec is None:
                return None, None
            lease = self._acquire_lease_locked(rec.layer_id, owner, kind)
            rec.last_accessed = self.now()
            rec.access_count += 1
            self._save_meta_locked()
            return rec, lease

    @property
    def evicted_keys(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._evicted_keys)

    # ------------------------------------------------------------------ leases

    def acquire_lease(self, layer_id: str, owner: str, *, kind: str = "lease") -> Lease:
        with self._lock:
            if layer_id not in self._layers:
                raise CacheLeaseError(f"cannot lease unknown layer {layer_id}")
            return self._acquire_lease_locked(layer_id, owner, kind)

    def _acquire_lease_locked(self, layer_id: str, owner: str, kind: str) -> Lease:
        lease = Lease(
            lease_id=self._lease_ids.next(),
            layer_id=layer_id,
            owner=owner,
            kind=kind,
            acquired_at=self.now(),
        )
        self._leases[lease.lease_id] = lease
        self._layer_leases.setdefault(layer_id, set()).add(lease.lease_id)
        self._owner_leases.setdefault(owner, set()).add(lease.lease_id)
        return lease

    def release_lease(self, lease_id: str) -> bool:
        """Release one lease. Returns True if it was active."""
        with self._lock:
            return self._release_lease_locked(lease_id)

    def _release_lease_locked(self, lease_id: str) -> bool:
        lease = self._leases.pop(lease_id, None)
        if lease is None or lease.released:
            return False
        lease.released = True
        ids = self._layer_leases.get(lease.layer_id)
        if ids is not None:
            ids.discard(lease_id)
            if not ids:
                self._layer_leases.pop(lease.layer_id, None)
        owners = self._owner_leases.get(lease.owner)
        if owners is not None:
            owners.discard(lease_id)
            if not owners:
                self._owner_leases.pop(lease.owner, None)
        return True

    def release_owner(self, owner: str) -> int:
        """Release every lease held by ``owner`` (e.g. a finishing build)."""
        with self._lock:
            ids = list(self._owner_leases.get(owner, ()))
            for lease_id in ids:
                self._release_lease_locked(lease_id)
            return len(ids)

    def active_leases(self, layer_id: str) -> list[Lease]:
        with self._lock:
            return [
                self._leases[lid]
                for lid in self._layer_leases.get(layer_id, set())
                if lid in self._leases
            ]

    def holders(self, layer_id: str) -> list[str]:
        """Human-readable reference owners of a layer (tests/diagnostics)."""
        with self._lock:
            holders = [lease.owner for lease in self.active_leases(layer_id)]
            for branch, pub in self._publications.items():
                if pub.layer_id == layer_id:
                    holders.append(f"publication:{branch}@r{pub.revision}")
            return holders

    def reference_count(self, layer_id: str) -> int:
        with self._lock:
            return self._reference_count_locked(layer_id)

    def _reference_count_locked(self, layer_id: str) -> int:
        count = len(self._layer_leases.get(layer_id, set()))
        count += sum(1 for p in self._publications.values() if p.layer_id == layer_id)
        return count

    def is_protected(self, layer_id: str) -> bool:
        with self._lock:
            return self._is_protected_locked(layer_id)

    def _is_protected_locked(self, layer_id: str) -> bool:
        if self._layer_leases.get(layer_id):
            return True
        return any(p.layer_id == layer_id for p in self._publications.values())

    # ------------------------------------------------------------- publication

    def publish(
        self, branch: str, layer_id: str, revision: int = 0
    ) -> PublicationRef | None:
        """Atomically point ``branch`` at ``layer_id``.

        Revision fence: a publication with ``revision`` smaller than the
        branch's current revision is rejected with
        :class:`StalePublication`.  Equal revisions may re-publish.
        Returns the previous publication ref (or ``None``).
        """
        with self._lock:
            if layer_id not in self._layers:
                raise CacheLeaseError(f"cannot publish unknown layer {layer_id}")
            current = self._publications.get(branch)
            if current is not None and revision < current.revision:
                raise StalePublication(
                    branch, attempted_revision=revision, current_revision=current.revision
                )
            previous = current
            self._publications[branch] = PublicationRef(
                branch=branch,
                layer_id=layer_id,
                revision=int(revision),
                published_at=self.now(),
            )
            self._save_meta_locked()
            return previous

    def publication(self, branch: str) -> PublicationRef | None:
        with self._lock:
            return self._publications.get(branch)

    def publications_snapshot(self) -> dict[str, PublicationRef]:
        with self._lock:
            return dict(self._publications)

    # ---------------------------------------------------------------------- GC

    def gc(
        self,
        policy: EvictionPolicy,
        *,
        needed_bytes: int | None = None,
    ) -> GCReport:
        """Reclaim unreferenced layers using ``policy``.

        Parameters
        ----------
        needed_bytes:
            Free-space target.  If ``None``, GC evicts enough to bring usage
            down to ``capacity_bytes``.  Candidates are layers with zero leases
            and zero publications; protected layers are never touched.
        """
        with self._lock:
            used = self.usage_bytes()
            if needed_bytes is None:
                needed_bytes = max(0, used - self.capacity_bytes)

            candidates: list[LayerRecord] = []
            protected_bytes = 0
            protected_count = 0
            for rec in self._layers.values():
                if self._is_protected_locked(rec.layer_id):
                    protected_count += 1
                    protected_bytes += rec.size
                else:
                    candidates.append(rec)

            victims = policy.select(candidates, max(0, int(needed_bytes)))

            report = GCReport(
                policy=policy.name,
                candidates=len(candidates),
                protected=protected_count,
                protected_bytes=protected_bytes,
                capacity_bytes=self.capacity_bytes,
            )

            index_by_layer: dict[str, list[str]] = {}
            for key, lid in self._cache_keys.items():
                index_by_layer.setdefault(lid, []).append(key)

            for rec in victims:
                lid = rec.layer_id
                # Re-check under the lock: selection happened on this same
                # locked state, but keep the rule explicit at deletion time.
                if lid not in self._layers or self._is_protected_locked(lid):
                    continue
                for key in index_by_layer.get(lid, ()):  # pragma: no branch
                    self._cache_keys.pop(key, None)
                    self._evicted_keys.add(key)
                    report.evicted_keys.append(key)
                try:
                    os.remove(rec.path)
                except FileNotFoundError:
                    pass
                self._layers.pop(lid, None)
                report.victims.append(lid)
                report.bytes_freed += rec.size
                self.stats["layers_evicted"] += 1
                self.stats["bytes_evicted"] += rec.size

            report.shortfall = max(0, int(needed_bytes) - report.bytes_freed)
            report.usage_after = self.usage_bytes()
            self.stats["gc_runs"] += 1
            if report.victims:
                self._save_meta_locked()
            return report

    def reclaim(
        self,
        policy: EvictionPolicy | None = None,
        *,
        needed_bytes: int | None = None,
    ) -> GCReport:
        """Convenience alias used by the builder/CLI; defaults to store policy."""
        return self.gc(policy or self.default_policy, needed_bytes=needed_bytes)


def _default_clock() -> float:
    import time

    return time.time()

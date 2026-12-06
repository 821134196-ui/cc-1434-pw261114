"""cachelease — cache leasing for a parallel container builder.

The package implements a content-addressed container layer store with explicit
*leases* (reference counting) that the build graph scheduler, the result
publication path and the disk reclaimer all share.

Reference rules (single source of truth: :class:`cachelease.store.LayerStore`)
-----------------------------------------------------------------------------

A layer is protected from reclamation while it has any of these references:

1. **Read lease** ``read:<build>:<stage>`` — a stage execution is currently
   reading the layer as an upstream input.  Acquired atomically with cache-key
   resolution right before the stage function runs and released in a ``finally``
   block when the stage ends (success, failure or cancellation).
2. **Build lease** ``build:<build>`` — the build's own pin on every layer in
   its resolved footprint (produced layers *and* cache hits).  Held until the
   build reaches a terminal state, then released with ``release_owner``.
3. **Publication ref** ``pub:<branch>`` — the branch's current published root.
   Atomically swapped by :class:`cachelease.publication.PublicationManager`
   under a monotonic revision fence: a stale build can never move a branch
   pointer backwards.

The cache-key → layer index is a *hint*, not a reference.  Under disk pressure
an unreferenced layer may be evicted (its index entries removed); a later build
that resolves the key sees a miss and recomputes the stage deterministically.
This is what makes "reclaim cheap layers and recompute them later" possible.

Cache keys
----------
``cache_key = H(stage name + recipe identity + sorted input fingerprints +
sorted upstream stage cache keys)``.  Because upstream keys are themselves
content commitments, an input change propagates transitively down the DAG while
unchanged branches keep hitting.
"""

from .errors import (
    BuildCancelled,
    CacheLeaseError,
    DiskFullError,
    GraphError,
    StageFailed,
    StalePublication,
)
from .hashing import compute_cache_key, content_id, fingerprint_value
from .policies import CostAwarePolicy, EvictionPolicy, LRUPolicy
from .store import GCReport, LayerRecord, LayerStore, Lease
from .graph import BuildGraph, BuildRequest, StageContext, StageSpec
from .publication import Publication, PublicationManager
from .builder import BuildHandle, BuildResult, Builder, BuilderMetrics, StageOutcome
from .util import FakeClock

__version__ = "1.0.0"

__all__ = [
    # errors
    "CacheLeaseError",
    "DiskFullError",
    "GraphError",
    "StalePublication",
    "BuildCancelled",
    "StageFailed",
    # hashing
    "compute_cache_key",
    "content_id",
    "fingerprint_value",
    # store / policies
    "LayerStore",
    "LayerRecord",
    "Lease",
    "GCReport",
    "EvictionPolicy",
    "LRUPolicy",
    "CostAwarePolicy",
    "FakeClock",
    # graph
    "StageSpec",
    "StageContext",
    "BuildGraph",
    "BuildRequest",
    # publication
    "PublicationManager",
    "Publication",
    # builder
    "Builder",
    "BuildHandle",
    "BuildResult",
    "StageOutcome",
    "BuilderMetrics",
    "__version__",
]

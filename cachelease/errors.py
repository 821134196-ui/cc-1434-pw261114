"""Exception types for the cache-leasing builder."""

from __future__ import annotations


class CacheLeaseError(Exception):
    """Base class for all cache-lease subsystem errors."""


class GraphError(CacheLeaseError):
    """The build graph is invalid (unknown dependency, cycle, missing root)."""


class DiskFullError(CacheLeaseError):
    """No reclamation candidate could free enough space for a write.

    This is raised only after GC has evicted every layer with zero references;
    all remaining bytes are pinned by active leases or publications.
    """

    def __init__(self, *, needed_bytes: int, available_bytes: int, capacity_bytes: int):
        self.needed_bytes = needed_bytes
        self.available_bytes = available_bytes
        self.capacity_bytes = capacity_bytes
        super().__init__(
            "disk full: need %d bytes, only %d available of %d capacity; "
            "all remaining layers are leased or published"
            % (needed_bytes, available_bytes, capacity_bytes)
        )


class StalePublication(CacheLeaseError):
    """A build tried to publish a revision older than the branch's head."""

    def __init__(self, branch: str, attempted_revision: int, current_revision: int):
        self.branch = branch
        self.attempted_revision = attempted_revision
        self.current_revision = current_revision
        super().__init__(
            f"refusing stale publication for branch {branch!r}: "
            f"revision {attempted_revision} < current {current_revision}"
        )


class BuildCancelled(CacheLeaseError):
    """Raised by cooperative stage functions when the build cancel event fires."""


class StageFailed(CacheLeaseError):
    """A stage could not run or its required upstream layer was missing."""

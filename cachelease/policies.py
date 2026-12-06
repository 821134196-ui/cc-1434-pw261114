"""Eviction policies for unreferenced cache layers.

A policy only ever sees *candidate* layers — layers with zero active leases and
zero publication references.  The store performs the reference check and the
actual deletion; policies decide only the eviction order.

Two policies are provided for the comparison requested by the task:

* :class:`LRUPolicy` — reclaim the least recently accessed layer first.
* :class:`CostAwarePolicy` — reclaim the cheapest layer to rebuild first
  (``rebuild_cost`` ascending), preferring larger layers on ties so each
  eviction frees more space, with recency as the final tie-breaker.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # avoid an import cycle at module import time
    from .store import LayerRecord


class EvictionPolicy:
    name: str = "policy"

    def select(
        self, candidates: Sequence["LayerRecord"], needed_bytes: int
    ) -> list["LayerRecord"]:
        """Return victims in eviction order.

        The returned prefix (possibly the whole candidate list) is enough to
        free at least ``needed_bytes``; implementations may return all
        candidates when the sum of candidate sizes is smaller than the need.
        """
        raise NotImplementedError

    @staticmethod
    def _take_until(ordered: Sequence["LayerRecord"], needed_bytes: int) -> list["LayerRecord"]:
        if needed_bytes <= 0:
            return []
        victims: list[LayerRecord] = []
        freed = 0
        for rec in ordered:
            victims.append(rec)
            freed += rec.size
            if freed >= needed_bytes:
                break
        return victims


class LRUPolicy(EvictionPolicy):
    """Least-recently-used first; access count and id break ties."""

    name = "lru"

    def select(self, candidates, needed_bytes):
        ordered = sorted(
            candidates,
            key=lambda r: (r.last_accessed, r.access_count, r.layer_id),
        )
        return self._take_until(ordered, needed_bytes)


class CostAwarePolicy(EvictionPolicy):
    """Rebuild-cost aware: cheap-to-recompute layers are reclaimed first.

    Ordering key: ``(rebuild_cost asc, size desc, last_accessed asc, id)``.
    The policy encodes the operational rule "when the disk is full, it is safe
    to drop a layer whose stage is cheap to rerun; an expensive compiled layer
    should be the last thing we discard".
    """

    name = "cost-aware"

    def select(self, candidates, needed_bytes):
        ordered = sorted(
            candidates,
            key=lambda r: (r.rebuild_cost, -r.size, r.last_accessed, r.layer_id),
        )
        return self._take_until(ordered, needed_bytes)

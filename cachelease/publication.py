"""Result publication: atomic branch pointers with a revision fence.

Publication is the third participant in the shared reference rules.  Publishing
a root layer adds a ``publication:<branch>`` reference in the store, so GC can
never reclaim the current branch result.  When a newer revision publishes, the
store atomically swaps the pointer and drops the old publication reference; the
old root then survives only while live builds still hold leases on it.

A late build whose revision is older than the branch head is refused
(:class:`~cachelease.errors.StalePublication`) — a superseded build can never
regress the branch pointer, but its in-flight stages keep their read leases
until they finish.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from .store import LayerStore


@dataclass(frozen=True)
class Publication:
    branch: str
    revision: int
    layer_id: str
    build_id: str
    superseded_layer_id: str | None
    published_at: float


class PublicationManager:
    def __init__(
        self,
        store: LayerStore,
        *,
        clock: Callable[[], float] | None = None,
    ):
        self.store = store
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self.history: list[Publication] = []

    def publish_build(
        self,
        *,
        build_id: str,
        branch: str,
        revision: int,
        layer_id: str,
    ) -> Publication:
        """Publish a successful build's root, fenced by ``revision``."""
        previous = self.store.publish(branch, layer_id, revision=revision)
        pub = Publication(
            branch=branch,
            revision=revision,
            layer_id=layer_id,
            build_id=build_id,
            superseded_layer_id=previous.layer_id if previous is not None else None,
            published_at=self._clock(),
        )
        with self._lock:
            self.history.append(pub)
        return pub

    def current(self, branch: str):
        return self.store.publication(branch)

    def history_for(self, branch: str) -> list[Publication]:
        with self._lock:
            return [p for p in self.history if p.branch == branch]

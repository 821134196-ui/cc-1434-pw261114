"""Content fingerprints and cache-key construction.

The cache key of a stage commits to:

* the stage name and the recipe/command identity (so a changed build step
  invalidates the key even with identical inputs);
* every named stage input, fingerprinted (file contents, config values, ...);
* the *cache keys* of every upstream stage.

The last point is what makes upstream results influence downstream keys
transitively: if an input changes at the bottom of the DAG, the bottom key
changes, which changes every descendant key.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

KEY_DOMAIN = "cachelease/cache-key/v1"
LAYER_DOMAIN = "cachelease/layer-id/v1"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_value(value: Any) -> str:
    """Return a stable ``sha256:<hex>`` fingerprint for a stage input value.

    ``bytes``/``bytearray`` are hashed directly; strings are domain-separated
    from byte payloads; structured values are canonical-JSON encoded so mapping
    key order cannot affect the fingerprint.
    """
    if isinstance(value, (bytes, bytearray)):
        return "sha256:" + _sha256(b"bytes\x00" + bytes(value))
    if isinstance(value, str):
        return "sha256:" + _sha256(b"str\x00" + value.encode("utf-8"))
    if value is None or isinstance(value, (int, float, bool)):
        return "sha256:" + _sha256(("scalar\x00" + repr(value)).encode("utf-8"))
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return "sha256:" + _sha256(b"json\x00" + encoded)


def content_id(content: bytes) -> str:
    """Content-addressed layer id (the sha256 of the layer payload)."""
    return _sha256(LAYER_DOMAIN.encode("ascii") + b"\x00" + content)


def compute_cache_key(
    *,
    stage_name: str,
    recipe: str,
    inputs: Mapping[str, Any],
    upstream_keys: Mapping[str, str],
) -> str:
    """Compute the deterministic cache key for one stage execution.

    Both ``inputs`` and ``upstream_keys`` are sorted by name before hashing so
    insertion order cannot change the key.
    """
    h = hashlib.sha256()
    h.update(KEY_DOMAIN.encode("ascii"))
    h.update(b"\nstage=")
    h.update(str(stage_name).encode("utf-8"))
    h.update(b"\nrecipe=")
    h.update(str(recipe).encode("utf-8"))
    for name in sorted(inputs):
        h.update(b"\ninput=")
        h.update(str(name).encode("utf-8"))
        h.update(b"=")
        h.update(fingerprint_value(inputs[name]).encode("ascii"))
    for dep in sorted(upstream_keys):
        h.update(b"\nupstream=")
        h.update(str(dep).encode("utf-8"))
        h.update(b"=")
        h.update(str(upstream_keys[dep]).encode("utf-8"))
    return "ck1:" + h.hexdigest()[:32]

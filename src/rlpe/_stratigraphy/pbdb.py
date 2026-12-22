"""Pbdb helpers for ``rlpe.stratigraphy``."""

from __future__ import annotations

import threading
from typing import Any

from . import _compat

# ---------------------------------------------------------------------------
# PBDB fallback
# ---------------------------------------------------------------------------


_PBDB_INTERVALS_CACHE: list[dict[str, Any]] | None = None
_PBDB_LAST_FETCH: float = 0.0
_PBDB_CACHE_TTL_SECONDS: float = 30 * 24 * 60 * 60  # 30 days
# audit 2026-08-01 batch W2 (D1): the previous module-level cache
# state had no lock, no negative cache, and a non-atomic write.
# Concurrent callers (e.g. parallel PBDB fallback invocations from a
# web UI batch) raced on the read-modify-write of
# ``_PBDB_INTERVALS_CACHE`` and could either return a partially
# populated cache or write a half-finished JSON to disk. The lock +
# atomic write + negative-cache fixes below keep the helper correct
# under concurrent calls and during mid-write process crashes.
_PBDB_INTERVALS_LOCK = threading.Lock()
_PBDB_INTERVALS_NEG_CACHE: dict[str, float] = {}
_PBDB_NEG_TTL_SECONDS: float = 300.0  # 5 minutes
_PBDB_ENDPOINT_URL = "https://paleobiodb.org/data1.2/intervals/list.json?all_parents=1"


def fetch_pbdb_intervals(
    force: bool = False, cache_dir: _compat.Path | None = None
) -> list[dict[str, _compat.Any]]:
    """Fetch and cache the PBDB ``/intervals/list.json`` chronostratigraphic chart.

    Network call — does *not* run in unit tests.  Use :func:`_pbdb_lookup`
    which transparently uses the cache.

    Concurrency: thread-safe via :data:`_PBDB_INTERVALS_LOCK`. Repeated
    failures populate an in-memory negative cache (5 min TTL) so a
    transient outage does not turn into a thundering herd of network
    retries. Disk writes are atomic via ``tempfile`` + ``os.replace``.
    """
    with _compat._PBDB_INTERVALS_LOCK:
        if _compat._PBDB_INTERVALS_CACHE is not None and not force:
            return _compat._PBDB_INTERVALS_CACHE
        cache_dir = cache_dir or _compat.Path.home() / ".cache" / "rlpe" / "paleodb"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "intervals.json"
        # Negative cache: skip network for a short window after a
        # recent failure so a transient outage doesn't trigger a
        # thundering-herd of retries.
        neg_expires = _compat._PBDB_INTERVALS_NEG_CACHE.get(_compat._PBDB_ENDPOINT_URL)
        if neg_expires is not None and neg_expires > _compat.time.monotonic() and not force:
            return []
        # Check if cached data is still valid (within TTL)
        if cache_path.exists() and not force:
            # audit 2026-07-26: base TTL on the cache file's mtime, not
            # the in-process _PBDB_LAST_FETCH (which is 0.0 after a restart,
            # making a fresh on-disk cache look stale and forcing a re-fetch).
            try:
                age = _compat.time.time() - cache_path.stat().st_mtime
            except OSError:
                age = _compat._PBDB_CACHE_TTL_SECONDS
            if age < _compat._PBDB_CACHE_TTL_SECONDS:
                try:
                    # NOTE: setattr (not ``facade._NAME = ...``) — the cache
                    # lives as a module attribute on the facade, and mypy
                    # cannot type a dynamic module attribute. noqa: B010 keeps
                    # ruff from rewriting this back into an attribute
                    # assignment, which mypy rejects.
                    setattr(  # noqa: B010
                        _compat._get_facade(),
                        "_PBDB_INTERVALS_CACHE",
                        _compat.json.loads(cache_path.read_text(encoding="utf-8")),
                    )
                    return _compat._PBDB_INTERVALS_CACHE
                except (OSError, _compat.json.JSONDecodeError) as exc:
                    # Corrupted intervals cache — fall through to a live
                    # fetch (the right behaviour), but log at warning so the
                    # operator can clean up the bad file. Silent corruption
                    # used to make the live fetch look like a network
                    # regression.
                    _compat.logger.warning(
                        "PBDB intervals cache at %s is unreadable (%s); falling through to live fetch",
                        cache_path,
                        exc,
                    )
        try:
            import requests  # type: ignore

            resp = requests.get(
                _compat._PBDB_ENDPOINT_URL,
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json().get("records", [])
            # Atomic write: write to a temp file in the same directory
            # then ``os.replace`` it onto the target path. A process
            # crash mid-write leaves the original cache intact (the
            # temp file may linger but is invisible to consumers).
            tmp_fd, tmp_path = _compat.tempfile.mkstemp(
                dir=str(cache_dir),
                prefix="intervals.json.",
                suffix=".tmp",
            )
            try:
                with open(tmp_fd, "w", encoding="utf-8") as fh:
                    fh.write(_compat.json.dumps(data, ensure_ascii=False))
            except Exception:
                # Best-effort cleanup of the temp file on failure.
                try:
                    _compat.Path(tmp_path).unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            _compat.os.replace(tmp_path, cache_path)
            setattr(_compat._get_facade(), "_PBDB_INTERVALS_CACHE", data)  # noqa: B010
            setattr(_compat._get_facade(), "_PBDB_LAST_FETCH", _compat.time.time())  # noqa: B010
            # Clear any stale negative cache on success.
            _compat._PBDB_INTERVALS_NEG_CACHE.pop(_compat._PBDB_ENDPOINT_URL, None)
            return data
        except Exception:
            # Record the failure so subsequent callers within the TTL
            # don't re-hit the network. We expire the entry via
            # ``time.monotonic`` so a pause (suspend / sleep) does not
            # extend the cooldown.
            _compat._PBDB_INTERVALS_NEG_CACHE[_compat._PBDB_ENDPOINT_URL] = (
                _compat.time.monotonic() + _compat._PBDB_NEG_TTL_SECONDS
            )
            return []


def _pbdb_lookup(body: str) -> dict[str, _compat.Any] | None:
    """Look up a chronostratigraphic name in the PBDB intervals chart.

    Returns a row in the same shape as :data:`_ICS_ROWS` (best-effort), or
    ``None`` if not found / no network.
    """
    try:
        intervals = _compat.fetch_pbdb_intervals()
    except Exception:
        return None
    body_l = body.lower()
    for rec in intervals:
        nm = (rec.get("nam") or "").lower()
        if nm == body_l:
            # audit 2026-07-31: PBDB intervals/list.json field names —
            # ``rnk`` is the rank ("period"/"epoch"/"age"/…); the old
            # code read ``tpb`` which is not a field of this endpoint,
            # so every PBDB fallback silently degraded to rank="age".
            # Age bounds: PBDB ``eag`` = OLDER bound (larger number),
            # ``lag`` = YOUNGER bound (smaller number). The old code
            # assigned them to ma_top/ma_base the wrong way round,
            # producing inverted intervals.
            rank = (rec.get("rnk") or "").lower()
            parent = rec.get("par")
            parent_name = None
            if parent:
                for r in intervals:
                    if r.get("oid") == parent:
                        parent_name = r.get("nam")
                        break
            eag = rec.get("eag")
            lag = rec.get("lag")
            return {
                "name": rec.get("nam"),
                "cn": "",
                "rank": rank if rank in {"eon", "era", "period", "epoch", "age"} else "age",
                "parent": parent_name,
                "ma_top": lag,  # younger bound
                "ma_base": eag,  # older bound
            }
    return None

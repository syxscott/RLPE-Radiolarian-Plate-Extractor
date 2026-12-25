"""Regression tests for the GPU slot lease close path (review round 2).

2026-12-26: the lease close path was rewritten to add a GC fallback and a
context-manager protocol. The rewrite moved the "has this lease already
released its registration?" check OUTSIDE the lock that guards it, so two
threads closing the SAME lease could both call GpuSlotPool.close() and
consume the pool registration count twice. On a pool shared by several
leases that silently drops the registration of a sibling lease, and the
capacity accounting drifts for the rest of the process lifetime.

The race window is a few microseconds wide, so the tests below slow the
inner pool.close() down to make the interleaving deterministic.
"""

from __future__ import annotations

import threading
import time

import pytest

from rlpe._pipeline import gpu_scheduler as gs


@pytest.fixture(autouse=True)
def _clean_registry():
    gs._POOLS.clear()
    gs._GPU_CAPACITIES.clear()
    gs._GPU_IN_USE.clear()
    gs._GPU_REGISTRATIONS.clear()
    gs._POOL_REGISTRATIONS.clear()
    yield
    gs._POOLS.clear()
    gs._GPU_CAPACITIES.clear()
    gs._GPU_IN_USE.clear()
    gs._GPU_REGISTRATIONS.clear()
    gs._POOL_REGISTRATIONS.clear()


def _slow_pool_close(lease, delay: float = 0.25) -> None:
    """Widen the window between the guard check and the registration release."""
    pool = lease.pool
    original = pool.close

    def _slowed() -> None:
        time.sleep(delay)
        original()

    pool.close = _slowed  # type: ignore[method-assign]


def _close_concurrently(lease, threads: int = 8) -> None:
    workers = [threading.Thread(target=lease.close) for _ in range(threads)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=15)
    assert all(not worker.is_alive() for worker in workers)


def test_concurrent_close_releases_the_registration_exactly_once():
    """Eight threads closing one lease must release ONE registration."""
    lease = gs.shared_gpu_slot_pool((0,), 1)
    assert gs._POOL_REGISTRATIONS[(0,)] == 1
    assert gs._GPU_REGISTRATIONS[0] == 1
    _slow_pool_close(lease)

    _close_concurrently(lease)

    assert gs._POOL_REGISTRATIONS == {}
    assert gs._GPU_REGISTRATIONS == {}
    assert gs._GPU_CAPACITIES == {}
    assert gs._POOLS == {}


def test_concurrent_close_keeps_a_sibling_lease_registered():
    """Closing one lease twice must not consume the registration of the other."""
    first = gs.shared_gpu_slot_pool((0,), 1)
    second = gs.shared_gpu_slot_pool((0,), 1)
    assert gs._POOL_REGISTRATIONS[(0,)] == 2
    assert gs._GPU_REGISTRATIONS[0] == 2
    _slow_pool_close(first)

    _close_concurrently(first)

    # The sibling lease still holds exactly one registration on the card.
    assert gs._POOL_REGISTRATIONS[(0,)] == 1
    assert gs._GPU_REGISTRATIONS[0] == 1
    assert gs._GPU_CAPACITIES[0] == 1

    # And the card can still be handed out exactly once.
    gpu_id = second.acquire()
    assert gpu_id == 0
    second.release(gpu_id)


def test_close_is_idempotent_under_repetition():
    lease = gs.shared_gpu_slot_pool((0,), 1)
    for _ in range(5):
        lease.close()
    assert gs._POOL_REGISTRATIONS == {}
    assert gs._GPU_REGISTRATIONS == {}

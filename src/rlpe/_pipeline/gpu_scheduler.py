from __future__ import annotations

import threading


class GpuSlotCancelled(RuntimeError):
    pass


class GpuSlotPool:
    def __init__(
        self,
        gpu_ids: tuple[int, ...],
        workers_per_gpu: int = 1,
        *,
        _condition: threading.Condition | None = None,
        _in_use: dict[int, int] | None = None,
    ) -> None:
        if workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be >= 1")
        self._gpu_ids = tuple(gpu_ids)
        self.workers_per_gpu = workers_per_gpu
        self._condition = _condition or threading.Condition()
        self._next = 0
        self._in_use = _in_use if _in_use is not None else {gpu_id: 0 for gpu_id in self._gpu_ids}
        self._registration_key: tuple[int, ...] | None = None
        self._active_registrations = 0
        self._closed = False

    def acquire(
        self,
        cancel_event: threading.Event | None = None,
        *,
        close_event: threading.Event | None = None,
    ) -> int | None:
        with self._condition:
            if self._closed:
                raise GpuSlotCancelled("GPU slot pool registration is closed")
            if close_event is not None and close_event.is_set():
                raise GpuSlotCancelled("GPU slot pool lease is closed")
            if cancel_event is not None and cancel_event.is_set():
                raise GpuSlotCancelled("cancelled while waiting for GPU slot")
            if not self._gpu_ids:
                return None
            while True:
                if self._closed:
                    raise GpuSlotCancelled("GPU slot pool registration is closed")
                if close_event is not None and close_event.is_set():
                    raise GpuSlotCancelled("GPU slot pool lease is closed")
                if cancel_event is not None and cancel_event.is_set():
                    raise GpuSlotCancelled("cancelled while waiting for GPU slot")
                count = len(self._gpu_ids)
                for offset in range(count):
                    index = (self._next + offset) % count
                    gpu_id = self._gpu_ids[index]
                    if self._in_use[gpu_id] < self.workers_per_gpu:
                        self._in_use[gpu_id] += 1
                        self._next = (index + 1) % count
                        return gpu_id
                self._condition.wait(timeout=0.1)

    def release(self, gpu_id: int | None) -> None:
        if gpu_id is None:
            return
        with self._condition:
            self._in_use[gpu_id] -= 1
            self._condition.notify_all()
        _cleanup_orphan_gpu(gpu_id)

    def close(self) -> None:
        """Release one registration; GpuSlotLease makes this idempotent per lease."""
        if self._registration_key is None:
            return
        # Fixed lock order: registry lock before the slot condition. Acquire and
        # release only take the condition, so waiters never block registration.
        with _POOLS_LOCK:
            with self._condition:
                if self._active_registrations <= 0:
                    return
                self._active_registrations -= 1
                if self._active_registrations == 0:
                    self._closed = True
                _release_registration_locked(self._registration_key)
                self._condition.notify_all()


class GpuSlotLease:
    """One independently closeable registration over a shared GpuSlotPool."""

    def __init__(self, pool: GpuSlotPool) -> None:
        self._pool = pool
        self._closed = False
        self._close_event = threading.Event()
        self._close_lock = threading.Lock()

    @property
    def pool(self) -> GpuSlotPool:
        return self._pool

    def acquire(self, cancel_event: threading.Event | None = None) -> int | None:
        with self._close_lock:
            if self._closed:
                raise GpuSlotCancelled("GPU slot pool lease is closed")
        gpu_id = self._pool.acquire(cancel_event=cancel_event, close_event=self._close_event)
        with self._close_lock:
            closed = self._closed
        if closed:
            self._pool.release(gpu_id)
            raise GpuSlotCancelled("GPU slot pool lease is closed")
        return gpu_id

    def release(self, gpu_id: int | None) -> None:
        self._pool.release(gpu_id)

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._close_event.set()
        with self._pool._condition:
            self._pool._condition.notify_all()
        self._pool.close()


_EMPTY_POOL = GpuSlotPool(())
_POOLS: dict[tuple[int, ...], GpuSlotPool] = {}
_GPU_CAPACITIES: dict[int, int] = {}
_GPU_IN_USE: dict[int, int] = {}
_GPU_REGISTRATIONS: dict[int, int] = {}
_POOL_REGISTRATIONS: dict[tuple[int, ...], int] = {}
_GPU_CONDITION = threading.Condition()
_POOLS_LOCK = threading.Lock()


def _cleanup_orphan_gpu(gpu_id: int) -> None:
    with _POOLS_LOCK:
        with _GPU_CONDITION:
            if _GPU_REGISTRATIONS.get(gpu_id, 0) == 0 and _GPU_IN_USE.get(gpu_id, 0) == 0:
                _GPU_CAPACITIES.pop(gpu_id, None)
                _GPU_IN_USE.pop(gpu_id, None)


def _release_registration_locked(key: tuple[int, ...]) -> None:
    remaining = _POOL_REGISTRATIONS.get(key, 0) - 1
    if remaining > 0:
        _POOL_REGISTRATIONS[key] = remaining
    else:
        _POOL_REGISTRATIONS.pop(key, None)
        pool = _POOLS.get(key)
        if pool is not None and pool._active_registrations == 0:
            _POOLS.pop(key, None)
    for gpu_id in key:
        refs = _GPU_REGISTRATIONS.get(gpu_id, 0) - 1
        if refs > 0:
            _GPU_REGISTRATIONS[gpu_id] = refs
        else:
            _GPU_REGISTRATIONS.pop(gpu_id, None)
            if _GPU_IN_USE.get(gpu_id, 0) == 0:
                _GPU_CAPACITIES.pop(gpu_id, None)
                _GPU_IN_USE.pop(gpu_id, None)


def shared_gpu_slot_pool(gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> GpuSlotLease:
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1")
    key = tuple(sorted(set(gpu_ids)))
    if not key:
        return GpuSlotLease(_EMPTY_POOL)
    with _POOLS_LOCK:
        with _GPU_CONDITION:
            for gpu_id in key:
                existing = _GPU_CAPACITIES.get(gpu_id)
                if existing is not None and existing != workers_per_gpu:
                    raise ValueError(
                        f"GPU {gpu_id} already has workers_per_gpu={existing}; "
                        f"requested {workers_per_gpu}"
                    )
            pool = _POOLS.get(key)
            if pool is None:
                for gpu_id in key:
                    _GPU_CAPACITIES[gpu_id] = workers_per_gpu
                    _GPU_IN_USE.setdefault(gpu_id, 0)
                pool = GpuSlotPool(
                    key,
                    workers_per_gpu,
                    _condition=_GPU_CONDITION,
                    _in_use=_GPU_IN_USE,
                )
                pool._registration_key = key
                _POOLS[key] = pool
            pool._active_registrations += 1
            pool._closed = False
            _POOL_REGISTRATIONS[key] = _POOL_REGISTRATIONS.get(key, 0) + 1
            for gpu_id in key:
                _GPU_REGISTRATIONS[gpu_id] = _GPU_REGISTRATIONS.get(gpu_id, 0) + 1
            return GpuSlotLease(pool)

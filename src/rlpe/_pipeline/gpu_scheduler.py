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

    def acquire(self, cancel_event: threading.Event | None = None) -> int | None:
        if cancel_event is not None and cancel_event.is_set():
            raise GpuSlotCancelled("cancelled while waiting for GPU slot")
        if not self._gpu_ids:
            return None
        with self._condition:
            while True:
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


_EMPTY_POOL = GpuSlotPool(())
_POOLS: dict[tuple[int, ...], GpuSlotPool] = {}
_GPU_CAPACITIES: dict[int, int] = {}
_GPU_IN_USE: dict[int, int] = {}
_GPU_CONDITION = threading.Condition()
_POOLS_LOCK = threading.Lock()


def shared_gpu_slot_pool(gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> GpuSlotPool:
    if workers_per_gpu < 1:
        raise ValueError("workers_per_gpu must be >= 1")
    key = tuple(sorted(set(gpu_ids)))
    if not key:
        return _EMPTY_POOL
    with _POOLS_LOCK:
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
            _POOLS[key] = pool
        return pool

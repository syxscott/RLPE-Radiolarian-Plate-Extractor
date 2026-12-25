from __future__ import annotations

import threading


class GpuSlotCancelled(RuntimeError):
    pass


_POOLS: dict[tuple[int, ...], GpuSlotPool] = {}
_POOLS_LOCK = threading.Lock()


def shared_gpu_slot_pool(gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> GpuSlotPool:
    key = tuple(gpu_ids)
    with _POOLS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = GpuSlotPool(key, workers_per_gpu)
            _POOLS[key] = pool
        elif pool.workers_per_gpu != workers_per_gpu:
            raise ValueError(
                f"GPU pool for {key} already exists with workers_per_gpu="
                f"{pool.workers_per_gpu}; requested {workers_per_gpu}"
            )
        return pool


class GpuSlotPool:
    def __init__(self, gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> None:
        if workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be >= 1")
        self._gpu_ids = gpu_ids
        self.workers_per_gpu = workers_per_gpu
        self._condition = threading.Condition()
        self._next = 0
        self._in_use = {gpu_id: 0 for gpu_id in gpu_ids}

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

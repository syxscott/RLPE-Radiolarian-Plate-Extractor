from __future__ import annotations

import threading


class GpuSlotCancelled(RuntimeError):
    pass


class GpuSlotPool:
    def __init__(self, gpu_ids: tuple[int, ...], workers_per_gpu: int = 1) -> None:
        if workers_per_gpu < 1:
            raise ValueError("workers_per_gpu must be >= 1")
        self._gpu_ids = gpu_ids
        self._workers_per_gpu = workers_per_gpu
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
                    if self._in_use[gpu_id] < self._workers_per_gpu:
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

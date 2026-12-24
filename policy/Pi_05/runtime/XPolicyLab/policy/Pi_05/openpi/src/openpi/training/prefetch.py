"""Prepare a bounded queue of device-ready batches ahead of training."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import jax


class DevicePrefetch:
    def __init__(self, batches, buffer_size=1):
        self._batches = batches
        self._buffer_size = buffer_size

    def __iter__(self):
        iterator = iter(self._batches)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05-input") as executor:
            pending = deque(executor.submit(self._next, iterator) for _ in range(self._buffer_size))
            try:
                while pending:
                    batch = pending.popleft().result()
                    if batch is None:
                        return
                    pending.append(executor.submit(self._next, iterator))
                    yield batch
            finally:
                for future in pending:
                    future.cancel()

    @staticmethod
    def _next(iterator):
        batch = next(iterator, None)
        if batch is not None:
            jax.block_until_ready(batch)
        return batch

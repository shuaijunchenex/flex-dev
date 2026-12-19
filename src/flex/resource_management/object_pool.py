"""FIFO reuse. Only the budget-free build callback may run on a worker."""
from collections import deque
from contextlib import contextmanager


class ObjectPool:
    def __init__(self, create_func, on_get=None, on_return=None, max_size=1, *,
                 on_dispose=None, max_live=None, item_bytes=0, on_reserve=None, on_free=None):
        assert max_size >= 0 and (max_live is None or max_live >= max(1, max_size))
        assert (on_reserve is None) == (on_free is None)
        self.item_bytes = item_bytes
        self.reserved_count = 0
        self._on_reserve, self._on_free = on_reserve, on_free
        self._factory = create_func
        self.build = create_func if on_reserve is not None else None
        self.on_get = on_get
        self.on_return = on_return
        self.on_dispose = on_dispose
        self.max_size = max_size
        self.max_live = max_live
        self._idle = deque()
        self._active = {}
        self.closed = False
        self.created = self.hits = self.returned = self.invalidated = self.peak_active = 0

    @property
    def idle_count(self):
        return len(self._idle)

    @property
    def active_count(self):
        return len(self._active)

    @property
    def live_count(self):
        return self.idle_count + self.active_count + self.reserved_count

    def reserve(self):
        """Reserve capacity and bytes on the owner thread before submitting build."""
        if self.build is None:
            raise RuntimeError("Pool does not support reservations")
        if self.closed:
            raise RuntimeError("Pool is closed")
        if self.max_live is not None and self.live_count >= self.max_live:
            raise RuntimeError("Pool exhausted")
        self._on_reserve(self.item_bytes)
        self.reserved_count += 1

    def _finish_reservation(self):
        if not self.reserved_count:
            raise RuntimeError("No outstanding reservation")
        self.reserved_count -= 1

    def cancel(self, obj=None):
        """Return a reservation, disposing any object the worker already built."""
        self._finish_reservation()
        if obj is None:
            self._on_free(self.item_bytes)
            return
        self._dispose(obj)

    def commit(self, obj):
        """Convert a reservation into an active borrow, consuming it even on failure."""
        self._finish_reservation()
        if self.closed:
            self._dispose(obj)
            raise RuntimeError("Pool is closed")
        self.created += 1
        return self._activate(obj)

    def create(self):
        if self.build is None:
            return self._factory()
        self.reserve()
        try:
            obj = self.build()
        except BaseException as error:
            self.cleanup_after_error(error, self.cancel)
            raise
        self._finish_reservation()
        return obj

    def get(self):
        if self.closed:
            raise RuntimeError("Pool is closed")
        if self.max_live is not None and self.active_count + self.reserved_count >= self.max_live:
            raise RuntimeError("Pool exhausted")
        if self._idle:
            obj = self._idle.popleft()
            self.hits += 1
        else:
            obj = self.create()
            self.created += 1
        return self._activate(obj)

    def _activate(self, obj):
        if obj is None or id(obj) in self._active:
            if self._on_free:
                self._on_free(self.item_bytes)
            raise ValueError("Expected a fresh object")
        self._invoke(self.on_get, obj)
        self._active[id(obj)] = obj
        self.peak_active = max(self.peak_active, self.active_count)
        return obj

    def _take(self, obj):
        if self._active.pop(id(obj), None) is None:
            raise ValueError("Object was not borrowed from this pool")

    def _dispose(self, obj):
        try:
            if self._on_free:
                self._on_free(self.item_bytes)
        finally:
            if self.on_dispose:
                self.on_dispose(obj)

    @staticmethod
    def cleanup_after_error(error, cleanup, *args):
        """Keep the original operation's failure visible when cleanup also fails."""
        try:
            cleanup(*args)
        except BaseException as failure:
            raise error from failure

    @staticmethod
    def dispose_all(items, dispose):
        """Finish the batch before reporting the first failed disposal."""
        first_error = None
        for item in items:
            try:
                dispose(item)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _invoke(self, callback, obj):
        if callback is None:
            return
        try:
            callback(obj)
        except BaseException as error:
            self.invalidated += 1
            self.cleanup_after_error(error, self._dispose, obj)
            raise

    def release(self, obj):
        self._take(obj)
        self._invoke(self.on_return, obj)
        self.returned += 1
        if self.closed or self.idle_count >= self.max_size:
            self._dispose(obj)
        else:
            self._idle.append(obj)

    def invalidate(self, obj):
        self._take(obj)
        self.invalidated += 1
        self._dispose(obj)

    @contextmanager
    def borrow(self):
        obj = self.get()
        try:
            yield obj
        except BaseException as error:
            self.cleanup_after_error(error, self.invalidate, obj)
            raise
        else:
            self.release(obj)

    def warmup(self, count):
        if self.closed:
            raise RuntimeError("Pool is closed")
        assert count >= 0
        count = min(count, self.max_size - self.idle_count)
        if self.max_live is not None:
            count = min(count, self.max_live - self.live_count)
        self._idle.extend(self.create() for _ in range(count))
        return count

    def trim(self, target=0):
        assert target >= 0
        removed = max(0, self.idle_count - target)
        self.dispose_all((self._idle.popleft() for _ in range(removed)), self._dispose)
        return removed

    def clear(self):
        self.trim()

    def close(self):
        self.closed = True
        self.clear()

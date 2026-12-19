"""Client resource names point to keys, never to copies of the values."""
from .object_cache import ObjectCache


class ResourceMap:
    def __init__(self, cache=None):
        self.cache = ObjectCache() if cache is None else cache
        self.caches = {}
        self._bindings = {}
        self.templates = ()

    def bind(self, client_id, name, key, *, cache=None):
        source = self.cache if cache is None else cache
        self._bindings[client_id, name] = source, key
        return self

    def get(self, client_id, name):
        cache, key = self._bindings[client_id, name]
        return cache[key]

    def get_model_pools(self):
        return tuple(dict.fromkeys(cache[key] for (_, name), (cache, key) in self._bindings.items()
                                   if name == "model_pool"))

    def bind_shared(self, client_id, cache, names):
        for name in names:
            self.bind(client_id, name, name, cache=cache)

    def bind_private(self, client_id, cache, **values):
        for name, value in values.items():
            key = f"{name}.{client_id}"
            cache.register(key, value)
            self.bind(client_id, name, key, cache=cache)

    def set(self, client_id, name, value):
        cache, key = self._bindings[client_id, name]
        cache.register(key, value)

    def unbind(self, client_id, name):
        del self._bindings[client_id, name]

    def clear(self):
        self.templates = ()
        self._bindings.clear()
        self.caches.clear()

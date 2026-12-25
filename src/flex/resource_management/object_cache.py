"""Named resources belonging to one algorithm in one run."""


class ObjectCache(dict):
    """Store ordinary objects and pools alike. The creator owns their lifetime."""

    _custom_resources = None

    def register_resources(self, resources):
        """A manual factory may supply named resources instead of a specialized cache."""
        self._custom_resources = resources
        self.update(resources)

    def clear(self):
        if self._custom_resources is not None:
            self._custom_resources.clear()
            self._custom_resources = None
        super().clear()

    def register(self, key, value):
        self[key] = value
        return self

    def exists(self, key):
        return key in self

    def remove(self, key):
        return self.pop(key)

    def initialize(self, mode, device, memory, budget):
        """Only caches with device resources need a budget."""

    @staticmethod
    def get_model_template(node):
        return node.node_var.model

    def register_shared_resources(self, clients):
        """Register resources shared by this algorithm before binding any clients."""

    def bind_clients(self, clients, resource_map, layouts, views):
        self.register_shared_resources(clients)
        shared = tuple(self)
        groups = set()
        for node in clients:
            resource_map.bind_shared(node.node_id, self, shared)
            group = self.bind_client(node, resource_map, layout=layouts[node.node_id],
                                     view=views.get(node.node_id))
            groups.add(group)
        return len(groups - {None})

    def bind_client(self, node, resource_map, *, layout, view):
        """Bind per-client resources and return the model group, if any."""

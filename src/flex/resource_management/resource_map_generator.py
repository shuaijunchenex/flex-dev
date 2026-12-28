"""Generate one set of client bindings after the training roster is ready."""
from collections import defaultdict
from typing import NamedTuple

from .object_cache_factory import ObjectCacheFactory
from .resource_manager_args import ResourceManagerArgs
from .resource_map import ResourceMap
from .training_utils import ResourceTrainingUtils


class ModelLayout(NamedTuple):
    group: int
    size: int
    dtypes: dict
    shapes: dict


class ResourceMapGenerator:
    def generate(self, runner, options=None, *, manager=None, target=None, views=None, factory=None):
        from .resource_manager import ResourceManager

        args = manager.args if manager else options
        if not isinstance(args, ResourceManagerArgs):
            args = ResourceManagerArgs.from_options({} if args is None else args)
        factory = manager.object_cache_factory if manager else factory or ObjectCacheFactory()
        device = manager.device if manager else ResourceManager.get_training_device(runner, factory)
        result = target or ResourceMap()
        nodes = runner.client_node_list
        groups = self.get_client_groups(nodes, factory, args.algorithm)
        # 先由缓存声明所需模板。原图上传只绑定数据，不为它构造模型或预留显存。
        models = {}
        for algorithm, clients in groups.items():
            cache = factory.create_for_clients(algorithm, clients)
            result.caches[algorithm] = cache
            models.update((node.node_id, cache.get_model_template(node)) for node in clients)
        result.templates = tuple({id(m): m for m in models.values() if m is not None}.values())
        by_template = self.get_model_layouts(result.templates)
        layouts = {key: by_template.get(id(model)) for key, model in models.items()}
        sizes = [layout.size for layout in layouts.values() if layout is not None]
        result.mode, result.model_bytes = ResourceManager.get_model_mode(args, manager, sizes)
        result.model_groups = 0
        views = views or {}
        for algorithm, clients in groups.items():
            cache = result.caches[algorithm]
            cache.initialize(result.mode, device, manager, args.budget)
            result.model_groups += cache.bind_clients(clients, result, layouts, views)
        result.cache = next(iter(result.caches.values()))
        return result

    @staticmethod
    def get_client_groups(nodes, factory, requested):
        groups = defaultdict(list)
        for node in nodes:
            groups[factory.get_algorithm_name(node, requested)].append(node)
        return groups

    @staticmethod
    def get_model_layouts(templates):
        """Scan each template once. All clients with this layout share its downlink schema."""
        layouts, result = {}, {}
        for model in templates:
            signature, size, dtypes = ResourceTrainingUtils.get_model_info(model)
            key = signature, size
            if key not in layouts:
                shapes = {m[0]: m[1] for m in signature[1]}
                layouts[key] = ModelLayout(len(layouts), size, dtypes, shapes)
            result[id(model)] = layouts[key]
        return result

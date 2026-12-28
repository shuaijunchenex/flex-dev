"""Select adapters from prepared loader arguments and share one upload per source."""
from contextlib import ExitStack

import torch

from .object_cache import ObjectCache
from .dataset_loader_adapter import DatasetLoaderAdapter
from .resource_manager_args import UnsupportedResources


class DatasetLoaderAdapterFactory:
    @staticmethod
    def create(args, device) -> DatasetLoaderAdapter:
        match args.dataset_type.lower():
            case "camera_images":
                from .adapters._dataset_loader_adapter_camera_images import DatasetLoaderAdapter_CameraImages
                return DatasetLoaderAdapter_CameraImages(device)
            case _:
                raise UnsupportedResources(f"No dataset loader adapter for {args.dataset_type!r}")

    @staticmethod
    def prepare_data(nodes, memory, setup):
        if memory.device.type != "cuda":
            raise UnsupportedResources("gpu_uint8 requires a CUDA training device")

        # Validate every partition before reserving memory or copying any tensors.
        adapters, sources, clients = {}, {}, {}
        for node in nodes:
            loader = node.node_var.data_loader
            args = getattr(loader, "args", None)
            if not isinstance(getattr(args, "dataset_type", None), str):
                raise UnsupportedResources("A prepared loader with dataset_type is required")
            name = args.dataset_type.lower()
            if name not in adapters:
                adapters[name] = DatasetLoaderAdapterFactory.create(args, memory.device)
            adapter = adapters[name]
            adapter.check_loader(loader)
            key = name, adapter.get_dataset_key(loader)
            sources.setdefault(key, (adapter, loader))
            clients[node.node_id] = adapter, loader, key

        size = sum(adapter.get_dataset_size(loader) for adapter, loader in sources.values())
        datasets = ObjectCache()
        with ExitStack() as rollback:
            try:
                memory.before_allocate(size)
                rollback.callback(memory.release, size)
                rollback.callback(datasets.clear)
                for key, (adapter, loader) in sources.items():
                    datasets.register(key, adapter.load_dataset(loader))
                views = {}
                for client_id, (adapter, loader, key) in clients.items():
                    dataset = datasets[key]
                    rows = adapter.get_client_indices(loader)
                    views[client_id] = adapter.create_loader(loader, dataset, rows), dataset, rows
            except (MemoryError, torch.cuda.OutOfMemoryError) as exc:
                raise UnsupportedResources(f"Insufficient memory for gpu_uint8 ({size} bytes): {exc}") from exc
            memory.stats.update(data_cache_bytes=size, data_cache_datasets=len(datasets))
            setup.enter_context(rollback.pop_all())
        return views

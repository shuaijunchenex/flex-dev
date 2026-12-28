"""Client resources for one-shot uploads. The server owns all training state."""
from ..object_cache import ObjectCache
from ._object_cache_full_model import ObjectCache_FullModel


class ObjectCache_ImageData(ObjectCache):
    """Map CPU captures and share one codec per format, resolution and quality."""

    @staticmethod
    def get_model_template(node):
        return None

    def bind_client(self, node, resource_map, *, layout, view):
        loader, codec = node.node_var.data_loader, node.strategy.codec
        # 这里只注册编解码器。真正的图像编码留给上传缓存未命中的批次。
        self.setdefault(codec.name, codec)
        resource_map.bind(node.node_id, "image_codec", codec.name, cache=self)
        resource_map.bind_private(node.node_id, self, data_loader=loader, dataset=loader.images,
                                  sample_indices=loader.rows)


class ObjectCache_FrozenEncoder(ObjectCache_FullModel):
    """A frozen front stays in evaluation mode across all compatible clients."""

    def bind_client(self, node, resource_map, *, layout, view):
        from flex.sfl.cache import UploadCache

        model, loader = node.node_var.model, node.node_var.data_loader
        # 冻结编码器借出后不会再加载权重。即使结构相同，也要核对参数和 BN 统计量。
        digest = UploadCache.get_model_digest(model)
        group = self.get_model_key(node), layout.group, tuple(digest.items())
        pool_key = node.node_id if resource_map.mode == "resident" else group
        pool = self.register_model(pool_key, model, layout.size)
        # 同池客户端共用一份摘要，上传缓存可直接复用，避免重复扫描整个模型。
        digest_key = f"{pool}.digest"
        self.setdefault(digest_key, digest)
        resource_map.bind(node.node_id, "model_pool", pool, cache=self)
        resource_map.bind(node.node_id, "model_digest", digest_key, cache=self)
        resource_map.bind(node.node_id, "dataset", self.register_dataset(loader.images), cache=self)
        resource_map.bind_private(node.node_id, self, data_loader=loader, sample_indices=loader.rows)
        return group

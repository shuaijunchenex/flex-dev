"""Text resources for one trainer, keyed by client, split and representation."""
from copy import copy

from ..object_cache import ObjectCache


class ObjectCache_TextData(ObjectCache):
    def bind_split(self, resource_map, clients, split, *, frozen=False):
        # 每个分区只在首次使用时绑定。保留原始行，供其他方法读取相同的 token。
        for client_id, rows in clients.items():
            resource_map.bind(client_id, "model", "model", cache=self)
            views = {f"{split}.tokens": rows}
            if frozen:
                # 编码器只替换行上的 tokens 引用，浅拷贝行即可隔离写入。
                views[f"{split}.features"] = [copy(row) for row in rows]
            resource_map.bind_private(client_id, self, **views)

"""Front working copies. The split strategy owns synchronization and optimizer history."""
from ._object_cache_full_model import ObjectCache_FullModel
from ..resource_manager_args import UnsupportedResources


class ObjectCache_FrontModel(ObjectCache_FullModel):
    sync_contents = "front"

    @classmethod
    def check_client(cls, node):
        from ...model_trainer.trainer._model_trainer_split_client import ModelTrainer_SplitClient

        if not isinstance(node.node_var.trainer, ModelTrainer_SplitClient):
            raise UnsupportedResources(f"{node.node_id}: expected split client trainer")
        if node.strategy.sync_contents != cls.sync_contents:
            raise UnsupportedResources(f"{node.node_id}: expected {cls.sync_contents} synchronization")

    def bind_client(self, node, resource_map, *, layout, view):
        # 广播可以只包含部分参数，池中副本仍需加载本端完整状态，包括冻结权重和 BN。
        return self.bind_model_and_data(node, resource_map, layout, view)


class ObjectCache_FrontLoRA(ObjectCache_FrontModel):
    sync_contents = "front_lora_ab"


class ObjectCache_FrontModelWithAux(ObjectCache_FrontModel):
    sync_contents = "front_and_aux"

"""Temporary trainer bindings and independent snapshots for a cached client visit."""
from contextlib import contextmanager
from copy import copy, deepcopy
from itertools import chain

import torch
from torch import nn

from ..ml_utils.model_utils import ModelUtils
from .resource_manager_args import UnsupportedResources


class ResourceTrainingUtils:
    """Keep per-client optimizer state separate from borrowed model storage."""

    @staticmethod
    def restore_optimizer_slot(slot, parameter):
        restored = {}
        for name, value in slot.items():
            if not isinstance(value, torch.Tensor):
                restored[name] = deepcopy(value)
                continue
            expected = () if name == "step" else parameter.shape
            if value.shape != expected or value.device.type != "cpu":
                raise ValueError(f"incompatible optimizer state {name}")
            restored[name] = value.to(parameter.device, copy=True)
        return restored

    @staticmethod
    def create_optimizer(var, model, state=None, *, owner=None):
        # rebuild() replaces builder.parameters. Keep the node's builder intact.
        optimizer = copy(var.optimizer_builder).rebuild(model.parameters())
        if state is None:
            return optimizer
        groups = None
        if owner is not None:
            key = ModelUtils.get_optimizer_state_key(*owner, model, optimizer)
            groups = ModelUtils.check_optimizer_state(var, key, optimizer)
        ResourceTrainingUtils.restore_optimizer_state(optimizer, state, groups)
        return optimizer

    @staticmethod
    def restore_optimizer_state(optimizer, saved, groups=None):
        if groups is None:
            groups = optimizer.state_dict()["param_groups"]
        params = list(chain.from_iterable(g["params"] for g in optimizer.param_groups))
        indices = [g["params"] for g in groups]
        if indices != [g["params"] for g in saved["param_groups"]]:
            raise ValueError("incompatible optimizer groups")
        if not saved["state"].keys() <= set(range(len(params))):
            raise ValueError("incompatible optimizer state indices")
        slots = {i: ResourceTrainingUtils.restore_optimizer_slot(slot, params[i])
                 for i, slot in saved["state"].items()}
        optimizer.load_state_dict({"state": slots, "param_groups": groups})

    @staticmethod
    def copy_tensors_to_cpu(tensors):
        # .cpu() alone aliases reused parameter storage on CPU.
        return {k: v.detach().to("cpu", copy=True) if isinstance(v, torch.Tensor) else deepcopy(v)
                for k, v in tensors.items()}

    @staticmethod
    def save_optimizer_state(optimizer):
        snapshot = optimizer.state_dict()
        snapshot["state"] = {i: ResourceTrainingUtils.copy_tensors_to_cpu(slot)
                             for i, slot in snapshot["state"].items()}
        return snapshot

    @staticmethod
    def bind_trainer(trainer, model, optimizer, device, loader):
        args = trainer.trainer_args
        args.device = device or "cpu"
        args.train_loader = loader
        trainer.set_model(model)
        trainer.set_optimizer(optimizer)

    @staticmethod
    def unbind_trainer(trainer, model, previous_device, previous_loader):
        args = trainer.trainer_args
        trainer.model = args.model = args.optimizer = None
        args.device, args.train_loader = previous_device, previous_loader
        model.zero_grad(set_to_none=True)

    @staticmethod
    @torch.no_grad()
    def load_model_weights(model, weights, staging=None):
        # 评估可能已将 A/B 合入基座。先用旧因子解除合并，避免 train() 从新权重中减去旧增量。
        if getattr(model, "resource_cache_transformer", None):
            model.train()
        if staging is None:
            model.load_state_dict(weights, strict=True)
            return
        # begin_round 已校验键、形状和类型。自定义加载逻辑仍需交给 PyTorch 执行。
        if any(type(m)._load_from_state_dict is not nn.Module._load_from_state_dict
               and not isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules()):
            model.load_state_dict(staging, strict=True)
            return
        for name, target in model.state_dict().items():
            target.copy_(staging[name], non_blocking=True)

    @staticmethod
    @contextmanager
    def training_scope(strategy, model, bindings, *, persistent=None, loaded=False):
        """Bind the original trainer for one visit, including partial setup failures."""
        key = strategy._obj.node_id
        var = strategy._obj.node_var
        trainer = bindings.get(key, "trainer")
        args = trainer.trainer_args
        device, loader = args.device, args.train_loader
        hook = None
        try:
            # The metered runner already decoded this client's downlink. Strict
            # loading checks keys and shapes but silently casts mismatched dtypes.
            if not loaded:
                incoming = var.model_weight
                if any(incoming[name].dtype != dtype for name, dtype in bindings.get(key, "weight_dtypes").items()):
                    raise ValueError(f"{key}: incompatible downlink dtype")
                ResourceTrainingUtils.load_model_weights(model, incoming)
            prepare = getattr(strategy, "_prepare_training_model", None)
            if prepare:
                hook = prepare(model)
            # The manager supplies an explicit policy. Lower-level callers may use raw state_dicts.
            owner = (key, strategy._args.strategy_name) if persistent else None
            if persistent is None:
                persistent = strategy._args.preserve_optimizer_state
            state = bindings.get(key, "optimizer_state") if persistent else None
            if persistent and state is not var.persistent_optimizer_state:
                raise ValueError(f"{key}: optimizer snapshot changed during training")
            optimizer = ResourceTrainingUtils.create_optimizer(var, model, state, owner=owner)
            ResourceTrainingUtils.bind_trainer(trainer, model, optimizer, var.device, bindings.get(key, "data_loader"))
            yield trainer, optimizer
        finally:
            if hook is not None:
                hook.remove()
            ResourceTrainingUtils.unbind_trainer(trainer, model, device, loader)

    @staticmethod
    def export_model_update(weights, incoming, validate=None):
        if weights.keys() != incoming.keys():
            raise ValueError("incomplete update")
        update = ResourceTrainingUtils.copy_tensors_to_cpu(weights)
        if validate is not None:
            validate(update)
        return update

    @staticmethod
    def check_module_state(name, part, lora_types, transformer):
        if (part._forward_hooks or part._forward_pre_hooks
                or part._backward_hooks or part._backward_pre_hooks or part._state_dict_hooks
                or part._state_dict_pre_hooks or part._load_state_dict_pre_hooks or part._load_state_dict_post_hooks):
            raise UnsupportedResources(f"Unmanaged state or hooks at {name!r}")
        if type(part) in lora_types and (part.merged or (part.merge_weights and not transformer)):
            raise UnsupportedResources("Merging LoRA weights is not supported")
        if not part._non_persistent_buffers_set:
            return
        # BERT 的两个只读索引不随 state_dict 下发。仅允许能从位置编码长度重建的常量。
        if type(part).__module__ != transformer or type(part).__name__ not in ("BertEmbeddings", "RobertaEmbeddings"):
            raise UnsupportedResources(f"Unmanaged state or hooks at {name!r}")
        length = part.position_embeddings.num_embeddings
        expected = {"position_ids": torch.arange(length)[None, :],
                    "token_type_ids": torch.zeros(1, length, dtype=torch.long)}
        for key in part._non_persistent_buffers_set:
            value = part.get_buffer(key)
            if key not in expected or value.dtype != torch.long or not torch.equal(value.cpu(), expected[key]):
                raise UnsupportedResources(f"Unexpected embedding buffer {name}.{key}")

    @staticmethod
    def get_module_key(part, supported, lora_types):
        if type(part) in lora_types:
            return (part.r, part.lora_alpha, getattr(part, "scaling", None), part.use_lora_scaling, part.merge_weights,
                    getattr(part, "fan_in_fan_out", None), getattr(part, "lora_mode", None))
        if type(part) in supported or type(part).__module__.startswith("torch.nn.modules."):
            # extra_repr omits public settings such as AvgPool2d divisors.
            return tuple((k, repr(v)) for k, v in vars(part).items() if not k.startswith("_"))
        if not vars(type(part)).get("resource_cache_safe", False):
            raise UnsupportedResources(f"Unregistered module {type(part).__qualname__}")
        key = getattr(part, "get_cache_key", None)
        return key() if key else id(part)

    @staticmethod
    def get_module_signature(model):
        from ..ml_algorithms.lora import MSEmbedding, MSLoRAConv2d, MSLoRALinear
        from ..ml_models import AbstractNNModel

        # Opt-in belongs to the concrete model. A subclass may introduce new forward behaviour.
        declared = vars(type(model)) if isinstance(model, AbstractNNModel) else {}
        layers = declared.get("resource_cache_layers")
        transformer = declared.get("resource_cache_transformer")
        roots = (type(model),) if layers is not None or transformer else ()
        lora_types = (MSLoRAConv2d, MSLoRALinear, MSEmbedding)
        signature = []
        for name, part in model.named_modules(remove_duplicate=False):
            supported = roots if part is model else layers or ()
            if transformer and type(part).__module__ in (transformer, "transformers.activations"):
                supported = (type(part),)
            ResourceTrainingUtils.check_module_state(name, part, lora_types, transformer)
            key = ResourceTrainingUtils.get_module_key(part, supported, lora_types)
            signature.append((name, type(part), part.extra_repr(), part.training, key))
        return tuple(signature)

    @staticmethod
    def get_model_info(model):
        """Inspect hooks before calling state_dict and describe the working copy."""
        modules = ResourceTrainingUtils.get_module_signature(model)
        metadata, storages, parameters, sizes = [], {}, {}, {}
        state = model.state_dict(keep_vars=True)
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_meta or tensor.is_quantized:
                raise UnsupportedResources(f"Unsupported storage at {name}")
            storage = tensor.untyped_storage()
            identity = (tensor.device, storage.data_ptr(), storage.nbytes())
            slot = storages.setdefault(identity, len(storages))
            # Two Parameter objects can share storage but require separate optimizer slots.
            param = None
            if isinstance(tensor, nn.Parameter):
                param = parameters.setdefault(id(tensor), len(parameters))
                sizes["parameter", param] = tensor.numel() * tensor.element_size()
            else:
                sizes["buffer", slot] = storage.nbytes()
            metadata.append((name, tuple(tensor.shape), tensor.dtype, param, tensor.requires_grad,
                             slot, tensor.storage_offset(), tensor.stride()))

        # 非持久化索引随模型副本一起上卡，只计入预算，不加入下行权重表。
        if getattr(model, "resource_cache_transformer", None):
            sizes["indices"] = sum(t.numel() * t.element_size() for name, t in model.named_buffers() if name not in state)
        return (modules, tuple(metadata)), sum(sizes.values()), {m[0]: m[2] for m in metadata}

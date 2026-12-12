# FLEX 通信计量

[计量工具](payload.py)负责算载荷大小，[ByteMeter](byte_meter.py) 负责按客户端、方向、种类和轮次累计。策略决定同步哪些键、哪些客户端需要传输、广播记入哪一轮。公共层不持有模型、节点、数据加载器或切分协议。

## 在组合 YAML 里统一口径

新视觉实验在 runner 中显式指定传输精度。保留各方法原有的其他字段。

```yaml
strategy:
  role: runner
  strategy_name: fedavg_metered
  wire_dtype: fp16
  bytes_per_value: actual
```

| 实验 | 未指定宽度时 | 计入同步的状态 |
|---|---|---|
| [fedavg_metered](../../fed_strategy/runner_strategy_impl/_fedavg_metered_runner_strategy.py) | FP16 用 `actual`，旧配置每值 2 字节 | FP16 全量训练同步完整状态，含整数 BN 计数器。参数高效训练只同步可训练参数及对应浮点缓冲区，排除 `fixed_keys` 指定的键，例如 FFA-LoRA 的 `lora_A` |
| [视觉 SplitFed](../../sfl_strategy/runner_strategy_impl/_vision_split_runner.py) | `actual` | 完整前段，包含整数 BN 缓冲区。多客户端每轮计入训练用下发和上传，单客户端免前段同步费 |
| [通用 Split](../../sfl_strategy/runner_strategy_impl/_split_runner.py) | `actual` | 实际同步的前段载荷，包括按客户端秩选择的适配器。初始下发记第 0 轮，后续下发记在发送轮 |
| [旧独立前沿实验](../../sfl/trainer/sfl_trainer_args.py) | `sync_bytes_per_value: 2` | 该入口沿用独立的整数配置，训练器根据协议选择同步状态 |

- [TensorWire](tensor_wire.py) 对选定浮点状态做 FP16 转换，接收端恢复计算 dtype 后再加载或聚合。整数按原宽度传输。启用 `wire_dtype: fp16` 时必须按通信表示计量。省略该项时保留旧逻辑，`actual` 按原张量 dtype 计量，正整数表示统一估算宽度。
- 切分点的精度由 `cut_compression.value_dtype` 指定。视觉实验用 `fp16`，RandTopk 保留的数值每个占 2 B，位置只发一次。单进程的共享损失缩放状态未计入网络流量。
- `bytes_per_value: 1` 只将同步载荷估算为每值一字节。它不会启用量化、修改训练精度，也不会改变激活、注意力掩码、标签或梯度的计量。编解码实验使用 [codec](codec/) 的载荷与元数据大小。
- 计量单位为字节。这里统计的是逻辑载荷，不含网络包头、重传、序列化开销和本机复制。按轮比较时，先区分初始化、训练、验证和部署所计入的开销。视觉协议的归属规则见 [round_traffic.py](../../sfl/metrics/round_traffic.py)。

## 在策略中记录一次传输

```python
from flex.ml_utils.communication import ByteMeter, state_bytes, tensor_bytes

meter = ByteMeter()
totals = meter.record_round(
    client_id="c1", epoch=1,
    up={"sync": state_bytes(update, keys), "activation": tensor_bytes(activation)},
    down={"sync": state_bytes(broadcast, keys), "grad": tensor_bytes(gradient)},
)
```

`state_bytes` 接受状态字典和可选的键序列。`tensor_bytes` 对张量使用元素数乘元素大小，递归统计映射、列表和元组中每一次出现的张量。自定义载荷需显式展开要发送的张量。

- `record_round` 返回本次的 `up` 和 `down`。重复调用会累加。单笔或一次性发送可用 `add`，默认轮次为 0。类别见 [EByteKind](byte_types.py)。
- `total` 可按客户端、方向、类别和截至轮次过滤。`summary` 的分母为账本中出现的客户端数。`mean_by_kind(client_count)` 使用显式给出的总客户端数，允许未参与者计零。
- `to_dict()` 和 `ByteMeter.from_dict(rows)` 用于保存与恢复逐项记录。[测试](../../../unittest_ml/unittest_communication.py) 覆盖计量宽度、非法输入、恢复和 FL 监听器输出。

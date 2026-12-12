# 模型评估

[FedNodeVars](../fed_node/fed_node_vars.py) 负责提供当前模型、数据加载器、损失函数和设备。[ModelEvaluatorFactory](model_evaluator_factory.py) 按名称创建评估器，每个节点持有独立的评估状态。切分训练在服务端提供完整模型时，评估使用该模型。

## 配置

将 [model_evaluator](../../yamls/model_evaluator/) 中的一个片段加入实验 YAML 的 `server_yaml` 组合。逐样本分类评估使用下面的片段。

```yaml
model_evaluator:
  type: sample
```

| type | 用途 |
|---|---|
| `default` | 兼容旧实验。根据当前 criterion 识别 BCE 多标签任务，单标签任务沿用原有 GLUE 主指标映射 |
| `classification` | 单标签分类，返回通用分类指标 |
| `glue` | 单标签分类并根据任务名选择主指标，默认从 NLP 数据集名称读取 |
| `multilabel` | 使用 BCEWithLogitsLoss，统计整条样本的标签匹配率和多标签 F1 |
| `sample` | 在默认分类评估上额外记录有效标签的原始 NLL 和正确性，保存在 `latest_samples` |

缺省使用 `default`。旧配置 `record_samples: true` 等价于 `type: sample`。单标签评估沿用 `trainer.legacy_eval_rng_compat`。逐样本 NLL 从当前批次的 logits 计算，独立于可加权的 criterion。多标签路径沿用旧版汇总方式，不生成逐样本分类 NLL。

## Python 接口

旧的 `flex.model_trainer` 包级导入和原模块导入继续可用。客户端评估由 [ClientModelEvaluator](../model_trainer/client_model_evaluator.py) 调度，内部通过工厂创建 `observer` 并注入四参数回调。该回调用于单标签任务，需要每个有效标签对应一个损失值。

自定义评估器继承 [ModelEvaluatorABC](model_evaluator_abc.py)，实现 `evaluate` 并保存和返回 `latest_metrics`。自定义参数可在 `from_args` 中读取。启动时调用 `ModelEvaluatorFactory.register("my_task", MyEvaluator)` 注册类，随后即可用同名 YAML 类型选择。

# SFL 协议与维护说明

`flex.sfl` 只处理切分训练的协议、后段更新、切点压缩、访问阶段计时和独立实验。角色策略在 [sfl_strategy](../sfl_strategy/)。模型、数据和评估归各自的 FLEX 公共模块。通信载荷大小与账本见[公共计量说明](../ml_utils/communication/README.md)。公共模块接受模型、回调或数据对象，具体策略由工厂选择。

读视觉 SplitFed 主实验，建议先看 [`run_round()` 和 `_train_batch()`](../sfl_strategy/runner_strategy_impl/_split_runner.py)，再看 [`VisionSplitServerStrategy.step()`](../sfl_strategy/server_strategy_impl/_vision_split_server.py)。前者决定数据、模型和梯度怎样在一轮中流动，后者决定哪段代码更新服务器模型。启动命令和 YAML 分发见[实验索引](../../test/sfl/README.md)与[视觉实验说明](../../test/sfl/vision/README.md)。

## 先选对入口

| 研究问题 | 入口与调度 | 在哪里读结果 |
|---|---|---|
| 同一批相机图像下，V1、V2、作者实现对照和 FL 有何差异 | [视觉入口](../../test/sfl/vision/entry.py) 与 [FL 入口](../../test/sfl/fl_baseline/entry.py) 共用 [CameraFederatedEntry](../../test/sfl/common/camera_entry.py)。`FedRunner` 按三种角色的 YAML 选择策略 | `RoundWriter` 按实验 YAML 写 `<实验名>.jsonl`，首轮保存评估样本顺序和权重。视觉入口另存 `<实验名>.resolved.json`、`<实验名>.protocol.json` |
| LoRA 前段如何同步，后段与优化器状态归谁 | [SflLoRAAppEntry](../../entries/app/sfl_lora_entry.py) 自行装配节点，向同一个 `SplitRunnerStrategy.configure()` 注入数据视图和回调 | `_record_round()` 保存逐轮记录，`ClientModelEvaluator` 按客户端评估 |
| 原图上传、缓存特征、逐轮切分和本地损失的通信前沿 | [risk_5h](../../test/sfl/risk_5h/run_all.py) 驱动 [RiskValidationEntry](../../main_functions/sfl_frontier/risk_validation/entry.py)。训练任务走 [SflTrainerFactory](trainer/sfl_trainer_factory.py) | [ByteMeter](../ml_utils/communication/byte_meter.py) 记账，[TrainingRecord](../ml_utils/analysis/training_record.py) 保存检查点 |

**最容易看错的地方**是 `flex/sfl/trainer/`。这里的四个实现供独立前沿实验使用。当前视觉 YAML 走 `flex/sfl_strategy/` 和 `flex/model_trainer/`。改动 `_sfl_trainer_split_round.py` 会影响旧实验和 V2 对照测试，不会改变视觉主实验的每批更新。

## 视觉实验怎样装配

1. [CameraSplitEntry](../../test/sfl/vision/entry.py) 读取 [FedSS 风格的组合 YAML](../../test/sfl/vision/experiment/smoke/v1.yaml)，由 [CameraSplitConfig.validate()](../../test/sfl/vision/config.py) 检查三种角色、模型切点、客户端数、损失、聚合和后段协议。
2. [LoRAAppEntry.run()](../../entries/app/lora_entry.py) 调用 [FedRunner](../fed_runner/fed_runner.py) 的 `create_nodes()` 和 `create_run_strategy()`。此时 runner 已有节点列表，设备和训练对象稍后才就绪，因此 AMP 在策略配置阶段解析。
3. 先准备服务器，再准备客户端。[FedNodeVars.prepare()](../fed_node/fed_node_vars.py) 根据各自配置创建模型、数据加载器、训练器及优化器等。节点通过 `prepare_strategy()` 绑定角色策略。[StrategyFactory](../fed_strategy/strategy_factory.py) 按 `strategy_name: sfl_vision` 选择 runner、client、server 三个实现。
4. [CameraFederatedEntry.allocate_client_data()](../../test/sfl/common/camera_entry.py) 从服务器的 [CameraImageSet](../ml_data_loader/camera_image_set.py) 取每个客户端的训练行。`create_client_loader()` 复用 FL 的 [camera_images 加载器](../ml_data_loader/loader/_dataset_loader_camera_images.py)，洗牌与增强种子由 `general.seed` 和客户端索引决定。
5. `before_federated_run()` 注册 `RoundWriter`。`FedRunner.run()` 进入 [SplitRunnerStrategy.run()](../sfl_strategy/runner_strategy_impl/_split_runner.py)。[视觉子类](../sfl_strategy/runner_strategy_impl/_vision_split_runner.py) 补充本地 epoch、AMP 和每轮通信记录，基类执行轮次循环。

### 节点、变量、策略的职责

| 对象 | 拥有或操作的状态 | 下游依赖 |
|---|---|---|
| `node` | 客户端标识、连接、`node_var` 和 `strategy` | runner 遍历节点，节点把操作转给策略 |
| `node.node_var` | 模型、加载器、训练器、优化器与构造器，服务器还持有评估用完整模型 | 训练器对这些对象执行张量运算。策略通过 [OptimizerBuilder](../ml_algorithms/optimizer_builder.py) 绑定当前模型参数 |
| [客户端策略](../sfl_strategy/client_strategy_impl/_split_client.py) | `begin_visit()` 恢复优化器，`end_visit()` 保存状态、封装更新并将前段移回 CPU | [视觉客户端](../sfl_strategy/client_strategy_impl/_vision_split_client.py) 导入导出完整前段，包括 BN 缓冲区。`preserve_optimizer_state` 控制广播后的优化器保留 |
| [服务器策略](../sfl_strategy/server_strategy_impl/_split_server.py) | `front_sync` 管前段版本和聚合，`rear_state` 管后段。`evaluate()` 把聚合前段加载到与后段共享参数的 `full_model` | [视觉服务器](../sfl_strategy/server_strategy_impl/_vision_split_server.py) 建立初始前段并选择后段更新规则 |
| runner | 选参与者、排访问顺序、累计 `traffic` 和 `train_rows`、触发回调 | 视觉 YAML 使用服务器选择器，当前验证器要求固定顺序、全员参与 |

## 每轮的训练边界

- **批内**　客户端的 `train_front` 决定是否创建前段优化器，`needs_cut_grad` 决定后段是否返回切分梯度。默认 `prepare_upload()` 调用[前段训练器](../model_trainer/trainer/_model_trainer_split_client.py) 前向。[CutExchange](protocol/cut_exchange.py) 向[后段训练器](../model_trainer/trainer/_model_trainer_split_server.py) 传入重建的激活。需要切分梯度时，复用该批的位置掩码，将还原的梯度交给 `client.backward()`。
- **客户端结束**　[make_client_update()](../fl_algorithms/aggregation/client_update.py) 同时填写顶层和 `train_record` 中的 `data_sample_num`，供不同聚合器读取。客户端分片大小与本次实际处理的 `n_examples` 分开记录，多本地 epoch 时两者可能不同。
- **轮末**　`finish_round()` 先提交后段，后调用 [FrontSynchronizer.aggregate()](protocol/front_sync.py)。前段版本变化才触发广播。`on_round_end` 在视觉入口绑定到 `_evaluate_round()`，在早期 LoRA 入口绑定到 `_record_round()`。

### 客户端怎样选择前段状态

视觉服务器按客户端的 `sync_state()` 准备初始广播，之后客户端用同一规则导出更新与校验下发。默认同步完整前段。两种 [P6 配置](../../test/sfl/vision/fp16/experiment/p6/) 沿用原来的轮次循环和计量。

- [SplitLoRA](../sfl_strategy/client_strategy_impl/_vision_split_lora_client.py) 只传前段 A/B。模型在创建优化器之前就启用两段适配器，按原始卷积层号和种子初始化因子。冻结的骨干与 BN 统计量在所有节点保持相同。V1 后段跳过冻结缓冲区的复制、还原和聚合，避免浮点舍入改变常量。
- [本地损失](../sfl_strategy/client_strategy_impl/_vision_split_local_client.py) 将辅助头与前段一起同步。[本地训练器](../model_trainer/trainer/_model_trainer_split_local.py) 每批前向一次，按辅助损失更新后返回同一次前向的分离激活。后段仅训练自己的参数，切分梯度为零字节。辅助头保存在聚合状态里，服务器评估时只加载前段。客户端与服务器每批共用一次损失缩放更新。

### 在哪里切换 V1 和 V2

视觉协议由 [runner 配置](../../test/sfl/vision/sections/runner_strategy/) 中的 `rear_mode` 选择。[RearUpdateFactory.create()](rear_update/rear_update_factory.py) 创建对应实例。三个协议的 `front_sync` 都为 `fedavg`，前段的具体权重规则由注入的 `aggregation.method` 决定。

| 协议 | 访问与反传 | `commit_round()` |
|---|---|---|
| V1 [weighted_gradient](rear_update/methods/_rear_update_weighted_gradient.py) | 每个客户端从同一份 BN 状态开始。后段累加批均值损失乘实际批大小的梯度。返回前段前除回批大小 | 除以总处理样本数，后段优化器每轮走一步。BN 缓冲区按分片大小聚合 |
| V2 [shared](rear_update/rear_state.py) | [服务器训练器](../model_trainer/trainer/_model_trainer_split_server.py) 每批更新同一个后段，下一客户端继承上一客户端的结果和优化器状态，顺序会影响结果 | 共享模式无需再更新一次 |
| 作者实现对照 [author_average](rear_update/methods/_rear_update_author_average.py) | 每个客户端恢复同一份轮初后段，每批清空后段 Adam 状态后更新 | 用 `fedavg_equal` 对各端后段状态等权平均。前段也按等权聚合 |

`steps_optimizer_per_batch` 由后段实现声明。`train_rows[*]["rear_optimizer_steps"]` 只记客户端访问期间的步数，V1 的值为 0，轮末那一步发生在访问结束之后。LoRA 路径中的 `round_average` 则是 [RearStateStore](rear_update/rear_state.py) 按分片权重聚合已更新的可训练参数，优化器历史可单独配置。

## 记录结果时的三个边界

| 改动目标 | 函数与影响范围 |
|---|---|
| 每批激活、标签、梯度的字节数 | [CutExchange](protocol/cut_exchange.py) 默认按实际 dtype 计数。文本的 [TextCutPayload](../ml_models/split/text_cut_payload.py) 同时包含隐藏状态和注意力掩码。有压缩器时用 `CutPayload` 的值与元数据计费。标签始终单计 |
| 哪次广播记入哪一轮 | 视觉专用的 [VisionRoundTraffic.finish_round()](metrics/round_traffic.py) 将上次下发计入本轮。第一轮用初始广播，最后一次评估副本不计费。单客户端只免前段同步费。上行等于前段上传、激活与标签之和，下行等于前段下发与切点梯度之和 |
| 性能和结果写盘 | [SplitProfiler](metrics/split_profiler.py) 可选采集一次客户端访问的分阶段耗时、张量和优化器峰值。视觉评估由 [SampleModelEvaluator](../model_trainer/sample_model_evaluator.py) 提供逐样本数据。监听器收到从 0 开始的索引，[RoundWriter](../../test/sfl/common/camera_entry.py) 写出的轮号从 1 开始 |

旧前沿的 [FederatedResults.record()](../../main_functions/sfl_frontier/risk_validation/validations/federated_results.py) 面向 FL，把 `up/down` 归入模型同步。直接用它读取视觉 SFL 记录会丢失激活、标签和切点梯度的分类。

### 视觉切分层

在客户端与服务器 YAML 中组合相同的 [cut_compression 片段](../../test/sfl/vision/sections/cut_compression/)。两端策略分别通过 [CutCompressorFactory](compression/cut_compressor_factory.py) 在 `node_var.cut_compressor` 注入独立实例。省略片段时沿用原有稠密路径，`none` 配合 `value_dtype: fp32` 用于与 [rand_topk_eq7](compression/methods/_cut_compressor_rand_topk_eq7.py) 配对的全精度对照。

训练时，`_train_batch()` 为每批创建一次 `CutExchange`。前段图由训练器持有，压缩器只接触分离后的张量。服务器评估时，视觉策略把完整模型的前段、`compress_eval()` 和后段组合起来，交给原有逐样本评估器。这样无需改动公共模型、评估循环和 FL 节点。旧前沿的 `rand_topk` 仍可回放原有随机评估。

新 [FP16 视觉配置](../../test/sfl/vision/fp16/experiment/) 在 runner 指定 `amp_dtype: fp16` 和 `wire_dtype: fp16`，在两端切分片段指定 `value_dtype: fp16`。CUDA 两端共享每批的损失缩放因子。V1 将各批后段梯度还原后，按样本量在 FP32 累加。CPU 训练保留 FP32，通信精度与 CUDA 相同。

稀疏上行的 `activation_up` 已含 `index_up`。反向只计值，评估不计入训练量。模拟器使用与切点同形的张量和布尔掩码，按协议计算逻辑字节。实际网络字节和传输延迟需要单独测量。

## 另外两条路径与隐式依赖

**早期 SFL-LoRA**　`SflLoRAAppEntry.build_nodes()` 使用 [build_office_manifest()](../ml_data_loader/office_partition.py) 做 Office-Caltech10 划分，[build_client_views()](../ml_data_loader/client_views.py) 生成训练、监控及最终评估加载器。`run()` 在进入 `FedRunner` 前显式调用 `configure()` 和 `initialize()`，并单独记录第 0 轮。`_evaluate()` 使用 [ClientModelEvaluator](../model_trainer/client_model_evaluator.py) 评估每端模型。入口把 [SplitClientModel](protocol/client_model.py) 注入 `model_for`，由它按 `rear_state.state_for_eval()` 拼装端侧模型副本，通过 [ModelEvaluatorBatchObserver](../model_trainer/batch_observer.py) 汇总分域指标。这里的评估不会写入视觉入口的 `<实验名>.jsonl`。

维护共享 runner 时还要检查两处运行时替换。

- [PairedRecovery](../../test/sfl_lora/matrix_alignment/recovery/probe.py) 包装 `_train_batches(round_id, node, row)` 和 `view.train_batches`，在真实增强后的批次上做恢复实验。修改参数、访问顺序或计时边界需同时跑[恢复测试](../../test/sfl_lora/matrix_alignment/recovery/test_recovery.py)。
- [SupplementaryProbes](../../test/sfl_lora/supplementary/probes.py) 包装 `run_visit()`，按配置在 `rear_state.activate()` 后应用秩掩码。修改后段切换时需查[补充实验测试](../../test/sfl_lora/tests/test_supplementary.py)。

**独立前沿实验**　[风险验证入口](../../main_functions/sfl_frontier/risk_validation/main.py) 的前沿任务经 [FrontierPilot](../../main_functions/sfl_frontier/risk_validation/validations/frontier_pilot.py) 和 [JobRunner.resolve()/execute()](../../main_functions/sfl_frontier/risk_validation/validations/job_runner.py) 解析配置、注入 [ClientDataBundle](../ml_data_loader/client_data_bundle.py) 和编解码器。[AbstractSflTrainer.train()](trainer/sfl_trainer_abc.py) 调用 `_before_train()`、`_train_epoch()` 和 `_checkpoint()`。[methods](trainer/methods/) 包含 `split_round`、`split_local`、`frozen_cached`、`raw_image`。设备开销和前沿分析在 [analysis](../ml_utils/analysis/)，误差分解在 [decomposition](../ml_algorithms/decomposition/)。

F 和 R 共用 [OneShotUploadTrainer](trainer/one_shot.py) 的服务器训练循环，各自定义一次性载荷和前向过程。四个独立训练器通过 [ClassificationHeadFactory](../ml_models/split/classification_head.py) 创建分类头，由 [ClientDataBundle](../ml_data_loader/client_data_bundle.py) 提供分批和客户端行索引。[IndexedClassification](../model_trainer/indexed_classification.py) 接受各协议的推理回调，计算训练损失、加权指标和校准结果。切分训练器只在得到本轮评估结果后合并通信记录，确保包含验证阶段按协议计费的传输。

## 公共模块与外部导入迁移

仓库内已直接迁移，旧路径不提供转发模块。下表左列省略 `flex.sfl.`，右列均从 `flex` 包导入。

| 原模块 | 现有入口与职责 |
|---|---|
| `models.*`、`protocol.text_cut_payload` | [ml_models.split](../ml_models/split/) 持有切分模型、辅助头与文本载荷。模型选择继续使用 [NNModelFactory](../ml_models/nn_model_factory.py) |
| `data.*` | [ml_data_loader](../ml_data_loader/) 负责相机目录和划分、Office 分配、客户端视图与 `ClientDataBundle`。[ml_data_process](../ml_data_process/) 负责预处理、增强和目标分布权重 |
| `evaluation.*` | [model_trainer](../model_trainer/) 提供 `ClientModelEvaluator`、`ModelEvaluatorBatchObserver` 和 `TemperatureScaler` |
| `metrics.byte_meter`、`metrics.byte_types`、`codec.*` | [ml_utils.communication](../ml_utils/communication/) 提供字节数与分项汇总，也接收 FL 结果。编解码器在其 [codec](../ml_utils/communication/codec/) 子包。原 `ml_utils.model_utils.tensor_bytes` 一并迁入 |
| `metrics.sfl_train_record`、`analysis.*`、`decomposition.*` | [ml_utils.analysis.training_record.TrainingRecord](../ml_utils/analysis/training_record.py) 保存训练记录，前沿与设备代价在同级目录。损失分解在 [ml_algorithms.decomposition](../ml_algorithms/decomposition/) |
| `protocol.client_update` | [fl_algorithms.aggregation.client_update](../fl_algorithms/aggregation/client_update.py) 生成公共客户端更新格式 |

新增基线时，通用数据或模型沿用原工厂。前后段同步规则分别放在 [protocol](protocol/) 和 [rear_update](rear_update/)，只在策略层决定每轮传什么、何时传。新增策略通过 [StrategyFactory](../fed_strategy/strategy_factory.py) 注册。[依赖测试](../../unittest_ml/unittest_flex_dependencies.py) 检查公共库是否反向导入 SFL，仅允许策略工厂引用 `sfl_strategy`。

实验脚本从 `sfl.common.camera_entry` 导入 `CameraFederatedEntry` 和 `RoundWriter`。命令中的 `sfl.vision` 位于 `src/test/sfl/`，与库代码 `flex.sfl` 分开维护。

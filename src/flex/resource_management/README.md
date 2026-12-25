# FLEX 客户端资源缓存

在**新实验**的完整 `general` 中合入以下字段，保留原有的设备、训练轮数和其他优化开关。入口组装配置使用顶层字典合并，单独追加一段 `general` 可能覆盖已有配置。Runner、Server、Client 如共用配置，应引用同一份新片段。

```yaml
general:
  train_optimization:
    resource_cache: true
```

原命令、节点创建、训练器、通信和聚合流程保持不变。开关缺省或为 `false` 时走原路径。开关只接受布尔值。只写选项会收到提示，不会启用缓存。

## FedSS 鲁棒性与 ICDCS 实验

在私有仓库根目录执行 [cached_experiment.py](../../test/resource_management/cached_experiment.py)，每次传入一份原始 YAML。默认只生成独立配置并打印路径。追加 `--run` 才会训练。正式 ICDCS 任务仍沿用原有认领流程。

```powershell
python -B src/test/resource_management/cached_experiment.py src/test/fedss_experiment/experiment/robustness_test/rank_match/cifar10/dirichlet_0_4/seed_1/fedss_10.yaml
python -B src/test/resource_management/cached_experiment.py src/test/icdcs27/experiment/office_home/client_scaling/4_clients/clean/fedit_seed_1.yaml
python -B src/test/resource_management/cached_experiment.py src/test/icdcs27/experiment/office_home/client_scaling/4_clients/clean/splitlora_seed_1.yaml
python -B src/test/resource_management/cached_experiment.py src/test/fedss_experiment/experiment/robustness_test/rank_match/agnews/dirichlet_0_4/seed_1/fedss_02.yaml
```

默认 [pooled.yaml](../../test/resource_management/pooled.yaml) 使用 `algorithm: auto`、`model_mode: pooled`、`data_mode: existing`、`fallback: error`，关闭预取。可用 `--profile PATH` 指定另一份同结构的 YAML。副本更新缓存开关、缓存选项和日志目录，保留轮数、种子、分区和训练优化。GLUE 的客户端额外引用同一份 general，让训练器在初始化时就能延迟模型上卡。实验输出在仓库同级 `chatgpt_output/flex_cache_YYYYMMDD/时间戳/` 下，每次单独保存。ICDCS 副本按实际运行配置计算指纹。[ICDCS 统一目录](../../test/icdcs27/README.md) 中 X/N 的 144 项视觉任务以及 G/H、R1 视觉任务默认使用上述配置。新版 G/H、R1 的独立副本以任务编号作为 CSV 前缀，缩短 Windows 路径。12 项 GoEmotions 任务默认使用 `model_mode=auto`，共享单个文本模型与分区映射，不启用预取。只改日志目录时指纹不变。

| 实验范围 | 配置数 | 方法和注册 |
| --- | ---: | --- |
| FedSS 视觉鲁棒性 | 792 | 五种 FedSS 系数走 `sp`，RBLA 和 ZeroPadding 走 `rbla`，FLoRA 走 `flora`。各自持有独立的 LoRA 缓存，异构 rank 分池。 |
| ICDCS 正式视觉 FL | 96 | FedAvg、FedIT、FFA-LoRA 通过 `fedavg_metered` 使用各自的缓存。 |
| ICDCS 扩展视觉 FL | 12 | 仅使用任务表中已有原生 FL 入口的 FedIT 和 FFA-LoRA。 |
| ICDCS 视觉 SFL | 156 | 144 份正式配置和 12 份原生扩展配置。支持普通前端、RandTopK、LoRA 和本地辅助头。 |
| ICDCS 单次上传 | 102 | 72 份正式配置和 30 份原生扩展配置。54 份使用冻结编码器，48 份上传原图。 |
| FedSS 文本鲁棒性 | 504 | GLUE 训练器使用 TinyBERT 或 DistilRoBERTa，沿用各自的 LoRA 配置。 |
| ICDCS MASSIVE | 24 | FedIT、SplitLoRA、冻结句向量和原始文本共用语言映射逻辑。 |

以上共 1,686 份可生成配置。实际运行仍需对应的数据集、权重和设备。扩展任务以 `tasks.csv` 的原生入口为准，另 102 份尚缺分区、ExDark 或 GoEmotions 适配，生成前会给出原因。

FedSS 视觉实验使用原来的 `custom` 加载器。分区为 PyTorch `Subset` 时，`dataset` 指向底层数据集，`sample_indices` 指向客户端原有的索引。随机裁剪、打乱和数据增强仍在原加载器中执行。ICDCS 的 `camera_images` 训练子集还可使用下文的 `gpu_uint8` 选项。

### 不同训练流程如何使用映射

- **视觉 SFL** 在 [run_visit](../sfl_strategy/runner_strategy_impl/_split_runner.py) 中借用前端。每次访问都加载完整本地状态，归还成功后才更新 CPU 模板和优化器状态。普通前端同步 BN，LoRA 仅同步 A/B，本地辅助头和前端一起同步。后端、压缩器和 AMP 更新顺序由原策略管理。访问中断不会回滚已执行的服务器更新，精确恢复需要从完整检查点重建。
- **单次上传** 使用 CPU uint8 图像和原有 [UploadCache](../sfl/cache/upload_cache.py)。冻结编码器核对参数和 BN 摘要，首次未命中才借用，全部命中时不创建工作副本。服务器训练前清空闲置池。原图只登记数据和编解码器，生成映射时不会编码图像，统计中的模型模式为 `none`。
- **GLUE** 在同步加载和预取时都先解除工作模型的旧 LoRA 合并，再加载本端权重。只支持已登记的 BERT 和 RoBERTa 只读索引缓冲区。EMA 和学习率调度器暂未接入。
- **MASSIVE** 由独立训练器按语言、训练集、验证集、测试集以及 token 或特征绑定数据。沿用一个模型和优化器。SplitLoRA 只清理前端对应的优化器状态。单次上传和 MASSIVE 均不启动模型预取线程，数据模式使用 `existing`。

## 模式与预算

下面的例子用于隔离实验，强制按结构复用工作副本，预算或支持性检查不通过就停止。请按设备实际余量设置缓存上限。

```yaml
general:
  train_optimization:
    resource_cache: true
  resource_cache_options:
    algorithm: auto
    model_mode: pooled
    prefetch: true
    data_mode: existing
    fallback: error
    on_incomplete_round: error
    budget:
      gpu_cache_mib: 512
      headroom_mib: 1024
      max_idle_per_pool: 2
      max_live_per_pool: 2
    gc:
      policy: adaptive
      sample_every_clients: 8
      high: 0.85
      low: 0.70
      cooldown_seconds: 30
    diagnostics:
      level: summary
      validate_bindings: true
```

- `model_mode` 默认为 `auto`。CUDA 未设置 `budget.headroom_mib` 时保守选择 `pooled`。指定了训练临时空间余量或在 CPU 上运行时，所有私有副本可放下则选择 `resident`，否则尝试 `pooled`。计划在首次训练前确定，工作模型按需创建。
- `resident` 按客户端 ID 独占工作副本。`pooled` 在各算法内按结构、配置、设备、冻结策略与 LoRA 参数分组。两种模式都在每次访问时加载当前下行，重建优化器，按原策略决定是否恢复本客户端的 CPU 快照。梯度、激活和计算图不会随工作模型跨端复用。
- `gpu_cache_mib` 限制缓存账本，CPU 测试也使用该上限。未设置时根据首次可用内存和余量估算。CPU 缺少主机内存遥测时，需要显式上限。账本覆盖工作模型与可选训练数据，训练临时张量、优化器、聚合和其他进程仍需单独留出空间。
- `data_mode: existing` 使用原有加载器。`gpu_uint8` 只对单张 CUDA 卡上的标准 CameraImageSet 训练子集开放，要求原生成器、标准采样器及 `num_workers: 0`。同一图像集只保存一份训练图像和对应标签，每端使用自己的索引和随机流。GPU 插值可能出现舍入差异。
- `adaptive` 按客户端间隔和轮末检查内存压力，`round` 在轮末检查。达到高水位后会裁剪空闲池，降至低水位后退出压力状态。每次大额分配独立检查预算，压力回收只处理空闲资源。
- 默认 `fallback: legacy` 会在预检不支持或预算不够时发出警告并回到原流程。非法配置直接报错。训练已开始后发生异常会关闭会话并向上抛出，避免重复训练。

## 双槽预取

预取默认关闭。上面的完整示例开启预取，并允许同组相邻客户端借用两个工作副本。请按训练峰值调整 CUDA 余量。两个池容量选项的默认值均为 1。

[PrefetchRing](prefetch_ring.py) 在一次会话内用一个后台线程准备下一端。主线程独占模型借还、预算、优化器、数据加载、随机操作和训练结果发布。每轮只预取实际选中的客户端，顺序保持不变。连续重复选中同一端时，等待前一次更新发布后再准备。

- 主线程先预留对象容量和字节，再由后台构造模型或装载已借出的空闲副本。后台异常通过 Future 回传。退出时等待在途任务，取消未使用的预留，最后关闭池。
- 如果自定义池设置了 `on_get`，后台仍可解码和准备传输。模型借用和加载延至交接，主线程先执行一次回调，再加载当前客户端的下行。只读回调也会触发这一行为。
- 执行器拒绝提交下一端任务时，该端在交接时收到异常，当前端可以完成。内存耗尽或用户中断仍立即中止。取消已构造的预留对象会调用 `on_dispose`，单个处置回调失败后仍会清理其余对象。
- 同池只有一个可用副本或没有足够预算时，模型加载延至交接。Metered 的下行仍只转换一次。自定义模型启用预取前，应确保深拷贝和加载状态不修改共享对象或消耗全局随机数。
- CUDA 使用独立传输流。主机有足够可用内存时，后台用锁页内存暂存下行。训练流等待就绪事件，归还前等待当前端完成。未指定 `headroom_mib` 时，不在训练期间新建第二个 GPU 副本。指定余量应覆盖激活、梯度、优化器等临时开销，管理器另为 Standard Trainer 的训练前权重副本检查空间。
- 普通分配遇到预算缺口，优先逐出能填补缺口的最小空闲模型，否则逐出最大的空闲模型后再判断。预留和借出的对象都受保护。主动调用 `collect()` 或达到内存压力阈值仍可清空全部空闲资源。

启用后查看 `runner.cache_stats["prefetch"]` 的 `submitted`、`prepared` 和 `deferred`，分别表示提交任务数、后台完成模型准备的次数和交接时才加载模型的次数。首端也计入准备次数。请用真实负载比较端间等待和总轮时长，准备次数不能直接换算为加速倍数。

## 工厂和注册

[ResourceManagerArgs](resource_manager_args.py) 从 FLEX 已经合并的配置读取 `general`，构造时填充默认值并校验。只有准备好客户端以后才创建资源。无需在 YAML 填写 Python 类名、文件路径或逐客户端映射。

### 算法

[ObjectCacheFactory](object_cache_factory.py) 根据实际客户端策略和模型选择缓存。默认的 `algorithm: auto` 支持同一轮出现不同的客户端算法。显式指定 `algorithm` 时，每个客户端都必须与指定算法相符，冲突会在训练开始前报错。

| 客户端策略 | 模型 | 算法名 | 缓存实现 |
| --- | --- | --- | --- |
| `fedavg` | 普通模型 | `fedavg` | [ObjectCache_FullModel](object_caches/_object_cache_full_model.py) |
| `fedavg` | MobileNetV2 LoRA | `fedit` | [ObjectCache_LoRA](object_caches/_object_cache_lora.py) |
| `ffa_lora` | LoRA | `ffa_lora` | [ObjectCache_LoRAFixedA](object_caches/_object_cache_lora_fixed_a.py) |
| `rbla`、`sp`、`flora` | LoRA | 与策略同名 | 分别创建独立的 [ObjectCache_LoRA](object_caches/_object_cache_lora.py) |
| `sfl_vision` | 普通前端及 RandTopK | 与策略同名 | [ObjectCache_FrontModel](object_caches/_object_cache_front_model.py) |
| `sfl_vision_lora` | LoRA 前端 | 与策略同名 | [ObjectCache_FrontLoRA](object_caches/_object_cache_front_model.py) |
| `sfl_vision_local` | 前端及辅助头 | 与策略同名 | [ObjectCache_FrontModelWithAux](object_caches/_object_cache_front_model.py) |
| `sfl_frozen_feature` | 冻结编码器 | 与策略同名 | [ObjectCache_FrozenEncoder](object_caches/_object_cache_upload.py) |
| `sfl_raw_image` | 图像与编解码器 | 与策略同名 | [ObjectCache_ImageData](object_caches/_object_cache_upload.py) |
| MASSIVE 四种方法 | 语言分区数据 | `massive` | [ObjectCache_TextData](object_caches/_object_cache_text_data.py) |

FedIT 沿用 FedAvg 的客户端策略。FFA-LoRA 在工作副本上冻结 A 因子，模板保持原样。要给已有的串行训练流程增加算法缓存，在 `object_caches/` 实现资源定义，并在 `ObjectCacheFactory._types` 中登记算法名和缓存类。多个算法共用策略名时，在 `get_algorithm_name()` 中补充区分依据。

### 模型共享键

每次建图只扫描一次同一模板对象。`pooled` 在各算法内部用元组作为字典键，哈希冲突时仍比较完整键。键由两部分组成。

- [NNModelFactory](../ml_models/nn_model_factory.py) 按构建配置与运行时参数分配不可变的 `template_id`。相同配方可复用工作池，`share_model: false` 仍保留独立的客户端原始模型。无法比较的构建参数会产生私有 ID。没有工厂 ID 的普通 PyTorch 模块沿用原配置键。
- [AbstractNNModel](../ml_models/nn_model_abc.py) 提供 `set_template_id()` 和 `get_template_key()`。后者可声明构建后仍会影响计算的额外属性，如 MobileNetV2 的残差开关。若手工改动了没有声明的行为，请在建图前对独立模型调用 `invalidate_template()`，让它独占一个模板。
- 模板布局包含模块位置、模块设置、参数和缓冲区的名称、形状、dtype、冻结状态、存储关系及 Parameter 对象的共享关系。两个独立 Parameter 即使共用底层存储也需要不同的优化器状态槽。

可训练副本每次都加载当前下行，权重数值、客户端 ID 和优化器选项不参与其共享键计算。冻结编码器会保留权重，因此额外比较实际状态摘要。自定义模块声明 `resource_cache_safe = True` 后，默认按模板实例隔离。若不同实例可以安全共用一个池，再实现 `get_cache_key()`，返回能区分计算行为的不可变、可哈希值。例如下面的方法区分自定义池化设置。

```python
def get_cache_key(self):
    return self.count_include_pad, self.divisor_override
```

同一会话中请保持共享键稳定。若自定义模块只由其子模块和参数决定行为，可以返回空元组。

### 数据加载器

[DatasetLoaderAdapterFactory](dataset_loader_adapter_factory.py) 从准备好的 `loader.args.dataset_type` 选择适配器，该值来自原配置的 `data_loader.name`。`data_mode: existing` 直接使用原加载器。`gpu_uint8` 当前支持 [camera_images](adapters/_dataset_loader_adapter_camera_images.py)，同类型、同数据源只上传一份训练集。每个客户端的索引、采样器和增强随机流独立保留。

新增适配器时继承 [DatasetLoaderAdapter](dataset_loader_adapter.py)，实现 `check_loader`、`get_client_indices`、`get_dataset_key`、`get_dataset_size`、`load_dataset` 和 `create_loader`，然后在 `DatasetLoaderAdapterFactory.create()` 中按加载器名注册。数据集键应标识同一份底层数据。容量按实际缓存的字节数计算，校验阶段不能推进采样器或随机生成器。

## 五个核心类

| 类 | 职责 |
| --- | --- |
| `ObjectCache` | 保存本次运行的具名对象和对象池。用 `register(name, value)` 注册或替换。 |
| `ObjectPool` | 按需创建、先进先出复用。可用 `get()` 和 `release(obj)`，也可用 `with pool.borrow() as obj` 自动归还。 |
| `ResourceMap` | 将 `(client_id, name)` 映射到缓存和键。`get` 读取当前值，`set` 写回对应的键。 |
| `ResourceMapGenerator` | 根据已准备好的客户端和算法工厂生成映射。同组模型共用池，每个客户端保留自己的加载器、训练器和优化器快照。 |
| `ResourceManager` | 在 `run()` 期间管理映射、模型借还、内存预算和回收。结束时关闭池并清空缓存。 |

[ResourceTrainingUtils](training_utils.py) 提供模型兼容性检查、训练器绑定和 CPU 快照操作。客户端 A 和 B 可以依次借用同一个模型。每次借出后加载当前下行，绑定该客户端的优化器和数据。退出训练时恢复原加载器、解除模型绑定、清空梯度。成功归还后才发布 CPU 权重和优化器快照。训练或归还失败会丢弃该副本。归还后请释放本地引用。`collect()` 只回收空闲对象。

## 主动接入

启用 YAML 开关即可自动生成映射。需要注册额外对象时，在已有 `FedRunner` 上调用 `with_cache()`。省略 YAML 开关时，主动注入即启用。显式关闭与主动注入冲突，同时启用只创建一次会话。

```python
from flex.resource_management import ObjectCache, ResourceManager

def fedavg_cache(nodes):
    return ObjectCache().register("participants", tuple(n.node_id for n in nodes))

manager = ResourceManager().register_cache_factory("fedavg", fedavg_cache)
runner.with_cache(manager)
runner.run()
stats = runner.cache_stats
```

每次运行按算法调用一次工厂，返回新的 `ObjectCache`。手动注册仅对当前管理器生效。运行期间，回调可以通过 `manager.resource_map.get(client_id, "participants")` 读取上例的共享对象。

需要定制模型绑定时，继承对应的缓存实现，在 `register_shared_resources(clients)` 中注册共享对象，在 `bind_client(node, resource_map, *, layout, view)` 中绑定私有对象并返回模型组。自定义 FL 客户端可继承对应 Runner 的客户端类，并用其实际策略名调用 `manager.register_cache_factory(name, factory)`。注册只提供缓存，客户端仍需遵守原有训练和权重导出流程。

也可以使用 `ResourceManager(config_dict)` 直接传入完整的 FLEX 配置字典，或使用 `ResourceManagerArgs.from_options({"model_mode": "pooled"})` 先构造参数再传给管理器。主动配置和 Runner 已显式设置的选项须一致。

默认键包含 `model_pool`、`dataset`、`sample_indices`、`trainer`、`data_loader`、`preserve_optimizer_state`、`optimizer_state`、`weight_dtypes`、`weight_shapes` 和对应的点号后缀。额外资源请使用不同名称。自定义对象池由管理器统一回收，工厂负责控制自定义分配的字节数。

禁用时 `runner.cache_stats` 为 `None`。启用后可查看 `effective_mode`、`fallback_reason`、`visits`、`models_created`、`hits` 和 `gc`。正常结束时 `active_models` 和 `gc.cache_bytes` 均应为零。诊断级别支持 `off`、`summary` 和 `trace`。

## Python 接口迁移

YAML 开关、`runner.with_cache()`、`runner.cache_stats` 和上传结果的 `UploadCache` 保持原样。以下旧 Python 名称和映射键已移除。公共类可直接从 `flex.resource_management` 导入。

| 原名 | 当前名称 |
| --- | --- |
| `CacheObject`、`CacheObjectFactory` | `ObjectCache`、`ObjectCacheFactory` |
| `CacheObject_FedAvg`、`CacheObject_FedIT`、`CacheObject_FFALoRA` | `ObjectCache_FullModel`、`ObjectCache_LoRA`、`ObjectCache_LoRAFixedA` |
| `CacheMap`、`MapGenerator` | `ResourceMap`、`ResourceMapGenerator` |
| `manager.cache_map`、`manager.cache_factory`、`map_generator` | `manager.resource_map`、`manager.object_cache_factory`、`resource_map_generator` |
| `manager.register()`、`manager.activate()`、`manager.evict_for()` | `register_cache_factory()`、`borrow_model()`、`release_idle_models_for()` |
| `manager.ring`、`ResourceSlot` | `manager.prefetch_ring`、`prefetch_ring.PrefetchSlot` |
| `model`、`loader`、`indices` | `model_pool`、`data_loader`、`sample_indices` |
| `persistent`、`dtypes`、`shapes` | `preserve_optimizer_state`、`weight_dtypes`、`weight_shapes` |

## 优化器状态与异常

每次访问都新建优化器，保留 PyTorch 设置的初始状态，包括 Adagrad 的累加器。关闭 `strategy.preserve_optimizer_state` 时不读写历史优化器状态。开启时，节点的 `persistent_optimizer_state` 和映射中的 `optimizer_state` 引用同一份 CPU 状态。训练期间使用独立的工作张量，避免改写上一次访问的结果。

同一个 Runner 跨会话继续训练时，节点用 `optimizer_state_key` 单独记录客户端、策略、优化器类型和有序参数分组。仅调整学习率时保留动量和步数，使用当前优化器配置的学习率。切换优化器类型、修改其他参数组选项或调整训练参数顺序前，若确定需要冷启动，将该节点的 `persistent_optimizer_state` 置为 `None`。

直接替换状态字典会清除来源标记，缓存模式拒绝恢复来源不明的字典。外部恢复时用 `ModelUtils.publish_optimizer_state(var, state, key)` 一起恢复保存时的原始状态和标记。旧的非缓存 FedAvg 路径对无标记状态发出警告后兼容加载。

每轮先检查所选客户端收到的本地权重名称、形状和精度。标准 FedAvg 仍要求下行兼容。RBLA、SP、FLoRA 由各自算法将广播转换为本地 rank，再检查转换结果。三种策略均按原算法每次新建冷启动优化器，忽略跨轮持久化开关。

手动调用 `begin_round` 时请传入可重复遍历的有序序列，例如 list 或 tuple。RBLA 部分参与时，如果最高 rank 可能随轮次变化，且聚合结果包含完整的 LoRA A/B 因子，可在服务端策略设置 `evaluate_aggregate_rank: true`，让独立的评估模型匹配聚合 rank。

训练按客户端访问提交。下行预检通过后至轮末处理完成前若出现异常，`runner.cache_stats["incomplete_round"]` 记录本会话的轮序（从 1 开始）、计划和已发布访问数、最后发布的客户端。重复参与按访问次数统计。之前的更新仍保留，随机流也可能已前进。

`on_incomplete_round` 默认值为 `warn`，同一 Runner 再次启动时告警并允许重跑，已完成的客户端可能多训练一次。设置为 `error` 时，重开会在广播前被拒绝。中断时的策略在下次启动时仍有效，即使关闭缓存也一样。两种策略都不自动回滚。需要精确复现时，从完整检查点或已知初始条件重建 Runner。

## 支持范围

已覆盖 MobileNetV2、MobileNetV2 LoRA、CIFAR ConvNet、ResNet34、Simple LoRA MLP、CIFAR/CINIC LoRA CNN、VGG9 LoRA、CIFAR ResNet20 LoRA 和 CIFAR ShuffleNetV2 LoRA。新增 FLEX 模型时在具体类声明 `resource_cache_layers`，列出允许的额外子模块类型。只使用标准 torch 层或已支持的 LoRA 层时填写空元组。子类需自行声明。不同骨干可独立建池，跨骨干的下行与聚合仍由联邦算法定义。

支持单进程、单设备、串行训练。FL 支持 Standard 和 GLUE 训练器，视觉 SFL 使用 SplitClient 或 SplitLocal，单次上传无需本地训练器。自定义包装类只有在能保证完整状态载入和训练模式切换可重置全部可变状态时，才可显式声明 `resource_cache_safe = True`。带未管理钩子或非持久缓冲区的模块会被拒绝。

FedRunner 的映射在 `run()` 时创建。CPU 模板、初始优化器和训练器仍可能随客户端数量增长。一次会话内请保持模板结构、rank、设备、训练器和加载器绑定不变。调整这些设置后重新装配并启动会话。未注册的 SFL 策略、并行或编译模型走预检回退规则。

只执行本模块增量测试可在仓库根目录运行以下命令。测试使用合成数据与离线微型模型，需安装 pytest、transformers 和 safetensors。每次使用新的临时目录，避免 pytest 清理历史输出。

```powershell
$testRoot = "H:/chatgpt_output/flex_cache_$(Get-Date -Format yyyyMMdd)/$(Get-Date -Format HHmmss_fffffff)"
New-Item -ItemType Directory -Path $testRoot
python -B -m pytest -q -p no:cacheprovider --basetemp="$testRoot/tmp" src/test/resource_management/tests
```

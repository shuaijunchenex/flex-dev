# FLEX 资源缓存 GPU 验收报告（RTX 5090，2026-12-19/20；修订 2：DomainNet 案例数据恢复后重跑）

- 日期：2026-12-20
- 验证对象：`3d7e0e57bcbef6aa11e65df9ff565e4d5258434e`（`main`，`Add GPU scaling matrix and isolated FedSS and ICDCS cache trials`）
- 工作树：`G:\Dev\flex-cache-validation`（detached @ `3d7e0e57`，`.dataset` Junction 指向主仓；验证期间未修改代码）
- 环境：NVIDIA GeForce RTX 5090（32 GB，单卡独占，驱动 621.24，550 W 功耗墙）、torch 2.7.1+cu128、CUDA 12.8、Python 3.10.22、Windows
- 时间：2026-12-19 21:30:37 → 2026-12-20 04:16:08（6 小时 45 分）
- 修订 2：2026-12-20 17:08；在恢复后的 DomainNet 数据上重跑 `07_real_domain` 并更新相关数值（输出 `flex_gpu_validation_20261220/165011_007156`）；其余步骤/数值仍来自 12-19/20 原运行。
- 结论：**资源缓存功能验收通过**——合成验收（smoke 3、regression 427、compare 8、correctness 29、memory 11）、规模矩阵 9 档 153 次测量、真实短跑 31/32 案例 87 次运行全部通过，未发现缓存正确性、泄漏、驱逐或 OOM 问题；**两个既有/环境阻塞项保持不变**：① `legacy_cuda` 的 2 个 one_shot CUDA FP16 失败（详见 `docs/flex_resource_cache_gpu_validation_bug_report_2026-12-19_zh.md`，本次现象完全一致）；② 本机缺 AG News 数据集，`agnews_fedss` 未运行（本次唯一新增失败，非缓存缺陷）。

## 修订 2（2026-12-20）：DomainNet 数据恢复后重跑 `07_real_domain`

- 背景：原 `07_real_domain`（输出 `flex_gpu_validation_20261220/011046_323003`，12-20 01:10–01:28）运行时，本机 `.dataset/domainnet` 的 `clipart`/`painting` 类别标签因 12-14 重建错配而错乱（详见 `docs/flex_domainnet_data_recovery_2026-12-20_zh.md`），该运行的 DomainNet 数值不可用，已由本次重跑取代。
- 重跑：`--suite real --case domain4_ffa … domain64_top10`（6 案例 × 3 模式），2026-12-20 16:50:11–17:08:34（18.4 min），工作树 `08ad49b3`（缓存实现与验证目标 `3d7e0e57` 相同，仅新增 ext_v1 配置），输出 `flex_gpu_validation_20261220/165011_007156/`；EXIT=0、PASS，18/18 运行 `passed`、`rounds=3`、跨模式 `visits`/`optimizer_steps` 一致、缓存计数一致、准确率跨模式完全一致。
- 数据：恢复后的官方原编号 DomainNet（clipart 48,833 / painting 75,759；`real`/`sketch` 未动；官方重复图片保留）；评估集 1,774（374/446/480/474），与旧批次一致。
- 影响范围：仅 §1 的 07 行、§4.1/4.2/4.3/4.5 中 DomainNet 相关数值、新增 §4.6 与 §8 的输出/耗时；其余合成验收、矩阵与 25 个非 DomainNet real 案例未重跑、数值不变。

## 1. 运行清单

| 步骤 | 命令 | EXIT | 输出目录（`chatgpt_output/` 下） |
|---|---|---:|---|
| 01 合成验收 | `--suite all --profile` | 1（仅 2 个已知 legacy 失败） | `flex_gpu_validation_20261219/213037_770966` |
| 02 矩阵小规模 | `--suite matrix --case 4x4 --case 16x16 --case 64x64 --profile` | 0 | `flex_gpu_validation_20261219/213759_598367` |
| 03 矩阵中规模 | `--suite matrix --case 128x128 --case 256x256 --case 512x128` | 0 | `flex_gpu_validation_20261219/214530_192161` |
| 04 矩阵大规模 | `--suite matrix --case 1024x102 --case 1200x120 --case 1200x1200` | 0 | `flex_gpu_validation_20261219/224408_128583` |
| 05 真实冒烟 | `--suite real --case cifar10_fedss --case office4_splitlora` | 0 | `flex_gpu_validation_20261220/002414_338536` |
| 06 真实 office FL | `--suite real --case office4_fedit … office64_splitlora`（11 案例） | 0 | `flex_gpu_validation_20261220/004715_982199` |
| 07 真实 domain | `--suite real --case domain4_ffa … domain64_top10`（6 案例） | 0 | `flex_gpu_validation_20261220/165011_007156`（修订 2 重跑；旧 `011046_323003` 作废） |
| 08 真实单次上传 | `--suite real --case office4_frozen --case office4_raw` | 0 | `flex_gpu_validation_20261220/012849_735629` |
| 09 真实 MASSIVE | `--suite real --case massive_fedit … massive_raw`（4 案例） | 0 | `flex_gpu_validation_20261220/013032_970224` |
| 10 真实文本 | `--suite real --case cifar10_rbla … rte_rbla`（6 案例） | 0 | `flex_gpu_validation_20261220/021116_175930` |
| 11 真实 AG News | `--suite real --case agnews_fedss` | 1（缺数据） | `flex_gpu_validation_20261220/041544_428591` |

说明：`--suite real` 按案例分批执行（`10` 组含 CIFAR-10 FedSS 与 GLUE FedSS 文本；`07` 为 DomainNet，修订 2 在恢复数据上重跑，旧 `011046_323003` 数值作废）；`01` 与 `11` 的非零退出分别来自 2 个既有 `legacy_cuda` 失败与 AG News 缺数据。

## 2. 合成验收（`--suite all --profile`）

| 阶段 | 结果 |
|---|---|
| preflight / smoke | ✅ 3/3 |
| regression（资源管理回归） | ✅ 427/427（2 分 29 秒） |
| compare（关闭缓存对照） | ✅ 8 组全部匹配 `648f0afe1bcd40c692ef7962b6135aee2ac6b493` |
| correctness | ✅ 29/29（FL 15 + 视觉前端 5 + 单次上传 2 + GLUE 3 + MASSIVE 4） |
| memory | ✅ 11/11 |
| benchmark（clients=4，6 模式） | legacy 1483.69 ms/round → pooled 28.49（**52.07×**）、pooled_prefetch 27.76（53.44×）、resident 27.21（54.53×）、resident_prefetch 28.21（52.59×）、gpu_uint8 25.88（**57.33×**）；`prefetch.json` 3.73 MB |
| legacy_cuda（9 个既有 FL/SFL CUDA 用例） | ⚠️ 7/9；失败 2 例均为 `test_cuda_reuses_optimizer_after_evaluation[f_e2_fp16]`、`[r_jpeg_q90]`（既有 bug，与 12-19 报告一致） |

`--suite all` 当前不能整体 PASS：`legacy_cuda` 的 2 个既有失败仍会令其退出码为 1（位于最后阶段，不阻断之前各阶段的结果与记录）。

## 3. 规模矩阵（`--suite matrix`，9 档 153 次测量）

配置：batch 16、64×64、缓存预算 4096 MiB、headroom 2048 MiB；每档 3 轮 × 3 重复（`4/16/64/128/256` 全参与；`512x128`、`1024x102`、`1200x120` 部分参与并预热覆盖全轮转；`1200x1200` 仅 pooled/prefetch/gpu_uint8）。

| 规模 | legacy→pooled | pooled→pooled_prefetch | legacy→resident | pooled_prefetch→gpu_uint8 |
|---|---:|---:|---:|---:|
| 4x4 | **54.30×**（3/3） | 0.94×（0/3） | 51.35×（3/3） | 1.10×（3/3） |
| 16x16 | **50.56×**（3/3） | 1.04×（1/3） | 51.97×（3/3） | 1.11×（3/3） |
| 64x64 | **54.60×**（3/3） | 0.96×（0/3） | 55.48×（3/3） | 1.19×（3/3） |
| 128x128 | **58.77×**（3/3） | 0.99×（0/3） | 59.48×（3/3） | 1.20×（3/3） |
| 256x256 | **63.60×**（3/3） | 0.99×（0/3） | 64.14×（3/3） | 1.20×（3/3） |
| 512x128 | **70.86×**（3/3） | 0.98×（0/3） | 70.60×（3/3） | 1.18×（3/3） |
| 1024x102 | **85.15×**（3/3） | 0.99×（0/3） | 83.18×（3/3） | 1.18×（3/3） |
| 1200x120 | **90.26×**（3/3） | 0.97×（0/3） | 89.69×（3/3） | 1.19×（3/3） |
| 1200x1200 | — | 0.98×（0/3） | — | 1.18×（3/3） |

括号内为 `faster_5pct_repeats = 每次重复均较基线快 ≥5%` 的次数。要点：

- `legacy→pooled` 随规模单调上升（4→1024：54.3×→85.2×；1200x120：90.3×），全部重复 3/3 均降时 ≥5%——消除的是 legacy 每客户端访问重建模型/优化器与 Python GC 的固定开销。
- **预取在全部规模无收益**：`pooled→pooled_prefetch` 0.94–1.04×，≥64 端 `faster_5pct_repeats` 全为 0/3；`resident→resident_prefetch` 0.96–1.01×。
- `resident` 与 `pooled` 基本持平（如 1024x102：83.18× vs 85.15×），但 resident 需按端数常驻副本。
- `gpu_uint8` 在 pooled_prefetch 基础上稳定再快 10–20%（3/3 全胜）；1200x1200 无 legacy 对照（节省的是一份数据常驻与 legacy 开销）。
- 资源：缓存模式行全部 `evictions=0`、`deferred=0`、`returned=visits`、`created+hits=visits`（legacy 行按设计无缓存字段）；峰值显存最大 318 MB（1200x1200 gpu_uint8），缓存峰值最大 225.3 MB。无 OOM。

**口径提醒**：矩阵是合成 TinyModel（3 层 ConvNet、64px、batch 16）的“固定开销消减”测量，50–90× 不能当作正式实验的端到端加速。

## 4. 真实数据短跑（`--suite real`）

### 4.1 覆盖与完成度

- 计划：32 案例、90 次独立进程训练（26 个 FL 案例 × 3 模式 + 2 个单次上传与 4 个 MASSIVE 案例 × 2 模式）。
- 实际：**31/32 案例、87/90 次运行全部 `status=passed`**；仅 `agnews_fedss` 因缺数据失败（3 次运行未执行）。其中 DomainNet 6 案例/18 行为恢复数据后重跑（§4.6），其余 25 案例/69 行为原运行。
- 模式：`legacy`（关闭缓存）、`pooled`（池化复用）、`pooled_prefetch`（池化+双槽预取）；单次上传与 MASSIVE 只测 `legacy`/`pooled`；单次上传主指标为 `upload_ms`，其余为 `round_ms`（3 轮，FedSS 配置按 `rounds-1` 生成）。
- 隔离：每个 trial 使用输出目录内的配置副本与独立数据目录（camera 图像缓存按 trial、GLUE Arrow 缓存按案例复制、单次上传禁用磁盘上传缓存）；未写入 `chatgpt_output` 既有实验目录，也未修改主仓 `checktable` 或原始 YAML。

### 4.2 结果总表（`round_ms`，除注明外；`upload_ms` 为秒）

| 类别 | 案例 | legacy | pooled | prefetch | legacy→pooled | pooled→prefetch |
|---|---|---:|---:|---:|---:|---:|
| FL | `office4_fedavg` | 5,776 | 3,688 | 3,823 | **1.57×** | 0.96× |
| FL | `office4_fedit` | 5,930 | 4,031 | 4,160 | **1.47×** | 0.97× |
| FL | `office4_ffa` | 5,853 | 3,958 | 3,974 | **1.48×** | 1.00× |
| FL | `office16_fedit` | 15,608 | 6,807 | 7,361 | **2.29×** | 0.92× |
| FL | `office64_fedit` | 67,306 | 16,783 | 18,652 | **4.01×** | 0.90× |
| FL | `domain4_ffa` | 7,024 | 4,953 | 5,055 | **1.42×** | 0.98× |
| FL | `domain32_ffa` | 31,172 | 11,054 | 11,811 | **2.82×** | 0.94× |
| FL | `domain64_fedit` | 67,831 | 17,180 | 18,783 | **3.95×** | 0.91× |
| SFL | `office4_splitfed` | 3,268 | 3,296 | 3,269 | 0.99× | 1.01× |
| SFL | `office4_splitlora` | 3,448 | 3,487 | 3,443 | 0.99× | 1.01× |
| SFL | `office4_local` | 3,288 | 3,267 | 3,266 | 1.01× | 1.00× |
| SFL | `office16_splitfed` | 4,028 | 4,070 | 4,098 | 0.99× | 0.99× |
| SFL | `office16_splitlora` | 4,227 | 4,090 | 4,073 | 1.03× | 1.00× |
| SFL | `office64_splitfed` | 5,769 | 5,935 | 5,739 | 0.97× | 1.03× |
| SFL | `office64_splitlora` | 5,570 | 5,071 | 5,062 | 1.10× | 1.00× |
| SFL | `domain4_top1` | 4,258 | 4,225 | 4,243 | 1.01× | 1.00× |
| SFL | `domain16_top10` | 4,872 | 4,733 | 4,692 | 1.03× | 1.01× |
| SFL | `domain64_top10` | 6,525 | 6,707 | 6,608 | 0.97× | 1.02× |
| FedSS | `cifar10_fedss` | 140,319 | 140,076 | 139,088 | 1.00× | 1.01× |
| FedSS | `cifar10_rbla` | 139,769 | 138,864 | 138,600 | 1.01× | 1.00× |
| FedSS | `cifar10_zero` | 141,300 | 137,389 | 138,711 | 1.03× | 0.99× |
| FedSS | `cifar10_flora` | 137,449 | 135,640 | 134,878 | 1.01× | 1.01× |
| GLUE | `mnli_flora` | 299,596 | 286,125 | 286,560 | 1.05× | 1.00× |
| GLUE | `sst2_fedss` | 57,678 | 53,823 | 53,702 | 1.07× | 1.00× |
| GLUE | `rte_rbla` | 15,856 | 12,502 | 13,239 | **1.27×** | 0.94× |
| 单次上传（`upload_ms`） | `office4_frozen` | 1.28 s | 1.35 s | — | 0.95× | — |
| 单次上传（`upload_ms`） | `office4_raw` | 5.25 s | 5.18 s | — | 1.01× | — |
| MASSIVE | `massive_fedit` | 94,231 | 93,170 | — | 1.01× | — |
| MASSIVE | `massive_splitlora` | 92,335 | 93,166 | — | 0.99× | — |
| MASSIVE | `massive_frozen` | 550 | 553 | — | 1.00× | — |
| MASSIVE | `massive_raw` | 93,894 | 92,581 | — | 1.01× | — |
| 缺口 | `agnews_fedss` | — | — | — | 未运行（缺数据） | — |

（表中绝对值为单次重复的中位/单次测量；`faster_5pct_repeats` 因 real 默认 `repeats=1`，`>5%` 者记为 1/1，其余 0/1。`office4_frozen`/`office4_raw` 为 `upload_ms`，其余为 `round_ms`。DomainNet 6 行为修订 2 重跑（输出 `165011_007156`），旧数值见 git 历史。）

### 4.3 解读

- **真实收益集中在 FL 全模型复用（`fedavg`/`fedit`/`ffa_lora`）**：K=4 约 1.42–1.57×，K=16 2.29×，K=64 3.95–4.01×；随端数增长，与 legacy 逐端重建/加载模型与优化器的开销一致。这是可用于正式实验与论文的真实加速区间。
- **SplitFed / SplitLoRA / top-k / local**：0.97–1.10×，基本持平（这些入口的真实训练计算占主导，前端缓存节省有限）。
- **GLUE**：`rte_rbla`（DistilRoBERTa）1.27×、`sst2` 1.07×、`mnli` 1.05×；模型越大、单端重建越贵，收益越明显。`cifar10` FedSS 三方法为 1.00–1.03×（本地训练极重：`round_ms`≈140 s、`optimizer_steps`=11,790）。
- **MASSIVE**（Qwen-0.5B）：0.99–1.01×；MASSIVE 由独立训练器复用单模型与语言数据映射，无池化收益。
- **单次上传**：`upload_ms` 下 frozen 0.95×、raw 1.01×；只上传一次，缺少稳态复用场景，收益接近持平（frozen 的 5% 差距为单次重复、基数为 1.28 s，需多次重复确认）。
- **预取**：真实场景 0.90–1.04×，无收益；K=16/64 `fedit` 甚至慢 8–10%（见第 5 节）。
- **`gpu_uint8`** 仅在合成矩阵验证（+10–20%），未包含在 real 配置中；真实数据上的 uint8 常驻与数值一致性尚未验证。

### 4.4 AG News 失败（唯一新增失败）

```
FileNotFoundError: HF cache for fancyzhx/ag_news (eb185aade064a813bc0b7f42de02595523103ca4) is missing in
G:\Dev\flex-cache-validation\.dataset\hf_datasets. Enable is_download to prepare it.
```

- 发生于 `agnews_fedss` 的 `1_legacy` trial（`rounds=0`、未开始训练）；`11_real_agnews` 退出码 1，3 个模式均未执行。
- 本地 `.dataset/hf_datasets` 仅有 `flwrlabs___cinic10` 与 `nyu-mll___glue`，缺 `fancyzhx___ag_news`；`--dry-run` 按文档不检查数据。
- 属**环境数据缺口**，非缓存缺陷；`agnews_fedss` 的缓存行为未验证。
- **harness 小缺口**：`src/test/resource_management/gpu/real_cases.py` 的 `stage_data` 只预检 `camera_images`（Torch Hub 权重）与 GLUE（词表/权重/Arrow 缓存），未预检 `agnews`；全量 `real` 会在跑完 31 个案例（约 3 小时 52 分）后才在第 32 个案例失败。建议补数据或增加 AG News 预检以快速失败。

### 4.5 一致性与健壮性

- 87 条 real 行（其中 DomainNet 6 案例 18 行为恢复数据后重跑，见 4.6）：全部 `status=passed`、`rounds=3`；跨模式 `visits` 与 `optimizer_steps` 完全一致（例：`office64_fedit` 192/192；`cifar10_fedss` 30/11,790；`mnli_flora` 30/55,269；`sst2_fedss` 30/9,522；`rte_rbla` 30/129；`massive_fedit` 12/1,536）。
- **无泄漏/驱逐/回退**：缓存模式行全部 `returned=visits`、`active_models=0`、`evictions=0`、`deferred=0`、`created+hits=visits`（legacy 行按设计无缓存字段）；`effective_mode` 全部正确（legacy 无缓存；MASSIVE 为 `massive`；原图上传不借模型），`check_cache` 全部通过。
- **模型计数符合设计**（非 bug）：同构池 `pooled` 每案例 `created=1`、`hits=visits-1`；`pooled_prefetch` 为**双槽**（A/B 两份工作副本）`created=2`、`hits=visits-2`、`prepared=submitted=visits`；异构 rank 分池：`cifar10_*` 8 个模型/10 客户端、`rte_rbla` 9/10、`mnli_flora`/`sst2_fedss` 10/10；`office4_frozen` `created=1, hits=3`；`office4_raw` `created=0`（仅数据映射）；`massive_*` 复用独立 trainer，无池统计。
- **显存**：真实最大 `peak_reserved` 9.74 GB（`rte_rbla` pooled_prefetch，alloc 9.50 GB；rte legacy 7.12 GB），其余 ≤5.1 GB（DomainNet 重跑最大 5.09 GB，domain4_top1）；矩阵最大 318 MB（缓存峰值 225.3 MB）；全程无 OOM。
- **GPU 健康**：本次窗口最高 55.4 °C、423 W（watchdog 正常，无降频/断电告警）；历史 `gpu_watch.csv` 中 12-11 的 WARN 行不属本次运行。
- **日志告警**：`FutureWarning: torch.cuda.amp.GradScaler(args...) is deprecated`（`src/flex/ml_utils/training_utils.py:151`）在验收中 22 次（correctness 15、legacy_cuda 7）、真实训练日志 58 次；regression 的 11 条 `RuntimeWarning: Previous session ended with incomplete round` 为 `test_prefetch_ring`/`test_protocol_guards` 的异常路径测试故意触发。

### 4.6 DomainNet 恢复数据重跑结果（修订 2）

- 输出 `flex_gpu_validation_20261220/165011_007156/`（16:50:11–17:08:34，18.4 min）；`EXIT=0`、`PASS`，18/18 运行 `status=passed`、`rounds=3`；缓存模式行 `created+hits=visits`、`returned=visits`、`evictions=0`；跨模式 `visits`/`optimizer_steps` 一致（`domain4_ffa` 12/131、`domain4_top1` 12/133、`domain16_top10` 48/145、`domain32_ffa` 96/189、`domain64_fedit` 192/192、`domain64_top10` 192/193）；最终准确率与分域准确率跨模式完全一致。
- 数值（单次重复；`round_ms`；准确率为 3 轮验收短跑，非 60 轮正式 X2）：

| 案例 | legacy | pooled | prefetch | legacy→pooled | pooled→prefetch | 最终 acc | clipart / painting / real / sketch |
|---|---:|---:|---:|---:|---:|---:|---|
| `domain4_ffa` | 7,024 | 4,953 | 5,055 | **1.42×** | 0.98× | 79.93% | 71.66 / 85.65 / 92.29 / 68.57 |
| `domain4_top1` | 4,258 | 4,225 | 4,243 | 1.01× | 1.00× | 38.28% | 36.10 / 37.67 / 48.75 / 29.96 |
| `domain16_top10` | 4,872 | 4,733 | 4,692 | 1.03× | 1.01× | 69.17% | 60.96 / 76.46 / 85.42 / 52.32 |
| `domain32_ffa` | 31,172 | 11,054 | 11,811 | **2.82×** | 0.94× | 46.62% | 43.05 / 53.14 / 54.17 / 35.65 |
| `domain64_fedit` | 67,831 | 17,180 | 18,783 | **3.95×** | 0.91× | 28.86% | 30.48 / 29.37 / 29.58 / 26.37 |
| `domain64_top10` | 6,525 | 6,707 | 6,608 | 0.97× | 1.02× | 64.66% | 53.21 / 72.65 / 83.54 / 47.05 |

- 说明：旧运行 `011046_323003` 在错配标签数据上得到，其 DomainNet 数值作废；新旧计时差异在单次重复波动范围内（如 `domain4_ffa` legacy 6,670→7,024 ms、pooled 4,838→4,953 ms；`domain32_ffa` pooled 10,765→11,054 ms；`domain64_fedit` pooled 17,279→17,180 ms），加速比结论不变（FL K=4 1.42×、K=32 2.82×、K=64 3.95×；SFL 0.97–1.03×）。正式 60 轮 X2 重跑的平均最终准确率为 84.22%（clipart 82.26 / painting 85.72 / real 90.16 / sketch 78.32），见实验报告修订 2。
- 显存与健康：DomainNet 重跑最大 `peak_reserved` 5.09 GB（`domain4_top1`）；该窗口 watchdog 114 条全 OK（最高 42.3 °C / 142 W）；新 camera 缓存 18 个（各 637 MB，key `50e5cf92c2cec5ce`）。

## 5. 额外发现与非阻塞问题

1. **AG News 数据缺口 + 预检缺口**（见 4.4）：唯一新增失败；建议补数据或为 `agnews` 增加与 GLUE 同级的本地缓存检查。
2. **GradScaler 弃用告警**：`training_utils.py:151` 使用 `torch.cuda.amp.GradScaler(enabled=True)`；torch 2.7 下仅告警，建议迁移为 `torch.amp.GradScaler("cuda", ...)`，以免未来 torch 移除旧 API。与 12-19 报告的 one_shot CUDA FP16 失败无直接关系。
3. **预取轻微回退**：真实 K=16/64 `fedit` 为 0.90–0.92×、`rte_rbla` 0.94×；合成全规模 0.94–1.04×；`deferred=0`、`prepared=submitted=visits` 表明预取环本身工作正常，只是收益为负。**建议保持默认 `prefetch: false`**；若要定论需 `--repeats 3`（本次 real 默认 1 次重复）。
4. **小样本回退**（单次重复，多为噪声级）：`office4_frozen` 0.95×（1.28 s→1.35 s，`upload_ms` 基数很小）、`domain64_top10` 0.97×、`office64_splitfed` 0.97×、`office4_splitfed` 0.99×；建议关键案例加 `--repeats 3` 再判断。
5. **高显存案例**：`rte_rbla`（DistilRoBERTa，10 客户端）峰值 9.7 GB；同卡并发或更大 batch 需留意；单卡 32 GB 内安全。
6. **确认非 bug 的现象**：`pooled_prefetch` `created=2`（双槽）、`legacy` 行的 `effective_mode=legacy`（`check_cache` 允许）、MASSIVE 无池统计、原图上传 `created=0`、异构 rank 分池计数不等、测试中故意触发的 `RuntimeWarning`。

## 6. 结论与建议

**结论**

- 资源缓存在已验证路径上**功能正确、行为一致**：合成验收各段通过（除 2 个既有 `legacy_cuda` 失败），153 次矩阵测量与 87 次真实运行无泄漏、无驱逐、无 OOM。
- DomainNet 6 案例在恢复数据上重跑通过（18/18）：FL K=4 1.42×、K=32 2.82×、K=64 3.95×，SFL 0.97–1.03×，与旧趋势一致；DomainNet 数据恢复不影响缓存验收结论。
- **真实加速**：FL 全模型复用是主要收益来源，随端数增长：**K=4 约 1.4–1.6×、K=16 2.3×、K=64 约 3.9–4.0×**；GLUE `rte` 1.27×；其余路径（SFL、单次上传、MASSIVE、重型 FedSS）约 0.95–1.10×。
- **预取无收益**（合成与真实均 ≤1.04×，部分回退至 0.90×），建议默认关闭。
- 合成矩阵的 50–90× 仅代表固定开销消除，不应作为正式实验加速比引用。
- 正式跑缓存实验前仅剩两个阻塞：① 修复 `one_shot` CUDA FP16 既有 bug（见 12-19 报告）；② 准备 AG News 数据（或先跳过 `agnews_fedss`）。

**建议**

1. 补齐 AG News 本地缓存（`fancyzhx/ag_news` 到 `.dataset/hf_datasets`），重跑 `--suite real --case agnews_fedss`，并考虑在 `real_cases.stage_data` 增加 `agnews` 预检。
2. 关键真实案例补 `--repeats 3`（如 `office64_fedit`、`domain64_fedit`、`office4_frozen`、`rte_rbla`）以确认预取/小回退是否稳定。
3. 保持 `prefetch: false`；如未来要在真实负载启用，需先解决 K=16/64 的回退并重新验证。
4. 如计划使用 `gpu_uint8`，先在真实视觉配置上做数值一致性（尤其插值舍入）与显存验证；本次仅在合成矩阵验证其 +10–20%。
5. 低优先级：迁移 `torch.cuda.amp.GradScaler` 到新 API；修复 `one_shot` CUDA FP16 失败后重跑 `--suite all --profile` 以取得整体 PASS。
6. 论文/汇报口径：真实 FL 加速引用 1.4–4.0×（随 K 增长）；合成 50–90× 仅作开销分析。

## 7. 未覆盖 / 风险

- AG News 案例（TinyBERT 文本）缓存路径未验证；`agnews_fedss` 需补数据后重跑。
- `gpu_uint8`、`resident` 未在真实数据上运行（仅合成矩阵）；真实 224px 图像常驻与数值一致性待验证。
- 单卡、单进程串行验证；未验证多卡/并发/其他 GPU 型号与其他 torch 版本。
- `legacy_cuda` 2 个既有失败未修复，`--suite all` 仍不能整体 PASS。
- 真实短跑默认 1 次重复、3 轮；小回退（≤5%）与预取回退需更多重复确认。

## 8. 附录

**输出目录**（仓库同级 `chatgpt_output/`；未入库）

- 验收：`flex_gpu_validation_20261219/213037_770966/`（`summary.md`、`failure.txt`、`performance.csv`、`prefetch.json`、各阶段 JSON/XML）
- 矩阵：`flex_gpu_validation_20261219/213759_598367/`、`214530_192161/`、`224408_128583/`（各案例 `performance.csv`、根 `comparison.csv`；4x4 另含 `prefetch.json`）
- 真实短跑：`flex_gpu_validation_20261220/002414_338536/`、`004715_982199/`、`165011_007156/`（DomainNet 修订 2；旧 `011046_323003/` 作废保留）、`012849_735629/`、`013032_970224/`、`021116_175930/`、`041544_428591/`（各含 `comparison.csv`、`performance.csv`、各 trial 的 `train.log`/`trial.json`/原实验结果）
- 体量：验收+矩阵约 0.03 GB；真实短跑约 28.83 GB

**步骤耗时**

| 步骤 | 耗时 | 步骤 | 耗时 |
|---|---:|---|---:|
| 01 suite all | 7.4 min | 07 real domain | 18.4 min（修订 2 重跑） |
| 02 matrix small | 7.5 min | 08 real upload | 1.7 min |
| 03 matrix mid | 58.6 min | 09 real massive | 40.7 min |
| 04 matrix large | 100.1 min | 10 real text | 124.5 min |
| 05 real smoke | 23.0 min | 11 real agnews | 0.4 min（失败） |
| 06 real office FL | 23.5 min | **合计** | **405.5 min（6h45m）** |

**本地工具与日志**（未入库）：驱动 `G:\DshOutput\run_flex_tests.py`、状态 `G:\DshOutput\flex_test_status.txt`、每步日志 `G:\DshOutput\flex_test_logs\`、异常扫描 `G:\DshOutput\analyze_flex_tests.py`、GPU 监控 `G:\DshOutput\gpu_watch.csv`。

**仓库状态**：验证工作树 `3d7e0e57` 干净；主仓 `G:\Dev\flex-src` 无 modified 文件（39 个既有未跟踪 `src/test/batch_summary-*.log` 未动）；本次验证未改代码、未提交结果。

**相关文档**：`docs/flex_resource_cache_gpu_validation_bug_report_2026-12-19_zh.md`（one_shot CUDA FP16 既有失败）；`src/test/resource_management/gpu/README.md`（验收/矩阵/真实短跑说明）；`src/flex/resource_management/README.md`（缓存支持范围与配置）。

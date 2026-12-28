# ICDCS 2027 扩展批次 N1/N4 标签偏斜与数量偏斜实验报告（36 项，2026-12-20）

> 归档路径更新　本文保留当时的版本、路径和运行命令。结果包现位于 [ICDCS27 归档](../src/test/icdcs27/results/archives/)，任务 ID 见[统一登记表](../src/test/icdcs27/tasks.csv)。

- 日期：2026-12-20
- 测试对象：`4f9dccf3`（`Enable pooled cache in N1/N4 configs and register fingerprints`）+ `7c820157`（`Add manifest client partition adapter for N1/N4 DomainNet tasks`），工作树/主目录 `G:\Dev\flex-src`
- 环境：NVIDIA GeForce RTX 5090（32 GB 单卡）、torch 2.7.1+cu128、CUDA 12.8、Python 3.10.22；smoke 3 路、其余 33 项 4 路并行（每进程 4 线程、单进程/任务）
- 数据：恢复后的官方原编号 DomainNet-10（2026-12-20 数据恢复，见 `docs/flex_domainnet_data_recovery_2026-12-20_zh.md`）
- 结果包：**`results/icdcs27_ext_v1/n1n4_cache_pooled_20261220/`**（36 行汇总、2,160 行逐轮指标、36 原始 CSV、36 压缩 JSONL、manifest、脚本与 README）
- 结论：**36/36 完成**（60 轮齐全、指纹与缓存模式正确、分区配额与输出逐客户端一致、无中断/无 OOM/无 fallback）。0 项严格通过、36 项带 FP16 AMP 跳步（523/139320 = 0.3754%）；这些 64 端 / batch 64 配置每客户端每轮仅 1 个优化步，因此每次跳步同时表现为该轮 1 个 zero-update 客户端（zero_update_clients=523 = 跳步数，共 304 个客户端-轮；无“无跳步却 zero-update”的情况），按用户决定接受；全部记为 `completed`。N1 平均最终 acc **71.36%**（α=1 **80.30%** vs α=0.1 **62.42%**），N4 平均 **77.42%**（60/40 **77.53%** vs 70/30 **77.30%**）；N4 中 `ffa_lora` 最高（83.09%），`splitfed_v1_randtopk_1` 最低（63.36%）。

## 0. 批次说明

- N1（DomainNet-10 K64，标签偏斜 α=1/0.1，FFA-LoRA、RandTopK-10）与 N4（DomainNet-10 K64，数量偏斜 60/40、70/30，fedit、FFA-LoRA、RandTopK-10、RandTopK-1）原为 `needs_partition_adapter`，本次实现 `clients: manifest` 适配后转为 `native` 并运行。
- N1/N4 共 36 项（N1 12、N4 24），全部 64 客户端、batch 64、60 轮；种子 1–3；分区种子 5101–5103（N1）/5401–5403（N4）；重复编号 1–3。
- 与 X1–X4 一致，N1/N4 启用 pooled 资源缓存；36 份 YAML 已从 `icdcs27` 无缓存 general 片段切换到 `icdcs27_ext_v1/sections/general/`（见 commit `4f9dccf3`），`tasks.csv` 登记了启用缓存后的指纹；启动器 `CachedExperiment.prepare` 生成的副本指纹与 `tasks.csv` 一致。
- 本次未修改 X1–X4 的 54 项结果（`results/icdcs27_ext_v1/cache_pooled_20261220/` 修订 2）、未运行 N2/N3/X5/X6（仍 66 项未适配）。
- 运行命令：`G:\DshOutput\run_ext_v1_n1n4.py --only N1-001 N4-001 N4-004 --lanes 3`（19:00:29–19:22:28），随后 `--resume --lanes 4`（19:23:14–22:14）。

## 1. 范围与配置

| 组 | 设置 | 运行 | 方法（入口） | 布局 / 分区键 |
|---|---|---:|---|---|
| N1 | DomainNet-10 K64 B64；标签偏斜 Dirichlet α=1 与 α=0.1；60 轮；种子 1–3 | 12 | ffa_lora（`sfl.fl_baseline.entry`）；splitfed_v1_randtopk_10（`sfl.vision.entry`） | `N1-a1` `/` `N1-a01`；5101–5103，重复 1–3 |
| N4 | DomainNet-10 K64 B64；数量偏斜 60/40 与 70/30（每域 8 高 + 8 低客户端）；60 轮；种子 1–3 | 24 | fedit、ffa_lora（`sfl.fl_baseline.entry`）；splitfed_v1_randtopk_10、splitfed_v1_randtopk_1（`sfl.vision.entry`） | `N4-60` `/` `N4-70`；5401–5403，重复 1–3 |

- 数据版本：恢复后的官方 original-numbered DomainNet-10；评估集 1,774（clipart 374 / painting 446 / real 480 / sketch 474），与 X2 相同；训练集 2,660（clipart 560 / painting 671 / real 720 / sketch 709）。
- 缓存：`algorithm: auto`、`model_mode: pooled`、`data_mode: existing`、`fallback: error`、`prefetch: false`。

## 2. 数据与分区适配

- **数据恢复**：`clipart` 48,833、`painting` 75,759 来自官方 cleaned groundtruth 原编号归档（345 类、保留官方重复），`real` 175,327、`sketch` 70,386 未动；恢复记录见 `docs/flex_domainnet_data_recovery_2026-12-20_zh.md`。
- **配额清单**：`src/test/icdcs27_ext_v1/partitions/domainnet_quotas.csv`，SHA-256 `91420b2cd2dfc37a30ad53cc95ecfa1b656f31051a357441bfe680bbfaadf261`；4 个布局 × 3 个分区种子/重复 × 64 客户端 = 768 行。
- **适配器**：`src/flex/ml_data_loader/camera_partition.py`，在 `CameraImageSet.capture` 的 `clients: manifest` 分支调用；`DatasetLoader_CameraImages.DATASET_KEYS` 透传分区字段。
  1. 校验清单 SHA-256，按 `assignment_filter`（layout、partition_seed、replicate）选出 64 行；每域 16 客户端，客户端 ID 必须等于基础 `per_domain` 命名（如 `client.clipart.01`…`16`）。
  2. 校验每客户端 `n_train` 等于逐类配额之和；各域/类配额总数等于恢复数据实际训练样本数；总量等于 `expected_train_count: 2660`；N1 校验同域客户端容量相等（±1），N4 校验高配额组占比等于 `high_group_fraction`（±0.005）。
  3. 每个（域，类）训练单元按 `sha256(within_class_key)`（UTF-8、不附加换行）升序排列；`within_class_key = icdcs27_ext_v1|{replicate}|{domain}|{class}|{canonical_sample_id}`，本实现中 `canonical_sample_id` 为目录样本 ID `<domain>/<class>/<file>`。按客户端字典序依次切取整数配额；验证/测试行保持基础 `per_domain` 归属，评估 ID 不变。
  4. 分区摘要（清单 SHA、过滤键、策略、分配摘要、排序/键定义）与训练输入摘要（训练样本 ID、标签、客户端）加入图像缓存键与内存键；本轮 12 个数据集配置得到 12 个互异缓存键，不同分区不共享缓存。
- **验证**：新增合成测试 `src/test/sfl/common/tests/test_camera_manifest_partition.py`（配额切分、SHA-256 排序切取、缓存隔离、坏校验和/空过滤/缺字段拒绝），与 `test_icdcs_splits.py` 合计 8 项通过；12 个真实数据集配置全部通过静态校验（配额逐类/逐端一致、评估 1,774、12 个唯一缓存键）；真实数据 capture 检查 N1-001 配置得到 64 客户端、2,660/1,774、逐类配额 0 失配。
- **配置指纹**：N1/N4 36 份 YAML 已切换 general 片段并登记缓存版 `config_sha256`；全部 156 个配置指纹复核通过，`CachedExperiment` 对 N1/N4 36 项支持检查通过。

## 3. 执行与验收

- 运行窗口：2026-12-20T19:00:29+08:00 → 2026-12-20T22:14:53+08:00；smoke 3 路 **N4-001**（fedit 60/40 seed1）、**N1-001**（ffa α=1 seed1）、**N4-004**（splitfed RandTopK-1 60/40 seed1），随后 33 项 4 路 `--resume`。
- 36/36 完成 60 轮、`config_sha256` 与 `tasks.csv` 一致、`cache_mode=pooled`、无 fallback/预取、无 traceback、无 OOM；`zero_update_clients ≤` 跳步数且无跳步时无 zero-update。
- **分区验收**：36/36 首条 JSONL 的 `samples.clients` 为 64 节点 → 64 个清单客户端、`samples.train_counts` 与清单 `n_train` 完全一致（合计 2,660）、清单 SHA-256 一致、评估 ID 1,774 且全为原编号名（分布 374/446/480/474）。
- **AMP 跳步接受**：详见第 5 节；本批没有严格通过项（36/36 都出现至少 1 次跳步），全部为 `accepted_amp_skip`，与 X1/X2 类似（64 端 batch 64 每端每轮仅 1 步）。
- **GPU 看门狗**：批次窗口 2026-12-20 19:00–2026-12-20 22:14 共 1159 条样本全为 `OK`；最高温度 53.02 °C、最高功耗 238.4 W（限值 550 W）、最高显存 23804 MB、最高利用率 92%；无温度/功耗节流标记，无 OOM。

## 4. 结果

### 4.1 汇总

| 组 | 运行 | 严格通过 | 接受 AMP 跳步 | 跳步 / 计划步数 | 跳步占比 | zero-update 客户端 | zero 轮次 | 平均最终 acc | 范围 | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| N1 | 12 | 0 | 12 | 189/46440 | 0.407% | 189 | 104 | **71.36%** | 54.96%–82.98% | 19.9 min |
| N4 | 24 | 0 | 24 | 334/92880 | 0.3596% | 334 | 200 | **77.42%** | 60.32%–83.77% | 20.2 min |
| **合计** | **36** | **0** | **36** | **523/139320** | **0.3754%** | **523** | **304** | — | — | — |

### 4.2 按条件与方法

| 条件 | 运行 | 方法 | 平均最终 acc | 范围 | clipart | painting | real | sketch | 跳步 / 计划 | zero 轮次 | 平均耗时 |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `alpha_1` | 6 | ffa_lora, splitfed_v1_randtopk_10 | **80.30%** | 77.79%–82.98% | 73.57% | 83.11% | 88.19% | 74.96% | 59/23220 | 42 | 19.2 min |
| `alpha_0_1` | 6 | ffa_lora, splitfed_v1_randtopk_10 | **62.42%** | 54.96%–71.36% | 55.53% | 64.54% | 72.60% | 55.56% | 130/23220 | 62 | 20.6 min |
| `share_60_40` | 12 | fedit, ffa_lora, splitfed_v1_randtopk_1, splitfed_v1_randtopk_10 | **77.53%** | 62.97%–83.77% | 72.62% | 79.41% | 85.07% | 72.01% | 150/46440 | 85 | 20.1 min |
| `share_70_30` | 12 | fedit, ffa_lora, splitfed_v1_randtopk_1, splitfed_v1_randtopk_10 | **77.30%** | 60.32%–83.48% | 71.70% | 79.71% | 85.68% | 70.97% | 184/46440 | 115 | 20.4 min |

| 组:条件:方法 | 运行 | 平均最终 acc | 范围 | 跳步 / 计划 | zero 轮次 | 平均耗时 |
|---|---:|---:|---|---:|---:|---:|
| `N1:alpha_0_1:ffa_lora` | 3 | **57.12%** | 54.96%–60.26% | 114/11520 | 50 | 28.5 min |
| `N1:alpha_0_1:splitfed_v1_randtopk_10` | 3 | **67.72%** | 64.04%–71.36% | 16/11700 | 12 | 12.6 min |
| `N1:alpha_1:ffa_lora` | 3 | **81.40%** | 80.05%–82.98% | 43/11520 | 28 | 26.2 min |
| `N1:alpha_1:splitfed_v1_randtopk_10` | 3 | **79.20%** | 77.79%–80.67% | 16/11700 | 14 | 12.3 min |
| `N4:share_60_40:fedit` | 3 | **82.34%** | 81.79%–82.69% | 83/11520 | 34 | 27.1 min |
| `N4:share_60_40:ffa_lora` | 3 | **83.13%** | 82.53%–83.77% | 38/11520 | 29 | 28.8 min |
| `N4:share_60_40:splitfed_v1_randtopk_1` | 3 | **63.96%** | 62.97%–64.66% | 14/11700 | 10 | 11.7 min |
| `N4:share_60_40:splitfed_v1_randtopk_10` | 3 | **80.70%** | 80.27%–81.06% | 15/11700 | 12 | 12.6 min |
| `N4:share_70_30:fedit` | 3 | **81.94%** | 81.51%–82.24% | 97/11520 | 52 | 29.3 min |
| `N4:share_70_30:ffa_lora` | 3 | **83.05%** | 82.58%–83.48% | 55/11520 | 37 | 28.8 min |
| `N4:share_70_30:splitfed_v1_randtopk_1` | 3 | **62.76%** | 60.32%–66.07% | 15/11700 | 13 | 10.9 min |
| `N4:share_70_30:splitfed_v1_randtopk_10` | 3 | **81.45%** | 81.17%–81.74% | 17/11700 | 13 | 12.8 min |

分域均值（最终轮）：

| 组 / 条件 | clipart | painting | real | sketch |
|---|---:|---:|---:|---:|
| N1 全组 | 64.55% | 73.82% | 80.40% | 65.26% |
| N4 全组 | 72.16% | 79.56% | 85.37% | 71.49% |
| `alpha_1` | 73.57% | 83.11% | 88.19% | 74.96% |
| `alpha_0_1` | 55.53% | 64.54% | 72.60% | 55.56% |
| `share_60_40` | 72.62% | 79.41% | 85.07% | 72.01% |
| `share_70_30` | 71.70% | 79.71% | 85.68% | 70.97% |

### 4.3 条件效应（同方法同种子配对）

- N1：6 对同方法同种子配对中，`alpha_0_1` 相对 `alpha_1` 平均变化 **-17.88 pp**（逐对 -26.83, -19.79, -26.21, -7.78, -13.75, -12.91）。
- N4：12 对同方法同种子配对中，`share_70_30` 相对 `share_60_40` 平均变化 **-0.23 pp**（逐对 -0.45, +0.28, -1.01, -0.28, +0.06, +0.00, +1.41, -2.65, -2.37, +0.68, +0.11, +1.47）。
- 解读：**标签偏斜 α=0.1 的代价很大**（平均 −17.88 pp）：ffa 从 81.40% 降至 57.12%（−24.28 pp），splitfed 从 79.20% 降至 67.72%（−11.48 pp）；splitfed 对极端标签偏斜明显更鲁棒。**数量偏斜 60/40→70/30 的平均差仅 −0.23 pp**（12 对，逐对 −2.65 至 +1.47 pp），小于训练种子/分区波动，在本设置下未观察到一致的额外下降。上述为 3 种子、每条件 6–12 对的描述性结果，未做显著性检验。

### 4.4 方法对比

- N1：`ffa_lora` 均值 69.26%；`splitfed_v1_randtopk_10` 均值 73.46%（α=1 时 ffa 81.40% 略高于 splitfed 79.20%；α=0.1 时 splitfed 67.72% 明显高于 ffa 57.12%）。
- N4：`fedit` 82.14%；`ffa_lora` 83.09%；`splitfed_v1_randtopk_1` 63.36%；`splitfed_v1_randtopk_10` 81.08%。
- N4 中 `ffa_lora` > `fedit` ≈ `splitfed_v1_randtopk_10` > `splitfed_v1_randtopk_1`：`ffa_lora` 83.09%、`fedit` 82.14%、`randtopk_10` 81.08%，而每轮仅 1% 客户端参与的 `randtopk_1` 仅 63.36%，在两种数量偏斜条件下都明显偏低；`randtopk_10` 与 fedit 相差约 1 pp，接近种子波动。

### 4.5 逐任务结果

最终轮 accuracy（完整精度、loss、哈希见 `summary.csv`；逐轮见 `rounds.csv`）。

**N1**

| Run | 方法 | 条件 | 种子 | 布局 | Overall | clipart | painting | real | sketch | 跳步 | zero 轮次 | 耗时 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N1-001 | ffa_lora | alpha_1 | 1 | N1-a1 | **82.98%** | 75.67% | 85.43% | 92.29% | 77.00% | 14/3840 | 9 | 21.2 min |
| N1-002 | splitfed_v1_randtopk_10 | alpha_1 | 1 | N1-a1 | **79.14%** | 74.87% | 82.74% | 83.75% | 74.47% | 4/3900 | 3 | 12.1 min |
| N1-007 | ffa_lora | alpha_0_1 | 1 | N1-a01 | **56.14%** | 55.35% | 56.50% | 65.21% | 47.26% | 39/3840 | 20 | 29.4 min |
| N1-008 | splitfed_v1_randtopk_10 | alpha_0_1 | 1 | N1-a01 | **71.36%** | 66.58% | 71.97% | 80.21% | 65.61% | 5/3900 | 3 | 12.6 min |
| N1-003 | ffa_lora | alpha_1 | 2 | N1-a1 | **80.05%** | 72.73% | 84.30% | 90.62% | 71.10% | 10/3840 | 9 | 28.4 min |
| N1-004 | splitfed_v1_randtopk_10 | alpha_1 | 2 | N1-a1 | **77.79%** | 72.99% | 78.92% | 83.12% | 75.11% | 6/3900 | 5 | 12.4 min |
| N1-009 | ffa_lora | alpha_0_1 | 2 | N1-a01 | **60.26%** | 50.00% | 63.00% | 72.50% | 53.38% | 35/3840 | 14 | 27.9 min |
| N1-010 | splitfed_v1_randtopk_10 | alpha_0_1 | 2 | N1-a01 | **64.04%** | 55.35% | 65.25% | 74.79% | 58.86% | 6/3900 | 5 | 12.5 min |
| N1-005 | ffa_lora | alpha_1 | 3 | N1-a1 | **81.17%** | 73.80% | 85.43% | 91.25% | 72.78% | 19/3840 | 10 | 28.9 min |
| N1-006 | splitfed_v1_randtopk_10 | alpha_1 | 3 | N1-a1 | **80.67%** | 71.39% | 81.84% | 88.12% | 79.32% | 6/3900 | 6 | 12.5 min |
| N1-011 | ffa_lora | alpha_0_1 | 3 | N1-a01 | **54.96%** | 49.73% | 58.30% | 64.79% | 45.99% | 40/3840 | 16 | 28.3 min |
| N1-012 | splitfed_v1_randtopk_10 | alpha_0_1 | 3 | N1-a01 | **67.76%** | 56.15% | 72.20% | 78.12% | 62.24% | 5/3900 | 4 | 12.6 min |

**N4**

| Run | 方法 | 条件 | 种子 | 布局 | Overall | clipart | painting | real | sketch | 跳步 | zero 轮次 | 耗时 |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| N4-001 | fedit | share_60_40 | 1 | N4-60 | **82.69%** | 75.67% | 87.89% | 90.62% | 75.32% | 15/3840 | 12 | 22.0 min |
| N4-002 | ffa_lora | share_60_40 | 1 | N4-60 | **83.77%** | 74.87% | 88.12% | 92.29% | 78.06% | 13/3840 | 9 | 28.9 min |
| N4-003 | splitfed_v1_randtopk_10 | share_60_40 | 1 | N4-60 | **80.78%** | 81.82% | 79.60% | 87.29% | 74.47% | 4/3900 | 3 | 12.5 min |
| N4-004 | splitfed_v1_randtopk_1 | share_60_40 | 1 | N4-60 | **64.66%** | 58.29% | 62.33% | 71.46% | 64.98% | 6/3900 | 3 | 9.7 min |
| N4-013 | fedit | share_70_30 | 1 | N4-70 | **82.24%** | 78.07% | 85.20% | 90.62% | 74.26% | 34/3840 | 13 | 29.9 min |
| N4-014 | ffa_lora | share_70_30 | 1 | N4-70 | **83.48%** | 74.87% | 88.34% | 92.08% | 77.00% | 15/3840 | 8 | 28.4 min |
| N4-015 | splitfed_v1_randtopk_10 | share_70_30 | 1 | N4-70 | **81.45%** | 81.28% | 80.27% | 88.33% | 75.74% | 5/3900 | 4 | 12.7 min |
| N4-016 | splitfed_v1_randtopk_1 | share_70_30 | 1 | N4-70 | **66.07%** | 58.29% | 66.59% | 74.79% | 62.87% | 4/3900 | 4 | 12.5 min |
| N4-005 | fedit | share_60_40 | 2 | N4-60 | **81.79%** | 79.41% | 84.08% | 90.42% | 72.78% | 48/3840 | 9 | 30.3 min |
| N4-006 | ffa_lora | share_60_40 | 2 | N4-60 | **82.53%** | 75.40% | 87.44% | 91.67% | 74.26% | 13/3840 | 10 | 29.4 min |
| N4-007 | splitfed_v1_randtopk_10 | share_60_40 | 2 | N4-60 | **81.06%** | 77.81% | 81.61% | 87.08% | 77.00% | 6/3900 | 5 | 12.7 min |
| N4-008 | splitfed_v1_randtopk_1 | share_60_40 | 2 | N4-60 | **62.97%** | 56.68% | 62.78% | 71.67% | 59.28% | 4/3900 | 3 | 12.7 min |
| N4-017 | fedit | share_70_30 | 2 | N4-70 | **82.07%** | 71.93% | 86.10% | 90.62% | 77.64% | 36/3840 | 21 | 29.5 min |
| N4-018 | ffa_lora | share_70_30 | 2 | N4-70 | **82.58%** | 75.40% | 87.44% | 91.67% | 74.47% | 22/3840 | 13 | 28.8 min |
| N4-019 | splitfed_v1_randtopk_10 | share_70_30 | 2 | N4-70 | **81.17%** | 78.88% | 82.96% | 88.12% | 74.26% | 6/3900 | 4 | 12.8 min |
| N4-020 | splitfed_v1_randtopk_1 | share_70_30 | 2 | N4-70 | **60.32%** | 53.21% | 58.30% | 72.71% | 55.27% | 5/3900 | 4 | 11.8 min |
| N4-009 | fedit | share_60_40 | 3 | N4-60 | **82.53%** | 79.41% | 85.65% | 90.00% | 74.47% | 20/3840 | 13 | 29.1 min |
| N4-010 | ffa_lora | share_60_40 | 3 | N4-60 | **83.09%** | 76.47% | 88.34% | 91.25% | 75.11% | 12/3840 | 10 | 27.9 min |
| N4-011 | splitfed_v1_randtopk_10 | share_60_40 | 3 | N4-60 | **80.27%** | 75.67% | 80.72% | 85.00% | 78.69% | 5/3900 | 4 | 12.7 min |
| N4-012 | splitfed_v1_randtopk_1 | share_60_40 | 3 | N4-60 | **64.26%** | 59.89% | 64.35% | 72.08% | 59.70% | 4/3900 | 4 | 12.8 min |
| N4-021 | fedit | share_70_30 | 3 | N4-70 | **81.51%** | 75.67% | 86.10% | 90.83% | 72.36% | 27/3840 | 18 | 28.3 min |
| N4-022 | ffa_lora | share_70_30 | 3 | N4-70 | **83.09%** | 76.47% | 88.56% | 91.46% | 74.68% | 18/3840 | 16 | 29.3 min |
| N4-023 | splitfed_v1_randtopk_10 | share_70_30 | 3 | N4-70 | **81.74%** | 79.41% | 84.98% | 87.50% | 74.68% | 6/3900 | 5 | 12.8 min |
| N4-024 | splitfed_v1_randtopk_1 | share_70_30 | 3 | N4-70 | **61.89%** | 56.95% | 61.66% | 69.38% | 58.44% | 6/3900 | 5 | 8.4 min |

### 4.6 与 X2 的参照（谨慎对比）

X2 为 clean、16/32 客户端、恢复数据上的 12 项（见 `docs/flex_ext_v1_cache_54_experiment_report_2026-12-20_zh.md` 修订 2）：

| 方法 | 运行 | 平均最终 acc | clipart | painting | real | sketch |
|---|---:|---:|---:|---:|---:|---:|
| ffa_lora | 6 | 86.04% | 81.42% | 89.50% | 92.50% | 79.89% |
| splitfed_v1_randtopk_10 | 6 | 82.39% | 83.11% | 81.95% | 87.81% | 76.76% |

- 本批 N1/N4 为 64 客户端且含标签/数量偏斜，客户端数与数据分布均与 X2 不同，不能把差值直接归因于偏斜；X2 仅作同数据、同缓存、同评估集的参照。N1 α=1 FFA（81.40%）与 X2 FFA（16/32 端，86.04%）的差距同时包含客户端数（64 vs 16/32）与训练集划分/负载差异；N4 FFA（83.09%）接近 X2 splitfed（82.39%），低于 X2 FFA。

## 5. AMP 跳步与 zero-update 客户端（已接受）

- 判定：`optimizer_steps.completed < planned`；原因与 X1/X2 相同，为 FP16 `GradScaler` 遇到非有限梯度按设计跳过 `optimizer.step()`。
- 本批合计跳步 **523/139320（0.3754%）**，涉及 36 项运行；所有 36 项 `zero_update_clients == amp_skipped_steps`，共 523 个客户端-轮（每项 4–48 个）。
- 原因：N1/N4 的 batch_size=64，而每个客户端训练样本为 35–63（N1 每域 35–45；N4 低容量端 27/36 等、高容量端最高 63），因此每客户端每轮只有 1 个 batch、1 个优化步；该步被跳过后该客户端本轮不产生更新，RoundWriter 同时记为 1 个跳步和 1 个 zero-update 客户端。逐轮检查无“zero>0 且 skipped=0”或“zero>skipped”的轮次，故不是聚合/缓存/数据错误。
- 跳步分布通常集中在早期高 loss 轮（如 N4-004：第 1 轮 4 个、第 2 轮 1 个、第 27 轮 1 个；N1-001：第 2/7/20/21/24/25/30/31/35 轮，共 14 个），后续偶发 1–2 个；未出现 NaN 或损失发散。
- 按用户 2026-12-20 决定接受 AMP 跳步（X1–X4 同样处理）。若需严格优化步数对齐，可在后续用 BF16/FP32 重跑本批 36 项；当前结果无需重跑。

## 6. 缓存与完整性

- 36/36：60 轮（round 1..60）、首条 `config_sha256` 与 `tasks.csv` 一致、`cache.mode=pooled`、无 fallback、预取关闭、指标有限、无 traceback；评估 ID 1,774 且分布 374/446/480/474。
- 分区：36/36 `samples.clients`（64 节点→64 客户端）与 `samples.train_counts` 逐端等于清单 `n_train`；清单 SHA-256 校验通过；N1/N4 的 12 个数据集配置得到 12 个唯一图像缓存键。
- 图像缓存：`chatgpt_output/icdcs27_ext_v1/cache/camera/domainnet10/64_clients_*` 共 12 个目录、12 个 `domainnet10_<key>.pt`（各 637 MB，共约 7.6 GB）；12 个键见 `manifest.json`。X2 的 16/32 客户端缓存、office_home 缓存与 uploads 未改动。
- 模型池：`created=1`、`hits=3,839`/运行（64 客户端 × 60 轮 = 3,840 次访问，首次创建后命中其余 3,839 次）；`zero_update_clients` 不影响缓存计数。
- 数据/评估完整性：与恢复验证一致（评估 1,774 全原编号、0 哈希名；训练 2,660；恢复过程见数据恢复报告）；本轮只读使用恢复后的 `.dataset/domainnet`，未改动数据。

## 7. 运行期记录的问题

- **AMP/GradScaler 跳步（已接受）**：本批 64 端 / batch 64 配置每客户端每轮仅 1 个优化步，跳步与 zero-update 客户端一一对应（zero_update_clients == amp_skipped_steps，未见无跳步的 zero-update）；详见第 5 节。
- **N1/N4 配置缓存化**：原 36 份 YAML 引用 `icdcs27/sections/general`（无 resource_cache 字段）；本次改为引用 `icdcs27_ext_v1/sections/general`（pooled 缓存）并在 `tasks.csv` 登记缓存版 `config_sha256`（commit `4f9dccf3`）。未启用缓存时原始指纹仍可通过旧配置复现。
- `cached_experiment.py` 自动输出目录存在 `HHMMSS_%f` 冲突风险；本批改用确定性任务目录（`flex_cache_n1n4_20261220/<task_id>`），不影响结果。
- 结果 JSONL 的 `config_sha256` 仅出现在首条记录；汇总与验收均以首条 + `tasks.csv` 为准。
- `torch.cuda.amp.GradScaler` 弃用 `FutureWarning`（`training_utils.py:151`），不影响训练。
- 本轮只读使用恢复后的 `.dataset/domainnet`；旧（恢复前）本机输出/缓存与 N1/N4 无关。
- `splitfed_v1_randtopk_1`（1% 客户端参与）在 N4 两种条件下均显著偏低（见 4.4），属于方法设置效果而非运行错误；`randtopk_10` 正常。

## 8. 产物清单

- 代码（commit `7c820157` + `4f9dccf3`，均已推送）：`src/flex/ml_data_loader/camera_partition.py`、`camera_image_set.py`、`loader/_dataset_loader_camera_images.py`、`src/test/sfl/common/tests/test_camera_manifest_partition.py`、N1/N4 36 份 YAML、`tasks.csv`（N1/N4 → native，90 native / 66 未适配）、`src/test/icdcs27_ext_v1/README.md`。
- 结果包（本批新增，未改动 X1–X4 包）：`results/icdcs27_ext_v1/n1n4_cache_pooled_20261220/`（`summary.csv`、`rounds.csv`、`raw_csvs/`、`raw_jsonl/`、`manifest.json`、`tasks.csv`、`configs.txt`、`scripts/`、`validation/`、`analysis.txt`、`README.md`）。
- 本报告：`docs/flex_ext_v1_n1_n4_experiment_report_2026-12-20_zh.md`。
- 运行记录：`G:\DshOutput\n1n4_state.json`、`n1n4_task_map.csv`、`n1n4_status.txt`、`n1n4_logs/`；原始输出 `G:\Dev\chatgpt_output\flex_cache_n1n4_20261220/`；脚本 `run_ext_v1_n1n4.py`、`run_one_n1n4_task.py`、`build_n1n4_bundle.py`、`analyze_n1n4.py`、`enable_cache_n1n4.py`、`precheck_n1n4_manifest.py`。
- 数据恢复：`docs/flex_domainnet_data_recovery_2026-12-20_zh.md`、`G:\DshOutput\domainnet_recovery_20261220\`。

## 9. 复现与后续

```powershell
cd G:\Dev\flex-src   # commit 4f9dccf3（含 7c820157），恢复后的 .dataset/domainnet
# 单任务（自动按任务表语义准备并运行；smoke 用）
& 'G:\PythonEnv\envs\flex_env\python.exe' -B -u G:\DshOutput\run_ext_v1_n1n4.py --lanes 3 --only N1-001 N4-001 N4-004
# 其余任务（driver 自动续跑/重试中断）
& 'G:\PythonEnv\envs\flex_env\python.exe' -B -u G:\DshOutput\run_ext_v1_n1n4.py --resume --lanes 4
# 汇总（需先有完整输出）
& 'G:\PythonEnv\envs\flex_env\python.exe' -B G:\DshOutput\build_n1n4_bundle.py
& 'G:\PythonEnv\envs\flex_env\python.exe' -B G:\DshOutput\analyze_n1n4.py
```

后续：

- N2（Office-Home 逐图损坏，24 项）、N3（CCT-20 序列混合，12 项）、X5（ExDark，18 项）、X6（GoEmotions，12 项）仍需各自适配，尚未运行；`tasks.csv` 中 66 行保持 `needs_*`。
- 如需与均衡 64 端基线比较，可补一套 DomainNet-10 K64 B64 clean 的 FFA/fedit/splitfed 配置（当前仅有 X2 的 16/32 端）。
- 如需严格优化步数对齐，可用 BF16/FP32 重跑本批；当前结果按 AMP 接受口径有效。
- 每种（布局 × 方法）有 3 个训练种子（同时对应不同模型初始化、数据顺序与分区种子，并非同一分区的多种子重复）；样本量较小，条件对比为描述性结果。后续可固定分区种子、增加训练种子以估计方差。


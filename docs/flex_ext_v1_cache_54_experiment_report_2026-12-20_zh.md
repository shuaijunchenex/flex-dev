# ICDCS 2027 扩展批次 X1–X4 资源缓存实验报告（54 项，2026-12-20；修订 2）

> 归档路径更新　本文保留当时的版本、路径和运行命令。结果包现位于 [ICDCS27 归档](../src/test/icdcs27/results/archives/)，任务 ID 见[统一登记表](../src/test/icdcs27/tasks.csv)。

- 日期：2026-12-20（修订 2：X2 在恢复后的官方原编号 DomainNet 上重跑；修订 1 commit `bcb7c8df` 的 X2 行作废）
- 测试对象：`08ad49b3`（`Enable pooled resource caching for 54 native ICDCS 2027 extension experiments`），工作树 `G:\Dev\flex-cache-validation`（detached @ 08ad49b3）
- 环境：NVIDIA GeForce RTX 5090（32 GB 单卡）、torch 2.7.1+cu128、CUDA 12.8、Python 3.10.22；3 路并行（每路 4 线程、单进程/任务）
- 数据与结果包：**`results/icdcs27_ext_v1/cache_pooled_20261220/`**（修订 2：54 行汇总、3,240 行逐轮指标、54 原始 CSV、54 压缩 JSONL、manifest、脚本；见该目录 `README.md`）
- 结论：**54/54 完成**（60 轮齐全、指纹与缓存模式全部正确、无中断/无泄漏/无 fallback/无 OOM）。其中 **16 个严格通过**，**38 个带 FP16 AMP 跳步**（合计 **1,853/307,800 步，0.602%**），按用户决定接受，全部记为 `status=completed`。**X2 12 项已在恢复后的正确 DomainNet 数据上重跑，平均最终 acc 84.22%（旧错误数据版本为 47.11%，已作废）**；X1/X3/X4 42 项保持修订 1 的结果。

## 0. 修订记录（Erratum）

- **修订 1（commit `bcb7c8df`，13:57）的问题**：X2 12 行所用的本机 `.dataset/domainnet` 中，`clipart` 与 `painting` 的类别标签在 2026-12-14 重建时被错配——当时下载的是 original/VisDA 2019 Challenge 的哈希名归档（`clipart/{train,test}/trunkNN/<md5>.jpg`），`reorg_domainnet.py` 却把按 trunk 排序的 challenge 路径清单与按类别排序的 ICCV19 groundtruth 清单**按行号**配对，导致标签随机错位（如萨克斯图被放进 `clipart/airplane`）。`real`/`sketch` 未动，仍为正确原始数据。
  - 修订 1 的 X2 成绩无效：平均最终 acc **47.11%**，其中 clipart 均值 **9.87%**（8.82–10.96%）、painting 均值 **10.07%**（7.40–11.88%），约等于 10 类随机；real（86.60%）、sketch（71.34%）也因训练标签污染而低于正常。旧批次（`rtx_5080_01`，12-14）同配置 DomainNet 成绩为 67.23–88.24%。
- **修复（12-20 15:01–15:44）**：从官方 cleaned groundtruth 归档（`groundtruth/clipart.zip`、`groundtruth/painting.zip`）恢复完整原编号目录：clipart **48,833**、painting **75,759** 张，345 类，`<domain>/<class>/<domain>_<class序号3位>_<序号6位>.jpg`；**全量保留、官方重复图片未去重**（clipart 603 组/1,292 文件；painting 3,200 组/6,454 文件）；`real`（175,327）、`sketch`（70,386）未动。静态核对：文件名集合 == ICCV19 原编号 gt 集合、类别/标签/序号 0 不一致；内容 MD5 多重集与旧哈希文件完全相等；恢复后评估样本数为 clipart 374 / painting 446 / real 480 / sketch 474 = **1,774**，与旧批次一致（旧配置与 ext_v1 相同：`split: cell, split_seed: 0, limit: 120`；若用 cleaned 标注过滤集，clipart 会变成 370，与旧计数 374 不符，反证旧批次用的是完整原图集）。恢复后评估 ID 与旧坏数据 X2 记录重叠 954 个（real 480 + sketch 474），clipart/painting 820 个由哈希名恢复为原编号名；同时导出 1,774 个评估 ID 供旧批次逐 ID 外部核对（预期 1,774/1,774）。
  - 恢复校验、交叉表与备份：`G:\DshOutput\domainnet_recovery_20261220\`（`recovery_report.md`、`validation\`）；原错误数据保留在 `bad_original_20261214\`。
- **缓存迁移**：清理旧 key `57500954ba6d45f5` 的 20 个 `domainnet10_*.pt`（13.35 GB），重跑时以恢复数据重建 key **`50e5cf92c2cec5ce`** 的 2 个 camera 缓存（16/32 clients，各 637 MB）；office_home 与 uploads 缓存未动。
- **X2 重跑（12-20 16:02:06–16:48:52）**：`X2-001` smoke（16:02:06–16:09:08）+ `X2-002..X2-012` 3 路（16:09:51–16:48:52）；12/12 完成 60 轮、指纹一致、`cache=pooled`、`zero_update_clients=0`；AMP 跳步 **206/40,680（0.5064%）**；平均最终 acc **84.22%**（81.85–86.87%），分域均值 **clipart 82.26% / painting 85.72% / real 90.16% / sketch 78.32%**。
- **总计**：严格通过 16、接受 AMP 跳步 38；跳步 **1,853/307,800（0.6020%）**。X1/X3/X4 42 项与修订 1 完全相同。修订 1 的 X2 原始文件保留在 git 历史 `bcb7c8df` 与本机备份；结果包中 X2 行/原始文件已替换为本次重跑。
- 相关验收 `07_real_domain`（6 案例 ×3 模式）已在恢复数据上重跑；旧验收运行 `011046_323003` 的 DomainNet 数值来自错误数据，已由新运行取代，详见 `docs/flex_resource_cache_gpu_validation_report_2026-12-20_zh.md` 修订 2。

## 1. 范围与配置

- 范围：`src/test/icdcs27_ext_v1/tasks.csv` 中 `readiness=native` 的 **54** 项（X1 12、X2 12、X3 12、X4 18）；其余 102 项（N1–N4、X5、X6）未适配、未运行。
- 方法：X1 Office-Home K64 B12 / K128 B6：`fedit` + `splitfed_v1_randtopk_10`；X2 DomainNet-10 K16/K32：`ffa_lora` + `splitfed_v1_randtopk_10`；X3 Office-Home Noise 1/3 与 X4 Lowlight/Blur/Pixelate 5：`frozen_feature_upload_cut_5` + `raw_image_upload_webp_128`（各 3 seeds）。
- 数据版本：X1/X3/X4 = Office-Home（未变）；X2 = 恢复后的官方 original-numbered DomainNet（`real`/`sketch` 原数据，`clipart`/`painting` 官方 cleaned 归档恢复的完整原编号目录）。
- 缓存配置（`08ad49b3` 默认）：`algorithm: auto`、`model_mode: pooled`、`data_mode: existing`、`fallback: error`、`prefetch: false`；X3/X4 沿用原上传磁盘缓存。每个任务副本 `config_sha256` 与 `tasks.csv` 一致（54/54）。
- 运行：`G:\DshOutput\run_ext_v1.py --resume --lanes 3`（阶段 1，54 项，05:11:26→08:41:36）；X2 重跑用 `run_ext_v1_restored.py`：`--only X2-001`（16:02:06–16:09:08）再 `--resume --lanes 3 --only X2-002 … X2-012`（16:09:51–16:48:52）。任务累计 **10.25 h**（均值 11.4 min，中位 5.5 min，最长 62.1 min = `X1-009`）；X2 累计 116.3 min，均值 9.7 min（5.2–15.4 min）。

## 2. 结果汇总

| 组 | 运行 | 严格通过 | 接受 AMP 跳步 | 跳步任务 | 跳步 / 计划步数 | 跳步占比 | 平均最终 acc | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X1 | 12 | 0 | 12 | 12 | 1,626 / 207,720 | 0.7828% | 49.03% | 34.4 min |
| X2（重跑） | 12 | 0 | 12 | 12 | 206 / 40,680 | 0.5064% | **84.22%** | 9.7 min |
| X3 | 12 | 7 | 5 | 5 | 5 / 23,760 | 0.0210% | 48.37% | 2.9 min |
| X4 | 18 | 9 | 9 | 9 | 16 / 35,640 | 0.0449% | 33.46% | 2.9 min |
| **合计** | **54** | **16** | **38** | **38** | **1,853 / 307,800** | **0.6020%** | — | — |

- 严格通过（16）：X3 6 个 frozen + `X3-010`（raw）、X4 9 个 frozen（`X3-001/003/005/007/009/011`、`X3-010`、`X4-001/003/005/007/009/011/013/015/017`）。
- 接受 AMP 跳步（38）：X1 全 12、X2 重跑全 12、X3 raw 5（`X3-002/004/006/008/012`）、X4 raw 9（`X4-002/004/006/008/010/012/014/016/018`）。
- X2 旧（修订 1，错误数据）→新对照：平均 acc **47.11% → 84.22%**；clipart 均值 9.87%→82.26%；painting 10.07%→85.72%；real 86.60%→90.16%；sketch 71.34%→78.32%；AMP 跳步 141→206；平均耗时 11.0→9.7 min。旧数值仅留作审计，不再用于任何结论。

### 2.1 X2 重跑逐任务结果（恢复数据）

| Run | Method | Clients | clipart | painting | real | sketch | Overall | AMP 跳步 | 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| X2-001 | ffa_lora | 16 | 81.82% | 91.03% | 92.08% | 81.65% | 86.87% | 16/2880 | 7.0 min |
| X2-002 | splitfed_v1_randtopk_10 | 16 | 84.22% | 80.49% | 88.54% | 77.64% | 82.69% | 3/2940 | 6.5 min |
| X2-003 | ffa_lora | 16 | 82.35% | 88.56% | 92.29% | 79.75% | 85.91% | 18/2880 | 10.1 min |
| X2-004 | splitfed_v1_randtopk_10 | 16 | 83.42% | 81.39% | 88.33% | 78.27% | 82.86% | 4/2940 | 6.5 min |
| X2-005 | ffa_lora | 16 | 82.89% | 89.46% | 92.71% | 81.22% | 86.75% | 22/2880 | 10.2 min |
| X2-006 | splitfed_v1_randtopk_10 | 16 | 83.16% | 84.53% | 86.88% | 77.00% | 82.86% | 4/2940 | 5.2 min |
| X2-007 | ffa_lora | 32 | 80.21% | 90.36% | 92.71% | 79.32% | 85.91% | 37/3840 | 15.4 min |
| X2-008 | splitfed_v1_randtopk_10 | 32 | 85.29% | 80.49% | 86.88% | 76.16% | 82.07% | 6/3900 | 8.5 min |
| X2-009 | ffa_lora | 32 | 80.21% | 88.12% | 92.50% | 78.69% | 85.12% | 41/3840 | 15.2 min |
| X2-010 | splitfed_v1_randtopk_10 | 32 | 81.02% | 82.06% | 87.71% | 77.00% | 82.02% | 5/3900 | 8.5 min |
| X2-011 | ffa_lora | 32 | 81.02% | 89.46% | 92.71% | 78.69% | 85.68% | 44/3840 | 14.8 min |
| X2-012 | splitfed_v1_randtopk_10 | 32 | 81.55% | 82.74% | 88.54% | 74.47% | 81.85% | 6/3900 | 8.3 min |

- 分域均值：clipart 82.26%、painting 85.72%、real 90.16%、sketch 78.32%；FFA（32 端）整体 85.1–85.9%，splitfed 81.9–82.9%。逐任务完整指标/缓存/哈希见结果包 `summary.csv`、`README.md`；逐轮指标见 `rounds.csv`。

## 3. AMP 跳步说明（已接受）

- 判定：`optimizer_steps.completed < planned`（`completed` 由 `optimizer.step()` post-hook 计数；`_model_trainer_standard.py:59-70`、`_vision_split_runner.py:33-60`）。
- 原因：**FP16 混合精度下 `GradScaler` 遇非有限梯度按设计跳过 `optimizer.step()`**。证据：X1 K128 fedit 跳步集中在早期高 loss 轮（第 1 轮 62–68/384；loss 4.18→2.37 后降至 1–8 步/轮）；frozen one_shot 15/15 全 0；raw one_shot 14/15 偶发 1–3/1,980 步；X2 重跑：32 端 FFA 0.96–1.15%（37–44 步），16 端 splitfed 仅 0.10–0.14%（3–4 步），X2-001 第 1 轮即 62/384（与旧 X1 早期模式一致）。
- 分布：X1 1,626/207,720（0.78%）；X2 206/40,680（0.51%）；X3 5/23,760（0.02%）；X4 16/35,640（0.04%）；总 **1,853/307,800（0.60%）**。
- 所有运行 `zero_update_clients=0`、无 traceback、无 fallback、无 NaN、60 轮齐全；X2 重跑准确率正常（81.85–86.87%）。与 `docs/flex_resource_cache_gpu_validation_bug_report_2026-12-19_zh.md` 的 one_shot CUDA FP16 smoke 属同一机制；按用户决定接受，不再重跑；若要求严格步数一致，用 BF16（`amp_dtype: auto`）/FP32 重跑。

## 4. 缓存与完整性核对（全部通过）

- 54/54：60 轮（round 1..60）、`config_sha256` 与 `tasks.csv` 一致、无 fallback、预取关闭；`cache.mode`：X1/X2/frozen=`pooled`、raw=`none`（符合预期）。
- 池计数：`created=1` 且 `hits=visits-1`（X1 K64 3839/3840、K128 7679/7680；X2 重跑 K16 959/960、K32 1919/1920；frozen 3/4）；raw `created=0`（仅数据/编解码器映射）。重跑任务 `cache_created=1`（每次运行重建/持有一个池模型），`cache_hits` 与旧一致。
- X2 camera 缓存：恢复数据重跑重建 key `50e5cf92c2cec5ce`（16/32 clients 各 637 MB，位于 `chatgpt_output/icdcs27_ext_v1/cache/camera/domainnet10/{16,32}_clients_clean/`）；旧 key `57500954ba6d45f5` 的 20 个 `.pt`（13.35 GB，含验收 18 个）已在重跑前删除。
- 数据完整性（静态验证，见 `G:\DshOutput\domainnet_recovery_20261220\recovery_report.md`）：clipart/painting 原编号文件名集合 == ICCV19 gt（48,833/75,759；345 类；0 缺失/0 多余/0 分类错/0 标签错/0 序号断）；内容 MD5 多重集与旧哈希目录完全相等；重复保留（603 组/1,292 文件；3,200 组/6,454 文件）；`0ad…`→`clipart/saxophone/clipart_251_000234.jpg`、`038a…`→`painting/paint_can/painting_207_000138.jpg`（MD5/SHA256 与旧文件一致）；`real`/`sketch` 文件数、字节数、mtime 未变。
- 评估集：恢复后 1,774 个评估 ID 全为原编号名、0 哈希名；分域 374/446/480/474；与旧坏 X2 记录重叠 954（real+sketch）；旧批次配置与 ext_v1 相同，且旧 clipart 374 对应完整原图集（过滤集为 370），预期旧批次 1,774/1,774 匹配；导出清单 `validation/post_eval_ids_16_clients.json`。
- 无 zero-update client、无泄漏/驱逐、无 OOM；唯一重复告警为 `GradScaler` 弃用 `FutureWarning`（54 份日志各 1 条）。
- GPU：X2 重跑窗口 watchdog 286 条全 OK，最高 51.8 °C / 229.7 W / 16.6 GB；全天 6,019 条全 OK，最高 55.4 °C / 423 W（阶段 1）；无 OOM。

## 5. 运行期记录的其他问题

1. **DomainNet 数据事故（已解决）**：12-14 重建 `clipart`/`painting` 时把 challenge 哈希列表与 ICCV19 标签按行号配对，标签错乱；12-20 通过本机 agent 的旧/新评估 ID 对比发现（820/1,774 无法对应、两域准确率≈10%）。已恢复官方完整原编号目录并重跑 X2 12 项（见第 0 节）。
2. **`cached_experiment.py` 输出目录撞名（小 bug）**：默认输出根 `flex_cache_<YYYYMMDD>/<HHMMSS_%f>/`；3 路同时启动在 05:06:16 撞名（`FileExistsError` on `sections/`）。以每任务固定目录规避，未改仓库代码。
3. **结果 JSONL 的 `config_sha256` 仅首行有**（round 1）；校验按首行处理。
4. **`torch.cuda.amp.GradScaler` 弃用 FutureWarning**（`training_utils.py:151`），54 份日志各 1 条。
5. 12-19 的 one_shot CUDA FP16 既有失败（`legacy_cuda` 2 例）未涉及、仍未修复。
6. 旧 X2 输出（坏数据）保留在 `G:\Dev\chatgpt_output\flex_cache_20261220\X2-*`；修订 1 状态/日志仍为 `G:\DshOutput\ext_v1_*`；重跑状态/日志/任务映射为 `ext_v1_restored_*`。
7. 旧 `011046_323003` 验收运行（坏数据）保留仅供审计；新验收运行见验收报告修订 2。

## 6. 产物位置

- **提交入库**：`results/icdcs27_ext_v1/cache_pooled_20261220/`（修订 2：`README.md`、`summary.csv` 54 行、`rounds.csv` 3,240 行、`manifest.json` 含 erratum/阶段/数据版本、`raw_csvs/` 54、`raw_jsonl/*.jsonl.gz` 54、`tasks.csv`、`configs.txt`、`scripts/`：`run_ext_v1.py`、`run_ext_v1_restored.py`、`run_one_ext_task.py`；约 21 MB）；`docs/flex_ext_v1_cache_54_experiment_report_2026-12-20_zh.md`（本文件）；`docs/flex_resource_cache_gpu_validation_report_2026-12-20_zh.md`（修订 2）；`docs/flex_domainnet_data_recovery_2026-12-20_zh.md`（恢复与静态验证记录）。
- **本地保留（未入库）**：
  - 恢复数据：`.dataset/domainnet/{clipart,painting}`（官方原编号完整集；`real`/`sketch` 未动）。
  - 原错误数据备份：`G:\DshOutput\domainnet_recovery_20261220\bad_original_20261214\{clipart,painting}`；恢复校验与交叉表：`domainnet_recovery_20261220\validation\`、`recovery_report.md`；归档与分段：`downloads\`。
  - 阶段 1 工作目录：`G:\Dev\chatgpt_output\flex_cache_20261220\<task_id>`（含旧 X2 无效目录）；X2 重跑：`flex_cache_20261220_restored\X2-*`；日志/状态：`G:\DshOutput\ext_v1_restored_logs\`、`ext_v1_restored_state.json`、`ext_v1_restored_task_map.csv`、`ext_v1_restored_status.txt`。
  - 新验收运行：`G:\Dev\chatgpt_output\flex_gpu_validation_20261220\165011_007156\`（6 案例×3 模式）；新 camera 缓存：ext 2 个 + 验收 18 个（key `50e5cf92c2cec5ce`）；`office_home` 7 组 camera 缓存与 1,800 个 upload 缓存未动。
- 仓库：`checktable.md` 未改；原 336 项实验批次、102 个非原生扩展任务、N1/N4 未触碰；无设备认领变更。

## 7. 复现与注意

```powershell
cd G:\Dev\flex-cache-validation   # 08ad49b3；.dataset/domainnet 为恢复后的原编号数据
# 全部 54 项（阶段 1；X2 需恢复数据）：python -B -u G:\DshOutput\run_ext_v1.py --lanes 3
# X2 重跑（阶段 2，本次实际）：python -B -u G:\DshOutput\run_ext_v1_restored.py --resume --lanes 3 --only X2-001 ... X2-012
# 单任务：python -B G:\DshOutput\run_one_ext_task.py <ext_v1 yaml> <输出目录>
```

- 需要本地 `.dataset/office_home`、`.dataset/domainnet`（恢复后的 `clipart`/`painting` 原编号目录 + 原 `real`/`sketch`）与 Torch Hub MobileNetV2 `IMAGENET1K_V2` 权重；离线环境变量与线程设置见 driver。
- X2 重跑使用独立输出根 `flex_cache_20261220_restored` 与状态文件，未覆盖阶段 1 的旧 X2 目录；结果包 X2 行来自重跑，X1/X3/X4 来自阶段 1。
- 每配置仅 1 次运行（无重复）；3 路共享单卡，耗时含并行竞争。
- `accepted_amp_skip` 的任务与名义计划步数不完全一致；若要求严格一致，用 BF16/FP32 重跑。
- 旧批次评估 ID 的逐 ID 外部核对清单：`G:\DshOutput\domainnet_recovery_20261220\validation\post_eval_ids_16_clients.json`（本机无旧结果文件；以旧配置与分域计数推导预期 1,774/1,774）。
- `raw_jsonl/` 是本地原始 JSONL 的 gzip 副本；完整工作目录未入库。

## 8. 建议

1. 修订 2 结果包可直接作为 54 项“默认启用 pooled 缓存”的正式记录；X2 以恢复后的 84.22% 为准，修订 1 的 47.11% 仅作事故审计。
2. N1/N4（36 项）及任何 DomainNet-10 后续任务使用已恢复数据；旧缓存已清理，重跑会按新 key 重建。
3. 用旧批次（`rtx_5080_01`）评估 ID 清单与导出的 1,774 个恢复后 ID 做最终逐项确认（本机预期已由配置/计数/954 重叠验证）。
4. 修复 `cached_experiment.py` 输出根命名，避免并发撞名。
5. 若要求严格优化器步数：对 38 个 `accepted_amp_skip` 用 BF16 重跑；`X1-007`/`X2-009` 可作 A/B 样本。
6. `legacy_cuda` 的 2 个 one_shot 既有失败与 AG News 缺数据仍需单独处理；`gpu_uint8` 真实数据数值一致性仍未验证。

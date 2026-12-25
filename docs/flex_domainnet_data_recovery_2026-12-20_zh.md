# DomainNet-10 数据事故、恢复与 X2 重跑记录（2026-12-20）

> 归档路径更新　本文保留当时的版本、路径和运行命令。结果包现位于 [ICDCS27 归档](../src/test/icdcs27/results/archives/)，任务 ID 见[统一登记表](../src/test/icdcs27/tasks.csv)。

- 日期：2026-12-20
- 范围：本机 `.dataset/domainnet` 的 `clipart`/`painting`；X2（12 项 DomainNet-10 扩展实验）；验收 `07_real_domain`（6 案例）
- 对象提交：`08ad49b3`（工作树 `G:\Dev\flex-cache-validation`）；主仓 `main`（结果包修订见 `results/icdcs27_ext_v1/cache_pooled_20261220/`）
- 结论：事故根因为 12-14 重建 `clipart`/`painting` 时把不同版本的路径清单与标签清单按行号配对，导致类别标签错乱；已从官方 cleaned groundtruth 归档恢复完整原编号目录（保留官方重复图片），X2 12 项在恢复数据上重跑（平均最终准确率 84.22%，旧错误数据为 47.11%），验收 DomainNet 案例亦重跑；`real`/`sketch` 与 X1/X3/X4 未受影响。

## 1. 事故与影响

- **表现**：X2 12 项（修订 1，commit `bcb7c8df`）中 `clipart`/`painting` 评估准确率仅 8.8–11.9%（约 10 类随机），`real`/`sketch` 也偏低；合并评估 1,774 个样本中 820 个（clipart 374 + painting 446）的评估 ID 与旧批次无法对应，`real` 480/480、`sketch` 474/474 可对应；旧批次（`rtx_5080_01`，12-14，checktable batch 10）DomainNet 成绩为 67.23–88.24%。
- **影响面**：本机 12-14 14:44/14:46 之后使用 DomainNet-10 的运行——X2 12 项（含已入库修订 1 结果）、12-20 凌晨验收 `07_real_domain` 6 案例（仅计时/缓存对照，准确率数值未入报告）；旧 336 项中的 DomainNet 批次在 `rtx_5080_01` 上运行，不受本机数据影响；N1/N4（36 项）未运行，保持暂停；X1/X3/X4（Office-Home）与其余数据集不受影响。

## 2. 根因

- 12-14 下载并解压了 **original / VisDA 2019 Challenge** 的 `clipart.zip`（1,272,750,339 B）与 `painting.zip`（3,682,180,186 B）：内部为 `clipart/{train,test}/trunkNN/<md5>.jpg`、`painting/...`（无类别目录）。
- 同时下载了官方 **ICCV19 original groundtruth** 标签清单 `groundtruth/txt/{clipart,painting}_{train,test}.txt`（`<domain>/<class>/<domain>_<class序号>_<seq>.jpg <label>`，按类别分块）。
- `reorg_domainnet.py`（14:36）按行号把 challenge 路径清单与 ICCV19 标签清单配对并移入类别目录：`plain[i]` ↔ `gt[i]`。但两份清单排序不同——challenge 清单按 `trunk00…trunk16` 分片（每片 2,000 行），ICCV19 标签按 345 个类别分块；脚本仅检查了 gt 类别块唯一，未检查两份清单的对应关系。结果每张哈希图片被随机分到某类别。
- 证据：
  - 官方 md5 比对：本地 `clipart_{train,test}.txt` = `multi-source/txt/clipart_*`（challenge）；`gt_clipart_*`/`gt_painting_*` = `groundtruth/txt/*`（ICCV19 标签）；重排未使用 cleaned 标注 `domainnet/txt/*`。
  - 两个重点文件：`clipart/airplane/0ad0073d…jpg` 实为萨克斯卡通（plain train 第 26 行 → gt[26]=`clipart/airplane/clipart_002_000068.jpg`）；`painting/airplane/038a6b66…jpg` 实为油漆桶（plain train 第 198 行 → gt[198]=`painting/airplane/painting_002_000127.jpg`）。
  - 官方 cleaned 归档（`groundtruth/clipart.zip`、`groundtruth/painting.zip`）为类别目录 + 原编号名；内容哈希比对显示两文件真实归属为 `clipart/saxophone/clipart_251_000234.jpg`（label 250）与 `painting/paint_can/painting_207_000138.jpg`（label 206）。
- `real`（`real_001_…`，175,327 张，12-01）与 `sketch`（`sketch_001_…`，70,386 张，10-05）为旧 original 数据，未参与 12-14 重排。

## 3. 数据恢复与静态验证

- 恢复来源（官方 cleaned groundtruth 归档）：
  - `https://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip`：1,270,909,081 B，SHA256 `f8f248a3…33554d`
  - `https://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip`：3,679,366,174 B，SHA256 `fa47e6d4…770015`
- 恢复内容：clipart **48,833** 张、painting **75,759** 张，345 类，`<domain>/<class>/<domain>_<class序号3位>_<序号6位>.jpg`；**完整原图集、官方重复图片保留**（clipart 603 组/1,292 文件；painting 3,200 组/6,454 文件），未采用 cleaned 标注过滤子集（48,129/72,266）。
- 切换：原错误目录移动到 `G:\DshOutput\domainnet_recovery_20261220\bad_original_20261214\`（未删除）；恢复目录放入 `.dataset/domainnet/`；`real`/`sketch` 文件数、字节数、mtime 未变。
- 静态验证（`G:\DshOutput\domainnet_recovery_20261220\validation\{pre,staging,post}_snapshot.json`）：
  - 文件名集合 == ICCV19 原编号 gt（缺 0/多 0）；文件名模式/类别目录/gt 标签/类内序号不一致均为 0（类别编号为 DomainNet 规范顺序，非 ASCII 排序；`The_*` 位于 t 段）。
  - 与旧哈希目录内容 MD5 多重集完全相等（48,833/75,759；only-in-pre=only-in-stage=0）；重复图片保留；两个重点文件 MD5/SHA256 与旧文件一致，旧哈希路径仅存在于备份。
  - 备份内容多重集 == 恢复前；`real`/`sketch` 未变。

## 4. 评估集、缓存与旧批次核对

- 旧配置 `src/test/icdcs27/sections/dataset_loader/domainnet10/{4,64}_clients_clean.yaml` 与 ext_v1 相同：`split: cell`、`split_seed: 0`、`limit: 120`、10 类/4 域；仅 `clients_per_domain` 与 `cache_dir` 不同。
- 恢复后静态重建（`CameraCatalogLoader` + `CameraSplit`，不加载图像、不训练）：catalog records 13,007；split **4,434**（train 2,660 / eval 1,774）；分域 **clipart 374 / painting 446 / real 480 / sketch 474**，与旧批次一致；eval 中哈希名 0 个；`0ad`/`038a` 不再进入 eval（其真实类不在 10 类中）。
- 旧批次数据版本推断：旧 clipart 评估计数 374 与完整原图集预测一致（若按 cleaned 标注过滤集则为 370）；故旧批次使用完整 original-numbered 图集，恢复后评估 ID 预期与旧批次 **1,774/1,774** 一致。恢复后 ID 与旧坏 X2 记录重叠 954（real 480 + sketch 474），clipart/painting 820 个由哈希名恢复为原编号名。导出清单：`G:\DshOutput\domainnet_recovery_20261220\validation\post_eval_ids_16_clients.json`（本机无旧结果文件，逐 ID 外部核对可在 `rtx_5080_01` 或本机 agent 侧完成）。
- 缓存：旧 key `57500954ba6d45f5` 的 20 个 `domainnet10_*.pt`（13,348,861,298 B / 13.35 GB）已清理；恢复后 key **`50e5cf92c2cec5ce`**（source_sha256 变化）；X2 重跑创建 2 个新缓存（16/32 clients，各 637 MB）；验收重跑创建 18 个新缓存。`office_home` camera 缓存与 uploads 缓存未动。

## 5. X2 重跑

- 时间：`X2-001` smoke 16:02:06–16:09:08（422.7 s）；`X2-002..X2-012` 3 路 16:09:51–16:48:52；总墙钟 46.8 min。
- 校验：12/12 完成 60 轮、`config_sha256` 一致、`fingerprint_ok=True`、`cache=pooled`、`zero_update_clients=0`；资源累计 6,978 s（均值 9.7 min，5.2–15.4 min）；GPU watchdog 286 条全 OK（最高 51.8 °C / 229.7 W / 16.6 GB）。
- 结果：平均最终 accuracy **84.22%**（81.85–86.87%）；分域均值 clipart **82.26%**、painting **85.72%**、real **90.16%**、sketch **78.32%**；旧错误数据均值 47.11%（clipart 9.87%、painting 10.07%、real 86.60%、sketch 71.34%）。逐任务表见 `docs/flex_ext_v1_cache_54_experiment_report_2026-12-20_zh.md` 与结果包。
- AMP 跳步：206/40,680（0.5064%，0.10–1.15%；32 端 FFA 37–44 步），仍按用户决定接受；`zero_update_clients=0`、指标有限、60 轮齐全。总计 54 项跳步 1,853/307,800（0.602%）。
- 结果入库：结果包 X2 行与原始 CSV/JSONL 已替换为本次重跑（`data_revision=domainnet_original_numbered_restored_20261220`）；`manifest.json` 含 erratum、阶段与数据版本；修订 1 的 X2 原始文件保留在 commit `bcb7c8df` 与本机 `flex_cache_20261220/X2-*`（无效）以及坏数据备份中。

## 6. 验收 DomainNet 案例重跑

- `07_real_domain` 6 案例 × 3 模式（legacy / pooled / pooled_prefetch）于 2026-12-20 16:50:11–17:08:34（18.4 min）在恢复数据上重跑，`EXIT=0`、`PASS`，18/18 运行 `passed`、`rounds=3`；输出 `flex_gpu_validation_20261220/165011_007156/`，旧运行 `011046_323003`（错误数据）保留仅作审计。
- 计时（`round_ms`，legacy/pooled/prefetch）与加速比：`domain4_ffa` 7,024/4,953/5,055（1.42×/0.98×）；`domain4_top1` 4,258/4,225/4,243（1.01×/1.00×）；`domain16_top10` 4,872/4,733/4,692（1.03×/1.01×）；`domain32_ffa` 31,172/11,054/11,811（2.82×/0.94×）；`domain64_fedit` 67,831/17,180/18,783（3.95×/0.91×）；`domain64_top10` 6,525/6,707/6,608（0.97×/1.02×）。新旧计时差异在单次重复波动内，加速比结论不变（FL K=4 1.42×、K=32 2.82×、K=64 3.95×；SFL 0.97–1.03×）。
- 一致性：跨模式 `visits`/`optimizer_steps` 完全一致；缓存计数 `created+hits=visits`、`returned=visits`、`evictions=0`；最终准确率与分域准确率跨模式完全一致。3 轮短跑最终 acc：`domain4_ffa` 79.93%（clipart 71.66 / painting 85.65 / real 92.29 / sketch 68.57）、`domain4_top1` 38.28%、`domain16_top10` 69.17%、`domain32_ffa` 46.62%、`domain64_fedit` 28.86%、`domain64_top10` 64.66%（短跑 3 轮，非 60 轮正式 X2）。
- 显存/健康：DomainNet 重跑最大 `peak_reserved` 5.09 GB（`domain4_top1`）；窗口 watchdog 114 条全 OK（最高 42.3 °C / 142 W）；新验收 camera 缓存 18 个（key `50e5cf92c2cec5ce`）。详见 `docs/flex_resource_cache_gpu_validation_report_2026-12-20_zh.md` 修订 2。

## 7. 产物与后续

- 恢复与校验：`G:\DshOutput\domainnet_recovery_20261220\`（`recovery_report.md`、`validation\`、`downloads\`、`bad_original_20261214\`）。
- 数据：`.dataset/domainnet/{clipart,painting}`（原编号完整集）；`.dataset/domainnet/{real,sketch}` 未动。
- X2 重跑：`G:\Dev\chatgpt_output\flex_cache_20261220_restored\X2-*\`；状态/日志：`G:\DshOutput\ext_v1_restored_{state.json,task_map.csv,status.txt,logs\}`；驱动：`G:\DshOutput\run_ext_v1_restored.py`（结果包 `scripts/run_ext_v1_restored.py`）。
- 后续：① 用旧批次评估 ID 与导出清单做逐 ID 外部确认（预期 1,774/1,774）；② N1/N4（36 项）及其他 DomainNet-10 任务在恢复数据上运行；③ 若要求严格优化器步数，对 AMP 跳步运行用 BF16/FP32 重跑；④ `legacy_cuda` 2 个 one_shot FP16 既有失败与 AG News 缺数据另行处理。

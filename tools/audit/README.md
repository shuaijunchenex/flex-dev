# FLEX 九基线离线审计

在仓库根目录运行。工具只读取训练 YAML 与已落盘的结果，沿用 [camera_results.py](../../src/main_functions/sfl_frontier/camera_results.py) 的指纹和轮次检查。整个分析过程不创建训练节点、加载模型权重、下载数据或调度实验。

## 运行

需要 Python 3.10+、NumPy 和 PyYAML。加 `--figures` 时需要 Matplotlib，生成 PNG 和矢量 PDF。命令中的 `-B` 关闭 Python 字节码写入。

```powershell
# 只计算独立理论表，不需要已有实验
python -B tools/audit/analyze.py --theory-only --figures

# 读取已有的 P6/P7 合成数据记录
python -B tools/audit/analyze.py --config tools/audit/smoke.yaml --figures

# 读取正式九方法结果
python -B tools/audit/analyze.py --config tools/audit/analysis.yaml --figures
```

[正式配置](analysis.yaml) 默认检查 Office-Home、K=4/16/64/128、clean 和 noise:5、FP16 训练、学习率 0.001、E2、RandTopk 10% 和 1%、seed 1/2/3。按九个方法和额外一档保留率共 240 格。它描述分析范围，执行命令不会补跑缺失任务。[合成配置](smoke.yaml) 用于检查导出流程，包含 P6 两种后段以及 P7 两种上传协议。

默认写到仓库同级 `chatgpt_output/flex_audit_20261213/reports/<时间戳>/`。使用 `--output` 可以指定新的或空的仓库外目录。输出为 UTF-8 CSV，`--format tsv` 可改成制表符分隔。已有报告不会被覆盖。

## 输入和筛选

可把分析 YAML 保存在任意位置。YAML 内路径相对该文件解析，命令行路径相对当前目录解析。重复提供 `--input 目录` 会替换 YAML 的整组输入，保留其他筛选条件。下列例子演示三种输入形式，使用时选择需要的条目即可。

```yaml
inputs:
  - H:/chatgpt_output/sfl_p6_20261213/fp16/runs/p6
  - path: H:/chatgpt_output/returned/runs/v1
    experiment: H:/flex-src/src/test/sfl/vision/fp16/experiment/smoke/v1.yaml
  - path: H:/chatgpt_output/icdcs_oh_10h_20261213
    queue: H:/flex-src/icdcs_10h/queue.csv
seeds: [1]
budgets_kib_per_sample: [4, 16, 64, 256, 1024]
targets:
  clean: [0.5]
  "noise:5": [0.3]
comparisons: [[randtopk, fedit], [randtopk, ffa_lora]]
consecutive: 1
bootstrap: 1000
bootstrap_seed: 1
```

- 目录自动发现 `<实验名>.jsonl` 和 `rounds.jsonl`。读取合作者移回的单个结果时，可通过 `experiment` 指向同名原始 YAML。训练时引用的 YAML 片段也要可用。P7 必须提供同名 `.protocol.json`。如有 `.resolved.json`，同时核对其指纹。
- 直接传入 P9 测量目录时，每个 job 只取编号最小、成功退出且有完整记录的正式 FLEX 重复。预热和失败任务不参与选取，能耗告警不影响训练结果的读取。不同 job 的重复 seed 仍需核查。显式指定 `experiment` 或 `queue` 时按指定路径读取。
- 队列中的 `yaml` 相对队列文件解析，`result` 相对输入目录解析。旧 100 份队列中有 32 个单任务使用不同训练或计费协议。旧 `record.json` 和缺少配置指纹的记录只报告问题，不参与当前版本的排名。
- 可选筛选项有 `dataset`、`clients`、`conditions`、`training_dtype`、`seeds`、`methods`、`learning_rates`、`cuts` 和 `ratios`。只分析单个 seed 时显式设置 `seeds: [1]`。不指定时，每个操作点都应覆盖同场景中观察到的全部 seed。默认排除 V2、作者更新和 shared 对照，`include_controls: true` 时它们会作为各自方法的候选配置进入选点。
- 支持 `fedavg`、`fedit`、`ffa_lora`、`splitfed`、`randtopk`、`splitlora`、`local_loss`、`f`、`r`。Reader 工厂按角色和策略识别方法，文件名不参与方法识别。

## 报告

先看 `integrity.csv` 和 `runs.csv`。进程退出码 0 表示没有阻断性错误，1 表示发现缺失、冲突或无法验证的数据，2 表示配置或执行失败。可读取但被排除的实验在 `runs` 中保留状态，`summary`、`rounds`、`domains`、`traffic` 和正式对比只使用 `eligible` 记录。`coverage=partial` 表示指定的方法或保留率尚未齐全。未声明的矩阵维度无法自动检查全覆盖。

新版逐轮 JSONL 的 `optimizer_steps` 分别记录 FL 客户端、SFL 前后段或 F/R 服务器的更新次数。P8 在 `rounds` 和 `runs` 中输出各端的计划、实际和跳过次数。加权梯度 V1 的后段每轮只计划一次更新。`zero_update_clients` 统计参与训练但没有一次成功更新的客户端数，跨轮汇总时同一客户端可能计入多次。出现跳步会在 `integrity` 中产生 `optimizer_steps_skipped` 警告，保留该次训练。旧数据没有这些字段时不推算更新次数。

| 表名 | 用途 |
|---|---|
| `integrity`、`runs` | 问题明细、实验路径、指纹、实际计算与传输精度、操作点、配对状态和理论核验 |
| `rounds`、`domains` | 每轮验证/测试准确率、负对数似然、分域表现、通信增量、累计开销、每端均值与最大值 |
| `traffic` | 每客户端、每次传输的字节分项。训练样本数为该客户端分区大小 |
| `summary` | 每次实验按验证集选中的轮次、对应测试表现和末轮指标。P7 有记录时另列准备、编码、接收、训练、评估耗时 |
| `budgets` | 共同预算下，各操作点、方法、方法族、全部候选与禁止原图上传时的最佳验证选点 |
| `targets` | 达到同一验证阈值的最低平均累计训练流量。未达标保留观测上限和最佳验证结果 |
| `comparisons` | 同预算下方法 A 减 B 的测试准确率差、候选状态和配对置信区间 |
| `target_comparisons` | 每个 SFL 操作点对照 FedIT、FFA-LoRA 的实际达标轮数比和成本比，正的 saving 表示 SFL 省流量 |
| `theory`、`crossovers` | YAML 中 theory 小节定义的独立预测表和连续临界 K。单独运行理论模式只写这两张表及可选图表 |

### 统计口径

1. 逐样本 JSONL 按 ID 排序，依照划分和权重分别计算验证与测试结果。CSV 的 round 从 0 开始，汇总的是两集合并指标，只作交叉检查。最差域是各测试域加权准确率的最小值。无法可靠提取域名时留空。现有记录只能核验评估样本 ID、权重、划分、训练分区数量与配置，无法证明原始训练像素逐一相同。
2. `summary` 按单次训练选轮。预算和达标分析要求同一操作点各 seed 使用同一轮次。预算内每个 seed 都要满足上限，先最大化平均验证准确率，再选更低平均流量、更早轮次。达标以多 seed 平均验证准确率连续满足 `consecutive` 次为准，在确认的最后一轮计费。准确率和差值均用 0–1 单位。
3. 每个预算选点后固定候选，配对重采样训练 seed 和正权重测试图像，给出逐点 95% 区间。单 seed 标为 exploratory。设置 `bootstrap: 0` 可关闭区间。多个预算可能共享选点，不能视为独立重复实验。
4. 训练 KiB/样本等于所有客户端累计训练上下行总字节除以唯一训练图数量与 1024。导出时 `activation_up` 仅含激活值，索引单列。F/R 在事件 0 计一次，首个服务器 epoch 显示该笔成本，后续不重复计费。缓存命中不改变逻辑预算，`executed_up` 只含未复用部分。`legacy_payload_bytes` 供回查旧图像编码口径，不能再加到合计中。
5. 账本反映逻辑载荷。评估、部署、网络包头、重传及能耗均不并入训练成本。已有 P7 准备时间包含编码和接收，不能重复相加。缺少测量时留空。未提供设备功率、能耗或真实联网观测时，工具不会推算这些数值。

### 理论模型

对全员参与、每轮 E 个本地 epoch 的 FP16 MobileNetV2，设总训练样本数为 N，客户端数为 K，每端单向同步量为 S，每样本切分通信量为 D（激活值、索引、标签和返回梯度之和）。每轮训练字节为 `2 K S + N E D`，FL 的 D 为零。单客户端切分不计前段同步。F 按实际视图数计算一次性上传。R 的长度取决于编码后的图像内容，仅使用实际记录。

当联邦对照的单向同步量大于前段同步量，多客户端连续交叉点为 `K* = N E D / (2 (S_FL − S_front))`。`max_round_ratio` 表示两种方法累计通信相等时 SFL 相对联邦对照允许的轮数比。单轮优势不保证达到同等精度时仍有优势。独立理论表用 `theory` 设置，各次实验的误差核验按该次训练 YAML 重新计算。

## 回归测试

```powershell
python -B -m pytest -q -p no:cacheprovider --basetemp=../chatgpt_output/flex_audit_20261213/audit_tests tools/audit/tests
```

测试的临时目录请使用独立路径。模型维度测试用本地随机初始化的 MobileNetV2 核对各切点，不下载权重。

### 历史数据的复核范围

[归档回归测试](tests/test_archive_selection.py) 单独读取仓库中 2026-12-10 和 2026-12-11 的实验摘要，核对 KC4 的 66 组预算选点及 Office-Home 客户端扩展的 8 组选轮与费用。历史 Office-Home 的验证准确率仅保留六位有效数字，先检查其与 520 张验证图的正确数是否相容，再按正确数处理并列。该换算仅用于此处的旧实验。

旧版 Office-Caltech10 的逐轮摘要和已选点表对同一配置的 FL 减 T 测试准确率差值最多相差约 0.338 个百分点。旧版选点表对测试样本等权平均，部分逐轮指标使用评估权重。归档中缺少逐样本预测，无法确认差异全部来自权重，也无法重新计算历史置信区间。历史摘要只用于回归检查，不加入九方法的正式比较。

# P9 设备测量

[measure.py](measure.py) 在本机采样，支持两种工作负载。传入独立训练 YAML 时，子进程使用 FLEX 现有的 FL、视觉 SFL 或一次上传入口，额外记录每轮时间和 PyTorch 显存峰值。通过 `--command` 可测量已有的端侧程序或多卡任务，采集范围为整个命令的存活时间。

**测量范围**　单机 FLEX 的结果包含同一进程中模拟的服务器和全部客户端。单独测 Orin 或树莓派客户端时，应在该设备运行客户端负载。整卡、模块电源轨和外接功率计的测量边界不同，跨设备分析时保留 `meta.json`。

## 快速开始

在仓库根目录运行，使用 Python 3.10+。控制器只需 PyYAML 和 psutil，NVIDIA 独立显卡另装 nvidia-ml-py。只有运行 FLEX 训练 YAML 的子进程需要现有训练环境。

```powershell
python -m pip install PyYAML psutil nvidia-ml-py
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/nvidia.yaml --probe
```

探测只读取一次设备状态。确认显卡 UUID 和功率通道，再选择下面的测量方式。默认将每次测量写到仓库同级的 `chatgpt_output/flex_p9_20261213/<时间戳>/`。可以用 `--output` 指定仓库外的新目录或空目录。

### 先试跑两轮

以下训练使用小规模合成图像与随机初始化模型。缺少标准视觉 smoke 数据时，子进程会在本次测量目录中生成测试图片。

```powershell
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/cpu.yaml
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/nvidia.yaml --experiment src/test/sfl/vision/fp16/experiment/smoke/v1.yaml
```

第一条只测 CPU 时间与内存。第二条使用 GPU，包含前后两段各 60 秒的空闲测量。短任务适合检查流程，建议把实际能耗比较放在持续负载上。

### 5090 上的九方法

先准备 `.dataset/office_home/` 和 torchvision 的 MobileNetV2 IMAGENET1K_V2 权重缓存，避免首次下载影响测量。可以先单跑一份训练 YAML，再跑整批。

```powershell
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/nvidia.yaml --experiment icdcs_10h/experiment/002_fl_fedit_k4_clean.yaml
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/office_home_k4.yaml
```

[整批配置](configs/office_home_k4.yaml) 固定 K=4、clean、seed 1 和学习率 0.001，覆盖九方法。RandTopk 分别运行 10% 和 1%，共 10 个任务，每个 60 轮或 60 个服务器 epoch。F、R 使用 P7 入口。默认重复一次，光空闲窗口累计就有 20 分钟。

每份训练 YAML 对应独立进程和独立图像、上传缓存。原训练 YAML、原日志、共享的 F/R 结果和缓存保持原样。模型预训练权重仍沿用 torchvision 的缓存机制。实验较多时请预留冷缓存所需的磁盘空间。

## 其余设备

| 配置 | 使用说明 |
|---|---|
| [nvidia.yaml](configs/nvidia.yaml) | `sensor.devices` 填 NVML 物理序号或完整 GPU UUID。单卡 FLEX 默认用选中卡的 UUID 限定可见设备，若已有 `CUDA_VISIBLE_DEVICES` 则保留并校验。 |
| [a6000_4.yaml](configs/a6000_4.yaml)、[a6000_8.yaml](configs/a6000_8.yaml) | 用 `--command` 包裹现有多卡程序。按每张卡的 UUID 分别采集，只在所有选中卡都具备有效能量时给出总和。实际使用哪些卡由该程序决定，请按作业分配调整配置。 |
| [orin.yaml](configs/orin.yaml) | 在 Jetson 上读 INA3221。默认寻找唯一的 `VDD_IN`。若不匹配，`--probe` 会列出可用标签。可填 `sensor.hwmon` 和 `sensor.rail` 明确选择一路。 |
| [pi.yaml](configs/pi.yaml) | 缺省无功率计，报告进程时间和采样 RSS。外接功率计若已暴露 Linux 数值文件，可按配置注释启用 `sysfs`，指定绝对路径和每个原始单位对应的瓦数。 |

```bash
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/orin.yaml --probe
python -B tools/device_profiler/measure.py --config tools/device_profiler/configs/pi.yaml --command python -B -c "import time; time.sleep(3)"
```

第二条仅演示命令计时。实际使用时，将 `--command` 后的参数替换为前台运行的程序和参数。控制器直接启动该程序，沿用当前工作目录、环境变量与 GPU 可见性。所有测量选项都应写在 `--command` 之前。参数会保存在元数据里，请勿直接传入密钥。程序自行启动后台作业后立即退出会导致测量提前结束。

## 输出与计算口径

先看 `device_table.csv`。每行对应一次测量或预热，`folder` 指向原始记录。检查 `exit_code`、`quality` 和 `phase`，再看 `summary.csv` 的各指标有效次数、中位数及四分位距。

`runs` 统计成功退出的非预热次数，`flagged_runs` 记录其中带警告的次数。所有指标的汇总都排除主窗口缺少能量、已启用的空闲基线缺失或漂移超限的测量，剩余次数为 `usable_runs`。仅累计能耗可用或回退到有效功率积分时，仍保留该次测量。显式禁用传感器时可正常汇总耗时和内存。若没有可用记录，中位数和四分位距留空。

| 文件 | 内容 |
|---|---|
| `meta.json` | 采集机平台、代码提交、运行环境、解析后的路径和传感器信息 |
| `jobNNN/repNN/record.json` | 成功退出的负载、实际训练精度、原配置指纹、每个设备和阶段的测量值与告警。功耗可用性另看 `quality`。 |
| `power.csv`、`resources.csv` | 单调时钟、功率、累计能耗、整卡已用显存、温度、进程树 RSS 与 CPU 时间等可用通道 |
| `events.jsonl`、`phases.csv` | 阶段边界及逐卡能耗、峰值功率和采样显存。无传感器时只列阶段数据。 |
| `worker/training/` | FLEX 原始训练结果，可将此目录作为 [P8 Audit](../audit/README.md) 的输入。一次只选择同一训练配置和 seed 的一份重复记录。 |
| `failure.json`、`workload.log` | 失败信息与子进程日志。进程失败会跳过该任务剩余重复，继续下一份 YAML。 |

- 每次启动都有 `process`，含解释器启动、导入、训练和退出。FLEX 的主时间窗 `flex` 从调用训练入口前开始，到训练返回并完成 CUDA 同步时结束，包含 `initialize`、各 `round_N` 和 `finalize`。轮次含评估与日志，F/R 的第一轮包含一次性上传。嵌套窗口不能相加。外部命令使用 `process`。CPU 时间与墙钟时间各自统计。
- `peak_allocated_bytes` 与 `peak_reserved_bytes` 来自同进程的 [PyTorch 已分配显存峰值](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_allocated.html)和[分配器管理的显存峰值](https://docs.pytorch.org/docs/main/generated/torch.cuda.memory.max_memory_reserved.html)。整个 FLEX 窗口只清一次峰值。外部命令无权读取这些数值。整卡 `board_peak_used_bytes` 按采样计算，可能包括其他进程，也可能漏掉短峰值。多卡汇总显示单卡最大值。RSS 为存活进程树的采样和，共享页面可能重复。
- 每个电源通道单独积分，在边界插值。优先使用硬件能耗计数器增量，同时保留功率梯形积分。出现计数器回退、停滞、采样间隔超限或窗口覆盖不足时查看 `warnings`。少于两个窗口内采样点，或计数器无增量且无可用功率积分时，主能耗留空。每样本开销的分母是唯一训练图像数，分子包含整个 FLEX 窗口。
- `idle_s` 控制负载前后各自的空闲时长。净能量等于总能量减去两段平均空闲功率的均值乘以窗口时长。两段差值除以其均值超过 `max_drift_fraction` 时只保留总能量，建议待设备稳定后重测。外部任务与测量争用同一设备会影响结果。
- `interval_s` 是轮询间隔。[NVML 文档](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)说明较新 GPU 的功率值可能是约 1 秒的滑动平均，因此短阶段会标记 `short_nvml_window`。建议循环执行短负载后再摊销。Orin 量测边界参见 [Jetson 电源轨文档](https://docs.nvidia.com/jetson/archives/r36.5/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html)。外接功率计的 `scale` 必须与设备单位匹配，标准 [hwmon](https://docs.kernel.org/6.15/hwmon/sysfs-interface.html) 的 `powerN_input` 为微瓦。

## 配置和回归

分析 YAML 中的实验路径相对其所在目录。重复提供 `--experiment` 会覆盖整个列表，命令行路径相对当前目录。用 `warmups` 和 `repeats` 控制每份 YAML 的预热和正式次数。每次都从独立进程开始，预热用于稳定机器状态。

退出码 0 表示任务成功且未发现整段能耗缺失，显式禁用功耗时也允许成功。退出码 1 表示负载失败或请求的功耗通道不能提供完整结果，退出码 2 表示配置、探测或执行错误。

```powershell
python -B -m pytest -q -p no:cacheprovider --basetemp=../chatgpt_output/flex_p9_20261213/profiler_tests tools/device_profiler/tests
```

单元测试使用模拟 NVML、临时传感器文件和本机小型进程。部署后仍需在每台目标设备检查 UUID、电源轨、空闲漂移和传感器精度。

# Office-Home 单卡实验 · 100 份 YAML，按约 10 小时分批运行

目标是在同一个学习率下直接覆盖所有已实现方法。前 9 份包含九个基线，前 12 份还包括 1% RandTopk、SplitFed V2 和作者更新对照。每个编号是一份独立的入口 YAML。可单跑，也可从队列的任意编号开始。

## 1. 准备目录

在训练机的 FLEX 仓库根目录，切到 `main` 分支并运行 `git pull --ff-only origin main`。本目录和 P5 代码随仓库一起更新。沿用训练机上能运行 FLEX 的 CUDA 环境。

- 项目根目录下需要有 `.dataset/office_home/<域>/<类别>/<图片>`，数据目录应直接包含 4 个域。独立副本也可使用 Windows 目录联接指向现有 Office-Home 文件夹，无需复制图片。确认 torchvision 已缓存 MobileNetV2 的 IMAGENET1K_V2 权重，或者首次启动时可以下载。
- 保留整个 `icdcs_10h` 目录。入口文件依赖包内的 `sections`，所有片段路径均相对入口 YAML 解析。部分 FLEX 读取器会把文件路径转小写，在区分大小写的系统上请使用全小写配置路径。

```text
<项目根目录>/
    .dataset/office_home/
    src/
    icdcs_10h/
        experiment/      100 份可启动的 YAML
        sections/         90 份共享片段
        queue.csv         编号、方法、客户端数、条件、入口和输出位置
        README.md
```

## 2. 在 5090 上按顺序跑

在项目根目录打开 PowerShell，激活现有 Python 环境后复制整段命令。使用一张卡，每份 YAML 启动独立进程。默认限制可见 GPU 为物理卡 0，换卡时只改第一行。队列既不修改 YAML，也不搜索学习率。

```powershell
$env:CUDA_VISIBLE_DEVICES = '0'
$repo = (Get-Location).Path
$pack = Join-Path $repo 'icdcs_10h'
$out = Join-Path (Split-Path -Parent $repo) 'chatgpt_output/icdcs_oh_10h_20261213'
$logs = Join-Path $out 'dispatch'
$from = 1
$to = 100
if (-not (Test-Path -LiteralPath "$repo/.dataset/office_home" -PathType Container)) { throw 'Missing .dataset/office_home' }
if (-not (Test-Path -LiteralPath "$repo/src/flex/ml_utils/communication/tensor_wire.py")) { throw 'Missing P5 runtime' }
if (-not (Test-Path -LiteralPath "$pack/queue.csv")) { throw 'Missing icdcs_10h/queue.csv' }
python -B -c "import torch, torchvision; assert torch.cuda.is_available() and torch.cuda.device_count()==1; print(torch.__version__,torch.cuda.get_device_name(0)); print(torch.ones(1,device='cuda')+1)"
if ($LASTEXITCODE -ne 0) { throw 'Check Python and CUDA' }
$jobs = Import-Csv -LiteralPath "$pack/queue.csv" | Where-Object { [int]$_.order -ge $from -and [int]$_.order -le $to }
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$stopNew = (Get-Date).AddMinutes(570)
Push-Location -LiteralPath "$repo/src/test"
try {
    foreach ($job in $jobs) {
        if ((Get-Date) -ge $stopNew) { break }
        $file = Join-Path $pack $job.yaml
        $name = [IO.Path]::GetFileNameWithoutExtension($file)
        $result = Join-Path $out $job.result
        $ok = Join-Path $logs "$name.ok"
        if ((Test-Path -LiteralPath $ok) -and (Test-Path -LiteralPath $result)) { continue }
        $started = Get-Date
        $log = Join-Path $logs "$name-$($started.ToString('yyyyMMdd-HHmmss')).log"
        Write-Host "[$($job.order)] $name   $started"
        switch ($job.entry) {
            'fl'     { python -B -u -m sfl.fl_baseline.entry $file *> $log }
            'vision' { python -B -u -m sfl.vision.entry $file *> $log }
            'single' { python -B -u ../main_functions/sfl_frontier/risk_validation/main.py $file *> $log }
            default  { throw "Unknown entry $($job.entry)" }
        }
        $rc = $LASTEXITCODE
        $elapsed = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
        if ($rc -eq 0 -and (Test-Path -LiteralPath $result)) {
            "$elapsed seconds" | Set-Content -LiteralPath $ok
            Write-Host "OK  $elapsed seconds"
        } else {
            Write-Warning "Failed $name  exit=$rc  log=$log"
        }
    }
} finally {
    Pop-Location
}
```

这是一次约 10 小时的排程。9 小时 30 分后停止派发新任务，当前任务正常结束。运行速度很快时可能提前完成，个别长任务也可能超过 10 小时。再次执行会跳过本命令已标记成功、且结果文件仍在的任务。失败的任务保留日志并继续下一份。再次运行从实验级别重试，未提供训练轮内断点。若更改数据或配置，请使用独立的结果目录，避免复用旧结果。

单独跑某个编号时，把命令中的 `$from` 和 `$to` 都改成该编号。分给不同机器时可以使用互不重叠的编号范围，并让每台机器使用自己的缓存与输出目录。

## 3. 队列优先级

| 编号 | 条件 | 目的 |
|---|---|---|
| 001–009 | K=4，clean | FedAvg、FedIT、FFA-LoRA、SplitFed V1、V1 + RandTopk 10%、SplitLoRA、本地损失、F、R |
| 010–012 | K=4，clean | RandTopk 1%、V2、作者更新对照 |
| 013–022 | K=64 和 128，clean | 两种联邦 LoRA、V1 + 10%、V1 稠密、V1 + 1% 交错运行 |
| 023–034 | K=16，clean | 全部 12 种设置 |
| 035–048 | K=64 和 128，clean | 补齐另外 7 种设置 |
| 049–096 | 四种 K，noise:5 | 按方法依次对比 64、128、4 和 16 个客户端 |
| 097–100 | K=4，clean | E3 的 V1 稠密、10%、1% 和 V2 切点对照 |

**K 是模拟客户端总数。** Office-Home 的 4 个域各自拆分。每个域、类别最多取 12 张，固定划分后共约 2,080 张训练图像。K 越大，每个客户端持有的图像越少。K 与 RandTopk 的保留率相互独立。

| K | 每域客户端数 | 每客户端训练图像 | 每轮本地批次数 |
|---:|---:|---:|---:|
| 4 | 1 | 520 | 9 |
| 16 | 4 | 130 | 3 |
| 64 | 16 | 32–33 | 1 |
| 128 | 32 | 16–17 | 1 |

## 4. 比较口径与结果

- 所有方法统一学习率 0.001，固定训练 seed 1、划分 seed 0，每份实验运行一次。采用 MobileNetV2、224×224、batch 64、验证 batch 256。迭代方法跑 60 轮，每轮 1 个本地 epoch，F/R 一次上传后在服务器训练 60 个 epoch。V1 作者对照保留 Adam 和等权平均，学习率也统一为 0.001。这里只能说明统一学习率下的表现。
- FP16 混合精度训练和 FP16 浮点通信。模型主参数与聚合保留 FP32。R 使用 224 像素、质量 90 的 JPEG 实际码流。F 使用单视图 E2 FP16 特征。K 改变 F/R 的客户端划分与费用分摊，不能把跨 K 结果当作独立随机重复。
- 结果位于项目根目录上一级的 `chatgpt_output/icdcs_oh_10h_20261213/`。编号和具体文件见 `queue.csv` 的 `result` 列。`dispatch/` 保存运行日志和成功标记。两种 FedRunner 入口写入 `runs/` 下的 JSONL 和训练 CSV。后四种方法由旧入口写入 `single_job/runs/` 下的 `record.json` 和 `resolved.yaml`。
- 检查首轮 `precision` 或 `extra.precision` 中的 `training_dtype` 和 `wire_dtype`。两者均应为 `fp16`。若其中任一项为 `fp32`，请单列该结果。
- SplitLoRA 和本地损失仍用共享后段。旧训练器按一次上传计标签，多客户端第二轮起计前段下发。FedRunner 逐批计标签并计首轮下发。跨入口比较需单独对齐这两项和验证流量。统一用验证准确率选轮，平分取较早轮次，最后读取相应测试准确率。

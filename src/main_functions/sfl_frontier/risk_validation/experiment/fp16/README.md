# 四个视觉基线的 FP16 配置

这些 YAML 复用 `RiskValidationEntry`、`JobRunner` 和 `SflTrainerFactory`。每个文件只启动一次训练，跳过旧前沿实验的学习率搜索和其他方法。SplitLoRA 和本地损失沿用共享后段，尚未迁移到视觉 FedRunner 的 V1 协议。

## 运行

进入 `src/main_functions/sfl_frontier/risk_validation`，根据需要执行其中一条命令。每份 YAML 在独立进程中运行。

```shell
python main.py experiment/fp16/split_lora_fp16_clean_k4_seed1.yaml
python main.py experiment/fp16/local_loss_fp16_clean_k4_seed1.yaml
python main.py experiment/fp16/frozen_features_fp16_clean_k4_seed1.yaml
python main.py experiment/fp16/raw_images_fp16_clean_k4_seed1.yaml
```

[数据与模型](../../yamls/fp16/office_home_mc.yaml)默认使用仓库下的 `.dataset/office_home`，每个域一个客户端。初始配置统一采用干净数据、seed 1、学习率 0.001、60 轮或 60 个服务器 epoch。这些参数用于配对检查，尚未按方法调优。

| 基线 | 训练与通信 |
|---|---|
| SplitLoRA | E2 切分，前后段 rank 8。每批上传激活并回传梯度，仅同步前段 LoRA 因子 |
| 本地损失 | E2 切分，客户端用辅助分类头训练前段。上传激活，同步前段与辅助头，切点无下行梯度 |
| F | 冻结前段，一次上传 E2 的单视图 FP16 特征，服务器训练后段及分类头 |
| R | 一次上传 224 像素、质量 90 的 JPEG 图像，按编码长度计费，服务器训练完整模型 |

[训练配置](../../yamls/fp16/trainer.yaml)中，`amp_dtype: fp16` 启用 CUDA FP16 混合精度和动态损失缩放，模型主参数和聚合使用 FP32。CPU 回退到 FP32。F 的冻结前段推理仍按原流程生成特征缓存。`wire_dtype: fp16` 使传输的浮点张量实际经过 FP16 往返，CPU 验证也执行这一步。标签、整数 BN 计数和图像保留各自的传输格式。多客户端共享同一初始前段，第二轮起计入广播。省略两项精度字段时沿用旧回放规则。

## 输出与复查

[通用配置](../../yamls/fp16/general.yaml)控制输出目录。默认在仓库同级的 `chatgpt_output/flex_fp16_20261212/single_job/runs/<入口文件名去掉扩展名>/` 保存 `resolved.yaml` 和 `record.json`。检查 `extra.precision` 中的请求精度、实际训练精度及通信精度，按 `bytes` 中的方向、类别和轮次核对字节数。相同配置复用已完成记录。修改配置后请另取入口文件名或更换 `study`，避免复用旧结果。

在仓库根目录运行 `python -m pytest src/test/sfl/risk_5h/tests/test_fp16_jobs.py` 可用合成数据检验四份 YAML、两轮训练及字节账本。CUDA 测试会在没有 GPU 时跳过。

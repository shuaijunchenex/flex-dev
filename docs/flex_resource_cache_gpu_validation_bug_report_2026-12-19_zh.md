# FLEX 资源缓存 GPU 验收问题报告：one_shot CUDA FP16 梯度非有限导致 legacy_cuda 失败

- 日期：2026-12-19
- 状态：**已定位并复现；既有问题（main 同样失败），非候选分支引入**
- 影响：FLEX 资源缓存候选分支的单卡 GPU 验收 `--suite all --profile` 无法整体通过（阻塞在 `legacy_cuda` 阶段）
- 关联分支：`codex/integration-resource-cache` @ `5b48e1bdd0e4628533f6f3e6e8bbd51ae43a594d`
- 对照主线：`main` @ `d4fdb2b5`（= 候选分支的 merge-base）

## 1. 摘要

在 RTX 5090（单卡、32 GB）、torch 2.7.1+cu128、CUDA 12.8 环境上运行资源缓存候选分支的 GPU 验收：

```powershell
python -B src/test/resource_management/gpu/run.py --suite all --profile
```

`smoke`（3）与 `regression`（344）通过后，在 `legacy_cuda` 阶段失败：9 个既有 FL/SFL CUDA 用例中 **2 个用例失败**（均为 `one_shot` 的 `test_cuda_reuses_optimizer_after_evaluation`），命令以退出码 1 中止，`compare`、`correctness`、`memory`、`benchmark` 未在该次运行中执行。

根因定位：**`one_shot` 的合成 smoke 配置强制 CUDA FP16（runner、server trainer、evaluator 都要求 `use_amp: true` + `amp_dtype: fp16`）**；在该环境下，服务器训练反向出现非有限梯度（`f_e2_fp16` 为 NaN，`r_jpeg_q90` 为 Inf），`GradScaler` 6 次更新全部判定溢出并跳过 `optimizer.step()`，因此 `server.optimizer.state` 为空，测试断言失败。**同一用例在 `main` 上同样失败（2/2）**，与资源缓存改动无关。

## 2. 验证来源与环境

| 项 | 值 |
|---|---|
| 候选工作树 | `G:\Dev\flex-cache-validation`（`git worktree add --detach`，HEAD `5b48e1bdd0e4628533f6f3e6e8bbd51ae43a594d`，工作树干净） |
| 对照主线 | `G:\Dev\flex-src`，HEAD `d4fdb2b5`（`Record W3 completion on rtx_5090_01`） |
| 跨版本基线 | `648f0afe1bcd40c692ef7962b6135aee2ac6b493`（分支内提交，`compare` 用） |
| 硬件 | NVIDIA GeForce RTX 5090（32 GB，单卡，驱动 621.24，功耗墙 550 W） |
| 运行时 | Python 3.10.22（flex_env），torch 2.7.1+cu128，CUDA 12.8，pytest（flex_env） |
| 验收入口 | `src/test/resource_management/gpu/run.py`（`--suite all --profile`，`--clients 64`） |
| 输出目录（仓库同级） | `chatgpt_output/flex_gpu_validation_20261219_160716_134215/`（suite all，失败）<br>`chatgpt_output/flex_gpu_validation_20261219_161009_162481/`（correctness）<br>`chatgpt_output/flex_gpu_validation_20261219_161234_752300/`（memory）<br>`chatgpt_output/flex_gpu_validation_20261219_161255_263829/`（benchmark clients=4 + profile）<br>`chatgpt_output/flex_gpu_validation_20261219_161410_883743/`（benchmark clients=64） |

## 3. 失败现象与证据

### 3.1 `legacy_cuda` 阶段

`chatgpt_output/flex_gpu_validation_20261219_160716_134215/`：

- `summary.md`：`Smoke — 3 passed`、`Resource management — 344 passed`、`FAILED — see failure.txt and the stage logs`
- `legacy_cuda.json`：

```json
{"tests": 9, "expected": 9, "skipped": [], "exit_code": 1,
 "failed": ["test_cuda_reuses_optimizer_after_evaluation[f_e2_fp16]",
            "test_cuda_reuses_optimizer_after_evaluation[r_jpeg_q90]"]}
```

- `legacy_cuda.xml` 中两个失败用例的断言相同：

```text
src\test\sfl\one_shot\tests\test_entry.py:151: in test_cuda_reuses_optimizer_after_evaluation
    assert server.optimizer.state
E   AssertionError: assert defaultdict(<class 'dict'>, {})
E    +  where defaultdict(...) = AdamW(...).state
```

- `failure.txt`：`RuntimeError: legacy_cuda incomplete or failed (9/9 collected)`（`run.py` 在收集数与期望一致但存在失败时同样抛出）

两个失败用例来自 `src/test/resource_management/gpu/run.py` 的 `LEGACY_CUDA` 列表（`src/test/sfl/one_shot/tests/test_entry.py::test_cuda_reuses_optimizer_after_evaluation`）；其余 7 个既有 CUDA 用例通过。

### 3.2 测试与配置

- 用例（`src/test/sfl/one_shot/tests/test_entry.py:144-152`，引入提交 `f8cae4ce`，2026-12-13 15:03）：

```python
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA AMP requires a GPU")
@pytest.mark.parametrize("method", (F, R))
def test_cuda_reuses_optimizer_after_evaluation(upload_entry, method):
    entry = upload_entry(method, "cuda")
    _, protocol = _run(entry, "cuda:0")
    server = entry.fed_runner.server_node.node_var
    assert protocol["extraction_dtype"] == ("fp16" if method == F else None)
    assert server.optimizer.state
    assert all(torch.isfinite(p).all() for p in server.model.parameters())
```

- 该 smoke 配置（`src/test/sfl/one_shot/experiment/smoke/f_e2_fp16.yaml`、`r_jpeg_q90.yaml`）使用 `standard_fp16` trainer、`sfl_one_shot` runner、`record_samples_fp16` evaluator；`src/test/sfl/one_shot/config.py:84-90` 强制要求 runner 与 server trainer 都是 `use_amp: true`、`amp_dtype: fp16`（evaluator 也必须 fp16）。即该测试在 CUDA 上**只能**走 FP16 + GradScaler 路径；CPU 上 AMP 自动退化为 FP32。
- 服务器训练路径：`src/flex/sfl_strategy/server_strategy_impl/_one_shot_server.py`（`finish_upload` 绑定 `var.optimizer` 与 `trainer.set_optimizer`，`run()` 调 `trainer.train_step()`）→ `src/flex/model_trainer/trainer/_model_trainer_standard.py:131-143`（`scaler.scale(loss).backward()` → `scaler.step(optimizer)` → `scaler.update()`）。

## 4. 复现方式

在候选工作树或主线上，单独运行该用例（与验收脚本相同的环境变量）：

```powershell
cd G:\Dev\flex-src            # 或 G:\Dev\flex-cache-validation
$env:PYTHONPATH='G:\Dev\flex-src\src;G:\Dev\flex-src\src\test'   # 工作树时替换为对应路径
$env:PYTHONHASHSEED='0'; $env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'
$env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'

& 'G:\PythonEnv\envs\flex_env\python.exe' -B -m pytest -q -p no:cacheprovider `
  'src/test/sfl/one_shot/tests/test_entry.py::test_cuda_reuses_optimizer_after_evaluation'
```

结果：

| 运行位置 | 结果 |
|---|---|
| `G:\Dev\flex-cache-validation`（候选，5b48e1bd） | `legacy_cuda` 阶段 2 failed（同第 3 节） |
| `G:\Dev\flex-src`（main，d4fdb2b5，单独运行） | **2 failed**，`test_entry.py:151 AssertionError: assert defaultdict(<class 'dict'>, {})` |

修复前该失败是确定性的（同环境重复运行一致）。

## 5. 根因定位（证据链）

用与测试相同的构造方式（`SmokeData.make` + `CameraUploadEntry`）对 F / R 两个方法分别在 CPU 与 CUDA 上运行 2 个 epoch（脚本与输出在本地 `G:\DshOutput\diag_one_shot_cuda.py`、`diag1_out.txt`，未入库），检查 optimizer / scaler / 梯度：

| 方法 | 设备 / AMP | epoch 平均 loss | `optimizer.state` 键数 | 末梯度范数 | GradScaler |
|---|---|---|---:|---|---|
| `f_e2_fp16` | CPU（AMP 退化 FP32） | 1.029 → 0.266 | 104 | 27.56 | 无 |
| `f_e2_fp16` | **CUDA FP16** | 1.1446 → 1.1445（几乎不变） | **0** | **nan** | 存在，scale 1024.0，growth_tracker 0 |
| `r_jpeg_q90` | CPU | 1.105 → 0.767 | 158 | 365.75 | 无 |
| `r_jpeg_q90` | **CUDA FP16** | 1.2188 → 1.1866 | **0** | **inf** | 存在，scale 1024.0，growth_tracker 0 |

- 前向与 loss 均为有限值（表中 epoch loss 正常），问题出在**反向**：CUDA FP16 下参数梯度出现 NaN（F）或 Inf（R）。
- `GradScaler` 初始 scale 65536；每次 `update()` 遇到非有限梯度会减半（×0.5）。2 epoch × 3 batch = 6 次更新后 scale 恰好为 `65536 / 2^6 = 1024`，`growth_tracker=0` → **6 次优化器步全部被跳过**，因此 `optimizer.state` 为空、loss 停滞。
- F 用例中 104 个参数有梯度，其中 4 个非有限：`rear.0.conv.0.0.weight`、`rear.0.conv.0.1.weight`、`rear.0.conv.0.1.bias`、`rear.0.conv.1.0.weight`（即 split MobileNetV2 的 `rear` 起始 InvertedResidual 的卷积/BN 参数）。
- 用 `torch.autograd.set_detect_anomaly(True)` 重跑 F/CUDA FP16，首个异常为：

```text
RuntimeError: Function 'ConvolutionBackward0' returned nan values in its 1th output.
```

调用栈（节选）：`_model_trainer_standard._train_epoch` → `loss.backward()` → `split_mobilenetv2.py:149 forward_rear` → `torchvision/models/mobilenetv2.py:64` → `Conv2d._conv_forward`。

- 结论：**CUDA FP16 下 `one_shot` 服务器训练反向从 `split_mobilenetv2` 的 `rear` 首个卷积（E2 切点后的 InvertedResidual）产生 NaN/Inf 梯度；这是测试失败的直接原因**。`GradScaler` 按设计跳过这些步，参数本身保持有限（因此最后一条 `isfinite` 断言不触发），但 `optimizer.state` 为空触发断言失败。
- 尚未确认的更深层数值原因（待后续排查）：是某个层/算子的 FP16 溢出、特征幅度、缩放因子 65536 与反向的相互作用，还是随机初始化（`pretrained: false`、`initialization_seed: 1`）导致的极端值；与 GPU 架构（sm_120）及 torch 版本是否相关也需对照其他环境。

## 6. 影响范围

- **验收层面**：`--suite all --profile` 因 `legacy_cuda` 失败而退出码 1、`summary.md` 为 FAILED；该脚本的执行顺序是 `smoke → regression → legacy_cuda → compare → correctness → memory → benchmark`，失败点之后的阶段（compare/correctness/memory/benchmark）均未执行。`--suite all` 没有跳过 `legacy_cuda` 的开关。
- **功能层面**：失败仅出现在 `one_shot` 两个 CUDA FP16 用例；与资源缓存无关的 `regression` 344、`smoke` 3、`compare` 8 组、`correctness` 15、`memory` 11 均通过（见第 8 节）。
- **正式实验层面**：`one_shot`（`frozen_feature_upload*` / `raw_image_upload*`）在 CUDA 上同样要求 FP16；若该数值问题在正式配置/更大模型上复现，会影响 `one_shot` 系列结果。**在正式实验中已验证的是本用例所用的 32px 合成 MobileNetV2 smoke 配置；尚未在正式 Office-Home/CCT-20 配置上确认是否复现**（需另做验证）。
- **CPU 路径不受影响**；`one_shot` 的 CPU 用例（含 3 epoch、optimizer step=9 的断言）通过。

## 7. 既有性判定

- 在 `main` @ `d4fdb2b5`（资源缓存分支的 merge-base）上单独运行同一用例：**同样 2 failed**，断言与数值现象一致（`legacy_cuda` 在 main 上也会失败）。
- 候选分支未修改 `src/test/sfl/one_shot/tests/test_entry.py`、`src/test/sfl/one_shot/config.py`、`_model_trainer_standard.py` 的该路径；分支对 `fed_node_vars.py` / `fed_runner.py` / 若干 client/runner strategy / model 的改动不是本失败的来源。
- 测试引入提交为 `f8cae4ce`（2026-12-13 15:03）。推断该用例在本机环境（RTX 5090 + torch 2.7.1+cu128 + CUDA 12.8）下从未通过；在其它 GPU/torch 版本上可能表现不同，**尚未跨环境验证**。

## 8. 同次验收其余结果（供定位参考）

由于 `--suite all` 在 `legacy_cuda` 中止，其余阶段在同一工作树、同一环境单独执行（`run.py` 各子套件均会先跑 `smoke` 预检，随后运行对应阶段）：

| 命令 | 结果 | 输出目录（`chatgpt_output/` 下） |
|---|---|---|
| `--suite correctness` | ✅ PASS：smoke 3；**compare 8 组全部匹配 `648f0afe`**（`rtol=1e-5, atol=1e-6`）；**correctness 15 passed**（82 s） | `flex_gpu_validation_20261219_161009_162481` |
| `--suite memory` | ✅ PASS：smoke 3；**memory 11 passed**；`memory.csv` | `flex_gpu_validation_20261219_161234_752300` |
| `--suite benchmark --profile`（clients=4） | ✅ PASS：smoke 3；6 模式；`prefetch.json`（约 3.7 MB） | `flex_gpu_validation_20261219_161255_263829` |
| `--suite benchmark --clients 64` | ✅ PASS：smoke 3；6 模式 × 5 重复，`performance.csv` 30 行；无 `failure.txt` | `flex_gpu_validation_20261219_161410_883743` |

基准中位数（合成 TinyModel、64px；`round_ms`，相对 legacy 倍率）：

| 模式 | clients=4 | clients=64 |
|---|---:|---:|
| legacy | 1471.51 ms（1.00×） | 24484.20 ms（1.00×） |
| pooled | 28.85 ms（51.01×） | 425.70 ms（57.51×） |
| pooled_prefetch | 28.28 ms（52.03×） | 435.66 ms（56.20×） |
| resident | 27.17 ms（54.16×） | 431.33 ms（56.76×） |
| resident_prefetch | 28.00 ms（52.55×） | 437.50 ms（55.96×） |
| gpu_uint8 | 27.04 ms（54.42×） | 367.60 ms（66.60×） |

说明：这些是合成小模型的验收基准，不代表正式实验速度；`resident` 在 64 端下创建 64 份副本，真实 MobileNetV2 不能照搬。

## 9. 建议处理

1. **先定位 FP16 反向首个非有限值**：在 `split_mobilenetv2.forward_rear`（E2）上逐层打印前向幅值与梯度范数；对同一输入比较 FP32（CUDA）与 FP16；检查 `GradScaler` 初始 scale（65536）与首层数值范围、`pretrained: false` 的随机初始化幅度。
2. **确认是否只是该 smoke 配置/初始化导致**：若正式 `one_shot` 配置（Office-Home 224px、真实预训练权重）不复现，则该失败可归为 synthetic smoke 数值问题，但需缩小/稳定该 smoke 配置（例如限制初始化幅度、对首层/norm 做 FP32 保护、或允许该用例以 BF16/FP32 运行），**不能用放宽 `assert server.optimizer.state`、吞异常或跳过用例来"通过"**。
3. **若与 GPU/torch 版本相关**：在另一台不同架构/不同 torch 版本上跑同一用例，确认是否环境特有；记录环境矩阵。
4. **修复后重跑完整验收**：`python -B src/test/resource_management/gpu/run.py --suite all --profile`，要求 `legacy_cuda` 9/9、`summary.md` 为 `PASS`；当前 `run.py` 的 `EXPECTED["legacy_cuda"]=9` 保持不变。
5. 在修复前，可把 `legacy_cuda` 的 2 个失败视为**已知既有失败**记录（本报告），资源缓存本身的验收以其余阶段结果为准。

## 10. 附：相关路径

- 验收脚本：`src/test/resource_management/gpu/run.py`（`LEGACY_CUDA`、`EXPECTED`）；`compare.py`（基线 `648f0afe`）；`test_correctness.py`（15）；`test_memory.py`（11）；`benchmark.py`（6 模式）
- 资源管理文档：`src/flex/resource_management/README.md`
- 失败用例：`src/test/sfl/one_shot/tests/test_entry.py:144-152`；配置校验：`src/test/sfl/one_shot/config.py:84-106`
- 服务器训练绑定：`src/flex/sfl_strategy/server_strategy_impl/_one_shot_server.py`；训练步：`src/flex/model_trainer/trainer/_model_trainer_standard.py:131-143`；scaler：`src/flex/ml_utils/training_utils.py:135-153`
- 模型切分：`src/flex/ml_models/split/split_mobilenetv2.py:141-152`
- 本地诊断脚本（未入库）：`G:\DshOutput\diag_one_shot_cuda.py`、`diag2_one_shot_cuda.py`、`diag3_anomaly.py`；输出 `G:\DshOutput\diag1_out.txt`、`diag3_out.txt`
- 验收输出：`chatgpt_output/flex_gpu_validation_*`（仓库同级）

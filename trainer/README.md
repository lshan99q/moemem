# moemem-trainer

MoEMem 的 Python 训练端：记忆权重 safetensors 读写、捕获（capture）、对话摘要（digest）、
PyTorch 训练（train）以及由 plugin 调用的 `pipeline` CLI。接口契约见
[`../docs/CONTRACT.md`](../docs/CONTRACT.md)（§1 权重格式、§3 trainer、§5 测试）。

## 模块

| 文件 | 作用 |
|---|---|
| `moemem_trainer/weights.py` | §1 safetensors 格式：纯 Python 读写（`safetensors` 包仅做可选校验）、metadata 校验、F16/F32、原子写（tmp+rename） |
| `moemem_trainer/model.py` | `MemoryExpert`：`up/down/gate_w/gate_b` 参数，`gate = sigmoid(dot(gate_w,x)/sqrt(D)+gate_b)`，`delta = gate * (down @ (up @ x))`，默认零初始化、`gate_b=-5`，可存取 safetensors |
| `moemem_trainer/digest.py` | OpenAI 兼容 `/v1/chat/completions` 中文摘要 prompt、容错 JSON 解析（```json 围栏/前后缀）、分类归一化与字段校验 |
| `moemem_trainer/capture.py` | Strata 生命周期（停止/以 capture 环境变量启动/健康检查/恢复）、引擎 `/v1/memory/status` 校验、`max_tokens=1` 采样、`/v1/memory/capture/flush` 与 `cap_<L>.f32` 读取 |
| `moemem_trainer/train.py` | 数据集 `dataset.npz`、向量化训练（`[N,L,D]` 张量）、契约损失、AdamW、每轮 checkpoint + `train-state.json`、续训、取消检查 |
| `moemem_trainer/pipeline.py` | CLI 与完整编排：digest / train / full，stdout JSON 事件，结果 JSON 原子写，退出码 0/1/130 |
| `moemem_trainer/generic.py` | 30 条内置通用短问答（中英，编程/常识/数学），与 job 的 `generic_prompts` 合并并按 `generic_ratio`/`max_generic_prompts` 截取 |
| `moemem_trainer/cancel.py` | SIGINT/SIGTERM 标志 + `cancel_file` 轮询 |
| `moemem_trainer/net.py` / `proc.py` / `runtime.py` | 标准库 HTTP、脚本执行（超时/分离启动）、可注入运行时（测试用 fake runtime） |
| `moemem_trainer/errors.py` | 统一异常类型 |
| `moemem_trainer/augment.py` | v3 多视角问法合成（5 风格、20–30 条/记忆）、20% held-out 切分、teacher 回答、50–100 通用锚定 |
| `moemem_trainer/parity.py` | v3 Parity Gate：非零 probe safetensors、PyTorch/Strata 8081 top-10 logits 偏移对比、skip_threshold=0 校验 |
| `moemem_trainer/e2e_model.py` | v3 旁挂专家（FP32 主权重、gate_b=0、Kaiming up、down 零初始化）、前向注入 hook、early-layer no_grad、top-K KL |
| `moemem_trainer/e2e_train.py` | v3 词表级上下文自蒸馏：CE+KL(T=2)、通用 KL+Δ² 惩罚、AdamW/cosine/早停/断点、post-train HTTP 盲测 |

## 安装

```bash
cd /home/lshan/moemem/trainer
pip install -e .            # 或仅设置 PYTHONPATH，不安装
```

依赖：Python >= 3.10、`torch`、`numpy`、`safetensors`（运行时只用标准库 HTTP/subprocess；
`safetensors` 包仅用于可选校验）。测试需要 `pytest`。

## 运行

```bash
python3 -m moemem_trainer.pipeline --job /path/to/job.json
```

- 工作目录任意；不安装时用 `PYTHONPATH=/home/lshan/moemem/trainer` 即可。
- stdout 每行一个 JSON 事件：`{"type":"progress","phase":"digest|capture|train|restart|reload","progress":0..1,"message":"..."}`，结束时 `{"type":"result",...}`。日志走 stderr（`MOEMEM_TRAINER_LOG=DEBUG|INFO|WARNING|ERROR`，默认 INFO）。
- 结果文件由 job 的 `result` 指定，原子写入；退出码：`0` 成功、`1` 失败、`130` 取消。
- Job JSON 结构见 `docs/CONTRACT.md` §3.1；默认路径见 §0（引擎脚本 `/data3/dflash2/...`、Strata `http://127.0.0.1:8081`、状态目录 `~/.local/share/moemem` 等）。
- 模式：`digest` 只整理对话；`train` 只做捕获+训练；`full` 先 digest，成功且 job 含 `train` 时继续 train。
- 训练中途取消：保存 `checkpoint.safetensors`（旁边有 `train-state.json`，`partial: true`），以 detached 方式启动 `engine.start_script` 恢复 Strata，写 `cancelled: true` 结果，退出 130。
- `settings.resume=true` 时从 checkpoint 的 `epoch+1` 继续。
- 训练设备：`settings.device` 显式指定优先；否则 CUDA 可用且能实际执行一个最小 kernel 时用 `cuda`，否则回退 `cpu`（部分 CUDA 构建与旧 GPU 计算能力不匹配时会触发回退）。

## 测试

```bash
cd /home/lshan/moemem/trainer
python3 -m pytest -q    # 77 passed
```

测试全部 mock HTTP/子进程，强制 CPU（`tests/conftest.py` 关闭 CUDA），约 5 秒完成。

## v3 端到端训练入口

```bash
# job.settings.trainer = "e2e-v3"（或 job.train.trainer）
python3 -m moemem_trainer.pipeline --job /path/to/job.json
# 单独脚本（均需要可用模型/服务端）
python3 -m moemem_trainer.parity --model-path /data2/moemem-hf-base --base-url http://127.0.0.1:8081
python3 -m moemem_trainer.augment --memories /path/to/job.json --output-dir /path/to/out
```

真机训练依赖 `/home/lshan/.venv-moemem-v100`（torch 2.6.0+cu124，sm_70）与
`/data2/moemem-hf-base`（4-bit HF safetensors 底座）；默认路径可由 `MOEMEM_MODEL_PATH` 或
`job.train.model_path` 覆盖。权重导出仍是 `moemem-1`，metadata 含 `activation=silu`、
`trainer=e2e-v3`。

## 约定与偏差

- 纯 Python safetensors 为主实现，保留 metadata 与 F16/F32 dtype，写入走临时文件 + `os.replace`；`safetensors` 包存在时额外校验。
- 训练时 `up/down` 使用小随机初始化（契约允许“零初始化（或小随机）”），`MemoryExpert` 默认仍为零初始化。
- `/v1/memory/reload` 失败视为非致命：结果 `ok:true`、`reloaded:false` 并带 `reload_error`；成功为 `reloaded:true`。
- `full` 模式结果中 `train` 字段与顶层训练结果字段镜像（`output`/`version`/`bytes`/`layers`/`rank`/`metrics`/`reloaded`）。

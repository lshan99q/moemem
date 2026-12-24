# MoEMem 引擎补丁（Strata / Python server）

本目录保存 MoEMem 在本地 Strata 推理引擎与其 Python HTTP server 上的全部改动，用于在任意一台装有相同
Strata 源码与 DFlash2 配置的机器上复现「记忆专家」推理路径。

## 内容

| 文件 | 说明 |
|---|---|
| `patches/moemem-strata.patch` | C++/CUDA 引擎补丁（8 个文件，含新增 `memory_expert.hpp` / `memory_expert.cu`） |
| `patches/strata-server-moemem.patch` | Python `serve/server.py` 补丁（`/v1/memory/*` HTTP 路由） |
| `scripts/apply.sh` | 对 `/data3/strata-src` 打补丁、对运行中的 server.py 打补丁（自动备份）并重新构建引擎 |
| `scripts/restart.sh` | 停止并以可选 capture 环境变量重启 DFlash2 服务 |

## 补丁覆盖的挂接点

1. `src/core/verify.cpp` — 实际 decode/短 prompt 路径（`Verifier::record_window` 的 `pre`）在
   `gr_read_group` 后对 `mixed_`（`[T, N]` float32）调用 `memory_expert_apply`；该路径被 graph replay
   复用，因此 launch 必须始终存在，是否启用由 device 上的 `apply` 标志控制。
2. `src/prefill/prefill.cpp` — 长 prompt 的 `run_impl` 路径，每层 `m.mixed` 算完后调用（`capture=true`）。
3. `src/core/layer.cpp` — 单 token `block_layer_pre` 的 `run0` 之后、`run1` 之前调用。
4. `src/program/generate.cpp` — 新增 CLI：`--memory-expert FILE`、`--memory-layers A-B`（默认 `20-35`）、
   `--memory-rank N`（默认 `64`）、`--memory-skip-threshold F`（默认 `0.01`）；stdin 命令：
   `MEMINFO` / `MEMLOAD` / `MEMFLUSH` / `MEMCAPTURE`。
5. `src/kernels/cuda/dense_i8_tc.cu` — 修复 `sm_70` 编译时 host 侧 W8A8 调用有声明但 repack kernel 被
   `STRATA_DENSE_I8_SM80` 裁掉导致的链接失败（运行期仍按 sm_80+ 判断）。
6. `include/strata/kernels/memory_expert.hpp` + `src/kernels/cuda/memory_expert.cu` — 记忆专家实现：
   - 每层 `up [rank, hidden]` / `down [hidden, rank]` / `gate_w [hidden]` / `gate_b [1]`，F16 权重在
     host 侧转为 FP32 后按 device 缓存；
   - `gate = sigmoid(dot(gate_w, x) / sqrt(hidden) + gate_b)`，`delta = down @ (up @ x)`，
     `x += gate * delta`；`gate < skip_threshold` 时跳过 delta 计算；
   - 多卡：按 `layer_split` 把每层权重复制到负责该层的 device；
   - capture：每层每 device 一个 float32 缓冲（记录最后一行输入），`MEMCAPTURE 0|1` 通过 device 标志
     生效（graph replay 安全），`STRATA_MOEMEM_CAPTURE=1` 启动即开启，`STRATA_MOEMEM_DISABLE=1`
     只采集不应用；
   - `MEMLOAD` 在 `batch_on()` 时返回 `MERR busy`，校验 `layers/rank/hidden` 与启动配置一致后异步复制；
   - `MEMFLUSH <dir>` 写 `cap_<L>.f32`（raw little-endian float32）与 `capture.json`。

## 环境与构建

本机实际路径（可按需改脚本顶部变量）：

- 引擎源码：`/data3/strata-src`（git 仓库，`engine/` 子目录为 CMake 根）
- 构建目录：`/data3/strata-build`（Ninja，`CMAKE_BUILD_TYPE=Release`，`CMAKE_CUDA_ARCHITECTURES=70`，
  `STRATA_GEOMETRY=q4_lite`）
- 引擎二进制：`/data3/strata-build/strata`
- Python server：`/home/lshan/.local/share/strata/terminal/0.1.74.4/serve/server.py`
- 服务脚本：`/data3/dflash2/{start-dflash2.sh,stop-dflash2.sh,switch-to-dflash2.sh}`
- 引擎配置：`/data3/dflash2/config-8081.json`

构建：

```bash
bash /home/lshan/moemem/engine/scripts/apply.sh     # 打补丁 + ninja strata
bash /home/lshan/moemem/engine/scripts/restart.sh   # 重启服务（默认加载 --memory-expert）
```

`config-8081.json` 的 `args` 需包含：

```json
"--memory-expert", "/home/lshan/.local/share/moemem/memory.safetensors"
```

文件不存在时引擎以全零权重启动，之后可用 `POST /v1/memory/reload` 热加载。

## 启动参数与环境变量

```bash
STRATA_MOEMEM_CAPTURE=1   # 启动即开启 capture（训练采集用）
STRATA_MOEMEM_DISABLE=1   # 只采集、不应用 delta（采集 teacher/base 隐状态用）
STRATA_MOEMEM_DEBUG=1     # 输出 memory_expert_apply 调试日志
```

## stdin/stdout 命令

```
MEMINFO
-> MEMINFO version=v1 layers=20-35 rank=64 hidden=2048 bytes=8454208 loaded=1 capture=0

MEMLOAD /abs/path.safetensors
-> MEMLOADED version=v1 bytes=8454208 ms=108
MEMFLUSH /abs/dir
-> MEMFLUSHED layers=20-35 files=16
MEMCAPTURE 1
-> MEMCAPTURED on=1
```

失败统一 `MERR <msg>`。

## HTTP API（server.py 新增）

| 方法 | 路径 | 请求 | 响应 |
|---|---|---|---|
| GET | `/v1/memory/status` | — | `{"enabled":true,"version":"v1","layers":"20-35","layer_list":[...],"rank":64,"hidden":2048,"bytes":...,"capture":false,"loaded":true}` |
| POST | `/v1/memory/reload` | `{"path":"/abs/file.safetensors"}` | `{"ok":true,"version":"v1","bytes":...,"ms":108}` |
| POST | `/v1/memory/capture/flush` | `{"dir":"/abs/dir"}` | `{"ok":true,"layers":[...],"hidden":2048,"files":[...]}` |
| POST | `/v1/memory/capture/clear` | `{}` | `{"ok":true}` |

- GET 需要 `_authorized()`；POST 需要 `_authorized()` + `_own_page()`（JSON + 非跨站 Origin）。
- 通过 `Service` 的 memory FIFO 与 batch control 串行化；请求进行中返回 409/503。
- 引擎未启用 memory expert 时返回 404 `{"error":{"message":"memory expert not enabled"}}`。
- `MERR` 映射为 400/409，带 `error.message`。

## 实测记录（2026-12-24）

- 引擎构建：`ninja strata` 成功（Release, sm_70）。
- `/v1/memory/status`：`enabled:true, layers:20-35, rank:64, hidden:2048, bytes:8454208, loaded:true`。
- 捕获：`POST /v1/memory/capture/flush` 输出 16 个 `cap_*.f32`；`cap_20.f32` max abs 5.2468、norm 24.69，
  `cap_21.f32` max abs 2.7517、norm 18.11（非零）。
- 热加载：`POST /v1/memory/reload` 返回 `ms=108`，端到端墙钟 137ms（< 500ms）。
- 引擎日志确认 40 层 hook 均被调用（`memory_expert_apply` 每层一行）。

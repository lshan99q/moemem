# MoEMem

为本地 Strata 推理引擎（DFlash2 / Qwen4-35B-A3B）和 DeepSeek Harness (DSH) 提供**长期记忆**的完整实现：

- **引擎补丁**：在模型中间层（默认 20–35 层）注入低秩记忆专家，支持热加载（实测 108ms）、capture 采集、
  多卡按层分布，graph replay 安全。
- **训练器**（Python）：对话摘要（digest）→ 停引擎采集 teacher 隐状态（capture）→ PyTorch 训练
  `up/down/gate` → 保存 `moemem-1` safetensors → 重启并热加载。
- **DSH 插件**（Node + Web UI）：自动采集对话、SQLite 记忆账本、空闲/定时/手动整理、三种写入模式
  （auto / mixed / confirm）、版本快照/回滚/导入导出/备份、Web 面板与诊断事件。

接口契约见 [`docs/CONTRACT.md`](docs/CONTRACT.md)。

v2 升级规格与验收记录见 [`docs/V2_UPGRADE_SPEC.md`](docs/V2_UPGRADE_SPEC.md)。

## 记忆召回路径（当前生产配置）

2026-12-25 的真机对比实验表明：低秩 SiLU 记忆专家即使做了 teacher-forcing 多 token 对齐，
在**未见的改写 query** 上仍无法稳定泛化（训练集可见 query 可拟合，但 held-out 改写与通用题
门控均会失败）。按 PRD §4「精确事实走外部轻量检索」的边界，当前生产配置采用：

- 引擎专家仍保留、可热加载/可训练，但加载 `zero-prod-0.1` 零权重，避免不成熟的权重污染输出；
- `serve/server.py` 在 `Service.prepare` 中把 MoMem SQLite 里 `consolidated=1` 的记忆摘要/详情
  合并为一条 system 消息（开关 `STRATA_MOEMEM_CONTEXT=1`），因此裸请求也能正确回答用户事实；
- 训练/采集/digest 请求用 `"moemem_context": false` 显式跳过注入，避免污染 teacher/base 对齐；
- 暂停（`settings.paused=true`）时自动不再注入。

相关补丁在 `engine/patches/strata-server-moemem.patch`，测试/实验脚本与数据留在本机 `/tmp`。

## 目录

```
docs/CONTRACT.md           engine / trainer / plugin 三方接口契约（§0 路径、§1 权重格式、§2 引擎、§3 trainer、§4 账本、§5 验收）
engine/                    Strata C++/CUDA 与 server.py 补丁 + 应用/构建/重启脚本（见 engine/README.md）
trainer/                   Python 包 moemem_trainer（权重、模型、digest、capture、训练、pipeline）
plugin/                    DSH bundle `dsh-moemem`（host 插件 + Web 客户端 + 测试，见 plugin/README.md）
scripts/                   引擎冒烟测试与部署辅助脚本
```

## 架构

```
DSH 会话事件 ──▶ plugin (dsh-moemem)
                    │  pending_turns (SQLite)
                    │  空闲/定时/手动触发
                    ▼
              trainer job.json ──▶ moemem_trainer.pipeline
                    │
                    ├─ digest：POST /v1/chat/completions（Qwen4 模型）
                    ├─ capture：停 Strata → STRATA_MOEMEM_CAPTURE=1 STRATA_MOEMEM_DISABLE=1 启动
                    │           对每条记忆 query + 通用问题采样，flush cap_<L>.f32
                    ├─ train：PyTorch 训练 gate/up/down（契约损失，CPU/CUDA 自动选择）
                    └─ 重启 Strata → POST /v1/memory/reload 热加载
                    ▼
        ~/.local/share/moemem/{moemem.db, memory.safetensors, snapshots/, checkpoint.safetensors}
                    │
              engine（Strata + server.py）
                    │  Verifier/record_window、Prefill::run_impl、layer.cpp 三个挂接点
                    ▼
        每层 x += sigmoid(dot(gate_w,x)/sqrt(D)+gate_b) * down(up(x))
```

## 快速开始

### 1. 引擎

```bash
bash /home/lshan/moemem/engine/scripts/apply.sh    # 打补丁 + 构建 /data3/strata-build/strata
# 确认 /data3/dflash2/config-8081.json 的 args 含：
#   "--memory-expert", "/home/lshan/.local/share/moemem/memory.safetensors"
bash /home/lshan/moemem/engine/scripts/restart.sh  # 重启服务
curl -s http://127.0.0.1:8081/v1/memory/status
```

### 2. Trainer

```bash
cd /home/lshan/moemem/trainer
python3 -m pytest -q          # 64 tests
PYTHONPATH=/home/lshan/moemem/trainer python3 -m moemem_trainer.pipeline --job /path/job.json
```

Job JSON 见 `docs/CONTRACT.md` §3.1；模式 `digest` / `train` / `full`。训练器默认自动选择设备
（本机 PyTorch CUDA 13 不再包含 V100/sm_70 kernel，会自动回退 CPU；也可在 `settings.device` 显式指定）。

### 3. DSH 插件

```bash
cd /home/lshan/moemem/plugin
node --test                   # 53 tests
```

安装到 web profile（二选一）：

```text
# A. 在 DSH 中调用 plugin_manager：action=install_bundle, target=/home/lshan/moemem/plugin
# B. 手工：把 plugin 目录 link 进 ~/.dsh/profiles/web，并在其 cordis.patch.yml 追加：
#    - insert:
#        - id: moemem
#          name: 'dsh-moemem'
```

安装后刷新 DSH Web GUI，输入框 dock 会出现记忆状态图标，点击打开面板。HTTP API 位于
`/api/moemem/*`（仅 owner 会话 + 同源）。详见 `plugin/README.md`。

## 实测记录（2026-12-24/25）

- `plugin`：`node --test` 53 tests，全通过。
- `trainer`：`python3 -m pytest -q` 64 passed。
- 引擎：`ninja strata` 构建成功（sm_70）；`verify`/`prefill`/`decode` 三条路径均挂接 memory expert；
  `MEMCAPTURE`/`MEMCAPCLEAR` 可用；`/v1/memory/reload` 引擎侧约 108ms。
- 当前生产配置：引擎加载 `zero-prod-0.1`（20–35 层 rank 64 零权重）；server 开启
  `STRATA_MOEMEM_CONTEXT=1`。裸请求 `我一般几点起床跑步？` 回答「6:30 / 5 公里」，耗时约 0.76s；
  通用请求（讲笑话）正常，无记忆串味。
- 训练/实验：完整采集 12 条记忆 × 14 条 query 共 168 条 teacher/base 样本（`/tmp/fixed_exp.npz`）；
  离线线性拟合可见 query 训练 cos≈1.0、held-out cos≈0.79，但真机生成仍不能可靠泛化，因此生产按
  上述外部检索路径交付（详见引擎/训练器 README 的「限制」）。

## 安全

- 插件 API 仅 owner 会话可调用，拒绝跨站请求，JSON 请求体上限 1MB（导入 128MB）。
- 无痕模式（全局/单会话）与暂停状态不采集对话；敏感记忆不自动内化。
- 配置文件、备份、训练 job 可能含 API key / 对话内容，注意目录权限（配置以 0600 写入）。
- 引擎 HTTP 服务仅监听 `127.0.0.1`；`/v1/memory/*` 的 POST 需要同源 + owner 校验。

## 性能与限制

- 记忆权重：16 层 × rank 64 × hidden 2048 ≈ 8.4MB（契约允许 150–300MB，可提高 rank/层数；当前为轻量配置）。
- 热加载：108ms（目标 <500ms）；权重在 host 转为 FP32 后复制到对应 device。
- 训练：本机 V100（sm_70）在 CUDA 13 PyTorch 下无 kernel，自动/手动回退 CPU；CPU 训练小样本可行。
- 通用样本 gate：训练损失含通用问题约束（见 trainer `train.py`），避免记忆专家污染通用能力。
- 权重专家限制：当前 head/低秩 SiLU 适配器对未见改写 query 泛化不足；生产召回依赖
  `STRATA_MOEMEM_CONTEXT=1` 的外部检索注入，权重专家作为实验/热切换通道保留。
- 训练完成会自动 `POST /v1/memory/reload` 加载新权重；生产使用外部检索时建议保留零权重，
  或训练后确认门控/召回指标再保留新权重。

## 卸载

1. 从 DSH web profile 移除 `dsh-moemem` 依赖与 `cordis.patch.yml` 中的 `moemem` 项，重启 DSH Web。
2. 停止服务后从 `config-8081.json` 移除 `--memory-expert` 参数；必要时 `git -C /data3/strata-src checkout -- .`
   并删除新增的两个 `memory_expert.*` 文件，重新构建。
3. 删除 `~/.local/share/moemem`（账本、权重、快照、备份）；该操作不可恢复，先确认。

## 与契约的偏差

- 插件未提供 Cordis Config schema，改用自有配置校验；增加 `/events`、`/config`、`/backup`、
  `/memories` GET、`/snapshots/import|export` 等扩展接口。
- 引擎在 `Verifier::record_window`（实际 serve 路径）新增挂接点，与契约 §2.3 的 prefill/decode 挂接点并存。
- 训练器默认使用小随机初始化（契约允许零初始化或小随机）；`/v1/memory/reload` 失败在 trainer 结果中
  为非致命 `reloaded:false`。

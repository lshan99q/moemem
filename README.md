# MoEMem

为本地 Strata 推理引擎（DFlash2 / Qwen4-35B-A3B）提供**长期记忆**的独立网关与训练系统，适用于任意 OpenAI 兼容客户端（DSH、Web 聊天客户端、脚本等）：

- **独立记忆网关与 WebUI**（`gateway/`，Node.js）：透明代理 `/v1/*`（SSE 零首字额外缓冲）、旁路采集对话、SQLite 记忆台账、多专家完全隔离（独立台账/权重/快照/备份）、空闲/定时/手动睡眠整理、Google Material Design 3 风格独立管理面板（`http://127.0.0.1:8083/ui`）。
- **引擎补丁**（`engine/`）：在模型中间层（默认 20–35 层）注入低秩记忆专家，支持热加载（实测 108ms）、capture 采集、多卡按层分布，graph replay 安全。
- **训练器**（`trainer/`，Python）：对话摘要（digest）→ 停引擎采集 teacher 隐状态（capture）→ PyTorch 训练 `up/down/gate` → 保存 `moemem-1` safetensors → 重启并热加载。

> **客户端集成策略**：当前**不再提供任何 DSH 客户端插件或薄开关插件**。客户端只需将 OpenAI-compatible `baseURL` 指向 `http://127.0.0.1:8083/v1`；所有记录开关（无痕模式、暂停自动学习）、写入/采集/召回模式、多专家切换、待入脑台账与快照备份均统一在独立 WebUI（`http://127.0.0.1:8083/ui`）中切换控制。

相关规格文档：
- 接口契约：[`docs/CONTRACT.md`](docs/CONTRACT.md)
- v2 升级规格与验收记录：[`docs/V2_UPGRADE_SPEC.md`](docs/V2_UPGRADE_SPEC.md)
- v3 端到端词表级自蒸馏规格：[`docs/V3_E2E_WEIGHT_SPEC.md`](docs/V3_E2E_WEIGHT_SPEC.md)
- v4 独立网关架构规格：[`docs/V4_GATEWAY_REFACTOR_SPEC.md`](docs/V4_GATEWAY_REFACTOR_SPEC.md)
- v4.1 多专家与独立 WebUI 规格：[`docs/V4_1_MULTI_EXPERT_UI_SPEC.md`](docs/V4_1_MULTI_EXPERT_UI_SPEC.md)

## 独立代理网关与 WebUI（默认端口 8083）

```bash
# 启动网关（默认仅监听 127.0.0.1:8083，上游指向 Strata 8081）
node gateway/bin/moemem-gateway.js --host 127.0.0.1 --port 8083 --upstream http://127.0.0.1:8081

# 浏览器打开管理面板
# http://127.0.0.1:8083/ui
```

- **零插件接入**：将 DSH 或任意 OpenAI 兼容客户端的 `baseURL` 配置为 `http://127.0.0.1:8083/v1` 即可。
- **WebUI 统一控制**：在 `http://127.0.0.1:8083/ui` 提供四页管理工作台（`#dashboard` 仪表盘、`#experts` 记忆专家、`#ledger` 记忆台账、`#settings` 设置），支持一键切换无痕模式、暂停/恢复自动学习、立即触发睡眠整理、切换激活专家、管理台账与自定义备份命名规则（零 CDN，完全离线运行，支持浅色/深色主题）。
- **请求级控制透传（可选）**：网关在转发上游前自动剥离 `body.moemem.*` 与 `X-MoEMem-*` 控制字段；日常直接通过 WebUI 全局切换即可，脚本/高级调用方仍可按需传参覆盖单次请求行为。
- **数据目录**：默认位于 `~/.local/share/moemem/`；首次启动自动兼容接管既有 `moemem.db` 为 `default` 专家，多专家注册表保存在 `~/.local/share/moemem/experts.json`。

### 白模（bootstrap prior）生成命令

预置白模 `gateway/assets/memory_v0_bootstrap.safetensors`（rank=256，layers=20–35，约 32.1 MiB）已随仓库入库，首次启动网关或创建专家时开箱即用（其它 `*.safetensors` 个人权重与快照仍保持 gitignore）。如需在停掉 8081 后重新训练生成：

```bash
cd /home/lshan/moemem/trainer
/home/lshan/.venv-moemem-v100/bin/python -m moemem_trainer.pipeline \
  --job /path/to/bootstrap-job.json
# bootstrap-job.json 关键字段:
#   mode: "bootstrap"
#   engine: {memory_rank: 256, memory_layers: "20-35", base_model: "/data3/moemem-hf-base-4bit"}
#   settings: {epochs: 8, trainer: "e2e-v3"}
#   bootstrap: {prior_path: "trainer/data/bootstrap_prior.jsonl",
#               output: "~/.local/share/moemem/memory_v0_bootstrap.safetensors"}
cp ~/.local/share/moemem/memory_v0_bootstrap.safetensors \
   /home/lshan/moemem/gateway/assets/memory_v0_bootstrap.safetensors
```

训练完记得用 `--memory-expert /data3/moemem-v3-work/memory_v3_ckpt.safetensors` 恢复生产权重，或调用 `POST /api/moemem/experts/default/activate`。

## v3 模块（端到端反向传播权重内化）

- **数据增强**（`trainer/moemem_trainer/augment.py`）：每条记忆合成 24 条（20–30）覆盖 direct/colloquial/scenario/correction/cross 五种风格的问法，按 20% 切出 held-out（至少 3–4 条，绝不进入训练集），用在线 Strata `[MoEMem 长期记忆]` System Prompt + `reasoning_effort=off` 生成 teacher 回答，并生成 60 条（50–100）通用锚定问答。
- **Parity Gate**（`trainer/moemem_trainer/parity.py`）：生成 rank=64、层 20–35 的非零 `parity_probe.safetensors`，对比 PyTorch 与 Strata 8081 的 top-10 logits 偏移（方向余弦 ≥ 0.70 或 Top-5 重合；Top-10 重合 ≥ 80%），强制 `--memory-skip-threshold 0.0`。
- **端到端蒸馏**（`e2e_model.py` / `e2e_train.py`）：同一份 4-bit 底座复用 teacher/student；teacher 无梯度、带记忆 System Prompt，student 纯裸输入 + 层 20–35 记忆专家前向注入；只对 answer token 计算 `0.5*CE + 0.5*T²*KL(T=2.0)`（pinned 权重 1.5），通用样本用 base 的 KL 锚定 + `0.05*mean(Δ_gen²)`；FP32 专家主权重 + FP16 计算、AdamW 5e-4 cosine + 10% warmup、wd 0.01、clip 1.0、micro-batch=1/grad-accum=8、早停；导出标准 `moemem-1`（`activation=silu`、`trainer=e2e-v3`），兼容 `MEMLOAD` / `/v1/memory/reload`。
- **pipeline 分支**：job 设置 `settings.trainer="e2e-v3"`（网关默认写入）时走 augment → E2E 训练 → 重启 Strata → 热加载 → post-train eval（`moemem_context:false` 盲测）；默认仍保留原 v2 流程与零权重/上下文兜底。
- **召回模式**：网关支持 `recallMode = weight_only | hybrid | context_fallback`，可在 WebUI「设置」中随时切换。`context_fallback` 加载零权重快照并只走上下文注入；`hybrid` 仅轻量注入未入权（`consolidated=0`）记忆；`weight_only` 完全关闭上下文。训练 held-out < 70% 时自动保留上一版健康快照、拒绝合并并在面板告警。
- **实测边界**：本机双 V100 显存由生产 Strata 占用，35B 全量训练需在空闲显存窗口执行；新增模块、pipeline 分支、网关门禁与引擎/服务端补丁均通过单测与 mock 验证，真机命令与路径已就绪。

## 记忆召回路径（当前生产配置）

2026-12-25 的真机对比实验表明：低秩 SiLU 记忆专家即使做了 teacher-forcing 多 token 对齐，在**未见的改写 query** 上仍无法稳定泛化（训练集可见 query 可拟合，但 held-out 改写与通用题门控均会失败）。按 PRD §4「精确事实走外部轻量检索」的边界，当前生产配置采用：

- 引擎专家仍保留、可热加载/可训练，但加载零权重或经验证的快照，避免不成熟的权重污染输出；
- `serve/server.py` 在 `Service.prepare` 中把 MoEMem SQLite 里 `consolidated=1` 的记忆摘要/详情合并为一条 system 消息（开关 `STRATA_MOEMEM_CONTEXT=1`），因此裸请求也能正确回答用户事实；
- 训练/采集/digest 请求用 `"moemem_context": false` 显式跳过注入，避免污染 teacher/base 对齐；
- 在 WebUI 开启无痕或暂停（`settings.paused=true`）时自动停止采集/注入。

相关补丁在 `engine/patches/strata-server-moemem.patch`。

## 目录

```
docs/                      接口契约与各版本升级规格（CONTRACT / V2 / V3 / V4 / V4.1）
gateway/                   独立记忆网关与 WebUI（OpenAI 反代、SQLite 台账、多专家、调度器、:8083/ui）
engine/                    Strata C++/CUDA 与 server.py 补丁 + 应用/构建/重启脚本（见 engine/README.md）
trainer/                   Python 包 moemem_trainer（权重、模型、digest、capture、训练、pipeline）
scripts/                   全套校验与引擎冒烟测试脚本
```

## 架构

```
任意 OpenAI 兼容客户端（DSH / Chat UI / 脚本）
        │  POST http://127.0.0.1:8083/v1/chat/completions
        ▼
  gateway (127.0.0.1:8083)  ◀──▶  独立 WebUI (http://127.0.0.1:8083/ui)
        │  1) 透明反代 SSE 到上游 Strata 8081（剥离控制字段）
        │  2) 旁路采集 pending_turns（受 WebUI 无痕/暂停/采集策略控制）
        │  3) 空闲 / 定时 / 手动触发睡眠巩固
        ▼
  trainer job.json ──▶ moemem_trainer.pipeline
        ├─ digest：对话归纳与台账合并
        ├─ capture / augment：采集 teacher 隐状态或蒸馏样本
        ├─ train：PyTorch 训练 gate/up/down（CPU/CUDA 自动选择）
        └─ 重启 Strata → POST /v1/memory/reload 热加载
        ▼
  ~/.local/share/moemem/{experts.json, moemem.db, memory.safetensors, snapshots/, backups/}
        │
  engine（Strata 8081 + server.py）
        │  Verifier/record_window、Prefill::run_impl、layer.cpp 三个挂接点
        ▼
  每层 x += sigmoid(dot(gate_w,x)/sqrt(D)+gate_b) * down(up(x))
```

## 快速开始

### 1. 引擎（Strata 8081）

```bash
bash /home/lshan/moemem/engine/scripts/apply.sh    # 打补丁 + 构建 /data3/strata-build/strata
# 确认 /data3/dflash2/config-8081.json 的 args 含：
#   "--memory-expert", "/home/lshan/.local/share/moemem/memory.safetensors"
bash /home/lshan/moemem/engine/scripts/restart.sh  # 重启服务
curl -s http://127.0.0.1:8081/v1/memory/status
```

### 2. 训练器（Trainer）

```bash
cd /home/lshan/moemem/trainer
python3 -m pytest -q
PYTHONPATH=/home/lshan/moemem/trainer python3 -m moemem_trainer.pipeline --job /path/job.json
```

Job JSON 见 `docs/CONTRACT.md` §3.1；模式 `digest` / `train` / `full` / `bootstrap`。训练器默认自动选择设备（本机 PyTorch CUDA 13 不再包含 V100/sm_70 kernel，会自动回退 CPU；也可在 `settings.device` 显式指定）。

### 3. 独立网关与 WebUI（Gateway 8083）

```bash
cd /home/lshan/moemem/gateway
node --test test/*.test.js    # 网关单测
node bin/moemem-gateway.js --host 127.0.0.1 --port 8083 --upstream http://127.0.0.1:8081
```

启动后：
1. 将客户端（如 DSH 的 OpenAI-compatible provider）`baseURL` 指向 `http://127.0.0.1:8083/v1`。
2. 打开 `http://127.0.0.1:8083/ui` 管理记忆专家、台账、无痕/暂停开关、召回模式与备份。

## 安全

- 网关与引擎默认仅监听 `127.0.0.1`；网关管理 API `/api/moemem/*` 支持配置 `MOEMEM_GATEWAY_TOKEN` Bearer 鉴权，JSON 请求体上限 1MB（导入 128MB）。
- WebUI 开启无痕模式或暂停自动学习后停止采集对话；敏感记忆可在混合/确认模式下人工审核再内化。
- 配置文件、备份、训练 job 可能含 API key / 对话内容，注意目录权限（配置以 0600 写入）。

## 性能与限制

- 记忆权重：16 层 × rank 64 × hidden 2048 ≈ 8.4MB，rank 256 ≈ 33.6MB（可按专家自由配置 64–1024）。
- 热加载：实测约 108ms（目标 <500ms）；权重在 host 转为 FP32 后复制到对应 device。
- 训练：本机 V100（sm_70）在 CUDA 13 PyTorch 下无 kernel，自动/手动回退 CPU；CPU 训练小样本可行。
- 通用样本 gate：训练损失含通用问题约束（见 trainer `train.py`），避免记忆专家污染通用能力。
- 权重专家限制：当前 head/低秩 SiLU 适配器对未见改写 query 泛化不足；生产召回依赖 `STRATA_MOEMEM_CONTEXT=1` 的外部检索注入，权重专家作为实验/热切换通道保留。

## 卸载

1. 停止 `moemem-gateway` 进程，并将客户端的 `baseURL` 改回直连上游（如 `http://127.0.0.1:8081/v1`）。
2. 停止引擎服务后从 `config-8081.json` 移除 `--memory-expert` 参数；必要时在 Strata 源码目录回滚补丁并重新构建。
3. 删除 `~/.local/share/moemem`（账本、权重、快照、备份）；该操作不可恢复，先确认。

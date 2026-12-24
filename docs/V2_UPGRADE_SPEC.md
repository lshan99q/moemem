# MoEMem v2.0 工程升级规格书（Engine / Trainer / Hippocampus Digest）

> **目标仓库**：`/home/lshan/moemem`  
> **适用对象**：执行编码、构建与真机验收的工程 Agent  
> **关联契约**：[`docs/CONTRACT.md`](./CONTRACT.md)  
> **硬件与运行时基线**：`2 × NVIDIA Tesla V100-SXM2-16GB`（Volta `sm_70`）、自编 Strata 0.1.90 + DFlash2（`/data3/strata-src` → `/data3/strata-build/strata`，端口 `8081`）、`Qwen4-35B-A3B-abliterated-UD-IQ4_XS`（40 层，hidden=2048）。  
> **运行设定**：允许“睡眠期（Sleeping）”短暂停服整理记忆，优先攻克**真实记忆召回率、门控激活、非线性能量与类人脑海马体整理**三大核心问题。

---

## 0. v1.0 实测根因诊断（为什么必须升级）

根据 v1.0 实测记录与源码审计，当前实现存在 4 个导致“链路跑通但模型几乎记不住”的根本缺陷：

1. **门控死锁导致推理 100% 跳过（严重 Bug）**：
   - `model.py` 与 `train.py` 将 `gate_b` 初始化为 `-5.0`（$\sigma(-5.0) = 0.0067$），梯度几乎消失；5 epoch 实测 `memory_gate_mean = 0.0072`、`generic_gate_mean = 0.0069`。
   - 引擎默认 `--memory-skip-threshold 0.01`，由于 `0.0072 < 0.01`，**推理阶段所有记忆专家层均被直接跳过，未参与实际计算**。
2. **纯线性低秩投影表达力不足**：
   - `memory_expert.cu` 与 `model.py` 当前计算 `delta = down @ (up @ x)`，缺少非线性激活函数，本质仅为低秩线性矩阵，极易在多条记忆间串味。
3. **单 token 静态隐状态对齐（无法学会完整多 token 回答）**：
   - `capture.py` 使用 `max_tokens=1` 仅捕获 prompt 最后一个 token 的隐状态 `[L, D]`，且 16 层彼此孤立拟合 `MSE(x_b + delta, x_t)`。生成回答的第 2~N 个 token 从未被监督，且前层残差修改会引发后层级联偏移。
   - `/v1/memory/capture/clear` 当前为空操作，跨请求捕获缓冲未显式清零。
4. **扁平记忆账本缺乏类人脑海马体筛选机制**：
   - `digest.py` 与 `plugin/src/db.js` 仅做扁平 `add/update/discard`，缺乏突触强度、艾宾浩斯衰减、主题反刍抽象与“入新皮层（权重）”分级门槛，容易把一次性琐事硬塞进权重。

---

## 1. 总体改造范围与工作包划分

本次升级拆分为 **3 个顺序衔接、可独立验收的工作包（WP）**，建议按 **WP-A → WP-B → WP-C** 依次实施并回归：

| 工作包 | 核心目标 | 负责文件范围（`ownedFiles`） |
| :--- | :--- | :--- |
| **WP-A：Engine 升级** | 加入 `SiLU` 非线性 + 多 token 序列捕获缓冲 + 真正的 `capture/clear` | `engine/patches/moemem-strata.patch`、`engine/patches/strata-server-moemem.patch`、`engine/README.md`、`/data3/strata-src` 对应源码与 `serve/server.py` |
| **WP-B：Trainer 升级** | 同步 `SiLU` + 解除门控死锁（两阶段训练）+ Teacher Forcing 多 token 序列捕获与联合损失 | `trainer/moemem_trainer/{model.py,weights.py,capture.py,train.py,pipeline.py}` 及 `trainer/tests/*` |
| **WP-C：海马体整理升级** | SQLite Schema v2 + 突触强度/遗忘曲线 + 睡眠反刍归纳 + 入权分级门槛 + 面板状态/徽章 | `trainer/moemem_trainer/digest.py`、`plugin/src/{db.js,ledger.js,digest-merge.js,scheduler.js,http.js,client.js}` 及 `plugin/test/*` |

---

## 2. WP-A：Strata 引擎补丁升级（SiLU + 多 Token Capture + Clear）

### 2.1 记忆专家计算升级（零新增参数）
在 `engine/src/kernels/cuda/memory_expert.cu` 中，将隐藏层计算由纯线性升级为 **SiLU 非线性激活**：

```text
h     = SiLU(up @ x)              // SiLU(z) = z / (1.0f + expf(-z))
delta = down @ h
x    += gate * delta
```

* **权重格式兼容性**：保持 `layers.<L>.{up, down, gate_w, gate_b}` 张量名称与形状完全不变；metadata 中新增 `"activation": "silu"`（向后兼容：未标明该字段的旧文件仍可按 `silu` 或兼容逻辑加载，但在 `MEMINFO` / `/v1/memory/status` 中回传 `activation` 字段）。
* **性能要求**：`SiLU` 直接融合在 `up @ x` 写出到共享内存/中间缓冲的同一个 CUDA kernel 内，**禁止新增额外 kernel launch**，保持 CUDA Graph Replay 100% 安全。

### 2.2 多 Token 序列捕获（Multi-Token Capture）
将单行 capture 缓冲 `[hidden]` 升级为定长序列缓冲 `[MAX_CAP_TOKENS, hidden]`：

* **缓冲容量**：每层默认 `MAX_CAP_TOKENS = 128`（可用环境变量 `STRATA_MOEMEM_CAPTURE_MAX_TOKENS` 覆盖，范围 `1..512`）。
  * 显存开销：16 层 × 128 × 2048 × 4 bytes = **16 MB 总显存**（双 V100 每卡仅 **8 MB**）。
* **捕获语义**：
  * 每个挂载层在 device 端维护 `float* cap_buf`（`[MAX_CAP_TOKENS, hidden]`）与 `int* cap_count`（标量，记录当前已写入行数）。
  * 在 `Prefill::run_impl` 与 `Verifier::record_window`（`capture=true`）中，当本次输入有 `T` 行时：
    * 将最后 `keep = min(T, MAX_CAP_TOKENS)` 行顺序写入 `cap_buf[0 .. keep-1]`，并更新 `*cap_count = keep`（即保留本次 prefill/decode 的尾部 `keep` 个 token 隐状态，覆盖上一次写入，或在 `clear` 后从 0 开始）。
  * **严禁破坏 Graph Replay**：`cap_count` 与 `capture_enabled` 均通过 device 内存标志读取，kernel launch 拓扑保持静态不变。
* **新增真正清零命令 `MEMCAPCLEAR`**：
  * `generate.cpp` 新增 stdin 命令 `MEMCAPCLEAR` → 将所有层的 `cap_count` 异步清零（`cudaMemsetAsync`）并返回 `MEMCAPCLEARED`。
  * `serve/server.py` 将 `POST /v1/memory/capture/clear` 从空操作改为真正调用 `MEMCAPCLEAR`。
* **`MEMFLUSH <dir>` 输出格式升级**：
  * 对每层写出 `cap_<L>.f32`，字节数为 `K * hidden * 4`（row-major float32，`[K, hidden]`，其中 `K = cap_count`）。
  * `capture.json` 新增字段：
    ```json
    {
      "captured": true,
      "layers": [20, 21, ...],
      "hidden": 2048,
      "tokens": 24,
      "files": ["cap_20.f32", ...]
    }
    ```

### 2.3 WP-A 禁区与验收
* **NEVER**：禁止破坏 `CMAKE_CUDA_ARCHITECTURES=70`（Volta `sm_70`）编译；禁止引入 `bfloat16` 或 `sm_80+` 专属指令；禁止在 `batch_on()` 时做阻塞性显存重分配。
* **验收**：
  1. `bash /home/lshan/moemem/engine/scripts/apply.sh` 编译零报错；
  2. `POST /v1/memory/reload` 引擎耗时 `< 500ms`；
  3. 跑 `STRATA_MOEMEM_CAPTURE=1` 发一段 20+ token 的 prompt，`capture/clear` → 请求 → `capture/flush` 后，验证 `capture.json` 中 `tokens >= 16` 且 `cap_20.f32` 大小为 `tokens * 2048 * 4` 字节、无 NaN/Inf。

---

## 3. WP-B：Trainer 升级（解门控死锁 + 多 Token 序列对齐）

### 3.1 模型结构与初始化（`model.py` / `weights.py`）
1. **同步 SiLU 非线性**：
   ```python
   h = torch.nn.functional.silu(torch.einsum("...ld,lrd->...lr", x, self.up))
   raw = torch.einsum("...lr,ldr->...ld", h, self.down)
   ```
2. **解除门控死锁**：
   * `gate_b` 默认初始化从 `-5.0` 调整为 **`-2.0`**（$\sigma(-2.0) \approx 0.119$，梯度健康且默认低激活）。
   * 训练初始化时：`up` 使用 Kaiming/小正态初始化（`std = 1 / sqrt(hidden)`），`down` 使用零初始化（或极小随机 `1e-3`），确保初始输出几乎为 0 但 `down` 具备非零梯度。
3. **元数据字段**：`weights.py` 的 `memory_metadata()` 增加 `"activation": "silu"`，兼容读取无此字段的 v1 权重文件。

### 3.2 Teacher Forcing 多 Token 序列捕获（`capture.py` / `pipeline.py`）
放弃 `max_tokens=1` 单点抓取，改为**完整回答轨迹对齐**：

1. **生成 Teacher 标准回答**：
   * 对每条进入训练池的记忆及其 `queries`（建议每条记忆 3~5 个不同问法），在 **Teacher 模式**（System Prompt 注入该条及关联记忆）下调用 `/v1/chat/completions`（`max_tokens=64, temperature=0, reasoning_effort="off"`），获得简洁准确的标准回答 `answer`（若回答为空或过短则跳过）。
2. **多 Token 轨迹捕获**：
   * 构造完整对话消息：`base_msgs = [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]`，以及带记忆系统提示词的 `teacher_msgs = [{"role": "system", "content": memory_prompt}, *base_msgs]`。
   * **估算对齐尾部长度**：先对 `teacher_msgs` 调用 `clear` → `chat(max_tokens=1)` → `flush`，得到 `[K_t, L, D]`；再对 `base_msgs` 调用 `clear` → `chat(max_tokens=1)` → `flush`，得到 `[K_b, L, D]`。
   * **尾部精确对齐切片**：因为两条序列的结尾都是完全相同的 `user + assistant(answer)`，取 `T_align = min(K_t, K_b, answer_token_budget)`（建议取回答段及紧邻的 assistant 起始位，默认截取末尾 `min(K_t, K_b, 48)` 个 token），得到严格逐 token 一一对应的 `x_b[T_align, L, D]` 与 `x_t[T_align, L, D]`！
   * 通用负样本（`generic.py`）采用同样流程（`base_msgs` 仅单次捕获，`x_t = x_b`，截取末尾 `min(K, 16)` 个 token）。
3. **Dataset 升级**：
   * `Dataset.base` / `Dataset.teacher` 保持 `[N_tokens, L, D]` 形状（`N_tokens` 为所有样本拼接后的总 token 采样点数），无需破坏 `.npz` 底层 3D 数组结构，新增 `sample_weights`（可选，Pin 核心记忆权重 `1.5`，普通记忆 `1.0`）。

### 3.3 两阶段训练与损失函数升级（`train.py`）
彻底解决 `memory_gate_mean` 拉不上去的问题，并提升方向对齐精度：

1. **分组学习率（Param Groups）**：
   * `gate_w`、`gate_b` 使用独立高学习率：`lr_gate = lr * 5.0`（默认 `lr = 1e-3`, `lr_gate = 5e-3`）。
   * `up`、`down` 使用基础学习率 `lr`。
2. **两阶段训练调度（默认 `epochs = 80`）**：
   * **Phase 1（门控预热，前 15% epochs，至少 8 epochs）**：
     * 冻结或弱化 `up/down` 权重，主攻门控分离损失：
       $$\mathcal{L}_{\text{gate}} = 0.4 \cdot \text{BCE}(g_{\text{mem}}, 0.85) + 0.8 \cdot \text{BCE}(g_{\text{gen}}, 0.0)$$
     * 促使模型在进入特征拟合前，先清晰学会“何时开门、何时闭嘴”。
   * **Phase 2（联合拟合，剩余 85% epochs）**：
     * **记忆样本损失**（归一化 MSE + 余弦方向对齐 + 门控维持）：
       $$\Delta_{\text{target}} = x_t - x_b, \quad \mathcal{L}_{\text{mem}} = \frac{\text{MSE}(\Delta, \Delta_{\text{target}})}{\text{mean}(\Delta_{\text{target}}^2) + 10^{-6}} + 0.3 \cdot (1 - \cos(\Delta, \Delta_{\text{target}})) + 0.25 \cdot \text{BCE}(g_{\text{mem}}, 0.85)$$
     * **通用样本损失**（强抑制误触发）：
       $$\mathcal{L}_{\text{gen}} = \text{generic\_ratio} \cdot \text{MSE}(\Delta, 0) + 0.6 \cdot \text{BCE}(g_{\text{gen}}, 0.0)$$
     * **低层温和阻尼（防级联偏移）**：对挂载层的前 1/3 层（如 20–24 层）施加轻微残差范数惩罚 `0.02 * mean(delta^2)`，引导主要记忆特征注入集中在语义更稳定的中后层（25–35 层）。
3. **训练质量门禁指标**：
   * `TrainOutcome.metrics` 新增 `gate_separation = memory_gate_mean - generic_gate_mean` 与 `cosine_sim`。
   * 达标阈值：`memory_gate_mean >= 0.65`、`generic_gate_mean <= 0.03`、`gate_separation >= 0.60`。

### 3.4 WP-B 验收
1. `cd /home/lshan/moemem/trainer && python3 -m pytest -q` 全部通过（补充 SiLU、多 token 对齐切片、两阶段门控分离合成单测）。
2. 合成数据单测验证：20 个 epoch 内 `memory_gate_mean > 0.70` 且 `generic_gate_mean < 0.03`。

---

## 4. WP-C：类人脑海马体记忆整理升级（Digest + Plugin Ledger）

### 4.1 SQLite Schema v2 无损迁移（`plugin/src/db.js`）
`SCHEMA_VERSION` 升级为 `2`，对现有 `memories` 表执行幂等列检查迁移（旧库数据 100% 保留）：

| 新增列 | 类型与默认值 | 语义 |
| :--- | :--- | :--- |
| `importance` | `INTEGER NOT NULL DEFAULT 3` | 重要性评分 `1..5`（1=琐事，3=常规长期，5=核心身份/重大事实） |
| `mentions` | `INTEGER NOT NULL DEFAULT 1` | 被提及/唤醒总次数 |
| `strength` | `REAL NOT NULL DEFAULT 1.0` | 突触强度（`0.0..5.0`），随时间衰减、随提及强化 |
| `entities_json` | `TEXT NOT NULL DEFAULT '[]'` | 关联实体标签数组（如 `["橘子","宠物"]`），用于联想聚类 |
| `consolidated` | `INTEGER NOT NULL DEFAULT 0` | 是否已成功内化进当前 `memory.safetensors`（`0/1`） |

### 4.2 睡眠期反刍整理（`trainer/moemem_trainer/digest.py`）
升级消化提示词与解析器，支持类人脑的 5 种动作：
* `add`：新增长期记忆（必须输出 `importance: 1..5`、`entities: [...]`、`queries: 3~5条不同视角问法`）。
* `update`：时间线演变更新（保留“以前 A → 现在 B”脉络）。
* `reinforce`：新对话再次印证了已有记忆，不重写正文，仅回传 `id` 触发强度强化（`mentions += 1`、`strength += 0.5`）。
* `consolidate`：将多条同一主题的零碎旧记忆（传入 `source_ids: [...]`）抽象合并为一条高层长期认知（旧条目归档，不堆积流水账）。
* `discard`：明确失效或错误的记忆。

### 4.3 艾宾浩斯衰减与入新皮层分级门槛（`plugin/src/ledger.js` / `digest-merge.js`）
1. **每次睡眠整理前执行衰减**：
   * 对所有 `pinned = 0` 且距 `last_used_at` 超过 1 天的记忆：`strength = max(0.05, strength * exp(-days / 30.0))`。
   * `pinned = 1` 的核心记忆免疫衰减（`strength` 锁定 `>= 3.0`）。
2. **入权重（新皮层）分级筛选**：
   * 仅当记忆满足以下任一条件时，才进入本次睡眠训练池：
     * `pinned == 1`；或
     * `importance >= 3` 且 `strength >= 0.6`；或
     * `mentions >= 2` 且 `strength >= 0.6`。
   * 未达门槛的零碎记忆留在海马体账本中观察，不污染权重；若后续再次被提及导致 `mentions >= 2`，自动晋升入权。
3. **核心老记忆重放（Sleep Replay）**：
   * 每次睡眠训练除本次新增/更新的待入权记忆外，自动从已入权记忆中抽取 `pinned = 1` 及 `strength` 排名前 `K`（默认 `K = 10`）的老记忆一起参与训练，防止新记忆覆盖旧核心记忆。
4. **面板 UI 同步（`plugin/src/client.js` / `http.js`）**：
   * 记忆卡片新增轻量徽章：`已入脑`（`consolidated=1`）/ `海马体暂存`（`consolidated=0`）、强度条（`strength`）、提及次数（`×N`）。
   * 睡眠训练期间顶部状态灯显示：`睡眠整理记忆中...`（附当前阶段：`消化 / 采集 / 训练 / 唤醒`）。

### 4.4 WP-C 验收
1. `cd /home/lshan/moemem/plugin && node --test` 全部通过（覆盖 Schema v1→v2 迁移、衰减公式、入权门槛过滤、`reinforce/consolidate` 合并逻辑）。

---

## 5. 端到端真机闭环验收标准（Definition of Done）

所有代码合并后，必须在双 V100 本机执行一次**完整真机盲测**，全部满足以下指标方可验收通过：

1. **单元与构建全绿**：
   * `engine`: `apply.sh`（`ninja strata` sm_70 Release）通过；
   * `trainer`: `pytest -q` 全通过；
   * `plugin`: `node --test` 全通过。
2. **门控分离达标**：
   * 使用 3~5 条全新私人事实（如自定义宠物名、项目代号、饮食偏好）跑完完整 `full` job，训练日志满足：
     * `memory_gate_mean >= 0.65`
     * `generic_gate_mean <= 0.03`
     * `reloaded: true` 且热加载 `< 500ms`
3. **无上下文真机盲测（核心验收）**：
   * 直接向 `http://127.0.0.1:8081/v1/chat/completions` 发送**完全不含历史记录、不含任何 System Prompt 的裸请求**询问上述私人事实：
     * 私人记忆盲测答对率 **≥ 80%**（能直接说出准确实体/偏好）；
     * 随机发送 5 道通用编码/常识题，回答流畅准确、无复读或记忆串味；
     * decode 速度相比未挂载记忆专家时损耗 **≤ 5%**。

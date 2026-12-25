# MoEMem v3.0 工程规格书：端到端反向传播权重内化（彻底告别外挂上下文）

> **目标仓库**：`/home/lshan/moemem`  
> **前置基线**：commit `3a9e7bc`（v2 引擎补丁、海马体账本与面板已就绪；当前生产因 v2 隐状态对齐无法在未见改写问法上泛化，临时回退到了 `STRATA_MOEMEM_CONTEXT=1` + 零权重）  
> **终极目标**：在 **关闭 `STRATA_MOEMEM_CONTEXT=0`（零 System Prompt、零外挂上下文）** 的纯权重模式下，通过**真正的端到端反向传播 + 词表级上下文自蒸馏（End-to-End Context Distillation）**，使 `Qwen4-35B-A3B` 的旁挂记忆专家在**未见过的改写问法（Held-out Paraphrases）**上实现稳定泛化召回，同时通用能力无退化。  
> **本机硬件与环境约束**：`2 × NVIDIA Tesla V100-SXM2-16GB`（Volta `sm_70`，双卡共 32GB 显存，不支持 `BF16` / `FlashAttention-2`）；系统 Python 为 `PyTorch 2.13+cu130`（已移除 `sm_70` kernel），必须使用独立 `sm_70` 兼容虚拟环境。

---

## 0. v2 泛化失败的根因与 v3 核心破局思路

| 维度 | v2（隐状态对齐捷径，已证伪） | v3（端到端词表级自蒸馏，本规格） |
| :--- | :--- | :--- |
| **反向传播深度** | 0 穿透：仅用冻结底座的中间隐状态做孤立 `MSE(x_b+delta, x_t)` | **全穿透**：梯度真实穿过第 20–39 层直至 `lm_head` 词表 `CE + KL` 损失 |
| **级联误差处理** | 16 层各自独立拟合，推理时前层残差引发后层级联漂移 | 端到端联合优化，后层自动协同消化前层残差 |
| **门控机制** | 2048 维单层硬门控 + `skip_threshold=0.01`，在 168 样本上严重过拟合，未见问法门控失效 | **软门控 / 平滑残差 + 通用题词表 KL 锚定**（`skip_threshold=0.0`），靠全网语义决定融合，彻底消除硬门控误杀 |
| **数据多样性** | 每条记忆仅 3~5 条固定问法 | 每条记忆由 Strata 合成 **20~30 条多视角/口语/交叉推理问法**，并严格切分 **20% Held-out 盲测集** |
| **专家容量** | `rank = 64`（8.4 MB） | 升级至 **`rank = 256`（33.6 MB）**（或 `512`），充分承载多条正交记忆 |

---

## 1. 工作包划分（按顺序实施，每步带硬门禁）

| 工作包 | 核心任务 | 负责范围 | 硬门禁（不通过禁止进入下一步） |
| :--- | :--- | :--- | :--- |
| **WP-0：环境与底座准备** | 搭建 `sm_70` PyTorch 虚拟环境 + 准备 HF 4-bit 底座权重 + 核对 `qwen4exp` PyTorch 前向 | `/home/lshan/.venv-moemem-v100`、`/data2/moemem-hf-base/` | 双 V100 `cuda:0/1` 能加载 4-bit `FP16` 底座跑通 1 步 `forward + backward` |
| **WP-1：挂载点数值对齐（Parity Gate）** | 精确对齐 PyTorch 与 Strata 0.1.90 的 `memory_expert` 注入位置、公式与精度 | `engine/`（如需微调 `skip_threshold`/接口）、`trainer/moemem_trainer/parity.py` | 同一非零测试 `.safetensors` 在 PyTorch 与 Strata 8081 上的输出差异在容差内（Top-10 token 重合度 ≥ 80%） |
| **WP-2：数据增强 + 端到端蒸馏训练器** | 升级样本合成（20~30 问法 + Held-out 切分）+ 实现双 V100 端到端 `CE + KL` 训练器 | `trainer/moemem_trainer/{augment.py,e2e_train.py,e2e_model.py,pipeline.py}` | 12 条测试记忆训练后，PyTorch 侧 Held-out 改写盲测答对率 ≥ 85%，通用题 KL < 0.05 |
| **WP-3：Strata 纯权重验收与插件切换** | 将 v3 权重热加载至 Strata 8081（`STRATA_MOEMEM_CONTEXT=0`）盲测 + 面板纯权重模式开关 | `plugin/src/{config.js,runtime.js,client.js}`、`/data3/dflash2/` | **关闭 `STRATA_MOEMEM_CONTEXT=0` 后**，Strata 8081 对 Held-out 未见改写问法盲测答对率 ≥ 80%，通用题无退化 |

---

## 2. WP-0：双 V100 (`sm_70`) 训练环境与 HF 底座准备

### 2.1 专用虚拟环境（解决系统 CUDA 13 不支持 V100 问题）
* 创建隔离环境：`/home/lshan/.venv-moemem-v100`（不污染系统 Python 与现有 Strata 环境）。
* 安装支持 Volta `sm_70` 的 PyTorch 版本（如 `torch==2.5.1+cu124` 或 `torch==2.6.0+cu124`），并实测：
  ```python
  assert torch.cuda.is_available() and torch.cuda.device_count() == 2
  # 必须在 cuda:0 与 cuda:1 上真实跑通 fp16 矩阵乘，验证无 sm_70 kernel 缺失报错
  ```
* 核心依赖：`transformers`（支持 Qwen4 / `qwen4exp` 架构的版本）、`accelerate`、`bitsandbytes`（支持 V100 FP16 4-bit 量化）、`safetensors`。

### 2.2 HF 格式训练底座
* 因本机 `/data2/strata/models/` 当前仅存 GGUF（Strata 推理专用），需准备与 `Qwen4-35B-A3B-abliterated` 同源的 HuggingFace Safetensors 底座（优先使用预量化 4-bit 版本以节省磁盘，或标准 HF 权重配合 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")`）。
* **显存预算（双 V100 共 32GB）**：
  * `device_map="balanced"`（或手动映射：层 `0-19` → `cuda:0`，层 `20-39` + `lm_head` → `cuda:1`，与 Strata 布局一致）；
  * 底座 4-bit 权重约占 18~20GB（每卡 ~10GB）；
  * 开启 `model.gradient_checkpointing_enable()` + `use_cache=False`；
  * 底座全参数 `requires_grad=False`，仅挂载在层 `20-35` 的旁挂记忆专家（FP32 master weights / FP16 compute，rank=256 约 33.6 MB）开启梯度。
  * **关键优化（省一半前向反向算力）**：层 `0-19` 全部冻结且没有挂载记忆专家！因此前向传播在 `0-19` 层完全可以在 `torch.no_grad()` 下执行，**反向传播仅穿透 `20-39` 层（都在 `cuda:1` 或双卡均衡），显存峰值压低 40%+、速度翻倍！**

---

## 3. WP-1：PyTorch 与 Strata 0.1.90 挂载点数值对齐（Parity Gate）

> **铁律**：v3 的核心风险是“PyTorch 训出来的 `.safetensors` 挂到 Strata 上坐标系错位”。必须先通过 Parity Gate，再写训练循环！

### 3.1 核对精确注入位置
对照 `engine/patches/moemem-strata.patch` 中的 3 个挂接点（`verify.cpp`、`prefill.cpp`、`layer.cpp`）：
* 确认 Strata 调用 `memory_expert_apply` 时，输入张量 `x` (`mixed_`) 处于每层 Transformer Block 的精确位置（例如：是在 RMSNorm 之前还是之后、在 Attention/SSM 之后还是在 MoE FFN 之前/之后、是否存在 Hyper-Connection `hc` 缩放系数）。
* 在 `trainer/moemem_trainer/e2e_model.py` 中，通过 `register_forward_hook`（或包装对应子模块）将 PyTorch 的 `MemoryExpert` 挂在**严格等价的张量位置**。

### 3.2 消除硬门控误杀（软门控升级）
* 将 Strata 启动参数 `--memory-skip-threshold` 调整为 **`0.0`**（或在 `memory_expert.cu` 中允许 `0.0` 彻底关闭硬跳过）。
* 旁挂专家公式保持与 `moemem-1` / v2 完全兼容：
  $$\text{gate} = \sigma\left(\frac{w_g^\top x}{\sqrt{D}} + b_g\right), \quad h = \text{SiLU}(W_{\text{up}} x), \quad \Delta = \text{gate} \cdot (W_{\text{down}} h), \quad x \leftarrow x + \Delta$$
* 初始值调整：`b_g = 0.0`（$\sigma(0) = 0.5$，完全无梯度消失问题！），`W_up` Kaiming 初始化，**`W_down` 严格全零初始化**（保证初始 $\Delta \equiv 0$，100% 无损底座）。

### 3.3 Parity Gate 自动验收脚本（`trainer/moemem_trainer/parity.py`）
1. 生成一份非零小幅随机 `parity_probe.safetensors`（`rank=64`, `layers=20-35`, `down` 非零小幅值使输出产生可观测扰动）。
2. 对同一组 3 条中文短 prompt，分别对比：
   * **(A)** PyTorch 加载冻结底座 + `parity_probe.safetensors` 的 next-token top-10 logits 分布与方向变化（对比零权重时的 logit 偏移 $\Delta \text{logits}_{\text{pt}}$）；
   * **(B)** Strata 8081 热加载 `parity_probe.safetensors` 后的输出（对比零权重时的输出/logprobs 偏移 $\Delta \text{logits}_{\text{strata}}$）。
3. **通过标准**：零权重下 PyTorch 与 Strata 回答语义一致；加载 `parity_probe.safetensors` 后两者产生的 logit 偏移方向余弦相似度 **≥ 0.70**（或 Top-5 预测集合高度重合）。若不通过，必须修正 PyTorch 挂接点/缩放系数直至通过！

---

## 4. WP-2：多视角数据增强 + 端到端词表级上下文自蒸馏

### 4.1 解决未见改写泛化：多视角样本合成（`trainer/moemem_trainer/augment.py`）
在停服 Strata 腾显存之前，先利用满血 337 tok/s 的在线 Strata 8081 批量合成高多样性训练数据（耗时仅 ~15–30 秒）：
1. **单条记忆扩写**：对每条入权记忆（含 Sleep Replay 老核心记忆），让 Qwen4 生成 **20~30 条高度多样化的问法**，强制覆盖 5 种风格：
   * 直接询问（“我几点起床？”）
   * 口语/模糊/间接提及（“我平时早上一般啥时候出门锻炼来着？”）
   * 场景带入（“明天帮我定个早起闹钟，按我平时的习惯”）
   * 纠错/反问（“我是不是每天 8 点才起床？” → 模型需能纠正为 6:30）
   * 跨记忆交叉组合（同时涉及 2 条不同记忆的自然问题）
2. **Teacher 回答生成**：带 `[MoEMem 长期记忆]` System Prompt，用 Strata 8081 对上述所有问法生成简洁、自然、无思考标签（`reasoning_effort="off"`）的标准回答 `answer`。
3. **严格切分 Held-out 验证集**：每条记忆强制切出 **20%（至少 3~4 条不同风格的改写问法）** 存入 `heldout_val.jsonl`，**绝对禁止进入训练集**！
4. **通用锚定集（Generic Anchor）**：抽取 50~100 条多样化通用问答（编程、百科、闲聊、逻辑题），同样用无记忆底座生成参考回答，用于防止权重过拟合或通用退化。

### 4.2 端到端自蒸馏训练循环（`trainer/moemem_trainer/e2e_train.py`）
停服 Strata 释放双 V100 后，在 `/home/lshan/.venv-moemem-v100` 中运行：

1. **零额外显存的同底座 Teacher-Student 蒸馏**：
   * **单模型复用**：只需加载 1 份 4-bit 底座！
   * **步骤 A（离线预计算 Teacher 词表分布，或同 batch 两次前向）**：
     * 在 `torch.no_grad()` 且**禁用记忆专家**下，给模型喂 `teacher_input = [System(记忆) + User(query) + Assistant(answer)]`，记录回答段每个 token 位置的 **Top-K（如 K=32）Teacher Logits 与 Token IDs**（只存 Top-32，1000 条样本仅占几十 MB 内存！）。
     * 对通用锚定集，同样在 `no_grad()` 禁用记忆专家下记录 Base 回答段的 Top-32 Logits。
   * **步骤 B（Student 端到端前向 + 反向传播）**：
     * 启用旁挂记忆专家（层 `0-19` 在 `no_grad()` 下直通，层 `20-39` 开启梯度 + Gradient Checkpointing）。
     * 给模型喂 **纯裸输入** `student_input = [User(query) + Assistant(answer)]`（**零 System Prompt！**）。
     * 仅在 `answer` 对应的 token 位置计算损失：
       * **记忆样本损失（CE + Top-K KL 蒸馏）**：
         $$\mathcal{L}_{\text{mem}} = 0.5 \cdot \text{CE}(\text{logits}_{\text{stu}}, y_{\text{ans}}) + 0.5 \cdot T^2 \cdot \text{KL}\big(\text{softmax}(z_{\text{tea}}^{\text{top32}} / T) \;\|\; \text{softmax}(z_{\text{stu}}^{\text{top32}} / T)\big)$$
         （默认温度 $T = 2.0$，Pin 核心记忆样本权重 `1.5`）
       * **通用样本损失（KL 锚定，防智商退化 & 防记忆串味）**：
         $$\mathcal{L}_{\text{gen}} = \lambda_{\text{gen}} \cdot \text{KL}\big(\text{softmax}(z_{\text{base}}^{\text{top32}}) \;\|\; \text{softmax}(z_{\text{stu}}^{\text{top32}})\big) + 0.05 \cdot \text{mean}(\Delta_{\text{gen}}^2)$$
         （默认 $\lambda_{\text{gen}} = 1.0$，强力锚定通用分布不变！）
2. **超参基线（双 V100 FP16 稳态配置）**：
   * `rank = 256`（16 层，约 33.6 MB；支持配置 `64 / 256 / 512`）；
   * 优化器：`AdamW`（`lr = 5e-4`，cosine decay + 10% warmup，`weight_decay = 0.01`，梯度裁剪 `max_norm = 1.0`）；
   * 精度：`FP16` 底座计算 + `FP32` 记忆专家主权重（避免 FP16 梯度下溢）；
   * Batch：`micro_batch_size = 1`，`gradient_accumulation_steps = 8`，`epochs = 4 ~ 8`（按 Held-out 验证集早停，避免死记硬背过拟合）；
   * 预计单次睡眠训练耗时（双 V100，300 条样本）：**3 ~ 8 分钟**。
3. **权重导出与断点恢复**：
   * 仍输出标准 `moemem-1`（带 `activation: "silu"`, `trainer: "e2e-v3"`）格式的 `memory.safetensors`，**完全兼容 Strata 0.1.90 的 `MEMLOAD` / `/v1/memory/reload` 热加载接口**！

---

## 5. WP-3：Strata 纯权重模式验收与插件切换

1. **自动真机盲测门禁（Post-Train Eval）**：
   * 训练结束并自动拉起 Strata 8081 后，热加载新版 `memory_vN.safetensors`。
   * 自动化脚本向 Strata 8081 发送 `heldout_val.jsonl` 中**全部未见过的改写问法**，且请求显式携带 **`"moemem_context": false`（严禁注入任何 System Prompt！）**。
   * 调用裁判逻辑（或关键词/语义核对）统计 **纯权重 Held-out 召回率**，同时跑 10 道通用题（代码、数学、常识、笑话）核对无记忆串味。
2. **插件面板新增“记忆召回模式”设置（`plugin/src/{config.js,runtime.js,client.js}`）**：
   * 支持三种模式自由切换：
     * **`weight_only`（纯权重模式，v3 目标）**：关闭 `STRATA_MOEMEM_CONTEXT`，完全靠旁挂记忆专家回答；
     * **`hybrid`（人脑双轨模式）**：已入权（`consolidated=1`）记忆靠权重回答，仅把尚未入权的“海马体近期暂存”极轻量注入上下文；
     * **`context_fallback`（安全兜底模式，v2 当前状态）**：加载零权重，全部由服务端上下文注入。
   * 当某次训练的 Held-out 盲测分数低于阈值（如 `< 70%`）时，自动保留上一版健康权重并在面板告警，绝不把坏权重推上线。

---

## 6. 端到端终极验收标准（Definition of Done）

只有当以下 **4 条硬指标全部实测通过**，v3.0 才算交付成功：

1. **Parity Gate 通过**：`parity.py` 证明 PyTorch 与 Strata 0.1.90 挂载点数值一致，无坐标系错位。
2. **关闭外挂上下文真机盲测达标（最核心）**：
   * 在 **`STRATA_MOEMEM_CONTEXT=0`**（完全无 System Prompt、无历史对话）的 Strata 8081 上：
   * 对 10~12 条个人记忆的 **Held-out 未见改写问法**（至少 30 题）盲测，**准确召回率 ≥ 80%**；
   * 10 道随机通用题（写代码、百科、闲聊）**0 记忆串味、逻辑无退化**。
3. **性能与显存守线**：
   * `rank = 256`（~33.6 MB）挂载后，Strata 8081 decode 速度损耗 **≤ 5%**，`/v1/memory/reload` 耗时 **< 500ms**；
   * 训练脚本在双 V100（`sm_70`）上全程跑在 GPU 上（不再回退 CPU），无 OOM。
4. **单测全绿**：`trainer`（`pytest`）与 `plugin`（`node --test`）原有及新增测试 100% 通过。

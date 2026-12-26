# MoEMem v4.0 架构重构开发文档：独立代理网关 + Web 面板 + 超薄端插件

> **目标仓库**：`/home/lshan/moemem`  
> **适用时机**：**在 v3.0 真机训练/闭卷验收完成后执行**（重构期间严禁中断正在运行的 `train_v3.py` 或破坏现有 `8081` Strata 服务）。  
> **核心理念**：从“绑死 DSH 的厚插件”彻底解耦为 **“厚网关（独立代理 + Web 面板） + 超薄端插件（仅注入请求开关参数）”**。任何客户端只要将 OpenAI API Base URL 指向 MoEMem 网关，即可共用同一个“大脑”、同一份记忆、同一套性格/情绪状态与控制开关。

---

## 1. 目标架构拓扑

```mermaid
flowchart LR
    C1["DSH (+ 超薄开关插件)"] -->|"OpenAI API + moemem 参数 / Header"| GW
    C2["OpenCode / Cherry Studio / AstrBot"] -->|"标准 OpenAI API (可带 Header)"| GW
    C3["浏览器"] -->|"http://127.0.0.1:8082/ui"| GW

    subgraph GW["MoEMem 独立网关 (127.0.0.1:8082, Node.js)"]
      Proxy["OpenAI 兼容反代 (/v1/*, 支持 SSE 流式透传)"]
      Ctrl["请求控制解析 (use_memory / record / recall_mode)"]
      Core["复用现有核心 (db / ledger / scheduler / trainer / backup)"]
      UI["独立 Web 管理面板 (台账 / 快照 / 导出导入 / 开关)"]
    end

    GW -->|"转发请求 + 单次开关标志 + 热加载 /v1/memory/*"| Strata["Strata 推理引擎 (127.0.0.1:8081)"]
    Core --> DB[("~/.local/share/moemem/moemem.db")]
    Core --> Weights[("memory.safetensors / snapshots / backups")]
    Core -.->|"睡眠期停服训完再拉起"| Trainer["moemem_trainer (Python v3 E2E)"]
```

### 职责边界一览
| 组件 | 负责 | 不负责 |
| :--- | :--- | :--- |
| **独立网关 (`gateway/`, `:8082`)** | OpenAI `/v1/*` 透明代理、SSE 流式透传与异步采集、按请求记忆开关识别、SQLite 海马体账本、睡眠调度、触发 `moemem_trainer`、备份/导入导出/回滚、托管独立 Web 面板 | 不直接运行模型前向推理 |
| **超薄端插件 (`plugins/dsh-moemem-toggle/`)** | 在客户端输入框旁提供极简开关（`启用记忆专家` / `无痕` / `召回模式`），在发请求时附加控制参数或 Header | **不建 SQLite、不跑调度、不写台账、不渲染大管理面板** |
| **Strata 引擎 (`:8081`)** | 满血推理、热加载权重、支持**单次请求级**启用/跳过记忆专家（0ms 切换） | 不管记忆台账、不管业务调度 |

---

## 2. 请求控制协议（Client ↔ Gateway Contract）

客户端（或超薄插件）通过 **JSON Body `moemem` 对象** 或 **HTTP Header** 传递本次请求的控制开关。网关识别后**必须先剥离 `moemem` 字段**再向 Strata 转发标准 OpenAI 请求体。

### 2.1 字段定义（Header 与 Body 二选一，Body 优先）

| JSON Body 字段 (`body.moemem.*`) | 对应 HTTP Header | 类型 | 默认值 | 含义 |
| :--- | :--- | :--- | :--- | :--- |
| `use_memory` | `X-MoEMem-Use-Memory` | `boolean` | `true` | 本次请求是否启用记忆专家（`false` = 单次 0ms 跳过记忆专家计算，不影响其他请求） |
| `record` | `X-MoEMem-Record` | `boolean` | `true` | 本次对话（user + assistant）是否采集写入 `pending_turns`（`false` = 无痕模式） |
| `recall_mode` | `X-MoEMem-Recall-Mode` | `"weight_only" \| "hybrid" \| "context_fallback" \| "off"` | 网关全局设置 | 覆盖本次请求的召回模式（如 `"off"` 同时关闭记忆专家与上下文注入） |
| `session_id` | `X-MoEMem-Session-Id` | `string` | 自动生成/透传 | 标识所属会话，便于台账归因与按会话无痕 |
| `persona_id` *(预留)* | `X-MoEMem-Persona` | `string` | `default` | 预留给后续多槽位性格专家选择 |
| `emotion_scale` *(预留)* | `X-MoEMem-Emotion-Scale` | `number (0..1)` | 全局状态 | 预留给后续多槽位情绪专家强度调节 |

### 2.2 请求示例（DSH 超薄插件注入）
```json
{
  "model": "qwen4-35b-a3b",
  "stream": true,
  "messages": [{ "role": "user", "content": "帮我写个快排" }],
  "moemem": {
    "use_memory": false,
    "record": false,
    "recall_mode": "off",
    "session_id": "sess-abc"
  }
}
```

### 2.3 安全与校验规则
* 非法字段值（如 `recall_mode` 不在枚举内）返回 `400 Bad Request`（带可读 `error.message`）。
* **监听与端口（已锁定）**：默认仅监听本机 `127.0.0.1:8082`（与 Strata `127.0.0.1:8081` 并排，不暴露局域网）；管理 API（`/api/moemem/*`）保留同源校验 + 可选 Bearer Token（环境变量 `MOEMEM_GATEWAY_TOKEN`）。
* **采集策略（Web 面板可配）**：
  * 支持三档默认采集开关自由切换：
    1. `all`（默认）：只要未开无痕，所有经过网关的对话均采集；
    2. `chat_only`：仅采集常规聊天轮次，跳过纯工具/超长代码调用；
    3. `opt_in`：默认不采集，必须由客户端插件显式传 `record: true` 才记。
  * **复选框开关 `refineAgentTurns`（“精炼超长代码/工具调用的 Agent 轮次内容”）**：勾选后，网关采集前先剥离工具 JSON / 超长代码块，仅保留用户意图与关键结论摘要入队，避免垃圾 token 淹没记忆队列。
* 当 `record: false` 或全局处于 `incognito / paused` 时，**网关严禁将请求内容或流式回复写入 `pending_turns` 或日志**。
* 若请求来自 `moemem_trainer` 自身（`moemem_context: false` 或 `use_memory: false` + `record: false`），网关直通 Strata 且绝不触发二次采集或递归调度。

---

## 3. 代码复用与目标目录结构

现有 `plugin/src/` 中 **约 90% 的后端代码都是纯 Node.js + SQLite**，几乎可原样复用：

```text
/home/lshan/moemem/
├── gateway/                          # 新增：独立代理网关 + Web 面板
│   ├── package.json                  # Node >= 24 (复用 node:sqlite, 零重型依赖)
│   ├── bin/moemem-gateway.js         # 启动入口 (支持 --host/--port/--upstream/--data-dir)
│   ├── assets/                       # 内置资产：如预置记忆白模 memory_v0_bootstrap.safetensors 与 bootstrap 语料集
│   ├── src/
│   │   ├── server.js                 # HTTP 服务：/v1/* 反代 + /api/moemem/* + /ui 静态页
│   │   ├── proxy.js                  # OpenAI 兼容透传、SSE 分块解析、异步采集、睡眠期拦截
│   │   ├── control.js                # 解析 body.moemem / X-MoEMem-* Header 并剥离字段
│   │   ├── core/                     # 复用自原 plugin/src/：
│   │   │   ├── db.js, ledger.js, scheduler.js, trainer.js,
│   │   │   ├── backup.js, digest-merge.js, engine.js,
│   │   │   ├── safetensors.js, runtime.js, config.js, errors.js, http.js
│   │   └── web/                      # 独立单页 Web 管理面板 (剥离 DSH __ModuleLoader__)
│   │       ├── index.html
│   │       ├── app.js                # 复用原 client.js 面板逻辑与样式（状态/台账/快照/设置）
│   │       └── style.css
│   └── test/                         # 代理透传、SSE 采集、control 解析、无痕隔离单测
├── plugins/
│   └── dsh-moemem-toggle/            # 瘦身后的 DSH 超薄开关插件（仅改请求参数）
│       ├── package.json
│       ├── src/index.js              # 注册轻量请求钩子，注入 moemem 参数
│       └── src/client.js             # 输入框旁极简开关Popover（记忆开关/无痕/模式/跳Web面板链接）
├── engine/                           # Strata 补丁微调：支持单次请求级跳过记忆专家
├── trainer/                          # 保持不变（继续对接 ~/.local/share/moemem/）
└── docs/
    └── V4_GATEWAY_REFACTOR_SPEC.md   # 本文档
```

> **平滑迁移策略**：重构时保持 `~/.local/share/moemem/`（`moemem.db`、`memory.safetensors`、`snapshots/`、`backups/`、`recall_mode`）路径不变，**老数据 100% 无损继承**。旧 `plugin/` 目录在 `gateway/` + `dsh-moemem-toggle` 验收通过前保留作为回滚备份。

---

## 4. 关键技术实现细节

### 4.1 网关 SSE 流式透传与异步采集（`gateway/src/proxy.js`）
1. 收到 `POST /v1/chat/completions` 后：
   * `control.js` 解析控制参数并剥离 `body.moemem`；
   * 若 `recall_mode === 'off'` 或 `use_memory === false`：向 Strata 传 `moemem_use_memory: false` + `moemem_context: false`；
   * **睡眠期新请求策略（Web 面板三档自由切换 `sleepPolicy`）**：
     1. **`wake`（自动唤醒优先回复）**：立即向 `trainer` 发送中断信号、拉起 Strata 后继续转发该请求；
     2. **`reject`（报错拒绝）**：**严禁伪装成正常 assistant 回复！** 直接返回标准 OpenAI 错误格式 + HTTP **`503 Service Unavailable`**（避免 Agent/工具调用客户端误把睡眠提示当成正常模型输出导致解析错误），且错误提示文本 `sleepRejectMessage` 支持在 Web 面板自定义（默认如：`"MoEMem is sleeping to consolidate memories, please retry later."`）；
     3. **`queue`（排队等待）**：将请求挂起排队，等本轮睡眠训练完成并恢复 Strata 后自动转发回复（带可配超时兜底，超时仍以 `503` 错误返回）。
2. **零首字延迟损耗（Zero TTFT Overhead）**：
   * 立即将 Strata 响应流 `pipe` 给客户端（SSE chunk 边收边发，**严禁等完整响应收完再转发**）；
   * 同时用轻量解码器在内存旁路累加 `choices[0].delta.content`；
   * 流结束（`[DONE]` 或连接正常关闭）后，若 `record === true` 且非无痕/暂停，异步将本次 `user` 最后一轮 + 完整 `assistant` 回复写入 `pending_turns`。

### 4.2 Strata 单次请求级记忆开关（0ms 切换，不来回 reload）
* **现状**：目前 Strata 只支持启动环境变量 `STRATA_MOEMEM_DISABLE` 或 `POST /v1/memory/reload`（~108ms 切零权重）。
* **升级目标**：
  * `serve/server.py` 读取请求体/内部控制参数 `moemem_use_memory`（默认 `true`）；
  * 在 `generate.cpp` 请求级控制标志（或 `MEMREQ 0|1` / 请求头指令）中同步切换 device 侧 `apply` 标志位；
  * **关键防坑（吸取 v3 Parity 缓存串扰教训）**：
    * 同一会话的前缀 KV Cache 不能混用 `use_memory=true` 与 `use_memory=false`！
    * **解决方案**：在 `server.py` / Strata 的前缀缓存 key 中加入 `use_memory` 标志位（或在 `use_memory` 与上一轮请求不同时跳过前缀 KV 复用），确保开关切换既 0ms 无重载又**绝对不会串扰缓存**。
* **降级兼容**：在 Strata 补丁尚未合入期间，网关可先通过 `recall_mode` / `moemem_context` 透传降级运行，并在网关 `/api/moemem/status` 明确标注 `perRequestToggle: false`。

### 4.3 超薄 DSH 开关插件（`plugins/dsh-moemem-toggle`）
* 仅提供 3 个轻量控件 + 1 个外链：
  1. `记忆专家` 开关（对应 `use_memory: true/false`）；
  2. `无痕` 开关（对应 `record: false`）；
  3. `召回模式` 下拉（`跟随网关` / `纯权重` / `双轨` / `上下文兜底` / `全关`）；
  4. `打开管理面板` 链接（新标签页打开 `http://127.0.0.1:8082/ui`）。
* 开关状态仅保存在客户端本地 `localStorage` / 内存，**重启网关或更换客户端互不干扰**。

---

### 4.4 WebUI 总览仪表盘（Dashboard）
在 `http://127.0.0.1:8082/ui` 首页提供轻量总览仪表盘（数据来自网关 `/api/moemem/stats` / SQLite 聚合）：
* **核心指标卡片**：
  * **今日收集记忆数**：当日新增入队/提炼的记忆条数；
  * **最近一次睡眠时间**：上次巩固训练的起止时间与耗时；
  * **平均睡眠时间**：近 N 次（如最近 30 次）巩固训练的平均耗时；
  * **待入脑记忆数**（`consolidated = 0` 且已达标或排队观察中）：卡片支持**点击展开列表**，直接预览待入脑记忆的摘要、重要性/强度、提及次数与触发入权状态（并可快捷置顶 Pin 或删除）。

### 4.5 记忆专家初始化“白模”（Bootstrap Prior：`memory_v0_bootstrap.safetensors`）
替代原有的“全 0 空白权重初始化”，让系统从第 0 天起就具备健康的记忆边界与自然归属本能：
* **什么是记忆白模**：一份预训练（或首次安装初始化自动生成）的初始旁挂记忆专家权重 `memory_v0_bootstrap.safetensors`（与目标底座 `layers / rank / hidden` 匹配，例如 `Qwen4-35B-A3B, 20-35, rank=256`）。
* **白模内置的 3 类基础本能数据（`trainer/data/bootstrap_prior.jsonl`）**：
  1. **诚实刹车（不乱答 / 不瞎编）**：面对账本中未提及的私人问题（如未告知的姓名、电话、经历、物品细节），自然坦白“这你没跟我提过 / 我真记不清了”，绝不硬编名字或虚构本地路径；
  2. **自然记忆归属（去“工具注入”AI 腔）**：被追问“你怎么知道的 / 从哪看到的 / 是不是工具注入”时，自然归因为平时聊天记下的熟人口语（且回答严禁出现“工具注入 / 系统提示 / 上下文 / 权重”等技术词）；
  3. **通用能力免疫锚定**：混入通用编程/常识/闲聊 KL 锚定，确保白模本身对底座通用智力 0 损伤。
* **首次初始化与日常演进逻辑**：
  1. 首次启动网关/初始化空记忆库时：若存在与当前 `rank / layers` 匹配的预置白模 `memory_v0_bootstrap.safetensors`，直接复制为初始 `memory_v0.safetensors` 并记入快照（零等待开箱即用）；若无预置文件或用户自定义了新 `rank`，提供一键“生成白模”入口（仅训练 `bootstrap_prior.jsonl` 产出 `v0`），仅在降级兜底时才回退至全 0 权重。
  2. 后续每次日常睡眠训练，均以现有权重（初始即 `v0` 白模）为起点增量学习用户新记忆，并自动按小比例（如 5%~10%）混入 `bootstrap_prior.jsonl` 做轻量回放，确保“不乱答 + 自然归属”的本能长期不丢失。
  3. **一键重置到白模**：Web 面板支持“重置记忆（回到白模 `v0`）”，清空个人记忆同时保留健康的记忆本能。

## 5. 分阶段实施与验收标准（DoD）

| 阶段 | 核心任务 | 验收标准（硬门禁） |
| :--- | :--- | :--- |
| **WP-G1：独立网关核心与反代** | 搭起 `gateway/`（监听 `8082`），复用原 `plugin/src/` 核心模块，实现 `/v1/*` 透明反代、SSE 流式透传、旁路采集与 `control.js` | ① `node --test` 全绿；② 客户端直连 `8082` 流式对话首字延迟增加 `< 10ms`；③ `record:false` 实测 `pending_turns` 新增 **0 条** |
| **WP-G2：独立 Web 管理面板** | 剥离 DSH `__ModuleLoader__`，在 `http://127.0.0.1:8082/ui` 托管完整管理面板（**总览仪表盘**、状态灯、海马体台账、快照回滚、导入导出、更新频率、召回模式、睡眠/采集策略开关） | 浏览器直接打开 `8082/ui` 四态正常（加载/空/异常/正常），仪表盘指标与可展开待入脑列表数据真实准确，所有管理操作与原插件功能 100% 对等 |
| **WP-G3：Strata 按请求开关** | 在 `engine/` 增加单次请求 `moemem_use_memory` 标志，并处理前缀 KV 缓存隔离 | 连续交替发送 `use_memory=true` / `false` 请求，响应无需 reload（无 108ms 停顿）且缓存零串扰 |
| **WP-G4：DSH 超薄开关插件** | 编写 `plugins/dsh-moemem-toggle`，并将 DSH provider `baseURL` 指向 `http://127.0.0.1:8082/v1` | DSH 关闭开关时，网关日志确认收到 `use_memory=false, record=false` 并透传生效；原厚插件安全下线归档 |

---

## 6. 绝对禁区（NEVER）
1. **NEVER** 在 v3 `train_v3.py` 仍在跑时停服/重启 Strata 或修改 `memory.safetensors`。
2. **NEVER** 在代理转发层缓存整个 SSE 流后再发给客户端（必须边收边转）。
3. **NEVER** 把 `body.moemem` 原样透传给上游标准 OpenAI API 服务导致 400/字段污染。
4. **NEVER** 允许 `use_memory=true` 与 `use_memory=false` 混用同一份前缀 KV Cache。
5. **NEVER** 在重构中删除或重置现有 `~/.local/share/moemem/moemem.db` 及快照文件。

## 7. 已锁定决策汇总
* **监听与端口**：仅监听本机 `127.0.0.1:8082`（Strata 维持 `127.0.0.1:8081` 并排）。
* **睡眠期新请求策略**：Web 面板提供 `wake（中断唤醒）/ reject（503 报错拒绝，支持自定义提示文案，不伪装成正常回复）/ queue（排队等待）` 三档开关。
* **对话采集策略**：Web 面板提供 `all / chat_only / opt_in` 三档开关，并附带 `refineAgentTurns` 复选框（“精炼超长代码/工具调用的 Agent 轮次内容”）。
* **初始化白模（Bootstrap Prior）**：首次初始化优先加载预置/生成的记忆白模 `memory_v0_bootstrap.safetensors`（内置“不乱答/诚实说不知道 + 记忆归属自然表达 + 通用防跑偏”本能），而非直接从全 0 权重起步；日常睡眠增量训练附带极轻量本能回放。
* **阶段优先级**：优先打磨**记忆专家**与独立网关/Web 仪表盘闭环；性格/情绪等其他扩展专家仅在协议中预留字段，暂不实施。

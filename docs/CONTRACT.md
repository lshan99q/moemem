# MoEMem 内部接口契约（engine / trainer / plugin）

本文件是三个组件的集成契约，所有组件必须严格按此实现。

## 0. 部署路径

| 项 | 默认值 |
|---|---|
| 仓库根 | `/home/lshan/moemem` |
| 状态目录 | `~/.local/share/moemem` |
| 账本数据库 | `<state_dir>/moemem.db` |
| 当前权重 | `<state_dir>/memory.safetensors` |
| 快照 | `<state_dir>/snapshots/vN.safetensors` + `vN.json` |
| 训练检查点 | `<state_dir>/checkpoint.safetensors` |
| 引擎配置 | `/data3/dflash2/config-8081.json` |
| 停止脚本 | `/data3/dflash2/stop-dflash2.sh` |
| 启动脚本 | `/data3/dflash2/switch-to-dflash2.sh` |
| Strata API | `http://127.0.0.1:8081` |
| 模型名 | `qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs` |
| 记忆层 | `20-35`（16 层） |
| rank | `64` |
| 隐藏维 D | `2048`（引擎从模型几何读取） |

## 1. safetensors 记忆权重格式

metadata（字符串键值）：

```
format = "moemem-1"
version = "v1"            # 版本号，单调递增
layers = "20,21,...,35"
rank = "64"
hidden = "2048"
base_model = "<模型名>"
created = "<ISO8601>"
```

张量（每个记忆层 `L`）：

| 名称 | dtype | shape | 说明 |
|---|---|---|---|
| `layers.L.up` | F16 | `[rank, hidden]` | W_up |
| `layers.L.down` | F16 | `[hidden, rank]` | W_down |
| `layers.L.gate_w` | F16 | `[hidden]` | 门控权重 |
| `layers.L.gate_b` | F32 | `[1]` | 门控偏置，初始化 -5.0 |

前向（在层输入 `x` 上）：

```
gate = sigmoid(dot(gate_w, x) / sqrt(hidden) + gate_b)
h = up @ x                 # [rank]
delta = down @ h           # [hidden]
x = x + gate * delta
```

训练时对 `delta` 做监督，`gate` 由训练目标约束（见 §4）。

## 2. 引擎（C++/CUDA）

### 2.1 CLI 参数（新增）

```
--memory-expert FILE     safetensors 路径；文件不存在时以全零权重启动，允许后续 MEMLOAD
--memory-layers A-B      默认 20-35（含两端）
--memory-rank N          默认 64
--memory-skip-threshold F 默认 0.01；gate < F 时跳过 delta 计算（仍允许 capture）
```

环境变量：

- `STRATA_MOEMEM_CAPTURE=1`：开启 capture（每层一个 device 缓冲，记录 prefill 最后一个 token 的层输入 x，float32 [D]）。
- `STRATA_MOEMEM_DISABLE=1`：不应用 delta（但仍 capture），用于训练时采集 teacher/base 的干净隐状态。

### 2.2 引擎 stdin/stdout 命令

所有命令一行，响应一行：

| 命令 | 成功响应 | 失败响应 |
|---|---|---|
| `MEMINFO` | `MEMINFO version=<v> layers=20-35 rank=64 hidden=2048 bytes=<n> loaded=0\|1 capture=0\|1` | `MERR <msg>` |
| `MEMLOAD <path>` | `MEMLOADED version=<v> bytes=<n> ms=<int>` | `MERR <msg>` |
| `MEMFLUSH <dir>` | `MEMFLUSHED layers=20-35 files=<n>` | `MERR <msg>` |
| `MEMCAPTURE 0\|1` | `MEMCAPTURED on=0\|1` | `MERR <msg>` |

- `MEMLOAD`：读入 safetensors（校验 metadata/layers/rank/hidden 与启动配置一致；layers/rank/hidden 不一致直接 `MERR`，要求重启），替换 host 权重并异步拷贝到所有已注册 device 缓冲，完成后才输出响应。必须在 `batch_on()` 为真时拒绝（`MERR busy`）。目标 <500ms。
- `MEMFLUSH <dir>`：把每个记忆层的 capture 缓冲写为 `<dir>/cap_<L>.f32`（raw float32，小端，D 个 float），并写 `<dir>/capture.json`：
  ```json
  {"layers":[20,21,...,35],"hidden":2048,"files":["cap_20.f32",...],"captured":true}
  ```
  capture 关闭时 `MERR capture off`。目录不存在时自动创建。
- 多卡：每个 stage 的 device 上为该 stage 负责的层分配缓冲并复制权重；`--layer-split auto` 下层 0-19 在 GPU0、20-39 在 GPU1，因此记忆层 20-35 全部在 GPU1。单卡时全部在 GPU0。

### 2.3 挂接点

- decode（单 token）：`src/core/layer.cpp` 的 `block_layer_pre`，`run0`（hc_read attn）之后、`run1` 之前，对 `bb.mixed`（float32 [D]）调用 `memory_expert_apply(layer, bb.mixed, 1, D, stream, /*capture=*/false)`。
- prefill：`src/prefill/prefill.cpp` 中每层计算完 `m.mixed`（[T][N] float32，`T*N` 行）后调用 `memory_expert_apply(layer, m.mixed, T*N, D, stream, /*capture=*/true)`。capture 只记录最后一个 token（最后一行）的输入。
- 层号越界或不在记忆层列表内直接返回。

### 2.4 Python server（Strata `serve/server.py`）新增 HTTP

| 方法 | 路径 | 请求 | 响应 |
|---|---|---|---|
| GET | `/v1/memory/status` | — | `{"enabled":true,"version":"v1","layers":"20-35","layer_list":[20,...],"rank":64,"hidden":2048,"bytes":123,"capture":false,"loaded":true}` |
| POST | `/v1/memory/reload` | `{"path":"/abs/memory.safetensors"}` | `{"ok":true,"version":"v1","bytes":123,"ms":12}` |
| POST | `/v1/memory/capture/flush` | `{"dir":"/abs/dir"}` | `{"ok":true,"layers":[...],"hidden":2048,"files":["cap_20.f32",...]}` |
| POST | `/v1/memory/capture/clear` | `{}` | `{"ok":true}`（引擎端可选，可只返回 ok） |

- 均需 `_authorized()`；POST 还需 `_own_page(...)`（JSON + 非跨站 Origin）。
- 通过 `Service` 层方法获取 FIFO 与 batch control line（参考 `/v1/vram` 实现），请求进行中返回 409/503 JSON 错误。
- 引擎未启用 memory expert 时返回 404 或 503，附 `{"error":{"message":"memory expert not enabled"}}`。
- 若引擎响应 `MERR`，映射为 HTTP 400/409 并带 `error.message`。

## 3. Trainer（Python 包 `moemem_trainer`）

启动方式（由 plugin 调用）：

```
python3 -m moemem_trainer.pipeline --job <job.json>
```

工作目录建议 `trainer/`，但包必须可在任意 cwd 下通过 `PYTHONPATH=<repo>/trainer` 运行。

stdout 每行一个 JSON 事件：

```json
{"type":"progress","phase":"digest|capture|train|restart|reload","progress":0.0,"message":"..."}
{"type":"result","ok":true}
```

失败时写 result 文件并以非零退出。取消时退出码 130，result 中 `"cancelled":true`。

### 3.1 Job JSON

```json
{
  "job_id": "20261224-...",
  "mode": "digest | train | full",
  "state_dir": "/home/lshan/.local/share/moemem",
  "result": "/home/lshan/.local/share/moemem/jobs/<id>.result.json",
  "cancel_file": "/home/lshan/.local/share/moemem/jobs/<id>.cancel",
  "api_base": "http://127.0.0.1:8081",
  "api_key": "",
  "model": "qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs",
  "engine": {
    "config": "/data3/dflash2/config-8081.json",
    "stop_script": "/data3/dflash2/stop-dflash2.sh",
    "start_script": "/data3/dflash2/switch-to-dflash2.sh",
    "start_timeout_s": 600,
    "memory_layers": "20-35",
    "memory_rank": 64,
    "base_model": "qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs"
  },
  "settings": {
    "generic_ratio": 0.2,
    "epochs": 60,
    "learning_rate": 0.001,
    "max_generic_prompts": 24,
    "max_queries_per_memory": 3,
    "resume": false
  },
  "digest": {
    "turns": [{"role":"user","content":"..."}],
    "existing_memories": [{"id":"m1","summary":"...","detail":"...","category":"...","status":"...","history":["..."]}]
  },
  "train": {
    "memories": [{"id":"m1","summary":"...","detail":"...","category":"...","queries":["用户会怎么问？"],"pinned":false}],
    "generic_prompts": ["..."],
    "output": "/home/lshan/.local/share/moemem/memory.safetensors",
    "checkpoint": "/home/lshan/.local/share/moemem/checkpoint.safetensors"
  }
}
```

### 3.2 digest 模式

调用 `POST <api_base>/v1/chat/completions`（OpenAI 格式，`stream:false`，`temperature:0.2`，`max_tokens:2048`），使用中文 prompt 要求模型只输出 JSON：

```json
{
  "items": [
    {
      "action": "add | update | discard",
      "id": "更新/丢弃时的已有记忆 id，否则 null",
      "summary": "一句话摘要",
      "detail": "详细事实",
      "category": "人物与关系 | 偏好与习惯 | 长期背景与项目 | 待消化队列",
      "sensitive": false,
      "major_change": false,
      "queries": ["用户可能提出的问题1", "问题2"],
      "confidence": 0.9
    }
  ],
  "notes": ""
}
```

- 摘要/整理规则：稳定身份/关系/偏好高优先级；长期项目正常；临时闲聊丢弃；精确数字/时间戳/原文引用不写入权重（放入 detail 作为外部备注，`sensitive:true`）。
- 解析容错：剥离 ```json 围栏、截取首个 `{` 到最后一个 `}`、非法项丢弃。
- 写 result：`{"ok":true,"mode":"digest","digest":{...}}`。
- 模型调用失败时：`{"ok":false,"mode":"digest","error":"..."}`，退出码 1。

### 3.3 train 模式

流程：

1. 读入 `train.memories`（只训练 `pinned` 或非 pending 的记忆由 plugin 保证）。
2. 停止 Strata：执行 `engine.stop_script`（超时 120s）。
3. 以环境变量 `STRATA_MOEMEM_CAPTURE=1`、`STRATA_MOEMEM_DISABLE=1` 执行 `engine.start_script`，轮询 `GET <api_base>/health` 直到成功（`start_timeout_s`）。
4. 对每个记忆的每条 query（无 queries 时用 `"关于「{summary}」，你记得什么？"` 兜底，最多 `max_queries_per_memory` 条）：
   - base 请求：`messages=[{"role":"user","content":query}]`
   - teacher 请求：`messages=[{"role":"system","content":"以下是关于用户的长期记忆，请据此回答：\n- {detail}"},{"role":"user","content":query}]`
   - 每次请求：`max_tokens:1, temperature:0, stream:false`；然后 `POST /v1/memory/capture/flush {"dir": <capture_dir>/<seq>_<base|teacher>}`，读 `capture.json` 和 `cap_<L>.f32`。
   - capture 目录：`<state_dir>/capture/<job_id>/`。
5. 通用样本：`generic_prompts` 加上内置通用短问答列表，数量 = max(1, round(记忆样本数 * generic_ratio)) 上限 `max_generic_prompts`；每条只采 base 一次，teacher = base（delta 目标 0）。
6. 停止 capture 用 Strata（stop_script），保存 `dataset.npz`（base/teacher 形状 `[N,L,D]` float32、kinds、memory_ids、layers）。
7. 训练：PyTorch（cuda 可用则 cuda）。每层独立参数（up/down/gate_w/gate_b），所有层联合优化：
   - 记忆样本损失：`MSE(x_b + delta, x_t) / (mean((x_t-x_b)^2) + 1e-6)`，加门控损失 `0.05 * BCE(gate, 0.5)`。
   - 通用样本损失：`MSE(delta, 0)`（按 `generic_ratio` 权重）+ `0.2 * BCE(gate, 0.0)`。
   - 初始：up/down 零初始化（或小随机），gate_w 零，gate_b=-5.0。
   - 优化器 AdamW(lr=learning_rate, weight_decay=1e-4)，`epochs` 轮。
   - 每轮结束（或每 5 轮）保存 checkpoint（safetensors，格式同 §1，metadata 含 `epoch`、`metrics`），原子写（tmp+rename）。
   - 记录 metrics：`loss`, `memory_gate_mean`, `generic_gate_mean`（最终轮）。
   - 若 `settings.resume=true` 且 checkpoint 存在：加载权重并从 `epoch+1` 继续。
8. 训练完成后写最终 `train.output`（safetensors，metadata：format/version/layers/rank/hidden/base_model/created/epoch/metrics）。version 由 plugin 传入？job 中可选 `train.version`（默认 `v1`）；写入 metadata。
9. 停止 capture 用 Strata，取消 capture/disable 环境变量，执行 `engine.start_script` 正常启动，等待 `/health`。
10. `POST <api_base>/v1/memory/reload {"path": output}`，成功则 `reloaded:true`。
11. 写 result：
```json
{"ok":true,"mode":"train","output":"...","version":"v1","bytes":123,"layers":"20-35","rank":64,
 "metrics":{"loss":0.01,"memory_gate_mean":0.4,"generic_gate_mean":0.01,"epochs":60},
 "reloaded":true,"elapsed_s":123}
```

异常/中断处理：

- SIGINT/SIGTERM 或检测到 `cancel_file`：尽快（<2s 完成保存动作）保存当前 checkpoint（若在训练阶段），然后若 Strata 处于停止/异常状态，立即以 detached 方式执行 `engine.start_script` 恢复服务，写 result `{"ok":false,"cancelled":true,"checkpoint":"..."}`，退出 130。
- 任何阶段失败：尽量恢复 Strata 服务（若被本进程停止），写 result `{"ok":false,"error":"..."}`，退出 1。
- 若 `/v1/memory/status` 返回 404/未启用，capture 阶段报错并恢复服务，给出明确信息（需要先部署引擎补丁并给 config 加参数）。

### 3.4 full 模式

先 digest（用 `digest` 字段），若成功且 `train` 字段存在则继续 train；result 同时含 `digest` 与 `train` 字段。

## 4. Plugin（`dsh-moemem`）

包名 `dsh-moemem`，DSH bundle，可被 `plugin_manager install_bundle` 安装。

### 4.1 配置（默认值）

```json
{
  "enabled": true,
  "stateDir": "/home/lshan/.local/share/moemem",
  "repoDir": "/home/lshan/moemem",
  "trainerPython": "python3",
  "apiBase": "http://127.0.0.1:8081",
  "apiKey": "",
  "model": "qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs",
  "engine": {
    "config": "/data3/dflash2/config-8081.json",
    "stopScript": "/data3/dflash2/stop-dflash2.sh",
    "startScript": "/data3/dflash2/switch-to-dflash2.sh",
    "startTimeoutS": 600,
    "memoryLayers": "20-35",
    "memoryRank": 64
  },
  "frequency": {
    "idleMinutes": 15,
    "scheduled": "off",
    "scheduledTime": "03:00"
  },
  "writeMode": "auto",
  "genericRatio": 0.2,
  "captureEnabled": true,
  "autoReload": true
}
```

`frequency.scheduled` ∈ `off | 1h | 6h | 12h | daily`；`writeMode` ∈ `auto | confirm | mixed`。

### 4.2 账本（SQLite `<state_dir>/moemem.db`，node:sqlite）

表：

```sql
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY, summary TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '',
  category TEXT NOT NULL DEFAULT '待消化队列', status TEXT NOT NULL DEFAULT 'pending',
  pinned INTEGER NOT NULL DEFAULT 0, sensitive INTEGER NOT NULL DEFAULT 0,
  confirmations INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  last_used_at TEXT, queries_json TEXT NOT NULL DEFAULT '[]', history_json TEXT NOT NULL DEFAULT '[]',
  version TEXT
);
CREATE TABLE IF NOT EXISTS pending_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT,
  created_at TEXT, captured INTEGER NOT NULL DEFAULT 0, job_id TEXT
);
CREATE TABLE IF NOT EXISTS snapshots (
  version TEXT PRIMARY KEY, path TEXT NOT NULL, bytes INTEGER, created_at TEXT,
  reason TEXT, metrics_json TEXT, ledger_json TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, type TEXT, detail TEXT
);
```

status ∈ `pending | internalized | pinned`；pinned 用 `pinned=1` 表示并保持 internalized 语义。pending_turns 只保存非无痕会话的 user/assistant 文本（跳过工具消息、空文本）。

### 4.3 HTTP API（host 插件注册到 DSH `webServer`，同源，`/api/moemem/...`）

所有 GET 返回 `{ok:true,...}`；错误返回 4xx/5xx `{ok:false,error:"..."}`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/moemem/status` | `{ok,enabled,paused,incognito,engine:{ok,version,layers,bytes,capture,enabled},ledger:{total,pending,internalized,pinned},job:{active,phase,progress,message},frequency,writeMode,lastConsolidation,nextIdleAt,version,sizeBytes}` |
| GET | `/api/moemem/ledger?category=&status=&q=` | `{ok,items:[...]}` |
| POST | `/api/moemem/memories` | body `{id?,summary,detail,category,status?,pinned?,queries?}` 新增/编辑 |
| POST | `/api/moemem/memories/:id/pin` | body `{pinned:true|false}` |
| DELETE | `/api/moemem/memories/:id` | 遗忘（删除或标记？契约：硬删除，记 event） |
| POST | `/api/moemem/memories/:id/confirm` | 待确认记忆 → internalized 并触发训练队列 |
| POST | `/api/moemem/memories/:id/reject` | 拒绝/丢弃待确认记忆 |
| POST | `/api/moemem/actions/consolidate` | 立即整理记忆（digest + 按 writeMode 决定训练） |
| POST | `/api/moemem/actions/pause` | body `{paused:bool}` |
| POST | `/api/moemem/actions/incognito` | body `{incognito:bool}` |
| POST | `/api/moemem/actions/reload` | 从磁盘 `memory.safetensors` 重新加载引擎 |
| POST | `/api/moemem/actions/cancel` | 取消当前 job |
| GET | `/api/moemem/snapshots` | `{ok,items:[...]}` |
| POST | `/api/moemem/snapshots/:version/rollback` | 回滚：拷贝快照到 memory.safetensors，reload，账本恢复为快照 ledger（仅状态/内容） |
| POST | `/api/moemem/snapshots/export` | body `{version}` → 返回文件下载？契约：返回 `{ok,path}`（导出到 `<state_dir>/exports/`），client 显示路径；也提供 GET `/api/moemem/snapshots/:version/download` 返回 safetensors 二进制（可选） |
| POST | `/api/moemem/snapshots/import` | body `{path}` 或 `{dataBase64}` → 校验 safetensors + ledger JSON，保存为新快照，可 reload |
| GET | `/api/moemem/config` / POST `/api/moemem/config` | 读写配置（frequency/writeMode 等） |
| GET | `/api/moemem/events?limit=50` | 最近事件 |
| GET | `/api/moemem/backup` / POST | 备份设置（目录、保留数量、每日） |

（实现时具体错误码：400 参数错，404 不存在，409 忙，500 内部错。）

### 4.4 行为

- 监听 `ctx.on('session/event', ...)`：收集 `user/message` 与 `assistant/message` 文本到 `pending_turns`；无痕模式（全局开关或会话 id 在无痕集合）不收集；暂停时不自动触发整理但仍记录？契约：暂停自动学习时不收集新对话（不写 pending_turns）。
- 空闲触发：`idleMinutes` 内无新消息且 pending_turns 非空 → 启动整理；用户聊天时推迟。定时触发：`scheduled` 到点且无正在进行的聊天（最近 2 分钟无消息）→ 整理。
- 整理流程：
  1. 写 job（mode digest/full），spawn trainer（`python3 -m moemem_trainer.pipeline --job <job>`，cwd=`<repoDir>/trainer`，env `PYTHONPATH=<repoDir>/trainer`）。
  2. digest 结果合并入账本：`add` → 新记忆 pending；`update` → 更新 detail/summary/history（旧摘要进 history），状态按规则；`discard` → 丢弃。
  3. 写模式：
     - auto：digest 产生的记忆直接置为 internalized（sensitive 的仍进 pending 待确认，detail 保留外部备注），然后触发 train。
     - confirm：所有新记忆 pending，等待用户确认后才训练。
     - mixed：`sensitive || major_change` → pending，其余 internalized，然后训练。
  4. 训练 job 只传 internalized + pinned 的记忆；成功后生成快照（`snapshots/vN.safetensors` + ledger JSON），更新 version/size，pending_turns 标记 captured，记忆 status 更新为 internalized，记录事件。
  5. 训练失败/取消：保留 pending_turns 或记录失败事件；确保 Strata 恢复（trainer 负责）；UI 显示错误可重试。
- 版本号：从现有 snapshots 最大值 +1，初始 `v0`（无权重时 status 显示未初始化）。首次训练生成 `v1`。
- 备份策略：默认 `<state_dir>/backups/`，保留最近 10 份，每日一次（仅当设置开启）。
- 导出/导入：safetensors + 账本 JSON（`{version,memories,snapshots,exported_at}`）。
- 面板 UI：状态图标（`conversation.composer.dock` slot，持久显示小圆点：绿=就绪/蓝=整理中/灰=暂停/红=错误）+ 点击打开抽屉/模态，包含：
  - 状态头部：版本/大小/最后更新时间/待消化数量；按钮「立即整理记忆」「无痕模式」「暂停自动学习」；写模式与频率设置；四态（loading 骨架、空状态引导+导入、错误重试/降级、正常，含高级诊断折叠）。
  - 记忆账本：分类筛选（人物与关系/偏好与习惯/长期背景与项目/待消化队列）、搜索、卡片（摘要/状态/首次时间/强化次数/固定/编辑/遗忘/确认/拒绝）。
  - 快照：列表、回滚、导出、导入、备份设置。
  - 高级诊断：引擎状态、任务阶段/进度、事件日志。
  - 使用 DSH 主题 token（`--dsw-alias-*`），不使用 iframe、不引入外部依赖、React 来自 module table。
- Locale：zh-CN 与 en。

## 5. 验收/测试

- trainer：pytest（mock HTTP 与引擎脚本）覆盖 safetensors 读写、训练收敛（合成数据）、digest 解析、取消/恢复、job 结果。
- plugin：node --test 覆盖账本 CRUD、digest 合并、写模式、调度器、HTTP handler（mock ctx）、导出/导入。
- engine：本地编译通过；单测脚本（或 C++ 小测试）验证 safetensors 解析、门控公式；实机 smoke 脚本（可选，需重启 Strata）。
- 文档：README 含架构、安装、部署（含 config 补丁示例）、使用、卸载、安全声明、性能与限制。

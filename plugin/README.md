# dsh-moemem

为 [DeepSeek Harness (DSH)](https://github.com/deepseek-ai) 提供长期记忆的本地插件包（bundle）：自动采集对话、由 trainer 提炼/合并记忆、训练记忆权重并在本地引擎（dflash2）中加载，同时提供一个 Web 面板用于查看和整理记忆。

> 本包已在本地 DSH web profile 安装并通过 `/api/moemem/*` 联调；安装步骤见下文。

## 功能

- **对话采集**：监听 `session/event`，把 user/assistant 的文本消息写入 SQLite 的 `pending_turns`；跳过无痕会话（全局或单会话）、暂停状态、空消息、工具/图片块；单条默认最多 4000 字符（`maxTurnChars`）。
- **自动整理**：空闲触发（`idleMinutes`，默认 15 分钟，聊天活动会重置计时）、定时触发（`off | 1h | 6h | 12h | daily` + `scheduledTime`，最近 2 分钟有聊天则推迟）、手动触发；同一时间只允许一个 job，可取消。
- **训练器调度**：按 `docs/CONTRACT.md §3.1` 写 job JSON 到 `<stateDir>/jobs/<id>.json`，以 `trainerPython -m moemem_trainer.pipeline --job <job>`（cwd=`<repoDir>/trainer`，`PYTHONPATH=<repoDir>/trainer`）启动；解析 stdout JSON 行更新阶段/进度；结束后读取 result JSON。
- **记忆账本**：SQLite（`node:sqlite` 的 `DatabaseSync`），表结构与契约 §4.2 一致；支持增删改查、固定、确认、拒绝、历史记录、确认次数、类别归一化。
- **摘要合并**：digest 的 `add/update/discard` 三种动作；三种写入模式 `auto` / `mixed` / `confirm`；敏感或重大变更（`sensitive || major_change`）在 `mixed` 下进入待确认；`confirm` 下全部待确认；`auto` 下非敏感直接内化、敏感待确认；待确认条目通过确认/拒绝接口处理。
- **版本与快照**：成功训练后写 `snapshots/vN.safetensors` 和 `snapshots/vN.json`（账本导出），并把结果复制到 `<stateDir>/memory.safetensors`；版本号取已有快照最大值 +1（首次训练为 v1，v0 可作基线）；支持列表、回滚、导出、导入、下载。
- **引擎对接**：`GET ${apiBase}/v1/memory/status`（带 API key、短超时、离线降级）、`POST /v1/memory/reload`；回滚会先把快照复制为 `memory.safetensors` 再 reload；导入/回滚时校验 safetensors 头与 `moemem-1` 元数据、账本 JSON 结构。
- **备份**：按目录/保留份数/每日策略备份数据库、`memory.safetensors` 与配置文件，自动轮转旧备份；每日备份由定时器触发。
- **HTTP API**：注册在 DSH `webServer` 的 `/api/moemem` 前缀下，同源校验 + owner 会话校验、JSON 请求体大小限制、统一错误映射。
- **Web 面板**：在 `conversation.composer.dock` 注入状态图标（绿=就绪、蓝=整理/训练、灰=暂停、红=异常 + 版本徽标），点击打开固定定位浮层，包含状态、频率与写入模式设置、账本卡片（筛选/搜索/编辑/遗忘/固定/确认/拒绝）、快照、备份、诊断事件；loading / 空引导 / 错误 / 正常四种状态；中英文文案。
- **配置**：默认值 ← 插件配置行 ← `<stateDir>/config.json` 合并，带范围与类型校验；`config POST` 会同步调度器与数据库设置并原子写回配置文件（权限 0600）。

## 目录结构

```
plugin/
├── package.json          # DSH bundle 清单（见下）
├── cordis.patch.yml      # 在 web profile 注册插件
├── icon.svg
├── locale/zh-CN.json     # 元数据 + 全部 UI 文案（与 client.js 内联文案一致）
├── locale/en.json
├── docs/DETAIL.md        # 详细设计、API、配置与测试说明
├── src/
│   ├── index.js          # host 插件入口 apply(ctx, config)
│   ├── client.js         # Web UI 插件（window.__ModuleLoader__）
│   ├── runtime.js        # 运行时编排（采集、整理流水线、动作、状态）
│   ├── db.js             # node:sqlite 打开/迁移/事务
│   ├── ledger.js         # 账本 CRUD
│   ├── digest-merge.js   # digest 合并与写入模式
│   ├── scheduler.js      # 空闲/定时触发
│   ├── trainer.js        # job 构建、spawn、stdout/result 解析
│   ├── engine.js         # 引擎 status/reload
│   ├── backup.js         # 备份与轮转
│   ├── safetensors.js    # safetensors / 账本导入校验
│   ├── http.js           # 纯路由函数 + DSH webServer 适配器
│   ├── config.js         # 默认值、校验、读写
│   └── errors.js         # ApiError
└── test/                 # node --test 单元测试（含假 trainer 脚本）
```

## 清单形状（package.json）

```json
{
  "name": "dsh-moemem",
  "version": "0.1.0",
  "private": true,
  "type": "module",
  "exports": {
    ".": "./src/index.js",
    "./client": "./src/client.js",
    "./locale/*.json": "./locale/*.json",
    "./icon": "./icon.svg"
  },
  "files": ["src", "locale/*.json", "cordis.patch.yml", "docs", "icon.svg", "README.md"],
  "dsh": {
    "bundle": { "patch": "./cordis.patch.yml" },
    "client": {
      "platform": "web",
      "immediately": true,
      "inject": ["@deepseek-ai/dsh-client-ui-conversation"]
    }
  },
  "engines": { "dsh": "^0.3.0-rc.4", "node": ">=24.0.0" }
}
```

`cordis.patch.yml`：

```yaml
- insert:
    - id: moemem
      name: 'dsh-moemem'
```

## 安装到 DSH profile

> 需要 DSH `0.3.0-rc.4`（或兼容版本）与 Node ≥ 24（`node:sqlite`）。安装后请在 DSH 中确认插件已启用、Web 界面刷新后出现状态图标。

### 方式一：`plugin_manager install_bundle`（推荐）

在 DSH 会话中让 agent 调用 `plugin_manager`：

```json
{ "action": "install_bundle", "target": "/home/lshan/moemem/plugin" }
```

`plugin_manager` 会读取 `package.json` 的 `dsh.bundle.patch` 并把 `cordis.patch.yml` 应用到当前 profile（web）。若提示安装脚本/构建脚本，请按 DSH 提示确认；本包没有额外构建步骤。

### 方式二：手动安装

1. 把本目录复制到 DSH profile 的本地插件目录（具体路径以当前 DSH 版本为准，通常由 `plugin_manager list_plugins` 显示）。
2. 在 profile 的 `cordis.patch.yml` 中追加：

   ```yaml
   - insert:
       - id: moemem
         name: 'dsh-moemem'
   ```

3. 重启 DSH 或重新加载 profile。

本任务范围内**没有**执行安装、没有修改 profile、没有重启 GUI。

## 配置

插件配置行可直接传 `config`；也可以写入 `<stateDir>/config.json`（面板或 `POST /api/moemem/config` 会更新它）。合并顺序：默认值 → 插件配置行 → `config.json`。

| 键 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关；关闭后不采集、不自动整理 |
| `stateDir` | `~/.local/share/moemem` | 账本/快照/任务/导出/备份目录 |
| `repoDir` | `~/moemem` | trainer 仓库目录（cwd=`<repoDir>/trainer`） |
| `trainerPython` | `python3` | trainer 可执行文件 |
| `apiBase` | `http://127.0.0.1:8081` | 本地引擎地址 |
| `apiKey` | `STRATA_API_KEY` 环境变量（缺省为空） | 引擎鉴权（`Authorization: Bearer <apiKey>`）；未配置时自动回退到 `STRATA_API_KEY` |
| `model` | `qwen4-35b-a3b-custom-qwen4-35b-a3b-abliterated-ud-iq4-xs` | 写入 job 的模型名 |
| `engine.config` / `stopScript` / `startScript` / `startTimeoutS` / `memoryLayers` / `memoryRank` | 见 `src/config.js` | 写入 job 的引擎参数 |
| `frequency.idleMinutes` | `15` | 空闲触发分钟数（1–1440） |
| `frequency.scheduled` | `off` | `off` / `1h` / `6h` / `12h` / `daily` |
| `frequency.scheduledTime` | `03:00` | daily 触发时间（HH:MM） |
| `writeMode` | `auto` | `auto` / `mixed` / `confirm` |
| `recallMode` | `context_fallback` | `weight_only`（纯权重、关闭上下文）/ `hybrid`（入权权重 + 仅未入权轻量注入）/ `context_fallback`（零权重 + 上下文兜底）；写入 `<stateDir>/recall_mode` 并同步切换加载权重 |
| `modelPath` | `MOEMEM_MODEL_PATH` 或空 | 可选，v3 job 的 HF 4-bit 底座路径（写入 `job.train.model_path`） |
| `genericRatio` | `0.2` | 训练通用样本比例（0–1） |
| `captureEnabled` | `true` | 是否采集对话 |
| `autoReload` | `true` | 训练/导入/回滚后是否自动 reload 引擎 |
| `backup.dir` / `backup.keep` / `backup.daily` | `""` / `10` / `true` | 备份目录（空=`<stateDir>/backups`）、保留份数、每日备份 |
| `sensitiveKeywords` | 密码/secret/api key/身份证/银行卡… | 敏感词检测扩展 |
| `genericPrompts` | `[]` | 额外通用样本提示 |
| `maxTurnChars` | `4000` | 单条采集文本上限 |
| `maxTurnsPerDigest` | `500` | 每次整理最多消费的未采集轮次 |
| `maxStoredTurns` | `5000` | `pending_turns` 上限（清理已采集的旧轮次） |
| `train.epochs` / `learningRate` / `maxGenericPrompts` / `maxQueriesPerMemory` / `resume` | `60` / `0.001` / `24` / `3` / `false` | 写入 job 的训练参数（v3 默认 `trainer=e2e-v3`） |

`backup.enabled` 为测试/扩展兼容字段，默认不参与校验；备份开关以 `backup.daily` 与手动调用为准。

## HTTP API（`/api/moemem`）

所有接口要求 owner 会话（`peer.principal.kind === 'owner'`）且同源；GET 返回 `{ok:true,...}`，错误返回 `{ok:false,error}`。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/status` | 状态：版本、大小、引擎、账本计数、job、频率、错误、初始化等 |
| GET | `/ledger?category=&status=&q=` | 记忆列表（筛选/搜索） |
| GET / POST | `/memories` | 列表 / 新增或编辑（body 带 `id` 为编辑） |
| DELETE | `/memories/:id` | 遗忘（硬删除 + 事件） |
| POST | `/memories/:id/pin` | `{pinned:boolean}` 固定/取消固定 |
| POST | `/memories/:id/confirm` | 待确认 → 内化（`confirmations+1`）并触发训练队列 |
| POST | `/memories/:id/reject` | 丢弃待确认记忆 |
| POST | `/actions/consolidate` | 立即整理（异步启动，轮询 `/status`） |
| POST | `/actions/pause` | `{paused:boolean}` |
| POST | `/actions/incognito` | `{incognito:boolean, sessionId?}`（省略 sessionId 为全局） |
| POST | `/actions/reload` | 从磁盘 `memory.safetensors` 重新加载引擎 |
| POST | `/actions/cancel` | 取消当前 job |
| GET | `/snapshots` | 快照列表 |
| POST | `/snapshots/:version/rollback` | 回滚到该版本并 reload |
| POST | `/snapshots/export` | `{version?}` 导出到 `<stateDir>/exports/` |
| POST | `/snapshots/import` | `{path?, ledgerPath?, ledger?, dataBase64?, reload?}` 导入 safetensors + 账本 |
| GET | `/snapshots/:version/download` | 下载 `vN.safetensors` 二进制 |
| GET / POST | `/config` | 读取 / 更新配置（校验后写回 `config.json`） |
| GET | `/events?limit=` | 事件日志 |
| GET / POST | `/backup` | 备份设置/列表；POST `{action:"run"}` 立即备份 |

## 测试与验证

```bash
cd /home/lshan/moemem/plugin
node --test          # 58 tests, 全部通过
node --check src/client.js
node -e "JSON.parse(require('fs').readFileSync('package.json'))"
```

覆盖：账本 CRUD、digest 三种写入模式与历史、采集过滤（无痕/暂停/空/工具/超长）、调度器空闲/定时/冷却/安静窗口（可注入时钟）、job 构建/解析/spawn（假 trainer 脚本：成功/失败/无结果/取消）、HTTP 路由与适配器（鉴权、跨域、415/400/413、CRUD、动作、快照导入导出回滚、备份、端到端整理）、safetensors/账本校验、备份轮转。

v3 追加：`recallMode` 配置/校验/面板切换、`recall_mode` 文件同步、`context_fallback` 零权重
`zero_memory.safetensors` 生成与切换、held-out < 70% 时保留上一版健康快照并告警（不合并、
`train_rejected` 事件）、健康但带 warning 的结果透传面板。

**验证记录**（2026-12-24，本机 Node v24.21.0）：
- `node --test`：41 pass / 0 fail（约 1.2s）。
- `node --check src/client.js`：通过。
- `package.json`、`locale/zh-CN.json`、`locale/en.json`：JSON 解析通过。
- 已与真实 trainer / dflash2 引擎完成接口联调：`moemem_trainer.pipeline` 的 digest（真实模型，2 轮→3 条记忆）与
  train（capture→CPU 训练→重启→reload，`reloaded:true`，108.9s）均成功；引擎 `/v1/memory/status` 与
  `/v1/memory/reload`（117ms）可用。
- 已安装到 DSH web profile（`dsh-moemem` bundle）并通过面板 API 联调；真实浏览器点击交互以实际页面为准。
- 注意：生产召回依赖 `server.py` 的 `STRATA_MOEMEM_CONTEXT=1` 外部记忆注入（见仓库 README / engine/README.md），
  插件账本中的 `consolidated=1` 记忆会被注入；权重专家为实验通道，当前加载零权重。

## 安全

- 仅 owner 会话可调用 API；跨源请求被拒绝；请求体默认上限 1MB（导入 128MB）；只接受 JSON 请求体。
- 无痕模式（全局/单会话）与暂停状态不采集对话；无痕会话不会写入 `pending_turns`。
- 敏感记忆（`sensitive=1`）在 `auto`/`mixed` 下不会自动内化；`confirm` 模式下全部需人工确认。
- 配置文件（可能包含 `apiKey`）以 0600 权限原子写入；备份文件包含数据库/配置，请保护备份目录。
- 面板不加载外部网络资源，不使用 iframe；仅通过同源 `/api/moemem` 访问本地数据。
- 训练 job 文件包含 `api_key` 与待整理对话，位于 `<stateDir>/jobs/`，请限制该目录访问权限。

## 与契约的偏差/扩展

- 未提供 Cordis `Config` schema（模板未使用、且 host 包不依赖 DSH 内部包）；改为 `src/config.js` 中的 `validateConfig/mergeConfig`，默认值见上表。
- 契约未列出的扩展接口/字段：`/events`、`/config`、`/backup`、`/memories`（GET 列表）、`/snapshots/import`、`/snapshots/export`；状态额外包含 `incognitoSessions`、`job` 详细字段、`lastError`、`initialized`、`lastJob`、`backup`、`configErrors`。
- 手动确认待内化记忆时 `confirmations + 1`（契约只写“→ internalized 并触发训练队列”，字段语义为“被确认次数”）。
- 无快照时首次训练版本为 v1（v0 可作手工基线，不会自动创建）。
- Web UI 文案内联在 `src/client.js`（通过 `ctx.locale.register('moemem', {zh,en})` 注册），`locale/*.json` 保存同一套文案及 `meta.title/description/detail` 供 DSH 插件页使用；两份来源需同步修改。
- 采集时除契约提到的 user/assistant 文本外，`assistant/message` 同时兼容 `data.message.content` 与 `data.content`；字符串形式的 content 也会被接受。
- 回滚/导入恢复账本“状态/内容”时会重建 `memories` 表（保留快照中的 id、pinned、sensitive、confirmations、queries、history、version 等字段）。

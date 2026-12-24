# MoEMem 记忆（dsh-moemem）详细设计

本文件是 DSH 插件页 `meta.detail` 指向的技术说明，对应 `docs/CONTRACT.md` §3–§5 的实现。所有模块都不依赖 DSH 运行时，可独立单测；只有 `src/index.js` 与 `src/client.js` 是 DSH 适配层。

## 1. 模块地图

| 文件 | 职责 |
|---|---|
| `src/index.js` | host 插件入口：`apply(ctx, config)`。创建 `MoememRuntime`，通过 `ctx.effect(() => ctx.webServer.register({kind:'prefix', path:'/api/moemem', auth:'required', handler: adapter}))` 注册 HTTP；`ctx.on('session/event', ...)` 采集；dispose 时关闭 DB/定时器/子进程；`runtime.start()` 启动调度。 |
| `src/runtime.js` | 运行时编排：会话采集过滤、无痕集合、暂停、digest→merge→train 流水线、动作（consolidate/pause/incognito/reload/cancel）、记忆 CRUD 包装、快照回滚/导入/导出、备份、状态组装。 |
| `src/db.js` | `node:sqlite` 的 `DatabaseSync` 封装：打开、PRAGMA（WAL/外键）、建表迁移（契约 §4.2 五张表）、事务 helper。 |
| `src/ledger.js` | 账本 CRUD：memories/pending_turns/snapshots/settings/events；筛选搜索、类别归一化、待确认确认/拒绝、训练集合（internalized + pinned）、版本号、导出账本。 |
| `src/digest-merge.js` | 合并 digest items（add/update/discard），按 `writeMode` 决定内化/待确认，写 history、确认计数、事件。 |
| `src/scheduler.js` | 纯逻辑调度器：空闲触发（活动重置计时、冷却）、定时触发（off/1h/6h/12h/daily + scheduledTime、2 分钟安静窗口、每日一次）、nextIdleAt/nextScheduledAt。 |
| `src/trainer.js` | 构建 job JSON（契约 §3.1）、spawn trainer、逐行解析 stdout JSON、读取 result JSON、取消（cancel 文件 + SIGTERM）、错误归一化。 |
| `src/engine.js` | 引擎 HTTP 客户端：`GET /v1/memory/status`（1.5s 超时、离线降级）、`POST /v1/memory/reload`、健康检查。 |
| `src/backup.js` | 备份/轮转/列表：DB、memory.safetensors、config.json 复制到 `backups/moemem-<stamp>.*`，保留最新 N 份。 |
| `src/safetensors.js` | 解析/校验 safetensors 头（metadata `format=moemem-1`）、账本导出校验、构造测试用 safetensors。 |
| `src/http.js` | 纯函数路由 `routeApi(runtime, {method,pathname,query,body})` + `createHttpAdapter(runtime, opts)`（DSH `webServer` handler：owner 鉴权、同源校验、方法/Content-Type 校验、请求体上限、下载流、错误映射）。 |
| `src/config.js` | 默认配置、类型/范围校验、`config.json` 读写（原子写 + 0600）、插件配置行与文件合并。 |
| `src/errors.js` | `ApiError(status, message, detail?)`。 |
| `src/client.js` | Web UI 插件（`window.__ModuleLoader__`）：`conversation.composer.dock` 状态图标 + 固定浮层面板。 |
| `locale/zh-CN.json`, `locale/en.json` | DSH 插件元数据（title/description/detail）与全部 UI 文案；与 `client.js` 内联文案一致。 |

## 2. 数据与状态

- 数据库 `<stateDir>/moemem.db`，表结构严格按契约 §4.2：`memories`、`pending_turns`、`snapshots`、`settings`、`events`。
- 目录布局：`jobs/<jobId>.json`（+ `.cancel`）、`snapshots/vN.safetensors`、`snapshots/vN.json`、`memory.safetensors`、`checkpoint.safetensors`、`exports/`、`backups/`。
- `status ∈ pending | internalized | pinned`；固定用 `pinned=1` 且 status 保持 `internalized`。`confirmations` 在“待确认→确认”时 +1。
- 版本：`snapshots` 中最大数字 +1（无快照首次训练为 v1；v0 可作基线）。`ledger.hasDirtyMemories()` 判断是否存在未训练到最新版本的内化记忆，用于队列触发。

## 3. 采集

`ctx.on('session/event', (session, event) => runtime.captureSessionEvent(session, event))`：

- 处理 `user/message`（`data.content` 数组中的 `type==='text'` 块）与 `assistant/message`（`data.message.content`，兼容 `data.content`；字符串也可）。
- 跳过：`incognito` 全局/会话集合命中、`paused`、`!config.enabled`、`!captureEnabled`、空文本、工具/图片等非文本块。
- 单条截断到 `maxTurnChars`（默认 4000）；写入 `pending_turns`（session_id/role/content/created_at/captured=0）。
- `maxStoredTurns` 控制表大小：超限时清理已采集旧轮次，保留未采集。

## 4. 整理与训练流水线

1. `startConsolidation(trigger)`：要求 `enabled`、无活动 job、`pending_turns` 非空（否则 400/409）。
2. digest job：`buildJob(config, ledger, {mode:'digest'})`，包含未采集 turns 与现有记忆（id/summary/detail/category/status/history）。
3. 合并：`mergeDigest(ledger, items, {writeMode, now})`。规则：
   - `action=add`：新建；`update` 按 id 更新（旧 summary 追加到 history）；`discard` 删除/忽略；未知 id 的 update 记为 skipped。
   - 类别归一化（`人物与关系`、`偏好与习惯`、`长期背景与项目`、`待消化队列`；未知归入待消化队列）。
   - `sensitive || major_change` 视为敏感；`writeMode=auto`：非敏感 internalized、敏感 pending；`mixed`：敏感或重大变更 pending，其余 internalized；`confirm`：全部 pending。
   - 确认/拒绝通过 `POST /memories/:id/confirm|reject`；确认会进入训练队列。
4. 标记已消费 turns（captured=1, job_id=digest jobId），记事件 `digest_done` 等。
5. 若写模式产出内化条目且 `autoReload` 或写入模式要求，则启动 train job：`buildJob(..., {mode:'train'})` 包含 internalized+pinned 记忆（含 queries、pinned）与 `generic_prompts`、输出/检查点路径、目标版本。
6. `trainer.run(mode)`：写 job 文件，spawn `trainerPython -m moemem_trainer.pipeline --job <file>`，cwd `<repoDir>/trainer`，env `PYTHONPATH=<repoDir>/trainer`；stdout 每行 JSON 更新 `{phase,progress,message}`；退出码 0 后读取 result 文件；非 0/取消（cancel 文件 + SIGTERM，退出码 130）记错误事件并恢复空闲。
7. 成功：复制 trainer 输出到 `snapshots/vN.safetensors`（校验 safetensors 头 + `moemem-1`）、写 `snapshots/vN.json`（`exportLedger(version)`）、`ledger.setMemoriesVersion(trainedIds, version)`、插入 snapshots 行（metrics、ledger）、按 `autoReload` 触发 `POST /v1/memory/reload`。
8. 单 job 约束：`pipelineActive || trainer.isActive()` 时拒绝新任务；保存 `trainQueued` 在空闲后补跑训练。

## 5. 调度器

- 空闲：记录 `lastActivityAt`（任何采集/聊天活动都会刷新），`idleMinutes`（1–1440）到点且 `pending_turns` 非空、未暂停、非无痕、无活动 job 时触发 `idle`。冷却/重试避免失败后刷屏（`nextIdleAt` 计入）。
- 定时：`off | 1h | 6h | 12h | daily` + `scheduledTime`（daily）；最近 2 分钟有活动则推迟；daily 每天只触发一次；`nextScheduledAt` 可计算。
- 手动：`POST /actions/consolidate`。
- `scheduler.js` 为纯函数 + 可注入时钟（`now`），内部 `setInterval` 默认 15s tick（`DEFAULT_TICK_MS = 15000`，测试可注入 `tickMs`）；备份每日检查定时器每小时一次。

## 6. 引擎与快照

- `fetchEngineStatus`：`GET ${apiBase}/v1/memory/status`，header `Authorization: Bearer <apiKey>`（若配置），1.5s 超时；不可达返回 `{ok:false,reachable:false,...}`，404 提示引擎未启用 memory patch；不抛异常。
- `reloadEngine`：`POST /v1/memory/reload`（body 可带 path），失败映射 502。
- 回滚：复制 `snapshots/vN.safetensors` → `<stateDir>/memory.safetensors`，reload，账本恢复为快照 `ledger`（状态/内容）；快照 v0 作为基线。
- 导入：`POST /snapshots/import` 支持 `path`（safetensors，账本取同目录 `<base>.json` / `<base>.ledger.json` / 同名 json）、`ledgerPath`、`ledger` 对象、`dataBase64`；校验 safetensors 头和 `moemem-1` 元数据、账本结构（memories 数组、summary 非空）；可选 reload。
- 导出：`POST /snapshots/export` 写 `<stateDir>/exports/` 并返回路径；`GET /snapshots/:version/download` 直接下载二进制。

## 7. HTTP 层

- 适配器：`auth: 'required'`（DSH 侧要求 live Peer）+ 自定义 `isOwnerPeer` 检查 `peer.principal.kind === 'owner'`；`isSameOrigin` 校验 Origin/Referer；仅允许 GET/POST/DELETE；POST/DELETE 非空 body 必须 `application/json`；读取上限 1MB（导入 128MB）→ 413；JSON 解析失败 400；`routeApi` 抛 `ApiError` 映射状态码，其余 500。
- 路由表见 README。所有 GET `{ok:true,...}`，错误 `{ok:false,error}`。

## 8. 配置

默认值、校验与合并见 README 表。`resolveConfig({pluginConfig, configFile})`：默认 ← 插件行 ← 文件；校验失败项记入 `errors`，运行时保留有效值。`writeConfigFile` 原子写并 chmod 0600。`POST /config` 校验后写回并调用 `runtime.updateConfig` 同步调度器/DB/备份。

## 9. Web UI

- 注册：`inject: ['slots','locale']`；`ctx.locale.register('moemem', {zh, en})` + `ctx.locale.bind('moemem')`；`ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({name:'conversation.composer.dock', ...}, Component))`。
- 图标：状态点颜色（绿=ready、蓝=digesting/training、灰=paused、红=error）+ 版本徽标；点击打开面板。`useDocumentPortal` 渲染固定浮层（不依赖 DOM 追加、无 iframe）。
- 面板：状态头部（版本/大小/上次更新/待确认数）、立即整理/无痕/暂停按钮、写入模式与频率设置、引擎状态、job 进度条与取消；账本分类标签 + 搜索 + 卡片（摘要/详情/状态徽标/首次出现/确认次数/内联编辑/遗忘确认/固定/待确认确认拒绝）；快照列表/回滚/导出/导入/备份设置/下载；诊断折叠区（引擎详情、事件日志、原始状态 JSON）；loading 骨架、空引导（含导入初始档案路径）、错误重试与降级说明、正常四态。
- 轮询：面板打开 4s，关闭 15s；卸载时清理 interval；请求同源 `/api/moemem`，无外部网络。样式全部内联/注入 scoped `<style>`，使用 `--dsw-alias-*` 主题变量，按钮带 aria-label/title。

## 10. 测试

`node --test`（41 项，全部通过）：
- `ledger.test.js`：schema/迁移、CRUD、筛选、确认/拒绝、历史、类别归一化、版本、导出、快照记录。
- `scheduler.test.js`：空闲触发、活动重置、暂停/无痕、冷却、定时 1h/6h/12h/daily、安静窗口、off、nextIdleAt/nextScheduledAt（注入时钟）。
- `trainer.test.js`：job 构建（turns/记忆/queries/genericRatio/version）、stdout 解析、result 解析、假 trainer spawn 成功/失败/无结果/取消/启动失败。
- `http.test.js`：鉴权/同源/方法/Content-Type/大小限制、CRUD/动作/配置/备份/快照端到端、手动整理生成 v1。
- `runtime.test.js`：文本提取、采集过滤、mixed/confirm 流水线、取消、备份轮转、safetensors 与账本校验。
- `helpers.js`：假 trainer 脚本与 safetensors 构造器。

## 11. DSH API 事实（基于已安装 0.3.0-rc.4）

- `ctx.webServer.register({kind:'prefix', path:'/api/moemem', auth:'required', handler})` 返回 disposer；handler 签名为 `(req, res, peer)`，`peer.principal.kind` 区分 owner/guest；prefix 按路径段匹配，`auth:'required'` 拒绝无 live Peer 的请求。重复注册路径会抛错，用 `ctx.effect(() => register(...), label)` 绑定生命周期。
- 会话事件：`ctx.on('session/event', (session, event) => ...)`，`session.id` 可用；`event.type` 为 `user/message` / `assistant/message`；`event.data`：user 为 `{role,id,content,source}`，assistant 为 `{turn,step,message:{content,...},stream,usage,interrupted}`。文本块 `{type:'text', text}`；工具/图片块忽略。
- 客户端模块：`window.__ModuleLoader__.load({id, factory(require){ const React = require('react'); ... return {inject:['slots','locale'], apply(ctx){...}} }})`，不得裸导入 `@deepseek-ai/*`；slot 组件从 props 取 `t`、`useDocumentPortal`、`sessionId` 等标准属性；`ctx.locale.bind(ns)` 返回 `t(key, params?)`，占位符 `{name}`；`ctx.effect` 用于注册/清理。
- 插件包：`package.json` 的 `exports`（`.`、`./client`、`./locale/*.json`、`./icon`）、`files`、`dsh.bundle.patch`、`dsh.client {platform:'web', immediately:true, inject:['@deepseek-ai/dsh-client-ui-conversation']}`；`cordis.patch.yml` 用 `- insert: [{id, name}]`。`plugin_manager install_bundle` 可安装本地目录。
- 主题变量：`--dsw-alias-label-primary/secondary/caption/dimmed/tertiary`、`--dsw-alias-bg-layer-1`、`--dsw-alias-border-l2`、`--dsw-alias-interactive-bg-hover`、`--dsw-alias-brand-primary-new-color`、`--dsw-alias-state-business-primary`、`--dsw-focus-ring-color`、`--dsw-radius-lg`、`--dsw-font-family` 等。

## 12. 偏差与限制

- 未定义 Cordis `Config` schema（改为自有 `validateConfig`，见 README）。
- 未自动创建 v0 基线快照；首次训练 v1。
- 未安装到 DSH profile、未与真实 Python trainer/引擎联调（用假 trainer 与离线地址验证）。
- `client.js` 文案内联注册到 `ctx.locale`；`locale/*.json` 供 DSH 插件页元数据并镜像同一套文案。
- 待确认确认时 `confirmations + 1`。
- 扩展接口/字段见 README“与契约的偏差/扩展”。

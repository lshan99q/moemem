# MoEMem v4.1 工程规格书：多记忆专家物理隔离 + 左侧导航分页面板 + Morphicons / Uiverse Galaxy 美化

> **目标工作区**：`/home/lshan/moemem-v4`（分支 `feat/v4-gateway`，完成后推送 `origin/feat/v4-gateway`，禁止触碰 `master`）  
> **前置基线**：commit `ed733fb`（v4.0 独立代理网关 `gateway/`、超薄插件与白模 `v0` 已就绪）  
> **核心目标**：
> 1. 彻底重构 WebUI 信息架构：**左侧竖排图标导航栏**，清晰拆分为 **仪表盘 / 记忆专家 / 记忆台账 / 设置** 四个独立界面，告别所有功能堆在一页；
> 2. 引入 **多记忆专家完全隔离管理**（如“小柚”“小白”各自独立台账、权重与历史备份，一键切换加载）；
> 3. 支持 **首次启动无专家自动跳转创建引导**、**自定义 `rank` / 白模或全 0 权重初始化**、**专家下拉详情与历史睡眠备份管理**、以及 **设置页自定义备份权重命名规则**；
> 4. 引入 **`morphicons`** 与 **`uiverse-io/galaxy`（MIT 纯 CSS 组件风格）** 提升界面质感与动效，全程离线本地托管，零外部 CDN 依赖。

---

## 1. 多记忆专家物理隔离架构（Backend & Storage）

### 1.1 存储目录布局
在 `stateDir`（默认 `~/.local/share/moemem`）下引入专家注册表与隔离目录：

```text
~/.local/share/moemem/
├── experts.json                      # 专家注册表：{ schemaVersion: 1, activeExpertId, experts: [...] }
├── config.json                       # 网关全局配置（含 backup.namePattern、sleepPolicy、capturePolicy 等）
├── recall_mode                       # 当前召回模式（与 Strata start-dflash2.sh 兼容）
├── memory.safetensors                # 同步指向/复制当前激活专家的生效权重（保证 Strata 启动兼容）
└── experts/
    ├── exp_xiaoyou_xxxx/             # 专家「小柚」完全隔离目录
    │   ├── moemem.db                 # 独立 SQLite（memories / pending_turns / snapshots / events）
    │   ├── memory.safetensors        # 当前生效权重
    │   ├── memory_v0_bootstrap.safetensors (可选)
    │   ├── snapshots/                # 该专家所有历史睡眠权重备份
    │   └── backups/                  # 按命名规则生成的自动/手动备份
    └── exp_xiaobai_yyyy/             # 专家「小白」完全隔离目录
        └── ...
```

### 1.2 现有老数据无损兼容迁移
* **已有旧库场景**：启动网关时，若 `experts.json` 不存在、但根目录已存在 `~/.local/share/moemem/moemem.db`（老用户生产数据）：
  * **严禁删除或破坏现有 `moemem.db`**；
  * 自动在 `experts.json` 中注册一个默认专家（如 `id: "default"`, `name: "默认专家"`, `dataDir: stateDir` 直接挂载既有目录与现有 `moemem.db` / `snapshots/` / `memory.safetensors`），并将 `activeExpertId` 设为 `"default"`，实现 **100% 无损零拷贝平滑升级**。
* **全新安装场景**：若既无 `experts.json` 又无历史 `moemem.db`：
  * `experts: []`, `activeExpertId: null`；
  * WebUI 打开时检测到 `experts.length === 0`，**自动跳转至「记忆专家」页并弹出/展示「创建你的第一个记忆专家」引导界面**。

### 1.3 新增专家管理 API（`gateway/src/core/experts.js` + `http.js` + `runtime.js`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/moemem/experts` | 返回 `{ ok, activeExpertId, needsOnboarding, experts: [...] }`；每个专家含 `id, name, rank, layers, initMode ("bootstrap"\|"zero"), createdAt, updatedAt, sleepCount, lastSleepAt, currentVersion, sizeBytes, memoryCount, pendingBrainCount, snapshots: [...]` |
| `POST /api/moemem/experts` | 创建新专家，入参 `{ name, rank, initMode: "bootstrap" \| "zero", layers?, activate?: true }`：<br>① 校验 `name` 非空、`rank` 为 `1..4096` 整数；<br>② 创建独立子目录 `experts/<id>/` 与独立 `moemem.db`；<br>③ 若 `initMode === "bootstrap"`：优先复制匹配的预置白模 `memory_v0_bootstrap.safetensors`，若无匹配则触发白模初始化或生成带 `initMode: "bootstrap"` 标记的初始权重并可一键训练；若 `initMode === "zero"`：立即生成合法 `moemem-1` 全 0 权重 `memory.safetensors`（记录 `v0` 快照）；<br>④ 若 `activate !== false`，自动切换为当前激活专家并尝试热重载 Strata。 |
| `POST /api/moemem/experts/:id/activate` | 一键切换到指定专家（如从“小柚”切换到“小白”）：<br>① 训练/睡眠期间拒绝切换（返回 `409`）；<br>② 关闭旧专家 DB 连接、打开目标专家 `moemem.db`；<br>③ 同步目标专家的 `memory.safetensors` 至根目录并调用 Strata `/v1/memory/reload` 热加载；<br>④ 若目标专家 `rank` 与运行中 Strata 不一致，返回 `engineRankMismatch: true` 与清晰提示。 |
| `GET /api/moemem/experts/:id/snapshots` | 获取该专家全部历史睡眠权重备份与手动备份列表（用于专家卡片下拉详情）。 |
| `POST /api/moemem/experts/:id/rollback` | 回滚该专家至指定历史版本快照（若该专家当前激活则同步热重载引擎）。 |
| `DELETE /api/moemem/experts/:id` | 删除指定专家（需二次确认；若删除的是当前激活专家，自动切换至剩余首个专家或进入空态引导；绝不允许在训练中删除）。 |

### 1.4 自定义备份权重命名规则（Settings）
* 在 `config.js` 的 `backup` 中新增字段：
  * `namePattern: "{expert}_{version}_{date}_{time}.safetensors"`（默认值，可自由修改）。
* 支持的占位符变量（并在 `backup.js` 中统一渲染、自动过滤路径分隔符与非法字符防止目录穿越）：
  * `{expert}`：专家名称安全 slug（支持中文/字母数字下划线连字符）；
  * `{expertId}`：专家 ID；
  * `{version}`：权重版本号（如 `v12`）；
  * `{rank}`：记忆专家 rank（如 `256`）；
  * `{date}`：`YYYYMMDD`；
  * `{time}`：`HHmmss`；
  * `{timestamp}`：Unix 秒级时间戳。
* 所有自动备份与一键导出均严格使用该命名规则（自动补齐 `.safetensors` 后缀，防重名自动追加序号）。

---

## 2. WebUI 信息架构与视觉美化（`gateway/src/web/`）

### 2.1 视觉组件与动效集成（100% 本地离线，零外部 CDN）
1. **集成 `morphicons`（`github.com/guillermolg00/morphicons`）**：
   * 在 `gateway/package.json` 安装 `morphicons`（或从本地 `node_modules/morphicons` 直接由 `server.js` 映射至 `/ui/vendor/morphicons/*` 提供 ESM 模块服务）；
   * 在左侧导航图标、专家详情展开/收起箭头、睡眠/在线状态图标、无痕模式切换、创建弹窗 `+ ↔ ×` 等高频交互点应用 `createMorph` 弹性形变动效（同时提供优雅静态 SVG 降级，避免任何环境报错）。
2. **融入 `uiverse-io/galaxy` 精选 MIT 纯 CSS 组件风格**（写在 `gateway/src/web/style.css`）：
   * **拟物微光开关（Toggle Switch）**：用于「是否使用白模」「无痕模式」「暂停自动学习」「精炼超长 Agent 轮次」等布尔开关；
   * **层次卡片与柔光微边（Elevated Glass/Surface Cards）**：用于仪表盘指标卡与记忆专家卡片，克制高级（深色/浅色主题自适应，禁止刺眼霓虹光污染）；
   * **触感按钮（Tactile Buttons）**：主操作按钮、切换专家按钮、危险重置/删除按钮具备清晰 hover/active 反馈；
   * **睡眠/训练脉动指示器（Pulse Loader）**：睡眠整理与训练阶段展示柔和呼吸动画。

### 2.2 左侧竖排导航栏 + 4 个独立页面（Hash 路由）
整体采用 **固定左侧窄边栏（桌面端宽 76px~200px 图标+标签，窄屏自适应） + 右侧主内容区** 布局，**严禁将四个页面的内容堆在同一页**：

1. **页面 1：仪表盘（`#dashboard`）**
   * 顶部轻量状态条：当前激活专家名（如 `当前专家：小柚 · Rank 256`）+ Strata 在线/睡眠状态灯 + 快捷操作（`立即整理记忆` / `无痕` / `暂停`）。
   * **核心 4 指标卡**：
     1. **已创建专家数**（如 `2 位`，副标题显示当前激活专家与版本，点击跳转 `#experts`）；
     2. **睡眠情况**（最近一次睡眠时间/耗时 + 平均睡眠时间 + 累计睡眠次数）；
     3. **记忆收集情况**（今日收集记忆数 + 今日对话轮数 + **待入脑记忆数卡片支持点击展开/收起列表**，可快捷 Pin/删除）；
     4. **训练与系统状态**（当前是否睡眠训练中、实时阶段与进度条、Strata 在线状态、单次 0ms 开关状态）。
2. **页面 2：记忆专家（`#experts`）**
   * 顶部栏：标题「记忆专家」+ 醒目主按钮 **「+ 创建专家」**（点击弹出创建表单弹窗；若 `needsOnboarding === true` 首次无专家时自动直接展示创建向导卡片）。
   * **创建专家表单**：
     * 专家名字输入框（必填，例如「小柚」「小白」）；
     * `Rank` 选择器（`64 / 128 / 256 / 512 / 1024` 附固定体积提示，如 `~33.6 MB`）；
     * **初始化方式开关**：开启 = **初始化白模 `v0`**（内置不乱答/自然记忆归属/防跑偏本能）；关闭 = **全 0 空白权重**；
     * 提交后立即创建并一键切换生效。
   * **已创建记忆专家列表**：
     * 每张卡片展示：专家名字、激活态徽章（`当前使用中` / `一键切换` 按钮）、Rank、初始化模式（`白模 v0` / `全 0 权重`）、睡眠次数、创建时间、当前权重体积与版本；
     * **点击「展开详情」按钮（带 Morphicons 动效）向下展开抽屉**：
       * 完整元数据（创建时间、专家目录、累计睡眠次数、记忆条数）；
       * **该专家所有历史睡眠权重备份列表**（时间、版本号、大小、触发原因、操作：`回滚此版本` / `按命名规则导出`）；
       * 快捷维护区：一键导入 `.safetensors` 到该专家、生成/重置白模 `v0`、删除该专家。
3. **页面 3：记忆台账（`#ledger`）**
   * 顶部提示当前所属专家（如 `小柚的记忆台账`），提供分类 Tab、关键词搜索、新增记忆表单、待审核记忆确认按钮、记忆卡片（Pin 置顶 / 编辑 / 遗忘删除 / 已入脑与海马体暂存徽章 / 强度条 / 提及次数）。
4. **页面 4：设置（`#settings`）**
   * 分组卡片清晰排布：
     * **网关与策略设置**：写入模式、全局召回模式、睡眠期三档策略（`wake` / `reject` + 自定义 503 提示 / `queue`）、采集三档策略 + `refineAgentTurns` 复选框、更新频率；
     * **备份与命名规则设置**：**备份权重命名规则输入框（`backup.namePattern`）+ 可点击插入变量标签（`{expert}` `{version}` `{rank}` `{date}` `{time}`）+ 实时文件名预览**、自动备份开关、备份目录、保留份数、按天归档；
     * **高级诊断（默认折叠）**：最近事件日志、原始状态 JSON、网关 Bearer Token 配置。

---

## 3. 测试与验收标准（DoD）
1. **单测全绿**：
   * `gateway/test/` 新增多专家隔离测试（创建“小柚”与“小白”不同 rank 与初始化方式、各自写入记忆互不串扰、一键切换激活、下拉快照列表与回滚、自定义备份命名规则渲染与路径穿越防护、无专家首启 `needsOnboarding: true`、旧单库无损自动迁移为默认专家）；
   * `node --test gateway/test/*.test.js`、`node --test plugins/dsh-moemem-toggle/test/*.test.js`、`node --test plugin/test/*.test.js`、`pytest -q` 全部通过。
2. **真机 WebUI 验活**：
   * 重启本机 `127.0.0.1:8083` 网关（无缝继承既有 `~/.local/share/moemem/` 数据不丢失）；
   * 验证 `/ui`、`/ui/vendor/morphicons/*`、`/api/moemem/experts`、`/api/moemem/stats` 全部返回 `200 OK` 且无前端控制台错误。
3. **分支推送**：
   * 干净提交至 `feat/v4-gateway` 并推送 `origin/feat/v4-gateway`（**禁止碰 `master`**）。

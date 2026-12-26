# dsh-moemem-toggle (MoEMem v4.0 超薄开关插件)

零 SQLite、零调度器、零重型管理面板；仅在 DSH 输入框旁提供极简开关 Popover：
- **记忆专家**开关（注入 `moemem.use_memory` / `X-MoEMem-Use-Memory`）
- **无痕**开关（注入 `moemem.record: false` / `X-MoEMem-Record: false`）
- **召回模式**下拉（`跟随网关` / `纯权重` / `双轨` / `上下文兜底` / `全关`）
- **打开管理面板**外链（`http://127.0.0.1:8082/ui`）

请将 DSH 的 OpenAI-compatible provider `baseURL` 指向 `http://127.0.0.1:8082/v1`。

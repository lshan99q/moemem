window.__ModuleLoader__.load({
  id: 'dsh-moemem',
  factory(require) {
    const React = require('react');
    const h = React.createElement;
    const { useState, useEffect, useCallback, useRef } = React;

    const NS = 'moemem';
    const API = '/api/moemem';
    const CATEGORIES = ['人物与关系', '偏好与习惯', '长期背景与项目', '待消化队列'];
    const WRITE_MODES = ['auto', 'mixed', 'confirm'];
    const RECALL_MODES = ['weight_only', 'hybrid', 'context_fallback'];
    const SCHEDULED_MODES = ['off', '1h', '6h', '12h', 'daily'];
    const SLEEP_PHASE_KEYS = {
      digest: 'phase.digest',
      capture: 'phase.capture',
      train: 'phase.train',
      restart: 'phase.restart',
      reload: 'phase.restart',
    };

    const ZH = {
      'app.title': 'MoEMem 记忆',
      'app.open': '打开 MoEMem 记忆面板',
      'app.loading': '加载中…',
      'state.ready': '就绪',
      'state.digesting': '整理中',
      'state.training': '训练中',
      'state.sleeping': '睡眠整理记忆中...',
      'phase.digest': '消化',
      'phase.capture': '采集',
      'phase.train': '训练',
      'phase.restart': '唤醒',
      'state.paused': '已暂停',
      'state.error': '异常',
      'state.loading': '加载中',
      'state.unknown': '未知',
      'header.version': '版本',
      'header.size': '记忆大小',
      'header.lastUpdate': '上次整理',
      'header.pending': '待内化',
      'header.pendingTurns': '待整理对话',
      'header.engine': '引擎',
      'header.engineOnline': '已连接',
      'header.engineOffline': '离线',
      'header.engineDisabled': '未启用',
      'header.incognito': '无痕中',
      'header.pausedBadge': '已暂停',
      'action.consolidate': '立即整理记忆',
      'action.consolidateHint': '存在待整理对话且未暂停时可用',
      'action.incognito': '无痕模式',
      'action.pause': '暂停自动学习',
      'action.resume': '恢复自动学习',
      'action.reload': '重载引擎',
      'action.cancelJob': '取消任务',
      'action.close': '关闭',
      'action.retry': '重试',
      'settings.writeMode': '写入模式',
      'settings.recallMode': '记忆召回模式',
      'settings.frequency': '自动整理',
      'settings.idleMinutes': '空闲触发（分钟）',
      'settings.scheduled': '定时触发',
      'settings.scheduledTime': '定时时间',
      'settings.save': '保存设置',
      'settings.saved': '设置已保存',
      'settings.invalidIdle': '空闲触发分钟数需为 1–1440 的整数',
      'writeMode.auto': '自动写入',
      'writeMode.mixed': '混合（敏感/重大变更待确认）',
      'writeMode.confirm': '全部待确认',
      'recallMode.weight_only': '仅权重（关闭上下文注入）',
      'recallMode.hybrid': '混合（权重 + 未合并记忆轻量上下文）',
      'recallMode.context_fallback': '上下文回退（注入已合并记忆）',
      'status.warning': '警告',
      'scheduled.off': '关闭',
      'scheduled.1h': '每 1 小时',
      'scheduled.6h': '每 6 小时',
      'scheduled.12h': '每 12 小时',
      'scheduled.daily': '每天',
      'job.title': '任务进度',
      'ledger.title': '记忆账本',
      'ledger.tab.all': '全部',
      'ledger.tab.people': '人物与关系',
      'ledger.tab.preferences': '偏好与习惯',
      'ledger.tab.projects': '长期背景与项目',
      'ledger.tab.pending': '待消化队列',
      'ledger.tabsAria': '记忆分类筛选',
      'ledger.searchPlaceholder': '搜索记忆…',
      'ledger.search': '搜索',
      'ledger.empty': '暂无记忆',
      'ledger.emptyFiltered': '没有匹配的记忆',
      'ledger.loading': '正在读取记忆…',
      'ledger.status.internalized': '已内化',
      'ledger.status.pending': '待内化',
      'ledger.status.pinned': '已固定',
      'ledger.status.archived': '已归档',
      'ledger.consolidated': '已入脑',
      'ledger.hippocampus': '海马体暂存',
      'ledger.strength': '强度 {value}',
      'ledger.mentions': '提及 ×{count}',
      'ledger.firstSeen': '首次出现 {date}',
      'ledger.confirmations': '确认 {count} 次',
      'ledger.queries': '查询 {count} 条',
      'ledger.edit': '编辑',
      'ledger.forget': '忘记',
      'ledger.pin': '固定',
      'ledger.unpin': '取消固定',
      'ledger.confirm': '确认内化',
      'ledger.reject': '拒绝',
      'ledger.forgetConfirm': '确定要忘记这条记忆吗？此操作不可撤销。',
      'ledger.editSummary': '摘要',
      'ledger.editDetail': '详情',
      'ledger.editCategory': '分类',
      'ledger.save': '保存',
      'ledger.cancel': '取消',
      'ledger.saved': '记忆已更新',
      'ledger.deleted': '记忆已删除',
      'ledger.pinnedToast': '已固定',
      'ledger.unpinnedToast': '已取消固定',
      'ledger.confirmedToast': '已确认内化',
      'ledger.rejectedToast': '已拒绝',
      'ledger.sensitive': '敏感',
      'ledger.pendingHint': '待内化记忆确认后才会进入训练',
      'ledger.summaryRequired': '摘要不能为空',
      'snapshots.title': '快照与备份',
      'snapshots.empty': '暂无快照，训练完成后会自动生成。',
      'snapshots.current': '当前',
      'snapshots.rollback': '回滚',
      'snapshots.rollbackConfirm': '回滚到 {version}？当前记忆将恢复为该快照的内容。',
      'snapshots.export': '导出',
      'snapshots.import': '导入快照',
      'snapshots.importPlaceholder': '快照文件路径（.safetensors）',
      'snapshots.download': '下载',
      'snapshots.rolledBack': '已回滚到 {version}',
      'snapshots.imported': '已导入 {version}',
      'snapshots.exported': '已导出到 {path}',
      'snapshots.importPathRequired': '请输入快照文件路径',
      'snapshots.missing': '文件缺失',
      'backup.title': '自动备份',
      'backup.dir': '备份目录',
      'backup.dirPlaceholder': '使用默认目录',
      'backup.keep': '保留份数',
      'backup.daily': '每日自动备份',
      'backup.save': '保存备份设置',
      'backup.run': '立即备份',
      'backup.saved': '备份设置已保存',
      'backup.done': '备份完成',
      'backup.last': '上次备份：{date}',
      'backup.none': '尚未备份',
      'backup.invalidKeep': '保留份数需为 1–1000 的整数',
      'onboarding.title': '开始使用 MoEMem',
      'onboarding.body': '还没有任何记忆。继续聊天，MoEMem 会在空闲时自动整理长期记忆；也可以导入已有的记忆档案。',
      'onboarding.importLabel': '导入已有档案',
      'onboarding.importPlaceholder': '/path/to/snapshot.safetensors',
      'onboarding.importBtn': '导入档案',
      'onboarding.importHint': '支持 .safetensors 快照文件（配套账本可放在同目录 .ledger.json）',
      'onboarding.imported': '档案已导入',
      'error.title': '无法连接 MoEMem',
      'error.degrade': '记忆服务暂时不可用，聊天不受影响。面板数据可能不是最新的。',
      'error.detail': '错误详情',
      'diagnostics.title': '高级诊断',
      'diagnostics.engine': '引擎详情',
      'diagnostics.events': '事件日志',
      'diagnostics.raw': '原始状态 JSON',
      'diagnostics.noEvents': '暂无事件',
      'toast.consolidateStarted': '已开始整理记忆',
      'toast.incognitoOn': '已开启无痕模式，不再记录对话',
      'toast.incognitoOff': '已关闭无痕模式',
      'toast.pausedOn': '已暂停自动学习',
      'toast.pausedOff': '已恢复自动学习',
      'toast.reloaded': '引擎已重载',
      'toast.cancelRequested': '已请求取消任务',
      'toast.actionFailed': '操作失败：{message}',
    };

    const EN = {
      'app.title': 'MoEMem memory',
      'app.open': 'Open MoEMem memory panel',
      'app.loading': 'Loading…',
      'state.ready': 'Ready',
      'state.digesting': 'Digesting',
      'state.training': 'Training',
      'state.sleeping': 'Sleep consolidating...',
      'phase.digest': 'Digest',
      'phase.capture': 'Capture',
      'phase.train': 'Train',
      'phase.restart': 'Wake',
      'state.paused': 'Paused',
      'state.error': 'Error',
      'state.loading': 'Loading',
      'state.unknown': 'Unknown',
      'header.version': 'Version',
      'header.size': 'Memory size',
      'header.lastUpdate': 'Last consolidation',
      'header.pending': 'Pending',
      'header.pendingTurns': 'Turns to digest',
      'header.engine': 'Engine',
      'header.engineOnline': 'Connected',
      'header.engineOffline': 'Offline',
      'header.engineDisabled': 'Disabled',
      'header.incognito': 'Incognito',
      'header.pausedBadge': 'Paused',
      'action.consolidate': 'Consolidate now',
      'action.consolidateHint': 'Available while there are turns to digest and learning is not paused',
      'action.incognito': 'Incognito mode',
      'action.pause': 'Pause auto learning',
      'action.resume': 'Resume auto learning',
      'action.reload': 'Reload engine',
      'action.cancelJob': 'Cancel job',
      'action.close': 'Close',
      'action.retry': 'Retry',
      'settings.writeMode': 'Write mode',
      'settings.recallMode': 'Memory recall mode',
      'settings.frequency': 'Automatic consolidation',
      'settings.idleMinutes': 'Idle trigger (minutes)',
      'settings.scheduled': 'Scheduled trigger',
      'settings.scheduledTime': 'Scheduled time',
      'settings.save': 'Save settings',
      'settings.saved': 'Settings saved',
      'settings.invalidIdle': 'Idle minutes must be an integer between 1 and 1440',
      'writeMode.auto': 'Automatic',
      'writeMode.mixed': 'Mixed (sensitive/major changes wait)',
      'writeMode.confirm': 'Confirm everything',
      'recallMode.weight_only': 'Weights only (no context injection)',
      'recallMode.hybrid': 'Hybrid (weights + light context for unconsolidated memories)',
      'recallMode.context_fallback': 'Context fallback (inject consolidated memories)',
      'status.warning': 'Warning',
      'scheduled.off': 'Off',
      'scheduled.1h': 'Every hour',
      'scheduled.6h': 'Every 6 hours',
      'scheduled.12h': 'Every 12 hours',
      'scheduled.daily': 'Daily',
      'job.title': 'Job progress',
      'ledger.title': 'Memory ledger',
      'ledger.tab.all': 'All',
      'ledger.tab.people': 'People and relationships',
      'ledger.tab.preferences': 'Preferences and habits',
      'ledger.tab.projects': 'Background and projects',
      'ledger.tab.pending': 'Pending queue',
      'ledger.tabsAria': 'Filter memories by category',
      'ledger.searchPlaceholder': 'Search memories…',
      'ledger.search': 'Search',
      'ledger.empty': 'No memories yet',
      'ledger.emptyFiltered': 'No matching memories',
      'ledger.loading': 'Loading memories…',
      'ledger.status.internalized': 'Internalized',
      'ledger.status.pending': 'Pending',
      'ledger.status.pinned': 'Pinned',
      'ledger.status.archived': 'Archived',
      'ledger.consolidated': 'Consolidated',
      'ledger.hippocampus': 'Hippocampus buffer',
      'ledger.strength': 'Strength {value}',
      'ledger.mentions': 'Mentions ×{count}',
      'ledger.firstSeen': 'First seen {date}',
      'ledger.confirmations': 'Confirmed {count} times',
      'ledger.queries': '{count} queries',
      'ledger.edit': 'Edit',
      'ledger.forget': 'Forget',
      'ledger.pin': 'Pin',
      'ledger.unpin': 'Unpin',
      'ledger.confirm': 'Confirm',
      'ledger.reject': 'Reject',
      'ledger.forgetConfirm': 'Forget this memory? This cannot be undone.',
      'ledger.editSummary': 'Summary',
      'ledger.editDetail': 'Detail',
      'ledger.editCategory': 'Category',
      'ledger.save': 'Save',
      'ledger.cancel': 'Cancel',
      'ledger.saved': 'Memory updated',
      'ledger.deleted': 'Memory deleted',
      'ledger.pinnedToast': 'Pinned',
      'ledger.unpinnedToast': 'Unpinned',
      'ledger.confirmedToast': 'Memory confirmed',
      'ledger.rejectedToast': 'Memory rejected',
      'ledger.sensitive': 'Sensitive',
      'ledger.pendingHint': 'Pending memories enter training only after confirmation',
      'ledger.summaryRequired': 'Summary is required',
      'snapshots.title': 'Snapshots and backups',
      'snapshots.empty': 'No snapshots yet. One is created after each successful training run.',
      'snapshots.current': 'Current',
      'snapshots.rollback': 'Roll back',
      'snapshots.rollbackConfirm': 'Roll back to {version}? Current memories will be restored from that snapshot.',
      'snapshots.export': 'Export',
      'snapshots.import': 'Import snapshot',
      'snapshots.importPlaceholder': 'Snapshot file path (.safetensors)',
      'snapshots.download': 'Download',
      'snapshots.rolledBack': 'Rolled back to {version}',
      'snapshots.imported': 'Imported {version}',
      'snapshots.exported': 'Exported to {path}',
      'snapshots.importPathRequired': 'Enter a snapshot file path',
      'snapshots.missing': 'File missing',
      'backup.title': 'Automatic backup',
      'backup.dir': 'Backup directory',
      'backup.dirPlaceholder': 'Use default directory',
      'backup.keep': 'Backups to keep',
      'backup.daily': 'Daily automatic backup',
      'backup.save': 'Save backup settings',
      'backup.run': 'Back up now',
      'backup.saved': 'Backup settings saved',
      'backup.done': 'Backup complete',
      'backup.last': 'Last backup: {date}',
      'backup.none': 'No backup yet',
      'backup.invalidKeep': 'Backups to keep must be an integer between 1 and 1000',
      'onboarding.title': 'Get started with MoEMem',
      'onboarding.body': 'There are no memories yet. Keep chatting and MoEMem will consolidate long-term memories while idle, or import an existing memory archive.',
      'onboarding.importLabel': 'Import an existing archive',
      'onboarding.importPlaceholder': '/path/to/snapshot.safetensors',
      'onboarding.importBtn': 'Import archive',
      'onboarding.importHint': 'Accepts .safetensors snapshots (an accompanying .ledger.json may sit next to it)',
      'onboarding.imported': 'Archive imported',
      'error.title': 'Cannot reach MoEMem',
      'error.degrade': 'The memory service is temporarily unavailable. Chat is unaffected; panel data may be stale.',
      'error.detail': 'Error detail',
      'diagnostics.title': 'Advanced diagnostics',
      'diagnostics.engine': 'Engine details',
      'diagnostics.events': 'Event log',
      'diagnostics.raw': 'Raw status JSON',
      'diagnostics.noEvents': 'No events yet',
      'toast.consolidateStarted': 'Memory consolidation started',
      'toast.incognitoOn': 'Incognito mode on; conversations are no longer captured',
      'toast.incognitoOff': 'Incognito mode off',
      'toast.pausedOn': 'Auto learning paused',
      'toast.pausedOff': 'Auto learning resumed',
      'toast.reloaded': 'Engine reloaded',
      'toast.cancelRequested': 'Job cancellation requested',
      'toast.actionFailed': 'Action failed: {message}',
    };

    const CSS = `
.moemem-dock{display:inline-flex;align-items:center;gap:6px;height:28px;padding:0 9px;border-radius:999px;border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.28));background:var(--dsw-alias-bg-layer-1,transparent);color:var(--dsw-alias-label-primary,inherit);font:inherit;font-size:12px;cursor:pointer;line-height:1;white-space:nowrap}
.moemem-dock:hover{background:var(--dsw-alias-interactive-bg-hover,rgba(127,127,127,.12))}
.moemem-dot{width:8px;height:8px;border-radius:50%;flex:none;box-shadow:0 0 0 2px rgba(127,127,127,.15)}
.moemem-badge{font-variant-numeric:tabular-nums;color:var(--dsw-alias-label-secondary,inherit);font-size:11px}
.moemem-overlay{position:fixed;inset:0;z-index:2147483000;background:rgba(0,0,0,.42);display:flex;align-items:center;justify-content:center;padding:16px;box-sizing:border-box}
.moemem-panel{width:min(960px,100%);max-height:min(88vh,920px);display:flex;flex-direction:column;background:var(--dsw-alias-bg-layer-1,#fff);color:var(--dsw-alias-label-primary,#1f2328);border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.28));border-radius:var(--dsw-radius-lg,14px);box-shadow:0 24px 80px rgba(0,0,0,.4);font-family:var(--dsw-font-family,system-ui,-apple-system,'Segoe UI',sans-serif);font-size:13px;overflow:hidden;text-align:left;position:relative}
.moemem-panel *{box-sizing:border-box}
.moemem-header{padding:16px 20px 12px;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.22));display:flex;flex-direction:column;gap:10px}
.moemem-body{padding:16px 20px 20px;overflow:auto;display:flex;flex-direction:column;gap:18px}
.moemem-title-row{display:flex;align-items:center;gap:10px;justify-content:space-between}
.moemem-title{font-size:16px;font-weight:600;margin:0;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.moemem-pill{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:400;padding:2px 8px;border-radius:999px;border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.3));color:var(--dsw-alias-label-secondary,#666);white-space:nowrap}
.moemem-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:8px}
.moemem-stat{background:var(--dsw-alias-fill-tsp-secondary,rgba(127,127,127,.08));border-radius:8px;padding:8px 10px;display:flex;flex-direction:column;gap:2px;min-width:0}
.moemem-stat-label{font-size:11px;color:var(--dsw-alias-label-caption,#888)}
.moemem-stat-value{font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.moemem-row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.moemem-between{justify-content:space-between}
.moemem-btn{appearance:none;border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.32));background:transparent;color:inherit;font:inherit;font-size:12px;line-height:1;padding:7px 11px;border-radius:8px;cursor:pointer;display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.moemem-btn:hover:not(:disabled){background:var(--dsw-alias-interactive-bg-hover,rgba(127,127,127,.12))}
.moemem-btn:disabled{opacity:.45;cursor:not-allowed}
.moemem-btn:focus-visible,.moemem-input:focus-visible,.moemem-select:focus-visible,.moemem-textarea:focus-visible,.moemem-tab:focus-visible,.moemem-dock:focus-visible{outline:2px solid var(--dsw-focus-ring-color,#3b82f6);outline-offset:2px}
.moemem-btn-primary{background:var(--dsw-alias-brand-primary-new-color,#2563eb);border-color:transparent;color:#fff}
.moemem-btn-primary:hover:not(:disabled){filter:brightness(1.06);background:var(--dsw-alias-brand-primary-new-color,#2563eb)}
.moemem-btn-danger{color:#dc2626;border-color:rgba(220,38,38,.4)}
.moemem-btn-active{background:rgba(59,130,246,.16);border-color:var(--dsw-alias-state-business-primary,#2563eb);color:var(--dsw-alias-state-business-primary,#60a5fa)}
.moemem-input,.moemem-select,.moemem-textarea{font:inherit;font-size:12px;color:inherit;background:var(--dsw-specific-input-major,transparent);border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.32));border-radius:8px;padding:6px 8px;min-width:0}
.moemem-textarea{width:100%;min-height:64px;resize:vertical}
.moemem-field{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--dsw-alias-label-secondary,#666);min-width:120px}
.moemem-settings{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;align-items:end;background:var(--dsw-alias-fill-tsp-secondary,rgba(127,127,127,.06));border-radius:10px;padding:10px}
.moemem-tabs{display:flex;gap:4px;flex-wrap:wrap;border-bottom:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.2));padding-bottom:8px}
.moemem-tab{appearance:none;border:none;background:transparent;color:var(--dsw-alias-label-secondary,#666);font:inherit;font-size:12px;padding:6px 10px;border-radius:8px;cursor:pointer}
.moemem-tab:hover{background:var(--dsw-alias-interactive-bg-hover,rgba(127,127,127,.1))}
.moemem-tab-active{background:rgba(59,130,246,.16);color:var(--dsw-alias-state-business-primary,#60a5fa);font-weight:600}
.moemem-card{border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.22));border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:8px;background:var(--dsw-alias-bg-layer-1,transparent)}
.moemem-card-summary{font-size:13px;font-weight:600;line-height:1.45;word-break:break-word}
.moemem-card-detail{font-size:12px;line-height:1.6;color:var(--dsw-alias-label-secondary,#555);white-space:pre-wrap;word-break:break-word;margin:0}
.moemem-muted{font-size:11px;color:var(--dsw-alias-label-caption,#888)}
.moemem-status-badge{font-size:10px;padding:2px 7px;border-radius:999px;font-weight:600;white-space:nowrap}
.moemem-status-internalized{background:rgba(34,197,94,.14);color:#15803d}
.moemem-status-pending{background:rgba(245,158,11,.16);color:#b45309}
.moemem-status-pinned{background:rgba(37,99,235,.14);color:#1d4ed8}
.moemem-status-consolidated{background:rgba(34,197,94,.14);color:#15803d}
.moemem-status-hippocampus{background:rgba(127,127,127,.14);color:var(--dsw-alias-label-secondary,#666)}
.moemem-status-archived{background:rgba(127,127,127,.14);color:#666}
.moemem-strength-wrap{display:inline-flex;align-items:center;gap:4px}
.moemem-strength{display:inline-block;width:56px;height:6px;border-radius:999px;background:var(--dsw-alias-fill-tsp-secondary,rgba(127,127,127,.15));overflow:hidden}
.moemem-strength-bar{display:block;height:100%;background:linear-gradient(90deg,#60a5fa,#2563eb)}
.moemem-section-title{font-size:13px;font-weight:600;margin:0}
.moemem-section{display:flex;flex-direction:column;gap:10px}
.moemem-progress{height:6px;border-radius:999px;background:var(--dsw-alias-fill-tsp-secondary,rgba(127,127,127,.15));overflow:hidden}
.moemem-progress-bar{height:100%;background:var(--dsw-alias-state-business-primary,#3b82f6);transition:width .3s ease}
.moemem-toast{position:absolute;left:50%;bottom:16px;transform:translateX(-50%);padding:8px 14px;border-radius:8px;font-size:12px;background:#1f2937;color:#fff;box-shadow:0 8px 24px rgba(0,0,0,.3);max-width:90%;white-space:normal;z-index:2}
.moemem-toast-error{background:#b91c1c}
.moemem-banner{display:flex;gap:8px;align-items:flex-start;justify-content:space-between;padding:8px 10px;border-radius:8px;background:rgba(245,158,11,.12);font-size:12px;line-height:1.5}
.moemem-banner-error{background:rgba(239,68,68,.12)}
.moemem-pre{margin:0;padding:10px;border-radius:8px;background:var(--dsw-alias-fill-tsp-secondary,rgba(127,127,127,.08));font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:11px;line-height:1.5;overflow:auto;max-height:260px;white-space:pre-wrap;word-break:break-word}
.moemem-skeleton{height:12px;border-radius:6px;background:linear-gradient(90deg,rgba(127,127,127,.12),rgba(127,127,127,.24),rgba(127,127,127,.12));background-size:200% 100%;animation:moemem-shimmer 1.2s ease-in-out infinite}
@keyframes moemem-shimmer{0%{background-position:200% 0}100%{background-position:-200% 0}}
.moemem-details summary{cursor:pointer;font-size:12px;font-weight:600;padding:4px 0}
.moemem-list{display:flex;flex-direction:column;gap:8px}
.moemem-snap-row{display:flex;align-items:center;gap:8px;justify-content:space-between;flex-wrap:wrap;padding:8px 10px;border:1px solid var(--dsw-alias-border-l2,rgba(127,127,127,.22));border-radius:8px}
.moemem-link{color:var(--dsw-alias-state-business-primary,#2563eb);text-decoration:none;font-size:12px}
.moemem-link:hover{text-decoration:underline}
.moemem-event{font-size:11px;color:var(--dsw-alias-label-caption,#888);word-break:break-word;line-height:1.5}
@media (max-width:640px){.moemem-panel{max-height:94vh}.moemem-header{padding:12px 14px 10px}.moemem-body{padding:12px 14px 16px}}
`;

    async function api(method, path, body) {
      const init = { method, headers: { accept: 'application/json' }, credentials: 'same-origin' };
      if (body !== undefined) {
        init.headers['content-type'] = 'application/json';
        init.body = JSON.stringify(body);
      }
      let res;
      try {
        res = await fetch(API + path, init);
      } catch (e) {
        throw new Error(e && e.message ? e.message : 'network error');
      }
      let data = null;
      try { data = await res.json(); } catch { data = null; }
      if (!res.ok || (data && data.ok === false)) {
        const raw = data && (data.error || data.message);
        const message = errorText(raw) || ('HTTP ' + res.status);
        throw new Error(message);
      }
      return data || {};
    }

    function dateLocale() {
      try {
        const lang = (typeof document !== 'undefined' && document.documentElement && document.documentElement.lang)
          || (typeof navigator !== 'undefined' && navigator.language) || 'en';
        return String(lang).toLowerCase().startsWith('zh') ? 'zh-CN' : 'en-US';
      } catch { return 'en-US'; }
    }

    function formatTime(value) {
      if (!value) return '—';
      const date = new Date(value);
      if (Number.isNaN(date.getTime())) return String(value);
      try {
        return date.toLocaleString(dateLocale(), { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' });
      } catch { return date.toISOString(); }
    }

    function formatBytes(n) {
      if (n === null || n === undefined) return '—';
      const v = Number(n);
      if (!Number.isFinite(v)) return '—';
      if (v < 1024) return v + ' B';
      if (v < 1024 * 1024) return (v / 1024).toFixed(1) + ' KB';
      if (v < 1024 * 1024 * 1024) return (v / 1024 / 1024).toFixed(1) + ' MB';
      return (v / 1024 / 1024 / 1024).toFixed(2) + ' GB';
    }

    function versionLabel(value) {
      if (!value) return 'v0';
      const text = String(value);
      return text.startsWith('v') ? text : 'v' + text;
    }

    function errorText(value) {
      if (value === null || value === undefined || value === '') return '';
      if (typeof value === 'string') return value;
      if (typeof value === 'object') {
        if (typeof value.message === 'string' && value.message) return value.message;
        if (typeof value.error === 'string' && value.error) return value.error;
        try { return JSON.stringify(value); } catch { return String(value); }
      }
      return String(value);
    }

    function dotColor(state) {
      switch (state) {
        case 'digesting':
        case 'training':
          return '#3b82f6';
        case 'paused':
          return '#9ca3af';
        case 'error':
          return '#ef4444';
        case 'ready':
          return '#22c55e';
        default:
          return '#9ca3af';
      }
    }

    function sleepLabel(t, status) {
      const job = (status && status.job) || {};
      const phase = job.phase || (status && status.sleepPhase) || '';
      const key = SLEEP_PHASE_KEYS[phase];
      return t('state.sleeping') + (key ? ' · ' + t(key) : '');
    }

    function categoryLabel(t, category) {
      if (category === '人物与关系') return t('ledger.tab.people');
      if (category === '偏好与习惯') return t('ledger.tab.preferences');
      if (category === '长期背景与项目') return t('ledger.tab.projects');
      if (category === '待消化队列') return t('ledger.tab.pending');
      return category || '—';
    }

    function Skeleton(props) {
      const { t } = props;
      return h('div', { className: 'moemem-section', 'aria-busy': 'true', 'aria-label': t('app.loading') },
        h('div', { className: 'moemem-skeleton', style: { width: '40%', height: '18px' } }),
        h('div', { className: 'moemem-skeleton', style: { width: '100%' } }),
        h('div', { className: 'moemem-skeleton', style: { width: '85%' } }),
        h('div', { className: 'moemem-skeleton', style: { width: '70%' } })
      );
    }

    function MemoryCard(props) {
      const { t, memory: m, busy } = props;
      const stored = m.storedStatus || m.status || 'internalized';
      const archived = stored === 'archived' || stored === 'superseded';
      const isPending = stored === 'pending';
      const badgeKey = archived ? 'archived' : (m.pinned ? 'pinned' : (isPending ? 'pending' : 'internalized'));
      const badgeLabel = t('ledger.status.' + badgeKey);
      const strengthValue = Math.max(0, Math.min(5, Number(m.strength ?? 0)));
      const strengthPercent = Math.round((strengthValue / 5) * 100);
      const consolidationBadge = (archived || isPending) ? null : h('span', {
        className: 'moemem-status-badge ' + (m.consolidated ? 'moemem-status-consolidated' : 'moemem-status-hippocampus'),
      }, m.consolidated ? t('ledger.consolidated') : t('ledger.hippocampus'));

      if (props.editing && props.draft) {
        const categories = CATEGORIES.filter((c) => c !== '待消化队列');
        if (props.draft.category && categories.indexOf(props.draft.category) === -1) categories.push(props.draft.category);
        return h('div', { className: 'moemem-card' },
          h('label', { className: 'moemem-field' }, t('ledger.editSummary'),
            h('input', { className: 'moemem-input', value: props.draft.summary, onChange: (e) => props.onDraftChange({ summary: e.target.value }) })
          ),
          h('label', { className: 'moemem-field' }, t('ledger.editDetail'),
            h('textarea', { className: 'moemem-textarea', value: props.draft.detail, onChange: (e) => props.onDraftChange({ detail: e.target.value }) })
          ),
          h('label', { className: 'moemem-field' }, t('ledger.editCategory'),
            h('select', { className: 'moemem-select', value: props.draft.category, onChange: (e) => props.onDraftChange({ category: e.target.value }) },
              categories.map((c) => h('option', { key: c, value: c }, categoryLabel(t, c)))
            )
          ),
          h('div', { className: 'moemem-row' },
            h('button', { className: 'moemem-btn moemem-btn-primary', disabled: Boolean(busy), onClick: props.onSaveEdit }, t('ledger.save')),
            h('button', { className: 'moemem-btn', onClick: props.onCancelEdit }, t('ledger.cancel'))
          )
        );
      }

      return h('div', { className: 'moemem-card' },
        h('div', { className: 'moemem-row moemem-between' },
          h('div', { className: 'moemem-row' },
            h('span', { className: 'moemem-status-badge moemem-status-' + badgeKey }, badgeLabel),
            consolidationBadge,
            m.sensitive ? h('span', { className: 'moemem-status-badge moemem-status-pending' }, t('ledger.sensitive')) : null,
            h('span', { className: 'moemem-muted' }, categoryLabel(t, m.category))
          ),
          h('div', { className: 'moemem-row' },
            h('button', {
              className: 'moemem-btn',
              disabled: Boolean(busy),
              'aria-pressed': Boolean(m.pinned),
              onClick: props.onPin,
            }, m.pinned ? t('ledger.unpin') : t('ledger.pin'))
          )
        ),
        h('div', { className: 'moemem-card-summary' }, m.summary || ''),
        m.detail ? h('div', { className: 'moemem-card-detail' }, m.detail) : null,
        h('div', { className: 'moemem-row' },
          h('span', { className: 'moemem-muted' }, t('ledger.firstSeen', { date: formatTime(m.createdAt) })),
          h('span', { className: 'moemem-muted' }, t('ledger.confirmations', { count: m.confirmations ?? 0 })),
          h('span', { className: 'moemem-muted moemem-strength-wrap', title: t('ledger.strength', { value: strengthValue.toFixed(1) }) },
            h('span', { className: 'moemem-strength' }, h('span', { className: 'moemem-strength-bar', style: { width: strengthPercent + '%' } })),
            h('span', null, t('ledger.strength', { value: strengthValue.toFixed(1) }))
          ),
          h('span', { className: 'moemem-muted' }, t('ledger.mentions', { count: m.mentions ?? 1 })),
          m.queries && m.queries.length ? h('span', { className: 'moemem-muted' }, t('ledger.queries', { count: m.queries.length })) : null
        ),
        isPending ? h('div', { className: 'moemem-muted' }, t('ledger.pendingHint')) : null,
        h('div', { className: 'moemem-row' },
          isPending ? h('button', { className: 'moemem-btn moemem-btn-primary', disabled: Boolean(busy), onClick: props.onConfirm }, t('ledger.confirm')) : null,
          isPending ? h('button', { className: 'moemem-btn', disabled: Boolean(busy), onClick: props.onReject }, t('ledger.reject')) : null,
          h('button', { className: 'moemem-btn', disabled: Boolean(busy), onClick: props.onEdit }, t('ledger.edit')),
          h('button', { className: 'moemem-btn moemem-btn-danger', disabled: Boolean(busy), onClick: props.onAskForget }, t('ledger.forget'))
        ),
        props.confirmForget ? h('div', { className: 'moemem-banner moemem-banner-error' },
          h('span', null, t('ledger.forgetConfirm')),
          h('div', { className: 'moemem-row' },
            h('button', { className: 'moemem-btn moemem-btn-danger', disabled: Boolean(busy), onClick: props.onForget }, t('ledger.forget')),
            h('button', { className: 'moemem-btn', onClick: props.onCancelForget }, t('ledger.cancel'))
          )
        ) : null
      );
    }

    function Panel(props) {
      const { t, status, error, loading, refresh, onClose, useDocumentPortal } = props;
      const Portal = typeof useDocumentPortal === 'function' ? useDocumentPortal() : React.Fragment;
      const panelRef = useRef(null);
      const alive = useRef(true);
      const toastTimer = useRef(null);
      const prevState = useRef(null);

      const [tab, setTab] = useState('all');
      const [search, setSearch] = useState('');
      const [memories, setMemories] = useState([]);
      const [memLoading, setMemLoading] = useState(true);
      const [memError, setMemError] = useState(null);
      const [snapshots, setSnapshots] = useState([]);
      const [events, setEvents] = useState([]);
      const [configDraft, setConfigDraft] = useState(null);
      const [backupDraft, setBackupDraft] = useState(null);
      const [backupInfo, setBackupInfo] = useState(null);
      const [busy, setBusy] = useState(null);
      const [toast, setToast] = useState(null);
      const [editId, setEditId] = useState(null);
      const [editDraft, setEditDraft] = useState(null);
      const [forgetId, setForgetId] = useState(null);
      const [importPath, setImportPath] = useState('');
      const [onboardingPath, setOnboardingPath] = useState('');

      useEffect(() => {
        alive.current = true;
        return () => {
          alive.current = false;
          if (toastTimer.current) clearTimeout(toastTimer.current);
        };
      }, []);

      useEffect(() => {
        if (typeof document === 'undefined') return undefined;
        const previous = document.body.style.overflow;
        document.body.style.overflow = 'hidden';
        return () => { document.body.style.overflow = previous; };
      }, []);

      useEffect(() => {
        if (panelRef.current && typeof panelRef.current.focus === 'function') panelRef.current.focus();
      }, []);

      const notify = useCallback((message, isError) => {
        if (!alive.current) return;
        setToast({ message, isError: Boolean(isError) });
        if (toastTimer.current) clearTimeout(toastTimer.current);
        toastTimer.current = setTimeout(() => { if (alive.current) setToast(null); }, 4000);
      }, []);

      const draftFromStatus = useCallback(() => ({
        writeMode: (status && status.writeMode) || 'auto',
        recallMode: (status && status.recallMode) || 'context_fallback',
        idleMinutes: String(status && status.frequency ? status.frequency.idleMinutes : 15),
        scheduled: (status && status.frequency && status.frequency.scheduled) || 'off',
        scheduledTime: (status && status.frequency && status.frequency.scheduledTime) || '03:00',
      }), [status]);

      const loadMeta = useCallback(async () => {
        const results = await Promise.allSettled([
          api('GET', '/snapshots'),
          api('GET', '/config'),
          api('GET', '/events?limit=50'),
          api('GET', '/backup'),
        ]);
        if (!alive.current) return;
        if (results[0].status === 'fulfilled') setSnapshots(results[0].value.items || []);
        if (results[1].status === 'fulfilled') {
          const cfg = results[1].value.config || {};
          const freq = cfg.frequency || {};
          setConfigDraft({
            writeMode: cfg.writeMode || 'auto',
            recallMode: cfg.recallMode || 'context_fallback',
            idleMinutes: String(freq.idleMinutes ?? 15),
            scheduled: freq.scheduled || 'off',
            scheduledTime: freq.scheduledTime || '03:00',
          });
        }
        if (results[2].status === 'fulfilled') setEvents(results[2].value.items || []);
        if (results[3].status === 'fulfilled') {
          const info = results[3].value;
          setBackupInfo({ lastBackupAt: info.lastBackupAt || null, backups: info.backups || [] });
          const settings = info.settings || {};
          setBackupDraft({
            dir: settings.dir || '',
            keep: String(settings.keep ?? 10),
            daily: settings.daily !== false,
          });
        }
      }, []);

      const loadLedger = useCallback(async (options) => {
        const silent = Boolean(options && options.silent);
        if (!silent) setMemLoading(true);
        try {
          const params = new URLSearchParams();
          if (tab === 'pending') params.set('status', 'pending');
          else if (tab !== 'all') params.set('category', tab);
          if (search.trim()) params.set('q', search.trim());
          const suffix = params.toString() ? '?' + params.toString() : '';
          const data = await api('GET', '/ledger' + suffix);
          if (!alive.current) return;
          setMemories(data.items || []);
          setMemError(null);
        } catch (e) {
          if (alive.current) setMemError(errorText(e && e.message ? e.message : e));
        } finally {
          if (alive.current && !silent) setMemLoading(false);
        }
      }, [tab, search]);

      useEffect(() => {
        loadMeta();
      }, [loadMeta]);

      useEffect(() => {
        const timer = setTimeout(() => { loadLedger({ silent: false }); }, 180);
        return () => clearTimeout(timer);
      }, [loadLedger]);

      useEffect(() => {
        const state = status && status.state;
        if (prevState.current && prevState.current !== state && (state === 'ready' || state === 'error')) {
          loadLedger({ silent: true });
          loadMeta();
        }
        prevState.current = state;
      }, [status && status.state, loadLedger, loadMeta]);

      const run = useCallback(async (key, fn, success) => {
        setBusy(key);
        try {
          const result = await fn();
          if (alive.current) {
            if (success) notify(typeof success === 'function' ? success(result) : success, false);
            await refresh();
            loadLedger({ silent: true });
            loadMeta();
          }
          return true;
        } catch (e) {
          if (alive.current) notify(t('toast.actionFailed', { message: errorText(e && e.message ? e.message : e) }), true);
          return false;
        } finally {
          if (alive.current) setBusy(null);
        }
      }, [refresh, loadLedger, loadMeta, notify, t]);

      const close = useCallback(() => onClose(), [onClose]);

      useEffect(() => {
        const onKeyDown = (event) => {
          if (event.key !== 'Escape') return;
          if (editId) {
            setEditId(null);
            setEditDraft(null);
          } else if (forgetId) {
            setForgetId(null);
          } else {
            close();
          }
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
      }, [editId, forgetId, close]);

      const updateDraft = (patch) => {
        setConfigDraft((previous) => Object.assign({}, previous || draftFromStatus(), patch));
      };
      const updateBackupDraft = (patch) => {
        setBackupDraft((previous) => Object.assign({}, previous || { dir: '', keep: '10', daily: true }, patch));
      };

      const saveConfig = () => {
        const draft = configDraft || draftFromStatus();
        const idle = Number(draft.idleMinutes);
        if (!Number.isInteger(idle) || idle < 1 || idle > 1440) {
          notify(t('settings.invalidIdle'), true);
          return;
        }
        run('config', () => api('POST', '/config', {
          writeMode: draft.writeMode,
          recallMode: draft.recallMode,
          frequency: { idleMinutes: idle, scheduled: draft.scheduled, scheduledTime: draft.scheduledTime },
        }), t('settings.saved'));
      };

      const saveBackup = () => {
        const draft = backupDraft || { dir: '', keep: '10', daily: true };
        const keep = Number(draft.keep);
        if (!Number.isInteger(keep) || keep < 1 || keep > 1000) {
          notify(t('backup.invalidKeep'), true);
          return;
        }
        const body = { keep, daily: Boolean(draft.daily) };
        if (draft.dir && draft.dir.trim()) body.dir = draft.dir.trim();
        run('backup', () => api('POST', '/backup', body), t('backup.saved'));
      };

      const runBackup = () => {
        const draft = backupDraft || { dir: '', keep: '10', daily: true };
        const keep = Number(draft.keep);
        if (!Number.isInteger(keep) || keep < 1 || keep > 1000) {
          notify(t('backup.invalidKeep'), true);
          return;
        }
        const body = { keep, daily: Boolean(draft.daily), action: 'run' };
        if (draft.dir && draft.dir.trim()) body.dir = draft.dir.trim();
        run('backupRun', () => api('POST', '/backup', body), t('backup.done'));
      };

      const importSnapshotFrom = (rawPath, key, successText) => {
        const value = (rawPath || '').trim();
        if (!value) {
          notify(t('snapshots.importPathRequired'), true);
          return;
        }
        run(key, () => api('POST', '/snapshots/import', { path: value, reload: true }),
          (res) => t(successText, { version: versionLabel(res && res.version) }));
      };

      const rollback = (version) => {
        const label = versionLabel(version);
        if (typeof window !== 'undefined' && typeof window.confirm === 'function'
          && !window.confirm(t('snapshots.rollbackConfirm', { version: label }))) return;
        run('rollback:' + version, () => api('POST', '/snapshots/' + encodeURIComponent(version) + '/rollback', {}),
          t('snapshots.rolledBack', { version: label }));
      };

      const startEdit = (memory) => {
        setEditId(memory.id);
        setEditDraft({ summary: memory.summary || '', detail: memory.detail || '', category: memory.category || CATEGORIES[0] });
        setForgetId(null);
      };
      const saveEdit = async (id) => {
        const draft = editDraft;
        if (!draft || !draft.summary.trim()) {
          notify(t('ledger.summaryRequired'), true);
          return;
        }
        const ok = await run('edit', () => api('POST', '/memories', {
          id, summary: draft.summary.trim(), detail: draft.detail || '', category: draft.category,
        }), t('ledger.saved'));
        if (ok && alive.current) { setEditId(null); setEditDraft(null); }
      };

      const state = status ? status.state : (loading ? 'loading' : 'unknown');
      const job = (status && status.job) || {};
      const stateLabel = (status && job.active) ? sleepLabel(t, status) : t('state.' + state);
      const engine = (status && status.engine) || {};
      const ledgerCounts = (status && status.ledger) || {};
      const pendingTurns = (status && status.pendingTurns) || 0;
      const isEmpty = Boolean(status) && !status.initialized
        && (ledgerCounts.total || 0) === 0 && pendingTurns === 0 && !job.active;
      const draft = configDraft || draftFromStatus();
      const backup = backupDraft || { dir: '', keep: '10', daily: true };

      function renderHeader() {
        const engineText = engine.ok ? t('header.engineOnline')
          : (engine.enabled === false ? t('header.engineDisabled') : t('header.engineOffline'));
        const stats = status ? h('div', { className: 'moemem-stats' },
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.version')),
            h('span', { className: 'moemem-stat-value' }, versionLabel(status.version))
          ),
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.size')),
            h('span', { className: 'moemem-stat-value' }, formatBytes(status.sizeBytes))
          ),
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.lastUpdate')),
            h('span', { className: 'moemem-stat-value' }, formatTime(status.lastConsolidation))
          ),
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.pending')),
            h('span', { className: 'moemem-stat-value' }, String(ledgerCounts.pending ?? 0))
          ),
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.pendingTurns')),
            h('span', { className: 'moemem-stat-value' }, String(pendingTurns))
          ),
          h('div', { className: 'moemem-stat' },
            h('span', { className: 'moemem-stat-label' }, t('header.engine')),
            h('span', { className: 'moemem-stat-value' }, engineText)
          )
        ) : null;

        const controls = status ? h('div', { className: 'moemem-row' },
          h('button', {
            className: 'moemem-btn moemem-btn-primary',
            disabled: Boolean(busy) || status.paused || Boolean(job.active) || pendingTurns === 0,
            title: t('action.consolidateHint'),
            onClick: () => run('consolidate', () => api('POST', '/actions/consolidate', {}), t('toast.consolidateStarted')),
          }, t('action.consolidate')),
          h('button', {
            className: 'moemem-btn' + (status.incognito ? ' moemem-btn-active' : ''),
            disabled: Boolean(busy),
            'aria-pressed': Boolean(status.incognito),
            onClick: () => run('incognito', () => api('POST', '/actions/incognito', { incognito: !status.incognito }),
              status.incognito ? t('toast.incognitoOff') : t('toast.incognitoOn')),
          }, t('action.incognito')),
          h('button', {
            className: 'moemem-btn' + (status.paused ? ' moemem-btn-active' : ''),
            disabled: Boolean(busy),
            'aria-pressed': Boolean(status.paused),
            onClick: () => run('pause', () => api('POST', '/actions/pause', { paused: !status.paused }),
              status.paused ? t('toast.pausedOff') : t('toast.pausedOn')),
          }, status.paused ? t('action.resume') : t('action.pause')),
          h('button', {
            className: 'moemem-btn',
            disabled: Boolean(busy),
            onClick: () => run('reload', () => api('POST', '/actions/reload', {}), t('toast.reloaded')),
          }, t('action.reload'))
        ) : null;

        const settings = status ? h('div', { className: 'moemem-settings' },
          h('label', { className: 'moemem-field' }, t('settings.writeMode'),
            h('select', { className: 'moemem-select', value: draft.writeMode, onChange: (e) => updateDraft({ writeMode: e.target.value }) },
              WRITE_MODES.map((mode) => h('option', { key: mode, value: mode }, t('writeMode.' + mode)))
            )
          ),
          h('label', { className: 'moemem-field' }, t('settings.recallMode'),
            h('select', { className: 'moemem-select', value: draft.recallMode, onChange: (e) => updateDraft({ recallMode: e.target.value }) },
              RECALL_MODES.map((mode) => h('option', { key: mode, value: mode }, t('recallMode.' + mode)))
            )
          ),
          h('label', { className: 'moemem-field' }, t('settings.idleMinutes'),
            h('input', { className: 'moemem-input', type: 'number', min: 1, max: 1440, value: draft.idleMinutes,
              onChange: (e) => updateDraft({ idleMinutes: e.target.value }) })
          ),
          h('label', { className: 'moemem-field' }, t('settings.scheduled'),
            h('select', { className: 'moemem-select', value: draft.scheduled, onChange: (e) => updateDraft({ scheduled: e.target.value }) },
              SCHEDULED_MODES.map((mode) => h('option', { key: mode, value: mode }, t('scheduled.' + mode)))
            )
          ),
          h('label', { className: 'moemem-field' }, t('settings.scheduledTime'),
            h('input', { className: 'moemem-input', type: 'time', value: draft.scheduledTime, disabled: draft.scheduled === 'off',
              onChange: (e) => updateDraft({ scheduledTime: e.target.value }) })
          ),
          h('div', { className: 'moemem-row' },
            h('button', { className: 'moemem-btn moemem-btn-primary', disabled: busy === 'config', onClick: saveConfig }, t('settings.save'))
          )
        ) : null;

        let jobRow = null;
        if (status && job.active) {
          const raw = Number(job.progress);
          const percent = Number.isFinite(raw) ? Math.max(0, Math.min(100, raw <= 1 ? raw * 100 : raw)) : 0;
          jobRow = h('div', { className: 'moemem-section' },
            h('div', { className: 'moemem-row moemem-between' },
              h('span', { className: 'moemem-muted' }, t('job.title') + (job.phase ? ' · ' + job.phase : '')),
              h('span', { className: 'moemem-muted' }, sleepLabel(t, status)),
              h('button', {
                className: 'moemem-btn moemem-btn-danger',
                disabled: busy === 'cancel',
                onClick: () => run('cancel', () => api('POST', '/actions/cancel', {}), t('toast.cancelRequested')),
              }, t('action.cancelJob'))
            ),
            h('div', {
              className: 'moemem-progress', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': Math.round(percent),
            }, h('div', { className: 'moemem-progress-bar', style: { width: percent + '%' } })),
            job.message ? h('div', { className: 'moemem-muted' }, job.message) : null
          );
        }

        return h('div', { className: 'moemem-header' },
          h('div', { className: 'moemem-title-row' },
            h('h2', { className: 'moemem-title' },
              t('app.title'),
              status ? h('span', { className: 'moemem-pill' },
                h('span', { className: 'moemem-dot', style: { background: dotColor(state) }, 'aria-hidden': true }),
                stateLabel
              ) : null,
              status && status.paused ? h('span', { className: 'moemem-pill' }, t('header.pausedBadge')) : null,
              status && status.incognito ? h('span', { className: 'moemem-pill' }, t('header.incognito')) : null
            ),
            h('button', { className: 'moemem-btn', onClick: close, 'aria-label': t('action.close') }, t('action.close'))
          ),
          stats,
          status && status.warning ? h('div', { className: 'moemem-banner moemem-banner-error', role: 'status' },
            h('span', null, t('status.warning') + ': ' + status.warning)
          ) : null,
          controls,
          settings,
          jobRow
        );
      }

      function renderBanners() {
        const banners = [];
        if (error && status) {
          banners.push(h('div', { key: 'err', className: 'moemem-banner moemem-banner-error' },
            h('span', null, t('error.degrade') + ' ' + (error || '')),
            h('button', { className: 'moemem-btn', onClick: () => { refresh(); } }, t('action.retry'))
          ));
        }
        if (status && status.lastError) {
          banners.push(h('div', { key: 'lastError', className: 'moemem-banner moemem-banner-error' },
            h('span', null, t('error.detail') + ': ' + errorText(status.lastError))
          ));
        }
        if (status && status.configErrors && status.configErrors.length) {
          banners.push(h('div', { key: 'configErrors', className: 'moemem-banner' },
            h('span', null, status.configErrors.join('; '))
          ));
        }
        return banners.length ? h(React.Fragment, null, banners) : null;
      }

      function renderErrorState() {
        return h('div', { className: 'moemem-section', role: 'alert' },
          h('h3', { className: 'moemem-section-title' }, t('error.title')),
          h('p', { className: 'moemem-card-detail' }, t('error.degrade')),
          error ? h('p', { className: 'moemem-muted' }, t('error.detail') + ': ' + error) : null,
          h('div', { className: 'moemem-row' },
            h('button', {
              className: 'moemem-btn moemem-btn-primary',
              onClick: () => { setMemLoading(true); refresh(); },
            }, t('action.retry'))
          )
        );
      }

      function renderLedger() {
        const tabs = [
          ['all', t('ledger.tab.all')],
          ['人物与关系', t('ledger.tab.people')],
          ['偏好与习惯', t('ledger.tab.preferences')],
          ['长期背景与项目', t('ledger.tab.projects')],
          ['pending', t('ledger.tab.pending')],
        ];
        return h('section', { className: 'moemem-section', 'aria-label': t('ledger.title') },
          h('h3', { className: 'moemem-section-title' }, t('ledger.title')),
          h('div', { className: 'moemem-tabs', role: 'tablist', 'aria-label': t('ledger.tabsAria') },
            tabs.map(([key, label]) => h('button', {
              key,
              role: 'tab',
              'aria-selected': tab === key,
              className: 'moemem-tab' + (tab === key ? ' moemem-tab-active' : ''),
              onClick: () => setTab(key),
            }, label))
          ),
          h('div', { className: 'moemem-row' },
            h('input', {
              className: 'moemem-input', style: { flex: '1 1 200px' }, type: 'search', value: search,
              placeholder: t('ledger.searchPlaceholder'), 'aria-label': t('ledger.search'),
              onChange: (e) => setSearch(e.target.value),
            })
          ),
          memError ? h('div', { className: 'moemem-banner moemem-banner-error' }, h('span', null, memError)) : null,
          memLoading
            ? h('div', { className: 'moemem-muted' }, t('ledger.loading'))
            : memories.length === 0
              ? h('div', { className: 'moemem-muted' }, (tab === 'all' && !search.trim()) ? t('ledger.empty') : t('ledger.emptyFiltered'))
              : h('div', { className: 'moemem-list' },
                memories.map((m) => h(MemoryCard, {
                  key: m.id,
                  t,
                  memory: m,
                  busy: Boolean(busy),
                  editing: editId === m.id,
                  draft: editDraft,
                  confirmForget: forgetId === m.id,
                  onEdit: () => startEdit(m),
                  onDraftChange: (patch) => setEditDraft((previous) => Object.assign({}, previous || {}, patch)),
                  onSaveEdit: () => saveEdit(m.id),
                  onCancelEdit: () => { setEditId(null); setEditDraft(null); },
                  onPin: () => run('pin:' + m.id, () => api('POST', '/memories/' + encodeURIComponent(m.id) + '/pin', { pinned: !m.pinned }),
                    m.pinned ? t('ledger.unpinnedToast') : t('ledger.pinnedToast')),
                  onAskForget: () => setForgetId(m.id),
                  onCancelForget: () => setForgetId(null),
                  onForget: async () => {
                    const ok = await run('forget:' + m.id, () => api('DELETE', '/memories/' + encodeURIComponent(m.id)), t('ledger.deleted'));
                    if (ok && alive.current) setForgetId(null);
                  },
                  onConfirm: () => run('confirm:' + m.id, () => api('POST', '/memories/' + encodeURIComponent(m.id) + '/confirm', {}), t('ledger.confirmedToast')),
                  onReject: () => run('reject:' + m.id, () => api('POST', '/memories/' + encodeURIComponent(m.id) + '/reject', {}), t('ledger.rejectedToast')),
                }))
              )
        );
      }

      function renderSnapshots() {
        return h('section', { className: 'moemem-section', 'aria-label': t('snapshots.title') },
          h('h3', { className: 'moemem-section-title' }, t('snapshots.title')),
          snapshots.length === 0
            ? h('div', { className: 'moemem-muted' }, t('snapshots.empty'))
            : h('div', { className: 'moemem-list' },
              snapshots.map((snapshot) => {
                const current = status && status.version && versionLabel(status.version) === versionLabel(snapshot.version);
                return h('div', { className: 'moemem-snap-row', key: snapshot.version },
                  h('div', { className: 'moemem-row' },
                    h('strong', null, versionLabel(snapshot.version)),
                    current ? h('span', { className: 'moemem-pill' }, t('snapshots.current')) : null,
                    h('span', { className: 'moemem-muted' }, formatTime(snapshot.createdAt)),
                    h('span', { className: 'moemem-muted' }, formatBytes(snapshot.bytes)),
                    snapshot.reason ? h('span', { className: 'moemem-muted' }, String(snapshot.reason)) : null,
                    snapshot.exists === false ? h('span', { className: 'moemem-muted' }, t('snapshots.missing')) : null
                  ),
                  h('div', { className: 'moemem-row' },
                    h('button', {
                      className: 'moemem-btn', disabled: Boolean(busy) || snapshot.exists === false,
                      onClick: () => rollback(snapshot.version),
                    }, t('snapshots.rollback')),
                    h('button', {
                      className: 'moemem-btn', disabled: Boolean(busy),
                      onClick: () => run('export:' + snapshot.version, () => api('POST', '/snapshots/export', { version: snapshot.version }),
                        (res) => t('snapshots.exported', { path: res && res.path ? res.path : '' })),
                    }, t('snapshots.export')),
                    h('a', {
                      className: 'moemem-link',
                      href: snapshot.downloadUrl || ('/api/moemem/snapshots/' + encodeURIComponent(snapshot.version) + '/download'),
                      download: '',
                    }, t('snapshots.download'))
                  )
                );
              })
            ),
          h('div', { className: 'moemem-row' },
            h('input', {
              className: 'moemem-input', style: { flex: '1 1 220px' }, value: importPath,
              placeholder: t('snapshots.importPlaceholder'), 'aria-label': t('snapshots.importPlaceholder'),
              onChange: (e) => setImportPath(e.target.value),
            }),
            h('button', {
              className: 'moemem-btn', disabled: busy === 'import',
              onClick: () => importSnapshotFrom(importPath, 'import', 'snapshots.imported'),
            }, t('snapshots.import'))
          )
        );
      }

      function renderBackup() {
        return h('section', { className: 'moemem-section', 'aria-label': t('backup.title') },
          h('h3', { className: 'moemem-section-title' }, t('backup.title')),
          h('div', { className: 'moemem-settings' },
            h('label', { className: 'moemem-field' }, t('backup.dir'),
              h('input', { className: 'moemem-input', value: backup.dir, placeholder: t('backup.dirPlaceholder'),
                onChange: (e) => updateBackupDraft({ dir: e.target.value }) })
            ),
            h('label', { className: 'moemem-field' }, t('backup.keep'),
              h('input', { className: 'moemem-input', type: 'number', min: 1, max: 1000, value: backup.keep,
                onChange: (e) => updateBackupDraft({ keep: e.target.value }) })
            ),
            h('label', { className: 'moemem-field', style: { flexDirection: 'row', alignItems: 'center', gap: '6px' } },
              h('input', { type: 'checkbox', checked: Boolean(backup.daily),
                onChange: (e) => updateBackupDraft({ daily: e.target.checked }) }),
              t('backup.daily')
            ),
            h('div', { className: 'moemem-row' },
              h('button', { className: 'moemem-btn', disabled: busy === 'backup', onClick: saveBackup }, t('backup.save')),
              h('button', { className: 'moemem-btn', disabled: busy === 'backupRun', onClick: runBackup }, t('backup.run'))
            )
          ),
          h('div', { className: 'moemem-muted' },
            backupInfo && backupInfo.lastBackupAt ? t('backup.last', { date: backupInfo.lastBackupAt }) : t('backup.none'))
        );
      }

      function renderDiagnostics() {
        return h('details', { className: 'moemem-details' },
          h('summary', null, t('diagnostics.title')),
          h('div', { className: 'moemem-section' },
            h('h4', { className: 'moemem-section-title' }, t('diagnostics.engine')),
            h('pre', { className: 'moemem-pre' }, JSON.stringify(engine, null, 2)),
            h('h4', { className: 'moemem-section-title' }, t('diagnostics.events')),
            events.length === 0
              ? h('div', { className: 'moemem-muted' }, t('diagnostics.noEvents'))
              : h('div', { className: 'moemem-list' },
                events.map((ev) => h('div', { key: ev.id, className: 'moemem-event' },
                  formatTime(ev.at) + ' · ' + ev.type + (ev.detail !== null && ev.detail !== undefined ? ' · ' + JSON.stringify(ev.detail).slice(0, 300) : '')
                ))
              ),
            h('h4', { className: 'moemem-section-title' }, t('diagnostics.raw')),
            h('pre', { className: 'moemem-pre' }, JSON.stringify(status || {}, null, 2))
          )
        );
      }

      function renderOnboarding() {
        return h('div', { className: 'moemem-section' },
          h('h3', { className: 'moemem-section-title' }, t('onboarding.title')),
          h('p', { className: 'moemem-card-detail' }, t('onboarding.body')),
          h('label', { className: 'moemem-field' }, t('onboarding.importLabel'),
            h('input', { className: 'moemem-input', value: onboardingPath, placeholder: t('onboarding.importPlaceholder'),
              onChange: (e) => setOnboardingPath(e.target.value) })
          ),
          h('div', { className: 'moemem-row' },
            h('button', {
              className: 'moemem-btn moemem-btn-primary', disabled: busy === 'onboardImport',
              onClick: () => importSnapshotFrom(onboardingPath, 'onboardImport', 'onboarding.imported'),
            }, t('onboarding.importBtn'))
          ),
          h('p', { className: 'moemem-muted' }, t('onboarding.importHint'))
        );
      }

      const overlay = h('div', {
        className: 'moemem-overlay',
        onMouseDown: (event) => { if (event.target === event.currentTarget) close(); },
      },
        h('div', {
          className: 'moemem-panel',
          role: 'dialog',
          'aria-modal': 'true',
          'aria-label': t('app.title'),
          tabIndex: -1,
          ref: panelRef,
          onMouseDown: (event) => event.stopPropagation(),
        },
          h('style', null, CSS),
          renderHeader(),
          h('div', { className: 'moemem-body' },
            renderBanners(),
            loading && !status ? h(Skeleton, { t }) : null,
            !loading && error && !status ? renderErrorState() : null,
            status ? (isEmpty ? renderOnboarding() : h(React.Fragment, null, renderLedger(), renderSnapshots(), renderBackup(), renderDiagnostics())) : null
          ),
          toast ? h('div', {
            className: 'moemem-toast' + (toast.isError ? ' moemem-toast-error' : ''),
            role: 'status',
          }, toast.message) : null
        )
      );

      return h(Portal, null, overlay);
    }

    function StatusDock(props) {
      const { t, useDocumentPortal, sessionId } = props;
      const [open, setOpen] = useState(false);
      const [status, setStatus] = useState(null);
      const [error, setError] = useState(null);
      const [loading, setLoading] = useState(true);
      const alive = useRef(true);

      useEffect(() => {
        alive.current = true;
        return () => { alive.current = false; };
      }, []);

      const refresh = useCallback(async () => {
        try {
          const data = await api('GET', '/status');
          if (!alive.current) return;
          setStatus(data);
          setError(null);
        } catch (e) {
          if (!alive.current) return;
          setError(errorText(e && e.message ? e.message : e));
        } finally {
          if (alive.current) setLoading(false);
        }
      }, []);

      useEffect(() => { refresh(); }, [refresh]);

      useEffect(() => {
        const interval = setInterval(() => { refresh(); }, open ? 3000 : 15000);
        return () => clearInterval(interval);
      }, [open, refresh]);

      const state = status ? (status.enabled === false ? 'paused' : status.state) : (error ? 'error' : 'paused');
      const sleeping = Boolean(status && status.job && status.job.active);
      const titleState = sleeping ? sleepLabel(t, status)
        : (status ? t('state.' + (status.state || 'unknown')) : (error ? t('state.error') : t('state.loading')));

      return h(React.Fragment, null,
        h('style', null, CSS),
        h('button', {
          type: 'button',
          className: 'moemem-dock',
          onClick: () => setOpen(true),
          'aria-label': t('app.open'),
          title: t('app.title') + ' · ' + titleState,
        },
          h('span', { className: 'moemem-dot', style: { background: dotColor(state) }, 'aria-hidden': true }),
          h('span', null, sleeping ? t('state.sleeping') : 'MoEMem'),
          h('span', { className: 'moemem-badge' }, versionLabel(status && status.version))
        ),
        open ? h(Panel, {
          t,
          status,
          error,
          loading,
          refresh,
          onClose: () => setOpen(false),
          useDocumentPortal,
          sessionId,
        }) : null
      );
    }

    return {
      inject: ['slots', 'locale'],
      apply(ctx) {
        ctx.effect(() => ctx.locale.register(NS, { zh: ZH, en: EN }), 'moemem: locale');
        const t = ctx.locale.bind(NS);
        ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({
          name: 'conversation.composer.dock',
          id: 'moemem-status',
          order: 30,
        }, (props) => h(StatusDock, Object.assign({}, props, { t }))));
      },
      __dicts: { zh: ZH, en: EN },
    };
  },
});

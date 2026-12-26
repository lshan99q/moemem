/**
 * MoEMem v4.0 Standalone Web Admin Panel (zero DSH host/loader dependency).
 * Hosted directly by moemem-gateway at http://127.0.0.1:8082/ui.
 */

const API_BASE = '/api/moemem';
const CATEGORIES = ['人物与关系', '偏好与习惯', '长期背景与项目', '待消化队列'];
const TOKEN_STORAGE_KEY = 'moemem.gateway.token';

const state = {
  loading: true,
  error: null,
  status: null,
  stats: null,
  memories: [],
  snapshots: [],
  backup: null,
  events: [],
  activeTab: 'all',
  search: '',
  pendingExpanded: false,
  busy: null,
  toast: null,
  editModal: null,
  importPath: '',
  bootstrapRank: null,
  token: sessionStorage.getItem(TOKEN_STORAGE_KEY) || '',
  draft: null,
  backupDraft: null,
};

let toastTimer = null;

function showToast(message, isError = false) {
  state.toast = { message, isError };
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { state.toast = null; render(); }, 3500);
  render();
}

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || !Number.isFinite(Number(bytes))) return '—';
  const n = Number(bytes);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return '暂无记录';
  const n = Math.max(0, Number(ms));
  if (n < 1000) return `${Math.round(n)} ms`;
  const s = n / 1000;
  if (s < 60) return `${s.toFixed(1)} 秒`;
  const m = Math.floor(s / 60);
  const rem = Math.round(s % 60);
  return `${m} 分 ${rem} 秒`;
}

function formatTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const p = (v) => String(v).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

async function api(method, endpoint, body = undefined) {
  const headers = {};
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const opts = { method, headers };
  if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(`${API_BASE}${endpoint}`, opts);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : {}; } catch { data = { error: text }; }
  if (!res.ok) {
    throw new Error(data?.error || `HTTP ${res.status}`);
  }
  return data;
}

function syncDraftFromStatus(status) {
  if (!status) return;
  if (state.bootstrapRank === null) {
    state.bootstrapRank = Number(status.bootstrap?.rank || status.engine?.rank || 256);
  }
  if (state.draft) return;
  state.draft = {
    writeMode: status.writeMode || 'auto',
    recallMode: status.recallMode || 'context_fallback',
    sleepPolicy: status.sleepPolicy || 'reject',
    sleepRejectMessage: status.sleepRejectMessage || 'MoEMem is sleeping to consolidate memories, please retry later.',
    sleepQueueTimeoutMs: Number(status.sleepQueueTimeoutMs || 120000),
    capturePolicy: status.capturePolicy || 'all',
    refineAgentTurns: Boolean(status.refineAgentTurns),
    idleMinutes: Number(status.frequency?.idleMinutes ?? 15),
    scheduled: status.frequency?.scheduled || 'off',
    scheduledTime: status.frequency?.scheduledTime || '03:00',
  };
}

function syncBackupDraft(backup) {
  if (!backup || state.backupDraft) return;
  state.backupDraft = {
    dir: backup.settings?.dir || '',
    keep: Number(backup.settings?.keep ?? 10),
    daily: Boolean(backup.settings?.daily),
  };
}

async function refreshAll({ silent = false } = {}) {
  if (!silent && !state.status) {
    state.loading = true;
    render();
  }
  try {
    const [status, stats, ledger, snapshots, backup, events] = await Promise.all([
      api('GET', '/status'),
      api('GET', '/stats'),
      api('GET', '/ledger'),
      api('GET', '/snapshots'),
      api('GET', '/backup'),
      api('GET', '/events?limit=40'),
    ]);
    state.status = status;
    state.stats = stats;
    state.memories = Array.isArray(ledger.items) ? ledger.items : [];
    state.snapshots = Array.isArray(snapshots.items) ? snapshots.items : [];
    state.backup = backup;
    state.events = Array.isArray(events.items) ? events.items : [];
    state.error = null;
    syncDraftFromStatus(status);
    syncBackupDraft(backup);
  } catch (err) {
    state.error = err.message || String(err);
  } finally {
    state.loading = false;
    render();
  }
}

async function runAction(key, fn, okMsg) {
  state.busy = key;
  render();
  try {
    const res = await fn();
    state.draft = null;
    state.backupDraft = null;
    await refreshAll({ silent: true });
    if (okMsg) showToast(okMsg);
    return res;
  } catch (err) {
    showToast(err.message || String(err), true);
    return null;
  } finally {
    state.busy = null;
    render();
  }
}

function getFilteredMemories() {
  const q = state.search.trim().toLowerCase();
  return state.memories.filter((m) => {
    if (state.activeTab !== 'all' && m.category !== state.activeTab) return false;
    if (!q) return true;
    return String(m.summary || '').toLowerCase().includes(q) || String(m.detail || '').toLowerCase().includes(q);
  });
}

function renderDashboard() {
  const stats = state.stats || {};
  const lastSleep = stats.lastSleep;
  const pendingItems = Array.isArray(stats.pendingBrainItems) ? stats.pendingBrainItems : [];
  const lastSleepTitle = lastSleep ? formatDuration(lastSleep.durationMs) : '尚未睡眠';
  const lastSleepSub = lastSleep
    ? `${formatTime(lastSleep.startedAt || lastSleep.finishedAt)} ${lastSleep.version ? `· ${lastSleep.version}` : ''}`
    : '等待首次巩固训练';
  const avgTitle = stats.avgSleepDurationMs !== null && stats.avgSleepDurationMs !== undefined
    ? formatDuration(stats.avgSleepDurationMs)
    : '—';
  const avgSub = stats.sleepSampleCount > 0 ? `近 ${stats.sleepSampleCount} 次巩固平均耗时` : '尚无历史睡眠样本';

  let drawerHtml = '';
  if (state.pendingExpanded) {
    const rows = pendingItems.length === 0
      ? '<div class="mm-empty">当前没有待入脑记忆（所有活跃记忆均已巩固入权）</div>'
      : `<div class="mm-list">${pendingItems.map((m) => {
        const pct = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
        const gateBadge = m.entryGatePass
          ? '<span class="mm-pill ok">达标 · 待下次睡眠入脑</span>'
          : `<span class="mm-pill warn">观察中 (${esc(m.entryGateReason || '待强化')})</span>`;
        return `
          <div class="mm-item" data-pending-id="${esc(m.id)}">
            <div class="mm-item-top">
              <div class="mm-item-title">${esc(m.summary)}</div>
              <div class="mm-row">
                ${gateBadge}
                <button class="mm-btn mm-btn-sm ${m.pinned ? 'mm-btn-active' : ''}" data-act="pin" data-id="${esc(m.id)}" data-pinned="${m.pinned ? '1' : '0'}">${m.pinned ? '取消固定' : '快捷 Pin'}</button>
                <button class="mm-btn mm-btn-sm mm-btn-danger" data-act="forget" data-id="${esc(m.id)}">删除</button>
              </div>
            </div>
            ${m.detail ? `<div class="mm-item-detail">${esc(m.detail)}</div>` : ''}
            <div class="mm-meta">
              <span>分类: ${esc(m.category)}</span>
              <span>重要性: ${esc(m.importance)}/5</span>
              <span>提及 ×${esc(m.mentions)}</span>
              <span>强度 ${Number(m.strength || 1).toFixed(2)} <span class="mm-strength-bar"><span class="mm-strength-fill" style="width:${pct}%"></span></span></span>
            </div>
          </div>`;
      }).join('')}</div>`;
    drawerHtml = `
      <div class="mm-pending-drawer" id="pending-brain-drawer">
        <div class="mm-pending-drawer-head">
          <h3>待入脑记忆明细（consolidated = 0，共 ${pendingItems.length} 条）</h3>
          <button class="mm-btn mm-btn-sm" data-act="toggle-pending">收起列表</button>
        </div>
        ${rows}
      </div>`;
  }

  return `
    <section class="mm-dashboard" aria-label="总览仪表盘">
      <div class="mm-kpi">
        <div class="mm-kpi-label"><span>今日收集记忆数</span></div>
        <div class="mm-kpi-value" data-kpi="today">${esc(stats.todayCollectedCount ?? 0)}</div>
        <div class="mm-kpi-sub">今日捕获对话轮次：${esc(stats.todayTurnsCount ?? 0)}</div>
      </div>
      <div class="mm-kpi">
        <div class="mm-kpi-label"><span>最近一次睡眠时间</span></div>
        <div class="mm-kpi-value" data-kpi="last-sleep">${esc(lastSleepTitle)}</div>
        <div class="mm-kpi-sub">${esc(lastSleepSub)}</div>
      </div>
      <div class="mm-kpi">
        <div class="mm-kpi-label"><span>平均睡眠时间</span></div>
        <div class="mm-kpi-value" data-kpi="avg-sleep">${esc(avgTitle)}</div>
        <div class="mm-kpi-sub">${esc(avgSub)}</div>
      </div>
      <div class="mm-kpi clickable ${state.pendingExpanded ? 'expanded' : ''}" data-act="toggle-pending" role="button" tabindex="0" aria-expanded="${state.pendingExpanded ? 'true' : 'false'}">
        <div class="mm-kpi-label"><span>待入脑记忆数</span><span>${state.pendingExpanded ? '▲ 收起' : '▼ 展开'}</span></div>
        <div class="mm-kpi-value" data-kpi="pending-brain">${esc(stats.pendingBrainCount ?? 0)}</div>
        <div class="mm-kpi-sub">已达标 ${esc(stats.pendingBrainReadyCount ?? 0)} 条 · 点击预览并 Pin / 删除</div>
      </div>
    </section>
    ${drawerHtml}
  `;
}

function render() {
  const root = document.getElementById('app');
  if (!root) return;

  if (state.loading && !state.status) {
    root.innerHTML = `<div class="mm-loading-screen"><div class="mm-spinner"></div><div>正在加载 MoEMem 网关状态…</div></div>`;
    return;
  }

  const st = state.status;
  const dotClass = !st ? 'error' : (st.sleeping ? 'sleeping' : (st.paused ? 'paused' : (st.lastError ? 'error' : 'ready')));
  const stateLabel = !st ? '连接异常' : (st.sleeping ? `睡眠整理中 (${st.sleepPhase || 'train'})` : (st.paused ? '已暂停' : '就绪'));
  const engineOnline = Boolean(st?.engine?.reachable);
  const perReqToggle = Boolean(st?.perRequestToggle);
  const bootstrap = st?.bootstrap || {};
  const draft = state.draft || {};
  const bDraft = state.backupDraft || { dir: '', keep: 10, daily: true };
  const filteredMemories = getFilteredMemories();

  const errorBanner = state.error
    ? `<div class="mm-banner err"><span>错误：${esc(state.error)}</span><button class="mm-btn mm-btn-sm" data-act="retry">重试</button></div>`
    : '';
  const warnBanner = st?.warning
    ? `<div class="mm-banner warn"><span>警告：${esc(st.warning)}</span></div>`
    : '';

  const jobHtml = st?.job?.active ? (() => {
    const raw = Number(st.job.progress || 0);
    const pct = Math.max(0, Math.min(100, raw <= 1 ? Math.round(raw * 100) : Math.round(raw)));
    return `
      <section class="mm-section">
        <div class="mm-section-head">
          <h2 class="mm-section-title">睡眠任务进行中 · ${esc(st.job.phase || st.sleepPhase || 'running')} (${pct}%)</h2>
          <button class="mm-btn mm-btn-sm mm-btn-danger" data-act="cancel-job" ${state.busy ? 'disabled' : ''}>取消任务</button>
        </div>
        <div class="mm-muted">${esc(st.job.message || '正在整理与巩固记忆…')}</div>
        <div class="mm-progress-track"><div class="mm-progress-fill" style="width:${pct}%"></div></div>
      </section>`;
  })() : '';

  const ledgerHtml = filteredMemories.length === 0
    ? `<div class="mm-empty">${state.memories.length === 0 ? '暂无记忆条目，开始对话或点击右上角“新增记忆”吧' : '当前筛选条件下没有匹配的记忆'}</div>`
    : `<div class="mm-list">${filteredMemories.map((m) => {
      const pct = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
      return `
        <div class="mm-item">
          <div class="mm-item-top">
            <div class="mm-item-title">${esc(m.summary)}</div>
            <div class="mm-row">
              <span class="mm-pill ${m.consolidated ? 'ok' : 'warn'}">${m.consolidated ? '已入脑' : '海马体暂存'}</span>
              <span class="mm-pill">${esc(m.category)}</span>
              ${m.status === 'pending' ? `<button class="mm-btn mm-btn-sm mm-btn-primary" data-act="confirm" data-id="${esc(m.id)}">确认内化</button><button class="mm-btn mm-btn-sm mm-btn-danger" data-act="reject" data-id="${esc(m.id)}">拒绝</button>` : ''}
              <button class="mm-btn mm-btn-sm ${m.pinned ? 'mm-btn-active' : ''}" data-act="pin" data-id="${esc(m.id)}" data-pinned="${m.pinned ? '1' : '0'}">${m.pinned ? '取消固定' : '固定'}</button>
              <button class="mm-btn mm-btn-sm" data-act="open-edit" data-id="${esc(m.id)}">编辑</button>
              <button class="mm-btn mm-btn-sm mm-btn-danger" data-act="forget" data-id="${esc(m.id)}">忘记</button>
            </div>
          </div>
          ${m.detail ? `<div class="mm-item-detail">${esc(m.detail)}</div>` : ''}
          <div class="mm-meta">
            <span>重要性 ${esc(m.importance)}/5</span>
            <span>提及 ×${esc(m.mentions)}</span>
            <span>强度 ${Number(m.strength || 1).toFixed(2)} <span class="mm-strength-bar"><span class="mm-strength-fill" style="width:${pct}%"></span></span></span>
            <span>更新于 ${esc(formatTime(m.updatedAt))}</span>
          </div>
        </div>`;
    }).join('')}</div>`;

  const snapshotsHtml = state.snapshots.length === 0
    ? '<div class="mm-empty">尚无权重快照。可生成 v0 记忆白模或执行一次巩固训练。</div>'
    : `<div class="mm-list">${state.snapshots.map((s) => `
      <div class="mm-item">
        <div class="mm-item-top">
          <div><strong>${esc(s.version)}</strong> <span class="mm-muted">· ${esc(s.reason || 'train')} · ${formatBytes(s.bytes)} · ${esc(formatTime(s.createdAt))}</span></div>
          <div class="mm-row">
            <button class="mm-btn mm-btn-sm" data-act="rollback" data-version="${esc(s.version)}">一键回滚</button>
            <button class="mm-btn mm-btn-sm" data-act="export-snap" data-version="${esc(s.version)}">导出</button>
            <a class="mm-btn mm-btn-sm" href="${API_BASE}/snapshots/${encodeURIComponent(s.version)}/download" download>下载 .safetensors</a>
          </div>
        </div>
      </div>`).join('')}</div>`;

  const modalHtml = state.editModal ? `
    <div class="mm-modal-backdrop" id="edit-modal">
      <div class="mm-modal">
        <h3>${state.editModal.id ? '编辑记忆' : '新增记忆'}</h3>
        <label class="mm-field">摘要（必填）<input class="mm-input" id="m-summary" value="${esc(state.editModal.summary)}"></label>
        <label class="mm-field">详情<textarea class="mm-textarea" id="m-detail">${esc(state.editModal.detail)}</textarea></label>
        <label class="mm-field">分类<select class="mm-select" id="m-category">${CATEGORIES.map((c) => `<option value="${esc(c)}" ${state.editModal.category === c ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select></label>
        <div class="mm-row" style="justify-content:flex-end">
          <button class="mm-btn" data-act="close-modal">取消</button>
          <button class="mm-btn mm-btn-primary" data-act="save-memory">保存</button>
        </div>
      </div>
    </div>` : '';

  const toastHtml = state.toast ? `<div class="mm-toast ${state.toast.isError ? 'err' : ''}" role="status">${esc(state.toast.message)}</div>` : '';

  root.innerHTML = `
    <header class="mm-header">
      <div class="mm-brand">
        <span class="mm-dot ${dotClass}"></span>
        <h1>MoEMem v4.0 独立记忆网关</h1>
      </div>
      <div class="mm-pills">
        <span class="mm-pill accent">${esc(stateLabel)}</span>
        <span class="mm-pill">版本 ${esc(st?.version || '未初始化')}</span>
        <span class="mm-pill">权重 ${formatBytes(st?.sizeBytes)}</span>
        <span class="mm-pill">待整理对话 ${esc(st?.pendingTurns ?? 0)}</span>
        <span class="mm-pill ${engineOnline ? 'ok' : 'err'}">Strata ${engineOnline ? '在线' : '离线'}</span>
        <span class="mm-pill ${perReqToggle ? 'ok' : 'warn'}">${perReqToggle ? '单次 0ms 开关已就绪' : '单次开关降级模式'}</span>
      </div>
    </header>
    ${errorBanner}${warnBanner}
    ${renderDashboard()}
    ${jobHtml}

    <section class="mm-section">
      <div class="mm-section-head">
        <h2 class="mm-section-title">快捷操作 & 初始化白模（Bootstrap Prior v0）</h2>
        <div class="mm-pills">
          <span class="mm-pill ${bootstrap.ready ? 'ok' : 'warn'}">${bootstrap.ready ? '白模 v0 已就绪' : '白模 v0 未初始化'}</span>
          <span class="mm-pill">配置 Rank ${esc(bootstrap.rank ?? 64)}</span>
          <span class="mm-pill">日常回放比例 ${Math.round(Number(bootstrap.replayRatio ?? 0.08) * 100)}%</span>
        </div>
      </div>
      <div class="mm-row">
        <button class="mm-btn mm-btn-primary" data-act="consolidate" ${(!st || state.busy || st.paused || st.sleeping || (st.pendingTurns ?? 0) === 0) ? 'disabled' : ''}>立即整理记忆</button>
        <button class="mm-btn ${st?.incognito ? 'mm-btn-active' : ''}" data-act="incognito" ${state.busy ? 'disabled' : ''}>${st?.incognito ? '退出无痕模式' : '开启无痕模式'}</button>
        <button class="mm-btn ${st?.paused ? 'mm-btn-active' : ''}" data-act="pause" ${state.busy ? 'disabled' : ''}>${st?.paused ? '恢复自动学习' : '暂停自动学习'}</button>
        <button class="mm-btn" data-act="reload" ${state.busy ? 'disabled' : ''}>重载引擎权重</button>
        ${(() => {
          const baseRanks = Array.isArray(bootstrap.rankOptions) && bootstrap.rankOptions.length ? bootstrap.rankOptions : [64, 128, 256, 512, 1024];
          const curRank = Number(state.bootstrapRank || bootstrap.rank || 256);
          const rankList = baseRanks.includes(curRank) ? baseRanks : [...baseRanks, curRank].sort((a, b) => a - b);
          const rankDesc = (r) => {
            const mb = (r * 2048 * 2 * 16 * 2 / (1024 * 1024)).toFixed(1);
            if (r === 64) return `Rank 64 (~${mb} MB · 轻量起步)`;
            if (r === 256) return `Rank 256 (~${mb} MB · 推荐)`;
            if (r === 512) return `Rank 512 (~${mb} MB · 原生专家宽度)`;
            if (r === 1024) return `Rank 1024 (~${mb} MB · 超大容量)`;
            return `Rank ${r} (~${mb} MB)`;
          };
          return `<select class="mm-select" id="bootstrap-rank" title="初始化白模 Rank（决定记忆专家固定体积与容量）" ${state.busy ? 'disabled' : ''}>${rankList.map((r) => `<option value="${r}" ${r === curRank ? 'selected' : ''}>${esc(rankDesc(r))}</option>`).join('')}</select>`;
        })()}
        <button class="mm-btn" data-act="bootstrap" ${state.busy ? 'disabled' : ''}>一键生成 / 加载白模 v0</button>
        <button class="mm-btn mm-btn-danger" data-act="reset-bootstrap" ${state.busy ? 'disabled' : ''}>重置记忆（回到白模 v0）</button>
      </div>
    </section>

    <section class="mm-section">
      <div class="mm-section-head">
        <h2 class="mm-section-title">网关策略与运行设置</h2>
        <button class="mm-btn mm-btn-primary mm-btn-sm" data-act="save-config" ${state.busy === 'config' ? 'disabled' : ''}>保存设置</button>
      </div>
      <div class="mm-grid-3">
        <label class="mm-field">写入模式
          <select class="mm-select" data-cfg="writeMode">
            <option value="auto" ${draft.writeMode === 'auto' ? 'selected' : ''}>自动写入 (auto)</option>
            <option value="mixed" ${draft.writeMode === 'mixed' ? 'selected' : ''}>混合确认 (mixed)</option>
            <option value="confirm" ${draft.writeMode === 'confirm' ? 'selected' : ''}>全部待确认 (confirm)</option>
          </select>
        </label>
        <label class="mm-field">全局记忆召回模式
          <select class="mm-select" data-cfg="recallMode">
            <option value="weight_only" ${draft.recallMode === 'weight_only' ? 'selected' : ''}>仅权重 (weight_only)</option>
            <option value="hybrid" ${draft.recallMode === 'hybrid' ? 'selected' : ''}>双轨混合 (hybrid)</option>
            <option value="context_fallback" ${draft.recallMode === 'context_fallback' ? 'selected' : ''}>上下文回退 (context_fallback)</option>
          </select>
        </label>
        <label class="mm-field">睡眠期新请求策略 (sleepPolicy)
          <select class="mm-select" data-cfg="sleepPolicy">
            <option value="reject" ${draft.sleepPolicy === 'reject' ? 'selected' : ''}>报错拒绝 — HTTP 503 (reject)</option>
            <option value="wake" ${draft.sleepPolicy === 'wake' ? 'selected' : ''}>自动中断唤醒 (wake)</option>
            <option value="queue" ${draft.sleepPolicy === 'queue' ? 'selected' : ''}>排队等待醒来 (queue)</option>
          </select>
        </label>
        <label class="mm-field">对话采集策略 (capturePolicy)
          <select class="mm-select" data-cfg="capturePolicy">
            <option value="all" ${draft.capturePolicy === 'all' ? 'selected' : ''}>全部采集 (all)</option>
            <option value="chat_only" ${draft.capturePolicy === 'chat_only' ? 'selected' : ''}>仅常规聊天 (chat_only)</option>
            <option value="opt_in" ${draft.capturePolicy === 'opt_in' ? 'selected' : ''}>按请求显式开启 (opt_in)</option>
          </select>
        </label>
        <label class="mm-field">空闲触发（分钟）
          <input class="mm-input" type="number" min="1" max="1440" data-cfg="idleMinutes" value="${esc(draft.idleMinutes ?? 15)}">
        </label>
        <label class="mm-field">定时触发频率
          <select class="mm-select" data-cfg="scheduled">
            <option value="off" ${draft.scheduled === 'off' ? 'selected' : ''}>关闭</option>
            <option value="1h" ${draft.scheduled === '1h' ? 'selected' : ''}>每 1 小时</option>
            <option value="6h" ${draft.scheduled === '6h' ? 'selected' : ''}>每 6 小时</option>
            <option value="12h" ${draft.scheduled === '12h' ? 'selected' : ''}>每 12 小时</option>
            <option value="daily" ${draft.scheduled === 'daily' ? 'selected' : ''}>每天定时</option>
          </select>
        </label>
      </div>
      <div class="mm-grid-2" style="margin-top:12px">
        <label class="mm-field">睡眠拒绝提示文案（HTTP 503 error.message）
          <input class="mm-input" data-cfg="sleepRejectMessage" value="${esc(draft.sleepRejectMessage || '')}">
        </label>
        <div class="mm-grid-2">
          <label class="mm-field">排队超时（ms）
            <input class="mm-input" type="number" min="1000" max="600000" data-cfg="sleepQueueTimeoutMs" value="${esc(draft.sleepQueueTimeoutMs ?? 120000)}">
          </label>
          <label class="mm-field">每日定时时间
            <input class="mm-input" type="time" data-cfg="scheduledTime" value="${esc(draft.scheduledTime || '03:00')}">
          </label>
        </div>
      </div>
      <div style="margin-top:12px">
        <label class="mm-field-inline">
          <input type="checkbox" data-cfg="refineAgentTurns" ${draft.refineAgentTurns ? 'checked' : ''}>
          <span>精炼超长代码/工具调用的 Agent 轮次内容（refineAgentTurns）</span>
        </label>
      </div>
    </section>

    <section class="mm-section">
      <div class="mm-section-head">
        <h2 class="mm-section-title">海马体记忆台账（共 ${state.memories.length} 条）</h2>
        <div class="mm-row">
          <input class="mm-input" style="width:220px" placeholder="搜索摘要或详情…" id="ledger-search" value="${esc(state.search)}">
          <button class="mm-btn mm-btn-primary mm-btn-sm" data-act="open-add">+ 新增记忆</button>
        </div>
      </div>
      <div class="mm-tabs">
        ${['all', ...CATEGORIES].map((tab) => `<button class="mm-tab ${state.activeTab === tab ? 'active' : ''}" data-tab="${esc(tab)}">${tab === 'all' ? '全部' : esc(tab)}</button>`).join('')}
      </div>
      ${ledgerHtml}
    </section>

    <section class="mm-section">
      <div class="mm-section-head">
        <h2 class="mm-section-title">权重快照与 .safetensors 导入 / 导出</h2>
      </div>
      ${snapshotsHtml}
      <div class="mm-row" style="margin-top:12px">
        <input class="mm-input" style="flex:1 1 260px" id="import-path" placeholder="输入本地 .safetensors 文件绝对路径导入…" value="${esc(state.importPath)}">
        <button class="mm-btn" data-act="import-snap" ${state.busy === 'import' ? 'disabled' : ''}>导入快照</button>
      </div>
    </section>

    <section class="mm-section">
      <div class="mm-section-head">
        <h2 class="mm-section-title">自动备份</h2>
        <div class="mm-row">
          <button class="mm-btn mm-btn-sm" data-act="save-backup">保存备份配置</button>
          <button class="mm-btn mm-btn-sm mm-btn-primary" data-act="run-backup">立即备份</button>
        </div>
      </div>
      <div class="mm-grid-3">
        <label class="mm-field">备份目录（留空则使用默认 stateDir/backups）<input class="mm-input" data-bk="dir" value="${esc(bDraft.dir)}"></label>
        <label class="mm-field">保留份数<input class="mm-input" type="number" min="1" max="100" data-bk="keep" value="${esc(bDraft.keep)}"></label>
        <label class="mm-field-inline" style="align-self:end;padding-bottom:6px"><input type="checkbox" data-bk="daily" ${bDraft.daily ? 'checked' : ''}><span>启用每日自动备份</span></label>
      </div>
      <div class="mm-muted" style="margin-top:8px">上次备份：${esc(state.backup?.lastBackupAt || '尚未备份')}</div>
    </section>

    <section class="mm-section">
      <details>
        <summary style="cursor:pointer;font-weight:600">诊断信息 & 网关认证令牌</summary>
        <div class="mm-row" style="margin:10px 0">
          <input class="mm-input" style="max-width:340px" type="password" id="gw-token" placeholder="可选 MOEMEM_GATEWAY_TOKEN" value="${esc(state.token)}">
          <button class="mm-btn mm-btn-sm" data-act="save-token">应用令牌</button>
        </div>
        <div class="mm-muted">最近事件（${state.events.length}）</div>
        <pre class="mm-pre">${esc(state.events.slice(0, 20).map((e) => `${formatTime(e.at)} · ${e.type} · ${e.detail ? JSON.stringify(e.detail) : ''}`).join('\n') || '暂无事件')}</pre>
        <div class="mm-muted">原始状态</div>
        <pre class="mm-pre">${esc(JSON.stringify(st || {}, null, 2))}</pre>
      </details>
    </section>
    ${modalHtml}${toastHtml}
  `;
}

function bindEvents() {
  const root = document.getElementById('app');
  if (!root) return;

  root.addEventListener('input', (e) => {
    const el = e.target;
    if (el.id === 'ledger-search') { state.search = el.value; render(); return; }
    if (el.id === 'import-path') { state.importPath = el.value; return; }
    if (el.dataset.cfg && state.draft) {
      state.draft[el.dataset.cfg] = el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value);
      return;
    }
    if (el.dataset.bk && state.backupDraft) {
      state.backupDraft[el.dataset.bk] = el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value);
    }
  });

  root.addEventListener('change', (e) => {
    const el = e.target;
    if (el.id === 'bootstrap-rank') {
      state.bootstrapRank = Number(el.value);
      return;
    }
    if (el.dataset.cfg && state.draft) {
      state.draft[el.dataset.cfg] = el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value);
    }
    if (el.dataset.bk && state.backupDraft) {
      state.backupDraft[el.dataset.bk] = el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value);
    }
  });

  root.addEventListener('click', async (e) => {
    const tabEl = e.target.closest('[data-tab]');
    if (tabEl) {
      state.activeTab = tabEl.dataset.tab;
      render();
      return;
    }
    const actEl = e.target.closest('[data-act]');
    if (!actEl) return;
    const act = actEl.dataset.act;
    const id = actEl.dataset.id;

    if (act === 'toggle-pending') {
      state.pendingExpanded = !state.pendingExpanded;
      render();
      return;
    }
    if (act === 'retry') { await refreshAll(); return; }
    if (act === 'consolidate') { await runAction('consolidate', () => api('POST', '/actions/consolidate', {}), '已触发记忆整理'); return; }
    if (act === 'incognito') { await runAction('incognito', () => api('POST', '/actions/incognito', { incognito: !state.status?.incognito }), state.status?.incognito ? '已退出无痕模式' : '已开启无痕模式'); return; }
    if (act === 'pause') { await runAction('pause', () => api('POST', '/actions/pause', { paused: !state.status?.paused }), state.status?.paused ? '已恢复自动学习' : '已暂停自动学习'); return; }
    if (act === 'reload') { await runAction('reload', () => api('POST', '/actions/reload', {}), '引擎权重已重载'); return; }
    if (act === 'cancel-job') { await runAction('cancel', () => api('POST', '/actions/cancel', {}), '已发送取消信号'); return; }
    if (act === 'bootstrap') {
      const rank = Number(state.bootstrapRank || state.status?.bootstrap?.rank || 256);
      state.busy = 'bootstrap';
      render();
      try {
        const res = await api('POST', '/actions/bootstrap', { rank });
        await refreshAll({ silent: true });
        if (res.engineRankMismatch) {
          showToast(`白模 v0 (Rank ${res.rank}) 已就绪；当前引擎为 Rank ${res.engineRank}，重启 Strata 并改 --memory-rank ${res.rank} 后生效`);
        } else {
          showToast(`白模 v0 (Rank ${res.rank ?? rank}) 已就绪`);
        }
      } catch (err) {
        showToast(err?.message || String(err), true);
      } finally {
        state.busy = null;
        render();
      }
      return;
    }
    if (act === 'reset-bootstrap') {
      if (!window.confirm('确定清空个人记忆并重置到白模 v0 吗？此操作会清空当前账本记忆。')) return;
      await runAction('reset', () => api('POST', '/actions/reset-bootstrap', {}), '已重置记忆并恢复白模 v0');
      return;
    }
    if (act === 'save-config' && state.draft) {
      const d = state.draft;
      await runAction('config', () => api('POST', '/config', {
        writeMode: d.writeMode,
        recallMode: d.recallMode,
        sleepPolicy: d.sleepPolicy,
        sleepRejectMessage: d.sleepRejectMessage,
        sleepQueueTimeoutMs: Number(d.sleepQueueTimeoutMs),
        capturePolicy: d.capturePolicy,
        refineAgentTurns: Boolean(d.refineAgentTurns),
        frequency: { idleMinutes: Number(d.idleMinutes), scheduled: d.scheduled, scheduledTime: d.scheduledTime },
      }), '设置已保存');
      return;
    }
    if (act === 'pin' && id) {
      const nextPinned = actEl.dataset.pinned !== '1';
      await runAction('pin', () => api('POST', `/memories/${encodeURIComponent(id)}/pin`, { pinned: nextPinned }), nextPinned ? '已固定记忆' : '已取消固定');
      return;
    }
    if (act === 'forget' && id) {
      if (!window.confirm('确定忘记这条记忆吗？')) return;
      await runAction('forget', () => api('DELETE', `/memories/${encodeURIComponent(id)}`), '已删除记忆');
      return;
    }
    if (act === 'confirm' && id) { await runAction('confirm', () => api('POST', `/memories/${encodeURIComponent(id)}/confirm`, {}), '已确认内化'); return; }
    if (act === 'reject' && id) { await runAction('reject', () => api('POST', `/memories/${encodeURIComponent(id)}/reject`, {}), '已拒绝并移除'); return; }
    if (act === 'open-add') { state.editModal = { id: null, summary: '', detail: '', category: CATEGORIES[0] }; render(); return; }
    if (act === 'open-edit' && id) {
      const target = state.memories.find((m) => m.id === id);
      if (target) { state.editModal = { id: target.id, summary: target.summary, detail: target.detail || '', category: target.category }; render(); }
      return;
    }
    if (act === 'close-modal') { state.editModal = null; render(); return; }
    if (act === 'save-memory') {
      const summary = document.getElementById('m-summary')?.value?.trim() || '';
      const detail = document.getElementById('m-detail')?.value || '';
      const category = document.getElementById('m-category')?.value || CATEGORIES[0];
      if (!summary) { showToast('摘要不能为空', true); return; }
      const payload = state.editModal?.id ? { id: state.editModal.id, summary, detail, category } : { summary, detail, category };
      state.editModal = null;
      await runAction('saveMem', () => api('POST', '/memories', payload), '记忆已保存');
      return;
    }
    if (act === 'rollback') {
      const ver = actEl.dataset.version;
      if (!window.confirm(`确定回滚到快照 ${ver} 吗？`)) return;
      await runAction('rollback', () => api('POST', `/snapshots/${encodeURIComponent(ver)}/rollback`, {}), `已回滚至 ${ver}`);
      return;
    }
    if (act === 'export-snap') {
      const ver = actEl.dataset.version;
      const res = await runAction('export', () => api('POST', '/snapshots/export', { version: ver }), `已导出 ${ver}`);
      if (res?.weightsPath) showToast(`已导出至 ${res.weightsPath}`);
      return;
    }
    if (act === 'import-snap') {
      const p = state.importPath.trim();
      if (!p) { showToast('请填写 .safetensors 文件路径', true); return; }
      await runAction('import', () => api('POST', '/snapshots/import', { path: p }), '快照已导入并加载');
      return;
    }
    if (act === 'save-backup' && state.backupDraft) {
      await runAction('backup', () => api('POST', '/backup', state.backupDraft), '备份设置已保存');
      return;
    }
    if (act === 'run-backup' && state.backupDraft) {
      await runAction('backupRun', () => api('POST', '/backup', { ...state.backupDraft, action: 'run' }), '已立即执行备份');
      return;
    }
    if (act === 'save-token') {
      const val = document.getElementById('gw-token')?.value?.trim() || '';
      state.token = val;
      if (val) sessionStorage.setItem(TOKEN_STORAGE_KEY, val); else sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      await refreshAll();
      showToast('令牌已更新');
    }
  });
}

bindEvents();
refreshAll();
setInterval(() => { if (!state.editModal) refreshAll({ silent: true }); }, 8000);

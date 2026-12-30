/**
 * MoEMem v4.1 · 独立管理面板（Google Material Design 3 风格 · 左侧导航 + 四页哈希路由）。
 * Zero DSH host/loader dependency, zero CDN: morphicons is served offline from
 * /ui/vendor/morphicons/ with a clean SVG fallback. No network URLs live in this file.
 */
const API_BASE = '/api/moemem';
const CATEGORIES = ['人物与关系', '偏好与习惯', '长期背景与项目', '待消化队列'];
const TOKEN_KEY = 'moemem.gateway.token';
const THEME_KEY = 'moemem.theme';
const PAGES = [
  { id: 'dashboard', label: '仪表盘', icon: 'grid' },
  { id: 'experts', label: '记忆专家', icon: 'users' },
  { id: 'ledger', label: '记忆台账', icon: 'book' },
  { id: 'settings', label: '设置', icon: 'sliders' },
];
const ICON_D = {
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M3 14h7v7H3z',
  diamond: 'M12 2l10 10-10 10L2 12z',
  users: 'M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M9 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8z M22 21v-2a4 4 0 0 0-3-3.87 M16 3.13a4 4 0 0 1 0 7.75',
  sparkle: 'M12 2l1.8 5.6L19.5 9l-5.7 1.4L12 16l-1.8-5.6L4.5 9l5.7-1.4z M19 15l.9 2.6 2.6.9-2.6.9L19 22l-.9-2.6-2.6-.9 2.6-.9z',
  book: 'M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z',
  doc: 'M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z M14 2v6h6 M8 13h8 M8 17h5',
  sliders: 'M21 4h-7 M10 4H3 M21 12h-9 M8 12H3 M21 20h-5 M12 20H3 M14 2v4 M8 10v4 M16 18v4',
  menu: 'M4 6h16 M4 12h16 M4 18h16',
  chevDown: 'M6 9l6 6 6-6',
  chevUp: 'M18 15l-6-6-6 6',
  plus: 'M12 5v14 M5 12h14',
  close: 'M18 6L6 18 M6 6l12 12',
  search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14z M21 21l-4.3-4.3',
  star: 'M12 3l2.7 5.8 6.3.8-4.6 4.3 1.2 6.1L12 17l-5.6 3 1.2-6.1L3 9.6l6.3-.8z',
  edit: 'M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7 M18.5 2.5a2.1 2.1 0 0 1 3 3L12 15l-4 1 1-4z',
  trash: 'M3 6h18 M8 6V4h8v2 M19 6l-1 14H6L5 6 M10 11v6 M14 11v6',
  rotate: 'M3 12a9 9 0 1 0 3-6.7L3 8 M3 3v5h5',
  download: 'M12 3v12 M7 10l5 5 5-5 M5 21h14',
  upload: 'M12 21V9 M7 14l5-5 5 5 M5 3h14',
  moon: 'M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8z',
  sun: 'M12 7a5 5 0 1 0 0 10 5 5 0 0 0 0-10z M12 1v2 M12 21v2 M4.2 4.2l1.4 1.4 M18.4 18.4l1.4 1.4 M1 12h2 M21 12h2 M4.2 19.8l1.4-1.4 M18.4 5.6l1.4-1.4',
  activity: 'M22 12h-4l-3 9L9 3l-3 9H2',
  pause: 'M9 4v16 M15 4v16',
  play: 'M6 3l14 9-14 9z',
  shield: 'M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z',
  brain: 'M12 3a4 4 0 0 0-4 4v1a4 4 0 0 0 0 8v1a4 4 0 0 0 8 0v-1a4 4 0 0 0 0-8V7a4 4 0 0 0-4-4z M12 3v18',
};
const NAV_ALT = { grid: 'diamond', users: 'sparkle', book: 'doc', sliders: 'menu' };
const AVATAR_COLORS = [
  '#1a73e8',
  '#1e8e3e',
  '#9334e6',
  '#129eaf',
  '#e37400',
  '#d93025',
];
const EVENT_LABELS = {
  sleep_started: ['开始睡眠整理', 'accent'],
  sleep_finished: ['睡眠巩固完成', 'ok'],
  sleep_wake_requested: ['睡眠被请求唤醒', 'warn'],
  train_done: ['权重训练完成', 'ok'],
  train_warning: ['训练警告', 'warn'],
  train_rejected: ['训练权重被拒绝', 'err'],
  train_cancelled: ['训练已取消', ''],
  digest_done: ['记忆消化完成', 'ok'],
  digest_merged: ['合并记忆', 'accent'],
  digest_reinforce: ['强化记忆', 'accent'],
  digest_add: ['新增记忆', 'accent'],
  digest_update: ['更新记忆', 'accent'],
  digest_noop: ['消化无变更', ''],
  job_started: ['任务启动', 'accent'],
  job_finished: ['任务完成', 'ok'],
  digest_cancelled: ['消化已取消', ''],
  memory_added: ['新增记忆', 'accent'],
  memory_updated: ['更新记忆', 'accent'],
  memory_pinned: ['固定记忆', 'accent'],
  memory_unpinned: ['取消固定', 'accent'],
  memory_forgotten: ['忘记记忆', ''],
  memory_confirmed: ['确认内化', 'ok'],
  memory_rejected: ['拒绝记忆', ''],
  expert_created: ['创建记忆专家', 'accent'],
  expert_activated: ['切换记忆专家', 'accent'],
  config_updated: ['更新网关设置', ''],
  bootstrap_initialized: ['初始化白模 v0', 'accent'],
  reset_to_bootstrap: ['重置到白模 v0', 'warn'],
  paused: ['暂停自动学习', 'warn'],
  resumed: ['恢复自动学习', 'ok'],
  incognito_on: ['开启无痕模式', 'warn'],
  incognito_off: ['退出无痕模式', 'ok'],
  backup_created: ['创建备份', ''],
  snapshot_exported: ['导出权重快照', ''],
  snapshot_rollback: ['回滚权重快照', 'warn'],
  engine_reloaded: ['重载引擎权重', ''],
  recall_mode_updated: ['更新召回模式', ''],
  job_failed: ['任务失败', 'err'],
  cancel_requested: ['请求取消任务', 'warn'],
};
const SPINNER = '<svg class="mm-ring" viewBox="0 0 66 66" aria-hidden="true"><circle class="path" stroke="var(--primary, #0b57d0)" r="22" cy="33" cx="33" stroke-width="3.5" fill="transparent"></circle></svg>';
const DIAMONDS = '<span class="mm-diamonds" title="睡眠整理中"><i></i><i></i><i></i></span>';

const state = {
  loading: true, error: null, status: null, stats: null, experts: null, memories: [], backup: null, events: [],
  activeTab: 'all', search: '', pendingExpanded: false, busy: null, toast: null, editModal: null,
  createOpen: false, createForm: { name: '', rank: 256, bootstrap: true },
  expanded: null, expertSnaps: {}, importPaths: {}, preview: '',
  token: sessionStorage.getItem(TOKEN_KEY) || '', draft: null, backupDraft: null,
};
let toastTimer = null;
let morph = null;
let lastAnimatedRoute = null;
let lastRefreshSig = '';
const lastIcon = {};
import('/ui/vendor/morphicons/dom.js').then((m) => { morph = m; }).catch(() => { morph = null; });

/* ---------------- helpers ---------------- */
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function ico(name, key, cls) {
  const prev = key ? lastIcon[key] : null;
  if (key) lastIcon[key] = name;
  const from = prev && prev !== name ? ' data-from="' + prev + '"' : '';
  return '<svg class="mm-ico ' + (cls || '') + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" data-icon="' + name + '"' + from + '><path d="' + ICON_D[name] + '"/></svg>';
}
function iconNode(name) { return [['path', { d: ICON_D[name] }]]; }
function applyMorphs() {
  document.querySelectorAll('svg[data-from]').forEach((svg) => {
    const from = svg.dataset.from;
    svg.removeAttribute('data-from');
    if (!morph || !morph.createMorph) return;
    try {
      const m = morph.createMorph(svg.querySelector('path'), iconNode(from));
      if (m.set) m.set(iconNode(from));
      m.morphTo(iconNode(svg.dataset.icon));
    } catch (e) { /* static SVG fallback */ }
  });
  if (!morph || !morph.createMorph) return;
  document.querySelectorAll('.mm-nav-item').forEach((a) => {
    const svg = a.querySelector('svg');
    const name = svg && svg.dataset.icon;
    if (!name || !NAV_ALT[name]) return;
    let m;
    try { m = morph.createMorph(svg.querySelector('path'), iconNode(name)); } catch (e) { return; }
    a.addEventListener('mouseenter', () => { try { m.morphTo(iconNode(NAV_ALT[name])); } catch (e) {} });
    a.addEventListener('mouseleave', () => { try { m.morphTo(iconNode(name)); } catch (e) {} });
  });
}
function bytes(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return '—';
  n = Number(n);
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1048576).toFixed(1) + ' MB';
}
function approxMB(rank) { return (16 * (4 * rank * 2048 + 4100) / 1e6).toFixed(1); }
function dur(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(Number(ms))) return '暂无记录';
  const n = Math.max(0, Number(ms));
  if (n < 1000) return Math.round(n) + ' ms';
  const s = n / 1000;
  if (s < 60) return s.toFixed(1) + ' 秒';
  return Math.floor(s / 60) + ' 分 ' + Math.round(s % 60) + ' 秒';
}
function ftime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  const p = (v) => String(v).padStart(2, '0');
  return d.getFullYear() + '-' + p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
}
function shortTime(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const p = (v) => String(v).padStart(2, '0');
  return p(d.getMonth() + 1) + '-' + p(d.getDate()) + ' ' + p(d.getHours()) + ':' + p(d.getMinutes());
}
function avatarColor(name) {
  const s = String(name || '?');
  let h = 0;
  for (let i = 0; i < s.length; i += 1) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return AVATAR_COLORS[h % AVATAR_COLORS.length];
}
function avatar(name, big) {
  const ch = String(name || '?').trim().slice(0, 1).toUpperCase() || '?';
  return '<span class="mm-avatar ' + (big ? 'mm-avatar-lg' : '') + '" style="background:' + avatarColor(name) + '">' + esc(ch) + '</span>';
}
function currentTheme() { return document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light'; }
function showToast(message, isError = false) {
  state.toast = { message, isError };
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    state.toast = null;
    const el = document.querySelector('.mm-toast');
    if (el) el.remove();
  }, 4200);
  render();
}
async function api(method, endpoint, body) {
  const headers = {};
  if (state.token) headers.Authorization = 'Bearer ' + state.token;
  const opts = { method, headers };
  if (body !== undefined) { headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  const res = await fetch(API_BASE + endpoint, opts);
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch (e) { data = { error: text }; }
  if (!res.ok) throw new Error(data.error || 'HTTP ' + res.status);
  return data;
}
function route() {
  if (state.experts && state.experts.needsOnboarding) return 'experts';
  const h = (location.hash || '').replace('#', '');
  return PAGES.some((p) => p.id === h) ? h : 'dashboard';
}
function syncDrafts() {
  const st = state.status;
  if (st && !state.draft) {
    state.draft = {
      writeMode: st.writeMode || 'auto', recallMode: st.recallMode || 'context_fallback',
      sleepPolicy: st.sleepPolicy || 'reject', sleepRejectMessage: st.sleepRejectMessage || '',
      sleepQueueTimeoutMs: Number(st.sleepQueueTimeoutMs || 120000), capturePolicy: st.capturePolicy || 'all',
      refineAgentTurns: Boolean(st.refineAgentTurns), idleMinutes: Number(st.frequency && st.frequency.idleMinutes != null ? st.frequency.idleMinutes : 15),
      scheduled: (st.frequency && st.frequency.scheduled) || 'off', scheduledTime: (st.frequency && st.frequency.scheduledTime) || '03:00',
    };
  }
  const bk = state.backup;
  if (bk && !state.backupDraft) {
    state.backupDraft = {
      dir: (bk.settings && bk.settings.dir) || '', keep: Number((bk.settings && bk.settings.keep) != null ? bk.settings.keep : 10),
      daily: Boolean(bk.settings && bk.settings.daily),
      namePattern: (bk.settings && bk.settings.namePattern) || '{expert}_{version}_{date}_{time}.safetensors',
    };
    updatePreview();
  }
}
async function refreshAll(options) {
  const silent = options && options.silent;
  if (!silent && !state.status) { state.loading = true; render(); }
  try {
    const results = await Promise.all([
      api('GET', '/status'), api('GET', '/stats'), api('GET', '/experts'), api('GET', '/ledger'),
      api('GET', '/backup'), api('GET', '/events?limit=40'),
    ]);
    state.status = results[0]; state.stats = results[1]; state.experts = results[2];
    state.backup = results[4];
    state.memories = Array.isArray(results[3].items) ? results[3].items : [];
    state.events = Array.isArray(results[5].items) ? results[5].items : [];
    state.error = null;
    syncDrafts();
    const sig = JSON.stringify(results);
    if (silent && sig === lastRefreshSig && !options.force) {
      state.loading = false;
      return;
    }
    lastRefreshSig = sig;
  } catch (err) {
    state.error = err.message || String(err);
  } finally {
    state.loading = false;
  }
  render();
}
async function runAction(key, fn, okMsg, options) {
  const resetDrafts = options && options.resetDrafts;
  state.busy = key; render();
  try {
    const res = await fn();
    if (resetDrafts) { state.draft = null; state.backupDraft = null; }
    await refreshAll({ silent: true, force: true });
    if (res && res.warning) showToast(res.warning, true);
    else if (res && res.activation && res.activation.warning) showToast(res.activation.warning, true);
    else if (okMsg) showToast(okMsg);
    return res;
  } catch (err) {
    showToast(err.message || String(err), true);
    return null;
  } finally { state.busy = null; render(); }
}
let previewTimer = null;
function updatePreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    try {
      const pattern = (state.backupDraft && state.backupDraft.namePattern) || '';
      const res = await api('GET', '/backup/preview?pattern=' + encodeURIComponent(pattern));
      state.preview = res.preview || '';
      const el = document.getElementById('pattern-preview');
      if (el) el.textContent = state.preview;
    } catch (e) { /* ignore */ }
  }, 200);
}

/* ---------------- page: dashboard ---------------- */
function statusStrip() {
  const st = state.status || {};
  const ex = st.activeExpert;
  const sleeping = Boolean(st.sleeping);
  const online = Boolean(st.engine && st.engine.reachable);
  const ver = state.stats && state.stats.activeExpert && state.stats.activeExpert.version;
  const statusDot = sleeping
    ? '<span class="mm-pulse" title="睡眠整理中"></span>'
    : '<span class="mm-dot ' + (online ? (st.paused ? 'paused' : 'ready') : 'error') + '"></span>';
  const pills = '<span class="mm-pill ' + (online ? 'ok' : 'err') + '">Strata ' + (online ? '在线' : '离线') + '</span>'
    + (sleeping ? '<span class="mm-pill accent">睡眠整理中</span>' : '')
    + (st.incognito ? '<span class="mm-pill warn">无痕模式</span>' : '')
    + (st.paused ? '<span class="mm-pill">已暂停学习</span>' : '');
  const leftAvatar = ex ? avatar(ex.name, true) : '<span class="mm-avatar mm-avatar-lg" style="background:var(--outline)">?</span>';
  const meta = ex
    ? 'Rank ' + esc(ex.rank) + ' · 权重 ' + esc(ver || 'v0') + (st.engine && st.engine.version ? ' · Strata ' + esc(st.engine.version) : '')
    : '前往「记忆专家」创建第一位专家';
  const canConsolidate = Boolean(ex && !state.busy && !st.paused && !sleeping && (st.pendingTurns || 0) > 0);
  const consolidateTip = !ex ? '请先创建专家' : sleeping ? '正在睡眠整理中' : st.paused ? '已暂停自动学习，请先恢复学习' : (st.pendingTurns || 0) === 0 ? '暂无待整理对话' : '立即触发睡眠整理记忆';
  return '<div class="mm-status-strip"><div class="mm-status-left">' + leftAvatar +
    '<div class="mm-status-info"><div class="mm-status-title">' + statusDot + (ex ? '<span>' + esc(ex.name) + '</span>' : '<span class="mm-muted">尚未创建记忆专家</span>') + pills + '</div>' +
    '<div class="mm-status-meta">' + meta + '</div></div></div>' +
    '<div class="mm-status-actions">' +
    '<button class="mm-btn mm-btn-primary mm-btn-sm" data-act="consolidate" title="' + esc(consolidateTip) + '" ' + (canConsolidate ? '' : 'disabled') + '>' + ico('sparkle', null, 'mm-ico-sm') + '立即整理记忆</button>' +
    '<button class="mm-btn mm-btn-sm ' + (st.incognito ? 'is-toggled' : '') + '" data-act="incognito">' + ico('shield', null, 'mm-ico-sm') + (st.incognito ? '退出无痕' : '无痕') + '</button>' +
    '<button class="mm-btn mm-btn-sm ' + (st.paused ? 'is-toggled' : '') + '" data-act="pause">' + ico(st.paused ? 'play' : 'pause', null, 'mm-ico-sm') + (st.paused ? '恢复学习' : '暂停') + '</button>' +
    '</div></div>';
}
function pendingDrawerHtml() {
  const stats = state.stats || {};
  const items = Array.isArray(stats.pendingBrainItems) ? stats.pendingBrainItems : [];
  const rows = items.length === 0
    ? '<div class="mm-empty">当前没有待入脑记忆（所有活跃记忆均已巩固入权）</div>'
    : '<div class="mm-list">' + items.map((m) => {
      const w = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
      return '<div class="mm-item"><div class="mm-item-top"><div class="mm-item-title">' + esc(m.summary) + '</div>' +
        '<div class="mm-item-actions">' +
        (m.entryGatePass ? '<span class="mm-pill ok">达标 · 待下次睡眠入脑</span>' : '<span class="mm-pill warn">观察中</span>') +
        '<button class="mm-icon-btn ' + (m.pinned ? 'is-active' : '') + '" data-act="pin" data-id="' + esc(m.id) + '" data-pinned="' + (m.pinned ? 1 : 0) + '">' + ico('star', null, 'mm-ico-sm') + (m.pinned ? '取消固定' : '快捷 Pin') + '</button>' +
        '<button class="mm-icon-btn danger" data-act="forget" data-id="' + esc(m.id) + '">' + ico('trash', null, 'mm-ico-sm') + '删除</button>' +
        '</div></div>' +
        '<div class="mm-meta"><span>重要性 <strong>' + esc(m.importance) + '/5</strong></span><span>提及 <strong>×' + esc(m.mentions) + '</strong></span>' +
        '<span class="mm-strength"><span class="mm-strength-bar"><span class="mm-strength-fill" style="width:' + w + '%"></span></span>' + Number(m.strength || 1).toFixed(2) + '</span></div></div>';
    }).join('') + '</div>';
  return '<div class="mm-pending-drawer" id="pending-brain-drawer"><div class="mm-pending-head"><h3>待入脑记忆明细 · ' + items.length + ' 条</h3><button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="toggle-pending">收起</button></div>' + rows + '</div>';
}
function feedHtml(events) {
  if (!events || events.length === 0) return '<div class="mm-empty">暂无活动记录</div>';
  return '<div class="mm-feed">' + events.slice(0, 8).map((e) => {
    const info = EVENT_LABELS[e.type] || (String(e.type || '').replace(/^digest[_\s]/, 'digest_') in EVENT_LABELS ? EVENT_LABELS[String(e.type).replace(/^digest[_\s]/, 'digest_')] : (String(e.type || '').indexOf('digest') === 0 ? ['记忆消化', ''] : [e.type, '']));
    const d = e.detail && typeof e.detail === 'object' ? e.detail : null;
    let extra = '';
    if (d) {
      if (d.version) extra = ' · ' + d.version;
      else if (d.name) extra = ' · ' + d.name;
      else if (d.id && e.type.indexOf('expert_') === 0) extra = ' · ' + d.id;
      if (typeof d.durationMs === 'number') extra += ' · ' + dur(d.durationMs);
      if (typeof d.added === 'number') extra += ' · 新增 ' + d.added;
    }
    return '<div class="mm-feed-row"><span class="mm-feed-time">' + shortTime(e.at) + '</span><span class="mm-feed-dot ' + (info[1] || '') + '"></span><span class="mm-feed-text"><b>' + esc(info[0]) + '</b>' + esc(extra) + '</span></div>';
  }).join('') + '</div>';
}
function pageDashboard() {
  const st = state.status || {};
  const stats = state.stats || {};
  const ls = stats.lastSleep;
  const ex = stats.activeExpert || st.activeExpert;
  const job = st.job || {};
  const raw = Number(job.progress || 0);
  const pct = Math.max(0, Math.min(100, raw <= 1 ? Math.round(raw * 100) : Math.round(raw)));
  const pendingCount = stats.pendingBrainCount || 0;

  const kpiExperts = '<a class="mm-kpi clickable" href="#experts">' +
    '<div class="mm-kpi-top"><span class="mm-kpi-label">已创建专家数</span><span class="mm-kpi-ico">' + ico('users', null) + '</span></div>' +
    '<div class="mm-kpi-value">' + esc(stats.expertCount ?? 0) + '<span class="mm-kpi-unit">位</span></div>' +
    '<div class="mm-kpi-sub"><span>' + (ex ? '当前 <b>' + esc(ex.name) + '</b> · ' + esc(ex.version || 'v0') : '点击前往创建') + '</span></div></a>';

  const kpiSleep = '<div class="mm-kpi">' +
    '<div class="mm-kpi-top"><span class="mm-kpi-label">睡眠巩固</span><span class="mm-kpi-ico tone-purple">' + ico('moon', null) + '</span></div>' +
    '<div class="mm-kpi-value">' + esc(ls ? dur(ls.durationMs) : '尚未睡眠') + '</div>' +
    '<div class="mm-kpi-sub"><span>' + (ls ? '最近 ' + esc(shortTime(ls.startedAt || ls.finishedAt)) + (ls.version ? ' · ' + esc(ls.version) : '') : '等待首次巩固训练') + '</span></div>' +
    '<div class="mm-kpi-sub"><span>平均 <b>' + esc(stats.avgSleepDurationMs != null ? dur(stats.avgSleepDurationMs) : '—') + '</b></span><span>累计 <b>' + esc(stats.sleepCount ?? 0) + '</b> 次</span></div></div>';

  const kpiMemory = '<div class="mm-kpi clickable ' + (state.pendingExpanded ? 'expanded' : '') + '" data-act="toggle-pending" role="button" tabindex="0" aria-expanded="' + (state.pendingExpanded ? 'true' : 'false') + '">' +
    '<div class="mm-kpi-top"><span class="mm-kpi-label">记忆收集</span><span class="mm-kpi-ico tone-ok">' + ico(state.pendingExpanded ? 'chevUp' : 'chevDown', 'kpi-pending-chev') + '</span></div>' +
    '<div class="mm-kpi-value">' + esc(stats.todayCollectedCount ?? 0) + '<span class="mm-kpi-unit">条今日新增</span></div>' +
    '<div class="mm-kpi-sub"><span>今日对话轮 <b>' + esc(stats.todayTurnsCount ?? 0) + '</b></span><span>待入脑 <b data-kpi="pending-brain">' + esc(pendingCount) + '</b>（展开）</span></div></div>';

  let kpiSystem;
  if (job.active) {
    kpiSystem = '<div class="mm-kpi">' +
      '<div class="mm-kpi-top"><span class="mm-kpi-label">训练与系统</span><span class="mm-kpi-ico tone-warn">' + ico('activity', null) + '</span></div>' +
      '<div class="mm-kpi-value">' + DIAMONDS + '<span>' + pct + '%</span></div>' +
      '<div class="mm-kpi-sub"><span>' + esc(job.phase || '运行中') + ' · ' + esc(job.message || '') + '</span></div>' +
      '<div class="mm-kpi-bar"><i style="width:' + pct + '%"></i></div>' +
      '<div class="mm-row" style="margin-top:4px"><button class="mm-btn mm-btn-sm mm-btn-danger" data-act="cancel-job">取消任务</button></div></div>';
  } else {
    kpiSystem = '<div class="mm-kpi">' +
      '<div class="mm-kpi-top"><span class="mm-kpi-label">训练与系统</span><span class="mm-kpi-ico tone-teal">' + ico('activity', null) + '</span></div>' +
      '<div class="mm-kpi-value">空闲</div>' +
      '<div class="mm-kpi-sub"><span>Strata <b>' + (st.engine && st.engine.reachable ? '在线' : '离线') + '</b></span><span>0ms 开关 <b>' + (st.perRequestToggle ? '就绪' : '降级') + '</b></span></div>' +
      '<div class="mm-kpi-sub"><span>待整理对话 <b>' + esc(st.pendingTurns ?? 0) + '</b></span><span>' + esc((st.engine && st.engine.version) || '—') + '</span></div></div>';
  }

  const events = state.events || [];
  const feed = '<div class="mm-card"><div class="mm-card-head"><h2 class="mm-card-title">' + ico('activity', null) + '最近活动</h2><button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="refresh">刷新</button></div>' + feedHtml(events) + '</div>';
  const sysRows = [
    ['Strata 引擎', st.engine ? (st.engine.reachable ? '在线' : '离线') : '—'],
    ['引擎版本', (st.engine && st.engine.version) || '—'],
    ['记忆层范围', (st.engine && st.engine.layers) || '—'],
    ['当前权重版本', (st.version || (ls && ls.version) || 'v0')],
    ['权重体积', bytes(st.sizeBytes)],
    ['待整理对话轮', String(st.pendingTurns ?? 0)],
    ['单次 0ms 开关', st.perRequestToggle ? '已就绪' : '降级模式'],
    ['写入 / 召回策略', (st.writeMode || '—') + ' / ' + (st.recallMode || '—')],
    ['睡眠期策略', st.sleepPolicy || '—'],
  ];
  const sys = '<div class="mm-card"><div class="mm-card-head"><h2 class="mm-card-title">' + ico('sliders', null) + '系统信息</h2></div><dl class="mm-kv">' +
    sysRows.map((r) => '<dt>' + esc(r[0]) + '</dt><dd>' + esc(r[1]) + '</dd>').join('') + '</dl></div>';

  return '<div class="mm-page">' +
    '<div class="mm-page-head"><div><div class="mm-eyebrow">Overview</div><h1>仪表盘</h1><p class="mm-page-sub">记忆收集、睡眠巩固与网关运行状态总览</p></div></div>' +
    statusStrip() +
    '<div class="mm-kpi-grid">' + kpiExperts + kpiSleep + kpiMemory + kpiSystem + '</div>' +
    (state.pendingExpanded ? pendingDrawerHtml() : '') +
    '<div class="mm-dash-grid">' + feed + sys + '</div>' +
    '</div>';
}

/* ---------------- page: experts ---------------- */
function expertFormFields() {
  const f = state.createForm;
  const ranks = [64, 128, 256, 512, 1024];
  return '<label class="mm-field">专家名字<input class="mm-input" id="cf-name" value="' + esc(f.name) + '" maxlength="40" placeholder="例如：小柚、小白"></label>' +
    '<div class="mm-field">Rank <span class="mm-muted" style="font-weight:400">（权重体积随 Rank 线性增长）</span>' +
    '<div class="mm-rank-grid">' + ranks.map((r) => '<label class="mm-rank-opt"><input type="radio" name="cf-rank" id="cf-rank-' + r + '" value="' + r + '" ' + (Number(f.rank) === r ? 'checked' : '') + '><span>' + r + '<small>约 ' + approxMB(r) + ' MB</small></span></label>').join('') + '</div></div>' +
    '<div class="mm-toggle-list"><div class="mm-toggle-row"><div class="mm-toggle-text"><span class="mm-toggle-title">初始化白模 v0</span><span class="mm-toggle-desc">开启 = 内置「不乱答 / 自然记忆归属 / 防跑偏」本能（优先加载匹配的预置白模）；关闭 = 全 0 空白权重</span></div>' +
    '<input class="mm-switch" type="checkbox" id="cf-bootstrap" ' + (f.bootstrap ? 'checked' : '') + '></div></div>';
}
function expertCard(ex) {
  const open = state.expanded === ex.id;
  const initLabel = ex.initMode === 'bootstrap' ? '白模 v0' : ex.initMode === 'legacy' ? '既有数据' : '全 0 权重';
  const badges = (ex.active ? '<span class="mm-pill accent">当前使用中</span>' : '') +
    (ex.bootstrapPending ? '<span class="mm-pill warn">白模待训练</span>' : '') +
    (ex.isLegacyDefault ? '<span class="mm-pill">无损接管</span>' : '');
  const switchBtn = ex.active ? '' : '<button class="mm-btn mm-btn-tonal mm-btn-sm" data-act="expert-activate" data-id="' + esc(ex.id) + '" ' + (state.busy ? 'disabled' : '') + '>切换至此</button>';
  return '<div class="mm-card mm-expert ' + (ex.active ? 'active' : '') + '">' +
    '<div class="mm-expert-head">' + avatar(ex.name, true) +
    '<div style="flex:1;min-width:0"><div class="mm-expert-name">' + esc(ex.name) + badges + '</div><div class="mm-expert-sub">' + esc(ex.id) + ' · ' + esc(initLabel) + '</div></div>' +
    '<div class="mm-expert-head-right">' + switchBtn + '</div></div>' +
    '<div class="mm-expert-meta">' +
    '<div><span>Rank</span><strong>' + esc(ex.rank) + '</strong></div>' +
    '<div><span>初始化模式</span><strong>' + esc(initLabel) + '</strong></div>' +
    '<div><span>累计睡眠</span><strong>' + esc(ex.sleepCount) + ' 次</strong></div>' +
    '<div><span>创建时间</span><strong>' + esc(shortTime(ex.createdAt)) + '</strong></div>' +
    '<div><span>当前权重</span><strong>' + esc(ex.currentVersion || 'v0') + ' · ' + bytes(ex.sizeBytes) + '</strong></div>' +
    '<div><span>记忆 / 待入脑</span><strong>' + esc(ex.memoryCount) + ' / ' + esc(ex.pendingBrainCount) + '</strong></div>' +
    '</div>' +
    '<div class="mm-expert-foot"><span class="mm-muted">' + (ex.lastSleepAt ? '最近睡眠 ' + esc(shortTime(ex.lastSleepAt)) : '尚未进行睡眠巩固') + '</span>' +
    '<button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="expert-toggle" data-id="' + esc(ex.id) + '" aria-expanded="' + open + '">' + ico(open ? 'chevUp' : 'chevDown', 'chev-' + ex.id, 'mm-ico-sm') + (open ? '收起详情' : '展开详情') + '</button></div>' +
    '</div>';
}
function snapMetricsHtml(m) {
  if (!m || typeof m !== 'object') return '';
  const parts = [];
  if (typeof m.loss === 'number') parts.push('loss ' + m.loss.toFixed(3));
  if (typeof m.gate_separation === 'number') parts.push('sep ' + m.gate_separation.toFixed(3));
  if (typeof m.cosine_sim === 'number') parts.push('cos ' + m.cosine_sim.toFixed(3));
  return parts.length ? '<div class="mm-snap-metrics">' + parts.map(esc).join(' · ') + '</div>' : '';
}
function expertDrawer(ex) {
  if (!ex) return '';
  const snaps = state.expertSnaps[ex.id] || ex.snapshots || [];
  const id = esc(ex.id);
  const snapRows = snaps.length === 0
    ? '<div class="mm-empty">暂无权重快照</div>'
    : snaps.map((s) => '<div class="mm-snap-row"><div><div class="mm-row"><span class="mm-snap-ver">' + esc(s.version) + '</span>' +
      '<span class="mm-pill">' + esc(s.reason || 'train') + '</span><span class="mm-muted">' + bytes(s.bytes) + ' · ' + esc(ftime(s.createdAt)) + '</span></div>' + snapMetricsHtml(s.metrics) + '</div>' +
      '<div class="mm-row"><button class="mm-btn mm-btn-sm" data-act="expert-rollback" data-id="' + id + '" data-version="' + esc(s.version) + '">' + ico('rotate', null, 'mm-ico-sm') + '回滚此版本</button>' +
      '<button class="mm-btn mm-btn-sm" data-act="expert-export" data-id="' + id + '" data-version="' + esc(s.version) + '">' + ico('download', null, 'mm-ico-sm') + '按命名规则导出</button></div></div>').join('');
  return '<div class="mm-drawer"><div class="mm-drawer-head"><div class="mm-drawer-title">' + avatar(ex.name) + esc(ex.name) + ' · 专家详情' + (ex.active ? '<span class="mm-pill accent">当前使用中</span>' : '') + '</div>' +
    '<button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="expert-toggle" data-id="' + id + '">' + ico('close', null, 'mm-ico-sm') + '收起</button></div>' +
    '<div class="mm-drawer-block"><h4>基础信息</h4><dl class="mm-kv">' +
    '<dt>专家目录</dt><dd style="word-break:break-all">' + esc(ex.dir) + '</dd>' +
    '<dt>初始化方式</dt><dd>' + esc(ex.initMode === 'bootstrap' ? '白模 v0' : ex.initMode === 'legacy' ? '既有数据（无损接管）' : '全 0 权重') + '</dd>' +
    '<dt>创建时间</dt><dd>' + esc(ftime(ex.createdAt)) + '</dd>' +
    '<dt>累计睡眠</dt><dd>' + esc(ex.sleepCount) + ' 次 · 最近 ' + esc(ftime(ex.lastSleepAt)) + '</dd>' +
    '<dt>记忆条数</dt><dd>' + esc(ex.memoryCount) + ' 条（待入脑 ' + esc(ex.pendingBrainCount) + '）</dd>' +
    '<dt>当前权重</dt><dd>' + esc(ex.currentVersion || 'v0') + ' · ' + bytes(ex.sizeBytes) + '</dd>' +
    '</dl></div>' +
    '<div class="mm-drawer-block"><h4>历史睡眠权重备份（' + snaps.length + '）</h4>' + snapRows + '</div>' +
    '<div class="mm-drawer-block"><h4>导入与维护</h4>' +
    '<div class="mm-row"><input class="mm-input" style="flex:1 1 260px" data-import="' + id + '" placeholder="输入 .safetensors 绝对路径导入到该专家…" value="' + esc(state.importPaths[ex.id] || '') + '">' +
    '<button class="mm-btn mm-btn-tonal" data-act="expert-import" data-id="' + id + '">' + ico('upload', null, 'mm-ico-sm') + '导入快照</button></div>' +
    '<div class="mm-row" style="margin-top:12px">' +
    '<button class="mm-btn mm-btn-sm" data-act="expert-bootstrap" data-id="' + id + '">生成 / 加载白模 v0</button>' +
    '<button class="mm-btn mm-btn-sm mm-btn-danger" data-act="expert-reset" data-id="' + id + '">重置到白模 v0</button>' +
    '<button class="mm-btn mm-btn-sm mm-btn-danger" data-act="expert-delete" data-id="' + id + '">删除专家</button></div></div></div>';
}
function pageExperts() {
  const data = state.experts || { experts: [], needsOnboarding: false };
  const onboarding = Boolean(data.needsOnboarding);
  const head = '<div class="mm-page-head"><div><div class="mm-eyebrow">Experts</div><h1>记忆专家</h1><p class="mm-page-sub">每个专家拥有独立的台账、权重快照与备份目录</p></div>' +
    (onboarding ? '' : '<button class="mm-btn mm-btn-primary" data-act="open-create">' + ico(state.createOpen ? 'close' : 'plus', 'create-btn', 'mm-ico-sm') + (state.createOpen ? '取消创建' : '创建专家') + '</button>') + '</div>';
  let form = '';
  if (onboarding) {
    form = '<div class="mm-card mm-onboard"><div class="mm-onboard-head"><div class="mm-onboard-badge">' + ico('users', null) + '</div>' +
      '<h2>创建你的第一个记忆专家</h2><p>为它取个名字，选择记忆容量（Rank）与初始化方式；之后可随时新增更多互相隔离的专家。</p></div>' +
      expertFormFields() +
      '<div class="mm-row" style="margin-top:20px"><button class="mm-btn mm-btn-primary" data-act="submit-create" ' + (state.busy === 'create' ? 'disabled' : '') + '>创建并开始使用</button></div></div>';
  }
  const grid = data.experts.length === 0 ? '' : '<div class="mm-expert-grid">' + data.experts.map(expertCard).join('') + '</div>';
  const expandedEx = data.experts.find((x) => x.id === state.expanded);
  const drawer = expandedEx ? expertDrawer(expandedEx) : '';
  return '<div class="mm-page">' + head + form + grid + (drawer ? '<div style="margin-top:16px">' + drawer + '</div>' : '') + '</div>';
}
function createExpertModal() {
  if (!state.createOpen || (state.experts && state.experts.needsOnboarding)) return '';
  return '<div class="mm-modal-backdrop" data-act="modal-backdrop"><div class="mm-modal" role="dialog" aria-modal="true" aria-label="创建记忆专家">' +
    '<div class="mm-modal-head"><h3>创建记忆专家</h3><button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="close-create" aria-label="关闭">' + ico('close', 'modal-close', 'mm-ico-sm') + '</button></div>' +
    expertFormFields() +
    '<div class="mm-row" style="justify-content:flex-end;margin-top:4px"><button class="mm-btn mm-btn-ghost" data-act="close-create">取消</button>' +
    '<button class="mm-btn mm-btn-primary" data-act="submit-create" ' + (state.busy === 'create' ? 'disabled' : '') + '>创建并切换生效</button></div></div></div>';
}

/* ---------------- page: ledger ---------------- */
function pageLedger() {
  const ex = state.status && state.status.activeExpert;
  const q = state.search.trim().toLowerCase();
  const counts = {};
  state.memories.forEach((m) => { counts[m.category] = (counts[m.category] || 0) + 1; });
  const list = state.memories.filter((m) => (state.activeTab === 'all' || m.category === state.activeTab) && (!q || String(m.summary || '').toLowerCase().includes(q) || String(m.detail || '').toLowerCase().includes(q)));
  const search = '<div class="mm-input-icon">' + ico('search', null, 'mm-ico-sm') + '<input class="mm-search-input" id="ledger-search" placeholder="搜索记忆摘要或详情…" value="' + esc(state.search) + '"></div>';
  const head = '<div class="mm-page-head"><div><div class="mm-eyebrow">Ledger</div><h1>' + esc(ex ? ex.name + '的记忆台账' : '记忆台账') + '</h1>' +
    '<p class="mm-page-sub">共 ' + state.memories.length + ' 条记忆' + (ex ? ' · 当前专家 ' + esc(ex.name) + ' · Rank ' + esc(ex.rank) : '') + '</p></div>' +
    '<div class="mm-row">' + search + '<button class="mm-btn mm-btn-primary" data-act="open-add" ' + (ex ? '' : 'disabled') + '>' + ico('plus', null, 'mm-ico-sm') + '新增记忆</button></div></div>';
  const tabs = '<div class="mm-tabs">' + ['all'].concat(CATEGORIES).map((t) => {
    const n = t === 'all' ? state.memories.length : (counts[t] || 0);
    return '<button class="mm-tab ' + (state.activeTab === t ? 'active' : '') + '" data-tab="' + esc(t) + '">' + esc(t === 'all' ? '全部' : t) + '<span class="mm-tab-n">' + n + '</span></button>';
  }).join('') + '</div>';
  const body = list.length === 0
    ? '<div class="mm-empty">' + (state.memories.length === 0 ? '暂无记忆条目，开始对话或点击右上角「新增记忆」' : '当前筛选条件下没有匹配的记忆') + '</div>'
    : '<div class="mm-list">' + list.map((m) => {
      const w = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
      const id = esc(m.id);
      const imp = Number(m.importance || 3);
      const impDots = '●'.repeat(Math.max(0, Math.min(5, imp))) + '○'.repeat(Math.max(0, 5 - Math.min(5, imp)));
      return '<div class="mm-item"><div class="mm-item-top"><div class="mm-item-title">' + esc(m.summary) + '</div>' +
        '<div class="mm-item-actions">' +
        (m.status === 'pending' ? '<button class="mm-btn mm-btn-primary mm-btn-sm" data-act="confirm" data-id="' + id + '">确认内化</button><button class="mm-btn mm-btn-sm" data-act="reject" data-id="' + id + '">拒绝</button>' : '') +
        '<button class="mm-icon-btn ' + (m.pinned ? 'is-active' : '') + '" data-act="pin" data-id="' + id + '" data-pinned="' + (m.pinned ? 1 : 0) + '" title="' + (m.pinned ? '取消固定' : '固定') + '">' + ico('star', null, 'mm-ico-sm') + (m.pinned ? '已固定' : '固定') + '</button>' +
        '<button class="mm-icon-btn" data-act="open-edit" data-id="' + id + '">' + ico('edit', null, 'mm-ico-sm') + '编辑</button>' +
        '<button class="mm-icon-btn danger" data-act="forget" data-id="' + id + '">' + ico('trash', null, 'mm-ico-sm') + '忘记</button>' +
        '</div></div>' +
        '<div class="mm-row"><span class="mm-pill ' + (m.consolidated ? 'ok' : 'warn') + '">' + (m.consolidated ? '已入脑' : '海马体暂存') + '</span><span class="mm-pill">' + esc(m.category) + '</span>' + (m.version ? '<span class="mm-pill mm-mono">' + esc(m.version) + '</span>' : '') + '</div>' +
        (m.detail ? '<div class="mm-item-detail">' + esc(m.detail) + '</div>' : '') +
        '<div class="mm-meta"><span>重要性 <span class="mm-imp" aria-label="' + imp + ' / 5">' + impDots + '</span> ' + imp + '/5</span><span>提及 <strong>×' + esc(m.mentions) + '</strong></span>' +
        '<span class="mm-strength"><span class="mm-strength-bar"><span class="mm-strength-fill" style="width:' + w + '%"></span></span> 强度 ' + Number(m.strength || 1).toFixed(2) + '</span><span>更新于 ' + esc(ftime(m.updatedAt)) + '</span></div></div>';
    }).join('') + '</div>';
  return '<div class="mm-page">' + head + tabs + body + '</div>';
}

/* ---------------- page: settings ---------------- */
function sel(attr, value, options) {
  return '<select class="mm-select" ' + attr + '>' + options.map((o) => '<option value="' + o[0] + '" ' + (value === o[0] ? 'selected' : '') + '>' + o[1] + '</option>').join('') + '</select>';
}
function pageSettings() {
  const d = state.draft || {};
  const b = state.backupDraft || { dir: '', keep: 10, daily: true, namePattern: '' };
  const items = ['{expert}', '{expertId}', '{version}', '{rank}', '{date}', '{time}', '{timestamp}'];
  const st = state.status || {};
  return '<div class="mm-page">' +
    '<div class="mm-page-head"><div><div class="mm-eyebrow">Settings</div><h1>设置</h1><p class="mm-page-sub">网关策略、采集规则与备份命名规范</p></div></div>' +

    '<div class="mm-card mm-section"><div class="mm-card-head"><h2 class="mm-card-title">' + ico('sliders', null) + '网关与策略</h2><button class="mm-btn mm-btn-primary mm-btn-sm" data-act="save-config">保存设置</button></div>' +
    '<div class="mm-form-grid">' +
    '<label class="mm-field">写入模式' + sel('data-cfg="writeMode"', d.writeMode, [['auto', '自动写入'], ['mixed', '混合确认（敏感/重大变更待确认）'], ['confirm', '全部待确认']]) + '</label>' +
    '<label class="mm-field">全局召回模式' + sel('data-cfg="recallMode"', d.recallMode, [['weight_only', '仅权重'], ['hybrid', '双轨混合'], ['context_fallback', '上下文回退']]) + '</label>' +
    '<label class="mm-field">睡眠期策略' + sel('data-cfg="sleepPolicy"', d.sleepPolicy, [['reject', '报错拒绝（HTTP 503）'], ['wake', '中断唤醒'], ['queue', '排队等待']]) + '</label>' +
    '<label class="mm-field">采集策略' + sel('data-cfg="capturePolicy"', d.capturePolicy, [['all', '全部采集'], ['chat_only', '仅常规聊天'], ['opt_in', '显式开启（opt_in）']]) + '</label>' +
    '<label class="mm-field">空闲触发（分钟）<input class="mm-input" type="number" min="1" max="1440" data-cfg="idleMinutes" value="' + esc(d.idleMinutes ?? 15) + '"></label>' +
    '<label class="mm-field">定时触发' + sel('data-cfg="scheduled"', d.scheduled, [['off', '关闭'], ['1h', '每 1 小时'], ['6h', '每 6 小时'], ['12h', '每 12 小时'], ['daily', '每天']]) + '</label>' +
    '<label class="mm-field">排队超时 ms<input class="mm-input" type="number" min="1000" max="600000" data-cfg="sleepQueueTimeoutMs" value="' + esc(d.sleepQueueTimeoutMs ?? 120000) + '"></label>' +
    '<label class="mm-field">每日定时时间<input class="mm-input" type="time" data-cfg="scheduledTime" value="' + esc(d.scheduledTime || '03:00') + '"></label>' +
    '<label class="mm-field mm-span-all">睡眠拒绝提示文案（HTTP 503 error.message）<input class="mm-input" data-cfg="sleepRejectMessage" value="' + esc(d.sleepRejectMessage || '关于记忆系统的整理休息中，等会儿再聊吧。') + '"></label>' +
    '</div>' +
    '<div class="mm-toggle-list">' +
    '<div class="mm-toggle-row"><div class="mm-toggle-text"><span class="mm-toggle-title">精炼超长代码 / 工具调用的 Agent 轮次内容</span><span class="mm-toggle-desc">采集前剥离超长代码块与工具 JSON，仅保留用户意图与关键结论（refineAgentTurns）</span></div><input class="mm-switch" type="checkbox" data-cfg="refineAgentTurns" ' + (d.refineAgentTurns ? 'checked' : '') + '></div>' +
    '<div class="mm-toggle-row"><div class="mm-toggle-text"><span class="mm-toggle-title">无痕模式</span><span class="mm-toggle-desc">全局暂停采集，请求内容与回复不写入台账与日志</span></div><input class="mm-switch" type="checkbox" data-live="incognito" ' + (st.incognito ? 'checked' : '') + '></div>' +
    '<div class="mm-toggle-row"><div class="mm-toggle-text"><span class="mm-toggle-title">暂停自动学习</span><span class="mm-toggle-desc">暂不自动触发睡眠整理与训练</span></div><input class="mm-switch" type="checkbox" data-live="paused" ' + (st.paused ? 'checked' : '') + '></div>' +
    '</div></div>' +

    '<div class="mm-card mm-section"><div class="mm-card-head"><h2 class="mm-card-title">' + ico('download', null) + '备份与命名规则</h2>' +
    '<div class="mm-row"><button class="mm-btn mm-btn-sm" data-act="save-backup">保存备份配置</button><button class="mm-btn mm-btn-primary mm-btn-sm" data-act="run-backup">立即备份</button></div></div>' +
    '<div class="mm-field">备份权重命名规则 <span class="mm-muted" style="font-weight:400">backup.namePattern</span>' +
    '<input class="mm-input mm-mono" id="name-pattern" value="' + esc(b.namePattern) + '"></div>' +
    '<div class="mm-chips" style="margin-top:10px">' + items.map((v) => '<button class="mm-chip" data-act="insert-var" data-var="' + v + '">' + v + '</button>').join('') + '</div>' +
    '<div class="mm-preview-box"><span>实时预览</span><code id="pattern-preview">' + esc(state.preview) + '</code></div>' +
    '<div class="mm-form-grid" style="margin-top:16px">' +
    '<label class="mm-field">备份目录（留空 = 专家 backups/）<input class="mm-input mm-mono" data-bk="dir" value="' + esc(b.dir) + '"></label>' +
    '<label class="mm-field">保留份数<input class="mm-input" type="number" min="1" max="100" data-bk="keep" value="' + esc(b.keep) + '"></label>' +
    '<div class="mm-field" style="justify-content:flex-end"><div class="mm-toggle-list" style="margin-top:0"><div class="mm-toggle-row" style="padding:9px 14px"><div class="mm-toggle-text"><span class="mm-toggle-title">每日自动备份</span></div><input class="mm-switch" type="checkbox" data-bk="daily" ' + (b.daily ? 'checked' : '') + '></div></div></div>' +
    '</div>' +
    '<div class="mm-muted" style="margin-top:12px">上次备份：' + esc((state.backup && state.backup.lastBackupAt) || '尚未备份') + '</div></div>' +

    '<div class="mm-card mm-section"><details class="mm-details"><summary>高级诊断</summary>' +
    '<div class="mm-row" style="margin:14px 0 6px"><input class="mm-input" style="max-width:340px" type="password" id="gw-token" placeholder="可选 MOEMEM_GATEWAY_TOKEN" value="' + esc(state.token) + '"><button class="mm-btn mm-btn-sm" data-act="save-token">应用令牌</button></div>' +
    '<div class="mm-muted" style="margin-top:12px">最近事件</div><pre class="mm-pre">' + esc((state.events || []).slice(0, 20).map((e) => ftime(e.at) + ' · ' + e.type + ' · ' + (e.detail ? JSON.stringify(e.detail) : '')).join('\n') || '暂无事件') + '</pre>' +
    '<div class="mm-muted" style="margin-top:12px">原始状态 JSON</div><pre class="mm-pre">' + esc(JSON.stringify(st, null, 2)) + '</pre>' +
    '</details></div></div>';
}

/* ---------------- shell & modal ---------------- */
function modalHtml() {
  if (!state.editModal) return '';
  const m = state.editModal;
  return '<div class="mm-modal-backdrop" data-act="modal-backdrop"><div class="mm-modal" role="dialog" aria-modal="true" aria-label="' + (m.id ? '编辑记忆' : '新增记忆') + '">' +
    '<div class="mm-modal-head"><h3>' + (m.id ? '编辑记忆' : '新增记忆') + '</h3><button class="mm-btn mm-btn-ghost mm-btn-sm" data-act="close-modal" aria-label="关闭">' + ico('close', null, 'mm-ico-sm') + '</button></div>' +
    '<label class="mm-field">摘要<input class="mm-input" id="m-summary" value="' + esc(m.summary) + '" placeholder="一句话总结这条记忆"></label>' +
    '<label class="mm-field">分类<select class="mm-select" id="m-category">' + CATEGORIES.map((c) => '<option value="' + esc(c) + '" ' + (m.category === c ? 'selected' : '') + '>' + esc(c) + '</option>').join('') + '</select></label>' +
    '<label class="mm-field">详情（可选）<textarea class="mm-textarea" id="m-detail" placeholder="补充上下文、细节或偏好原因…">' + esc(m.detail) + '</textarea></label>' +
    '<div class="mm-row" style="justify-content:flex-end;margin-top:4px"><button class="mm-btn mm-btn-ghost" data-act="close-modal">取消</button>' +
    '<button class="mm-btn mm-btn-primary" data-act="save-memory">保存记忆</button></div></div></div>';
}
function brandMarkSvg() {
  return '<svg class="mm-brand-mark" viewBox="0 0 36 36" aria-hidden="true">' +
    '<rect x="2" y="2" width="32" height="32" rx="10" fill="var(--primary-container)"></rect>' +
    '<path d="M10.5 19.2c2.2-4.6 4.5-4.6 6.7 0s4.5 4.6 6.7 0" stroke="var(--primary)" stroke-width="2.4" fill="none" stroke-linecap="round"></path>' +
    '<circle cx="11.5" cy="12" r="2.1" fill="#4285f4"></circle>' +
    '<circle cx="17.8" cy="10.8" r="2.1" fill="#ea4335"></circle>' +
    '<circle cx="24.2" cy="12.2" r="2.1" fill="#fbbc04"></circle>' +
    '<circle cx="25.2" cy="24.2" r="2.1" fill="#34a853"></circle>' +
    '</svg>';
}
function sidebarHtml(page) {
  const st = state.status || {};
  const ex = st.activeExpert;
  const theme = currentTheme();
  const online = Boolean(st.engine && st.engine.reachable);
  const sleeping = Boolean(st.sleeping);
  const canConsolidate = Boolean(ex && !state.busy && !st.paused && !sleeping && (st.pendingTurns || 0) > 0);
  const expertCount = state.stats && state.stats.expertCount != null ? state.stats.expertCount : (state.experts && state.experts.experts ? state.experts.experts.length : null);
  const memCount = state.memories ? state.memories.length : null;
  const badges = { experts: expertCount, ledger: memCount };
  const expertCard = ex
    ? '<a class="mm-side-expert" href="#experts" title="切换或管理专家">' + avatar(ex.name) +
      '<span class="mm-side-meta"><div class="mm-side-name">' + esc(ex.name) + '</div><div class="mm-side-sub">Rank ' + esc(ex.rank) + ' · ' + esc((state.stats && state.stats.activeExpert && state.stats.activeExpert.version) || 'v0') + '</div></span>' +
      '<span class="mm-dot ' + (online ? 'ready' : 'error') + '" title="' + (online ? 'Strata 在线' : 'Strata 离线') + '"></span></a>'
    : '<a class="mm-side-expert" href="#experts"><span class="mm-side-meta"><div class="mm-side-name">尚未创建专家</div><div class="mm-side-sub">点击创建</div></span></a>';
  return '<aside class="mm-nav">' +
    '<div class="mm-brand">' + brandMarkSvg() +
    '<div><div class="mm-brand-name">MoEMem</div><span class="mm-brand-sub">Memory Gateway · v4.1</span></div></div>' +
    '<button class="mm-nav-cta" data-act="consolidate" ' + (canConsolidate ? '' : 'disabled') + ' title="立即触发睡眠整理记忆">' + ico('sparkle', null) + '<span>' + (sleeping ? '整理中…' : '整理记忆') + '</span></button>' +
    '<div class="mm-nav-label">工作台</div>' +
    '<nav class="mm-nav-list" aria-label="主导航">' +
    PAGES.map((p) => {
      const n = badges[p.id];
      const badge = n != null && n > 0 ? '<span class="mm-nav-badge">' + esc(n) + '</span>' : '';
      return '<a class="mm-nav-item ' + (p.id === page ? 'active' : '') + '" href="#' + p.id + '" title="' + p.label + '">' + ico(p.icon, null) + '<span>' + p.label + '</span>' + badge + '</a>';
    }).join('') +
    '</nav>' +
    '<div class="mm-nav-spacer"></div>' + expertCard +
    '<div class="mm-side-foot"><button class="mm-theme-btn" data-act="toggle-theme" title="切换浅色 / 深色外观" aria-label="切换主题">' + ico(theme === 'dark' ? 'sun' : 'moon', null, 'mm-ico-sm') + '<span>' + (theme === 'dark' ? '浅色' : '深色') + '</span></button><span>' + esc(typeof location !== "undefined" ? location.host : "") + '</span></div>' +
    '</aside>';
}
function render() {
  const root = document.getElementById('app');
  if (!root) return;
  if (state.loading && !state.status) {
    root.innerHTML = '<div class="mm-loading-screen">' + SPINNER + '<div class="mm-loading-text">正在连接 MoEMem 网关…</div></div>';
    return;
  }
  const active = document.activeElement;
  const focusId = active && active.id ? active.id : null;
  const selStart = focusId && typeof active.selectionStart === 'number' ? active.selectionStart : null;
  const page = route();
  const body = { dashboard: pageDashboard, experts: pageExperts, ledger: pageLedger, settings: pageSettings }[page]();
  const errorBanner = state.error ? '<div class="mm-banner err"><span>错误：' + esc(state.error) + '</span><button class="mm-btn mm-btn-sm" data-act="retry">重试</button></div>' : '';
  const warn = state.status && state.status.warning ? '<div class="mm-banner warn"><span>警告：' + esc(state.status.warning) + '</span></div>' : '';
  const animatePage = page !== lastAnimatedRoute;
  lastAnimatedRoute = page;
  const pageHtml = animatePage ? body.replace('<div class="mm-page">', '<div class="mm-page mm-page-enter">') : body;
  root.innerHTML = '<div class="mm-shell">' + sidebarHtml(page) + '<main class="mm-main"><div class="mm-canvas">' + errorBanner + warn + pageHtml + '</div></main></div>' +
    createExpertModal() + modalHtml() + (state.toast ? '<div class="mm-toast ' + (state.toast.isError ? 'err' : '') + '" role="status">' + esc(state.toast.message) + '</div>' : '');
  if (focusId) {
    const el = document.getElementById(focusId);
    if (el) { el.focus(); if (selStart !== null && el.setSelectionRange) try { el.setSelectionRange(selStart, selStart); } catch (e) {} }
  }
  applyMorphs();
}

/* ---------------- events ---------------- */
function readInput(el) { return el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value); }
async function withExpert(id, fn, msg, key) {
  return runAction(key, async () => {
    if (!state.experts || state.experts.activeExpertId !== id) {
      await api('POST', '/experts/' + encodeURIComponent(id) + '/activate', {});
    }
    return fn();
  }, msg);
}
async function loadSnaps(id) {
  try { state.expertSnaps[id] = (await api('GET', '/experts/' + encodeURIComponent(id) + '/snapshots')).items; } catch (e) { /* ignore */ }
}
function bind() {
  const root = document.getElementById('app');
  root.addEventListener('input', (e) => {
    const el = e.target;
    if (el.id === 'ledger-search') { state.search = el.value; render(); return; }
    if (el.id === 'cf-name') { state.createForm.name = el.value; return; }
    if (el.id === 'name-pattern' && state.backupDraft) { state.backupDraft.namePattern = el.value; updatePreview(); return; }
    if (el.dataset.import) { state.importPaths[el.dataset.import] = el.value; return; }
    if (el.dataset.cfg && state.draft) state.draft[el.dataset.cfg] = readInput(el);
    if (el.dataset.bk && state.backupDraft) state.backupDraft[el.dataset.bk] = readInput(el);
  });
  root.addEventListener('change', async (e) => {
    const el = e.target;
    if (el.name === 'cf-rank') state.createForm.rank = Number(el.value);
    if (el.id === 'cf-bootstrap') state.createForm.bootstrap = el.checked;
    if (el.dataset.cfg && state.draft && el.type === 'checkbox') state.draft[el.dataset.cfg] = el.checked;
    if (el.dataset.bk && state.backupDraft) state.backupDraft[el.dataset.bk] = readInput(el);
    if (el.dataset.live === 'incognito') await runAction('incognito', () => api('POST', '/actions/incognito', { incognito: el.checked }), el.checked ? '已开启无痕模式' : '已退出无痕模式');
    if (el.dataset.live === 'paused') await runAction('pause', () => api('POST', '/actions/pause', { paused: el.checked }), el.checked ? '已暂停自动学习' : '已恢复自动学习');
  });
  root.addEventListener('click', async (e) => {
    const tab = e.target.closest('[data-tab]');
    if (tab) { state.activeTab = tab.dataset.tab; render(); return; }
    const el = e.target.closest('[data-act]');
    if (!el) return;
    const act = el.dataset.act;
    const id = el.dataset.id;
    const ver = el.dataset.version;
    const eid = id ? encodeURIComponent(id) : '';
    switch (act) {
      case 'modal-backdrop': if (e.target === el) { state.createOpen = false; state.editModal = null; render(); } return;
      case 'toggle-pending': state.pendingExpanded = !state.pendingExpanded; render(); return;
      case 'refresh': await refreshAll({ silent: true, force: true }); return;
      case 'retry': await refreshAll(); return;
      case 'toggle-theme': {
        const next = currentTheme() === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        try { localStorage.setItem(THEME_KEY, next); } catch (err) { /* ignore */ }
        render(); return;
      }
      case 'consolidate': await runAction('consolidate', () => api('POST', '/actions/consolidate', {}), '已触发记忆整理'); return;
      case 'incognito': await runAction('incognito', () => api('POST', '/actions/incognito', { incognito: !(state.status && state.status.incognito) }), '无痕状态已切换'); return;
      case 'pause': await runAction('pause', () => api('POST', '/actions/pause', { paused: !(state.status && state.status.paused) }), '学习状态已切换'); return;
      case 'cancel-job': await runAction('cancel', () => api('POST', '/actions/cancel', {}), '已发送取消信号'); return;
      case 'open-create': state.createOpen = true; render(); return;
      case 'close-create': state.createOpen = false; render(); return;
      case 'submit-create': {
        const f = state.createForm;
        if (!f.name.trim()) { showToast('请填写专家名字', true); return; }
        const wasOnboarding = Boolean(state.experts && state.experts.needsOnboarding);
        const res = await runAction('create', () => api('POST', '/experts', {
          name: f.name.trim(), rank: Number(f.rank), initMode: f.bootstrap ? 'bootstrap' : 'zero', activate: true,
        }), '专家已创建并切换生效', { resetDrafts: true });
        if (res) {
          state.createOpen = false;
          state.createForm = { name: '', rank: 256, bootstrap: true };
          if (wasOnboarding) location.hash = '#dashboard';
          render();
        }
        return;
      }
      case 'expert-toggle':
        state.expanded = state.expanded === id ? null : id;
        if (state.expanded) await loadSnaps(id);
        render(); return;
      case 'expert-activate': await runAction('activate', () => api('POST', '/experts/' + eid + '/activate', {}), '已切换专家', { resetDrafts: true }); return;
      case 'expert-delete':
        if (!window.confirm('确定删除该专家及其全部记忆与权重备份吗？此操作不可撤销。')) return;
        if (state.expanded === id) state.expanded = null;
        await runAction('delete', () => api('DELETE', '/experts/' + eid), '专家已删除', { resetDrafts: true }); return;
      case 'expert-rollback':
        if (!window.confirm('回滚到 ' + ver + '？')) return;
        await runAction('rollback', () => api('POST', '/experts/' + eid + '/rollback', { version: ver }), '已回滚到 ' + ver, { resetDrafts: true });
        await loadSnaps(id); render(); return;
      case 'expert-export': {
        const res = await runAction('export', () => api('POST', '/experts/' + eid + '/export', { version: ver }), null);
        if (res) showToast('已导出：' + res.path);
        return;
      }
      case 'expert-import': {
        const p = (state.importPaths[id] || '').trim();
        if (!p) { showToast('请填写 .safetensors 路径', true); return; }
        await withExpert(id, () => api('POST', '/snapshots/import', { path: p }), '已导入到该专家', 'import');
        await loadSnaps(id); render(); return;
      }
      case 'expert-bootstrap':
        await withExpert(id, () => api('POST', '/actions/bootstrap', {}), '白模 v0 已就绪', 'bootstrap');
        await loadSnaps(id); render(); return;
      case 'expert-reset':
        if (!window.confirm('清空该专家的个人记忆并重置到白模 v0？')) return;
        await withExpert(id, () => api('POST', '/actions/reset-bootstrap', {}), '已重置到白模 v0', 'reset');
        await loadSnaps(id); render(); return;
      case 'save-config': {
        const d = state.draft; if (!d) return;
        await runAction('config', () => api('POST', '/config', {
          writeMode: d.writeMode, recallMode: d.recallMode, sleepPolicy: d.sleepPolicy,
          sleepRejectMessage: d.sleepRejectMessage, sleepQueueTimeoutMs: Number(d.sleepQueueTimeoutMs),
          capturePolicy: d.capturePolicy, refineAgentTurns: Boolean(d.refineAgentTurns),
          frequency: { idleMinutes: Number(d.idleMinutes), scheduled: d.scheduled, scheduledTime: d.scheduledTime },
        }), '设置已保存', { resetDrafts: true }); return;
      }
      case 'save-backup': await runAction('backup', () => api('POST', '/backup', state.backupDraft), '备份设置已保存', { resetDrafts: true }); return;
      case 'run-backup': await runAction('backupRun', () => api('POST', '/backup', Object.assign({}, state.backupDraft, { action: 'run' })), '已立即备份', { resetDrafts: true }); return;
      case 'insert-var': {
        if (!state.backupDraft) return;
        const input = document.getElementById('name-pattern');
        const v = el.dataset.var;
        const cur = state.backupDraft.namePattern || '';
        const pos = input && typeof input.selectionStart === 'number' ? input.selectionStart : cur.length;
        state.backupDraft.namePattern = cur.slice(0, pos) + v + cur.slice(pos);
        updatePreview(); render(); return;
      }
      case 'save-token': {
        state.token = (document.getElementById('gw-token') && document.getElementById('gw-token').value.trim()) || '';
        if (state.token) sessionStorage.setItem(TOKEN_KEY, state.token); else sessionStorage.removeItem(TOKEN_KEY);
        await refreshAll(); showToast('令牌已更新'); return;
      }
      case 'pin': {
        const next = el.dataset.pinned !== '1';
        await runAction('pin', () => api('POST', '/memories/' + eid + '/pin', { pinned: next }), next ? '已固定' : '已取消固定'); return;
      }
      case 'forget':
        if (!window.confirm('确定忘记这条记忆吗？')) return;
        await runAction('forget', () => api('DELETE', '/memories/' + eid), '已删除'); return;
      case 'confirm': await runAction('confirm', () => api('POST', '/memories/' + eid + '/confirm', {}), '已确认内化'); return;
      case 'reject': await runAction('reject', () => api('POST', '/memories/' + eid + '/reject', {}), '已拒绝'); return;
      case 'open-add': state.editModal = { id: null, summary: '', detail: '', category: CATEGORIES[0] }; render(); return;
      case 'open-edit': {
        const t = state.memories.find((m) => m.id === id);
        if (t) { state.editModal = { id: t.id, summary: t.summary, detail: t.detail || '', category: t.category }; render(); }
        return;
      }
      case 'close-modal': state.editModal = null; render(); return;
      case 'save-memory': {
        const summary = (document.getElementById('m-summary') && document.getElementById('m-summary').value.trim()) || '';
        if (!summary) { showToast('摘要不能为空', true); return; }
        const payload = {
          summary,
          detail: (document.getElementById('m-detail') && document.getElementById('m-detail').value) || '',
          category: (document.getElementById('m-category') && document.getElementById('m-category').value) || CATEGORIES[0],
        };
        if (state.editModal && state.editModal.id) payload.id = state.editModal.id;
        state.editModal = null;
        await runAction('saveMem', () => api('POST', '/memories', payload), '记忆已保存'); return;
      }
      default:
    }
  });
  window.addEventListener('hashchange', () => render());
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && (state.editModal || state.createOpen)) {
      state.editModal = null; state.createOpen = false; render();
    }
  });
}

bind();
refreshAll();
setInterval(() => {
  const ae = document.activeElement;
  if (!state.editModal && !(ae && ae.matches && ae.matches('input,textarea,select'))) refreshAll({ silent: true });
}, 8000);

/**
 * MoEMem v4.1 standalone admin panel: left navigation + 4 hash-routed pages
 * (#dashboard / #experts / #ledger / #settings). Zero DSH host/loader dependency,
 * zero CDN: morphicons is served from /ui/vendor/morphicons/ with static SVG fallback.
 */
const API_BASE = '/api/moemem';
const CATEGORIES = ['人物与关系', '偏好与习惯', '长期背景与项目', '待消化队列'];
const TOKEN_KEY = 'moemem.gateway.token';
const PAGES = [
  { id: 'dashboard', label: '仪表盘', icon: 'grid' },
  { id: 'experts', label: '记忆专家', icon: 'brain' },
  { id: 'ledger', label: '记忆台账', icon: 'book' },
  { id: 'settings', label: '设置', icon: 'sliders' },
];
const ICON_D = {
  grid: 'M3 3h7v7H3z M14 3h7v7h-7z M14 14h7v7h-7z M3 14h7v7H3z',
  brain: 'M12 3a4 4 0 0 0-4 4v1a4 4 0 0 0 0 8v1a4 4 0 0 0 8 0v-1a4 4 0 0 0 0-8V7a4 4 0 0 0-4-4z M12 3v18',
  book: 'M4 4h12a4 4 0 0 1 4 4v12H8a4 4 0 0 1-4-4z M8 8h8',
  sliders: 'M4 6h10 M18 6h2 M4 12h4 M12 12h8 M4 18h12 M20 18h0',
  chevDown: 'M6 9l6 6 6-6',
  chevUp: 'M6 15l6-6 6 6',
  plus: 'M12 5v14 M5 12h14',
  close: 'M18 6L6 18 M6 6l12 12',
  diamond: 'M12 3l9 9-9 9-9-9z',
  sparkle: 'M12 3v4 M12 17v4 M3 12h4 M17 12h4 M7 7l2 2 M15 15l2 2 M15 9l2-2 M7 17l2-2',
  doc: 'M4 4h16v16H4z M8 9h8 M8 13h5',
  menu: 'M4 6h16 M4 12h16 M4 18h16',
};
const NAV_ALT = { grid: 'diamond', brain: 'sparkle', book: 'doc', sliders: 'menu' };
const SPINNER = '<svg class="mm-ring" viewBox="0 0 66 66" aria-hidden="true"><circle class="path" stroke="url(#mm-grad)" r="20" cy="33" cx="33" stroke-width="2" fill="transparent"></circle><linearGradient id="mm-grad"><stop stop-opacity="1" stop-color="#6c8cff" offset="0%"></stop><stop stop-opacity="0" stop-color="#77ebeb" offset="100%"></stop></linearGradient></svg>';
const DIAMONDS = '<span class="mm-diamonds" title="运行中"><i></i><i></i><i></i></span>';

const state = {
  loading: true, error: null, status: null, stats: null, experts: null, memories: [], backup: null, events: [],
  activeTab: 'all', search: '', pendingExpanded: false, busy: null, toast: null, editModal: null,
  createOpen: false, createForm: { name: '', rank: 256, bootstrap: true },
  expanded: null, expertSnaps: {}, importPaths: {}, preview: '',
  token: sessionStorage.getItem(TOKEN_KEY) || '', draft: null, backupDraft: null,
};
let toastTimer = null;
let morph = null;
const lastIcon = {};

import('/ui/vendor/morphicons/dom.js').then((m) => { morph = m; }).catch(() => { morph = null; });

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function ico(name, key, cls = '') {
  const prev = key ? lastIcon[key] : null;
  if (key) lastIcon[key] = name;
  const from = prev && prev !== name ? ' data-from="' + prev + '"' : '';
  return '<svg class="mm-ico ' + cls + '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" data-icon="' + name + '"' + from + '><path d="' + ICON_D[name] + '"/></svg>';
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
    } catch { /* static SVG fallback */ }
  });
  if (!morph || !morph.createMorph) return;
  document.querySelectorAll('.mm-nav-item').forEach((a) => {
    const svg = a.querySelector('svg');
    const name = svg && svg.dataset.icon;
    if (!name || !NAV_ALT[name]) return;
    let m;
    try { m = morph.createMorph(svg.querySelector('path'), iconNode(name)); } catch { return; }
    a.addEventListener('mouseenter', () => { try { m.morphTo(iconNode(NAV_ALT[name])); } catch { /* ignore */ } });
    a.addEventListener('mouseleave', () => { try { m.morphTo(iconNode(name)); } catch { /* ignore */ } });
  });
}
function bytes(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return '—';
  n = Number(n);
  if (n < 1024) return n + ' B';
  if (n < 1048576) return (n / 1024).toFixed(1) + ' KB';
  return (n / 1048576).toFixed(1) + ' MB';
}
function approxMB(rank) { return ((16 * (4 * rank * 2048 + 4100)) / 1048576 * 1.048576).toFixed(1); }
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
function showToast(message, isError = false) {
  state.toast = { message, isError };
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { state.toast = null; render(); }, 4200);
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
  try { data = text ? JSON.parse(text) : {}; } catch { data = { error: text }; }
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
      refineAgentTurns: Boolean(st.refineAgentTurns), idleMinutes: Number(st.frequency?.idleMinutes ?? 15),
      scheduled: st.frequency?.scheduled || 'off', scheduledTime: st.frequency?.scheduledTime || '03:00',
    };
  }
  const bk = state.backup;
  if (bk && !state.backupDraft) {
    state.backupDraft = {
      dir: bk.settings?.dir || '', keep: Number(bk.settings?.keep ?? 10), daily: Boolean(bk.settings?.daily),
      namePattern: bk.settings?.namePattern || '{expert}_{version}_{date}_{time}.safetensors',
    };
    updatePreview();
  }
}
async function refreshAll({ silent = false } = {}) {
  if (!silent && !state.status) { state.loading = true; render(); }
  try {
    const [status, stats, experts, ledger, backup, events] = await Promise.all([
      api('GET', '/status'), api('GET', '/stats'), api('GET', '/experts'), api('GET', '/ledger'),
      api('GET', '/backup'), api('GET', '/events?limit=40'),
    ]);
    Object.assign(state, { status, stats, experts, backup });
    state.memories = Array.isArray(ledger.items) ? ledger.items : [];
    state.events = Array.isArray(events.items) ? events.items : [];
    state.error = null;
    syncDrafts();
  } catch (err) {
    state.error = err.message || String(err);
  } finally {
    state.loading = false;
    render();
  }
}
async function runAction(key, fn, okMsg, { resetDrafts = false } = {}) {
  state.busy = key; render();
  try {
    const res = await fn();
    if (resetDrafts) { state.draft = null; state.backupDraft = null; }
    await refreshAll({ silent: true });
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
      const pattern = state.backupDraft?.namePattern || '';
      const res = await api('GET', '/backup/preview?pattern=' + encodeURIComponent(pattern));
      state.preview = res.preview || '';
      const el = document.getElementById('pattern-preview');
      if (el) el.textContent = state.preview;
    } catch { /* ignore */ }
  }, 220);
}

/* ---------------- pages ---------------- */
function statusBar() {
  const st = state.status || {};
  const ex = st.activeExpert;
  const sleeping = Boolean(st.sleeping);
  const dot = sleeping ? DIAMONDS : '<span class="mm-dot ' + (st.engine?.reachable ? 'ready' : 'error') + '"></span>';
  return '<div class="mm-statusbar"><div class="mm-row">' + dot +
    '<strong>' + (ex ? '当前专家：' + esc(ex.name) + ' · Rank ' + esc(ex.rank) : '尚未创建记忆专家') + '</strong>' +
    '<span class="mm-pill ' + (st.engine?.reachable ? 'ok' : 'err') + '">Strata ' + (st.engine?.reachable ? '在线' : '离线') + '</span>' +
    (sleeping ? '<span class="mm-pill warn">睡眠整理中</span>' : '') + '</div>' +
    '<div class="mm-row">' +
    '<button class="mm-btn mm-btn-primary mm-btn-sm" data-act="consolidate" ' + ((!ex || state.busy || st.paused || sleeping || (st.pendingTurns ?? 0) === 0) ? 'disabled' : '') + '>立即整理记忆</button>' +
    '<button class="mm-btn mm-btn-sm ' + (st.incognito ? 'mm-btn-active' : '') + '" data-act="incognito">' + (st.incognito ? '退出无痕' : '无痕') + '</button>' +
    '<button class="mm-btn mm-btn-sm ' + (st.paused ? 'mm-btn-active' : '') + '" data-act="pause">' + (st.paused ? '恢复学习' : '暂停') + '</button>' +
    '</div></div>';
}
function pageDashboard() {
  const st = state.status || {}; const stats = state.stats || {};
  const ls = stats.lastSleep; const items = Array.isArray(stats.pendingBrainItems) ? stats.pendingBrainItems : [];
  const job = st.job || {};
  const raw = Number(job.progress || 0);
  const pct = Math.max(0, Math.min(100, raw <= 1 ? Math.round(raw * 100) : Math.round(raw)));
  let drawer = '';
  if (state.pendingExpanded) {
    const rows = items.length === 0 ? '<div class="mm-empty">当前没有待入脑记忆</div>' : '<div class="mm-list">' + items.map((m) => {
      const w = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
      return '<div class="mm-item"><div class="mm-item-top"><div class="mm-item-title">' + esc(m.summary) + '</div><div class="mm-row">' +
        (m.entryGatePass ? '<span class="mm-pill ok">达标 · 待下次睡眠入脑</span>' : '<span class="mm-pill warn">观察中</span>') +
        '<button class="mm-btn mm-btn-sm ' + (m.pinned ? 'mm-btn-active' : '') + '" data-act="pin" data-id="' + esc(m.id) + '" data-pinned="' + (m.pinned ? 1 : 0) + '">' + (m.pinned ? '取消固定' : '快捷 Pin') + '</button>' +
        '<button class="mm-btn mm-btn-sm mm-btn-danger" data-act="forget" data-id="' + esc(m.id) + '">删除</button></div></div>' +
        '<div class="mm-meta"><span>重要性 ' + esc(m.importance) + '/5</span><span>提及 ×' + esc(m.mentions) + '</span><span>强度 ' + Number(m.strength || 1).toFixed(2) +
        ' <span class="mm-strength-bar"><span class="mm-strength-fill" style="width:' + w + '%"></span></span></span></div></div>';
    }).join('') + '</div>';
    drawer = '<div class="mm-pending-drawer" id="pending-brain-drawer"><div class="mm-pending-drawer-head"><h3>待入脑记忆明细（共 ' + items.length + ' 条）</h3><button class="mm-btn mm-btn-sm" data-act="toggle-pending">收起</button></div>' + rows + '</div>';
  }
  const trainBody = job.active
    ? '<div class="mm-kpi-value">' + DIAMONDS + ' ' + pct + '%</div><div class="mm-kpi-sub">' + esc(job.phase || '运行中') + ' · ' + esc(job.message || '') + '</div><div class="mm-progress-track"><div class="mm-progress-fill" style="width:' + pct + '%"></div></div>' +
      '<button class="mm-btn mm-btn-sm mm-btn-danger" data-act="cancel-job">取消任务</button>'
    : '<div class="mm-kpi-value">空闲</div><div class="mm-kpi-sub">Strata ' + (st.engine?.reachable ? '在线' : '离线') + ' · 单次 0ms 开关 ' + (st.perRequestToggle ? '已就绪' : '降级') + '</div>';
  return statusBar() +
    '<section class="mm-dashboard" aria-label="总览仪表盘">' +
    '<a class="mm-kpi clickable" href="#experts" style="text-decoration:none;color:inherit"><div class="mm-kpi-label"><span>已创建专家数</span></div><div class="mm-kpi-value" data-kpi="experts">' + esc(stats.expertCount ?? 0) + ' 位</div><div class="mm-kpi-sub">' + (stats.activeExpert ? esc(stats.activeExpert.name) + ' · ' + esc(stats.activeExpert.version || 'v0') : '点击创建第一个专家') + '</div></a>' +
    '<div class="mm-kpi"><div class="mm-kpi-label"><span>睡眠情况</span></div><div class="mm-kpi-value" data-kpi="last-sleep">' + esc(ls ? dur(ls.durationMs) : '尚未睡眠') + '</div><div class="mm-kpi-sub">' + (ls ? esc(ftime(ls.startedAt || ls.finishedAt)) : '等待首次巩固') + '</div><div class="mm-kpi-sub">平均 ' + esc(stats.avgSleepDurationMs != null ? dur(stats.avgSleepDurationMs) : '—') + ' · 累计 ' + esc(stats.sleepCount ?? 0) + ' 次</div></div>' +
    '<div class="mm-kpi clickable ' + (state.pendingExpanded ? 'expanded' : '') + '" data-act="toggle-pending" role="button" tabindex="0"><div class="mm-kpi-label"><span>记忆收集情况</span><span>' + (state.pendingExpanded ? '▲' : '▼') + '</span></div><div class="mm-kpi-value" data-kpi="today">' + esc(stats.todayCollectedCount ?? 0) + '</div><div class="mm-kpi-sub">今日对话轮 ' + esc(stats.todayTurnsCount ?? 0) + ' · 待入脑 <b data-kpi="pending-brain">' + esc(stats.pendingBrainCount ?? 0) + '</b>（点击展开）</div></div>' +
    '<div class="mm-kpi"><div class="mm-kpi-label"><span>训练与系统状态</span></div>' + trainBody + '</div>' +
    '</section>' + drawer;
}
function createFormHtml(onboarding) {
  const f = state.createForm;
  return '<div class="mm-section" id="create-form"><div class="mm-section-head"><h2 class="mm-section-title">' + (onboarding ? '创建你的第一个记忆专家' : '创建记忆专家') + '</h2>' +
    (onboarding ? '' : '<button class="mm-btn mm-btn-sm" data-act="close-create">' + ico('close', 'create-btn', 'mm-ico-sm') + ' 取消</button>') + '</div>' +
    '<div class="mm-grid-2"><label class="mm-field">专家名字（必填，如「小柚」「小白」）<input class="mm-input" id="cf-name" value="' + esc(f.name) + '" maxlength="40"></label>' +
    '<label class="mm-field">Rank（体积随 rank 线性增长）<select class="mm-select" id="cf-rank">' + [64, 128, 256, 512, 1024].map((r) => '<option value="' + r + '" ' + (Number(f.rank) === r ? 'selected' : '') + '>' + r + ' · 约 ' + approxMB(r) + ' MB</option>').join('') + '</select></label></div>' +
    '<div class="mm-toggle-row"><span>初始化白模 v0（内置不乱答 / 自然记忆归属 / 防跑偏本能；关闭则为全 0 空白权重）</span><input class="mm-switch" type="checkbox" id="cf-bootstrap" ' + (f.bootstrap ? 'checked' : '') + '></div>' +
    '<div class="mm-row"><button class="mm-btn mm-btn-primary" data-act="submit-create" ' + (state.busy === 'create' ? 'disabled' : '') + '>创建并切换生效</button></div></div>';
}
function expertCard(ex) {
  const open = state.expanded === ex.id;
  const snaps = state.expertSnaps[ex.id] || ex.snapshots || [];
  const id = esc(ex.id);
  const drawer = open ? '<div class="mm-drawer"><div class="mm-kv">' +
    '<span>创建时间 <b>' + esc(ftime(ex.createdAt)) + '</b></span><span>专家目录 <b>' + esc(ex.dir) + '</b></span><span>累计睡眠 <b>' + esc(ex.sleepCount) + ' 次</b></span><span>最近睡眠 <b>' + esc(ftime(ex.lastSleepAt)) + '</b></span><span>记忆条数 <b>' + esc(ex.memoryCount) + '</b></span><span>待入脑 <b>' + esc(ex.pendingBrainCount) + '</b></span></div>' +
    '<strong>历史睡眠权重备份（' + snaps.length + '）</strong>' +
    (snaps.length === 0 ? '<div class="mm-empty">暂无权重备份</div>' : '<div class="mm-list">' + snaps.map((s) => '<div class="mm-item"><div class="mm-item-top"><div><strong>' + esc(s.version) + '</strong> <span class="mm-muted">· ' + esc(s.reason || 'train') + ' · ' + bytes(s.bytes) + ' · ' + esc(ftime(s.createdAt)) + '</span></div><div class="mm-row">' +
      '<button class="mm-btn mm-btn-sm" data-act="expert-rollback" data-id="' + id + '" data-version="' + esc(s.version) + '">回滚此版本</button>' +
      '<button class="mm-btn mm-btn-sm" data-act="expert-export" data-id="' + id + '" data-version="' + esc(s.version) + '">按命名规则导出</button></div></div></div>').join('') + '</div>') +
    '<div class="mm-row"><input class="mm-input" style="flex:1 1 240px" data-import="' + id + '" placeholder="导入 .safetensors 绝对路径到该专家…" value="' + esc(state.importPaths[ex.id] || '') + '">' +
    '<button class="mm-btn" data-act="expert-import" data-id="' + id + '">导入</button></div>' +
    '<div class="mm-row"><button class="mm-btn" data-act="expert-bootstrap" data-id="' + id + '">生成 / 加载白模 v0</button>' +
    '<button class="mm-btn mm-btn-danger" data-act="expert-reset" data-id="' + id + '">重置到白模 v0</button>' +
    '<button class="mm-btn mm-btn-danger" data-act="expert-delete" data-id="' + id + '">删除专家</button></div></div>' : '';
  return '<div class="mm-expert ' + (ex.active ? 'active' : '') + '"><div class="mm-expert-top"><div><div class="mm-expert-name">' + esc(ex.name) +
    (ex.active ? '<span class="mm-pill ok">当前使用中</span>' : '') + (ex.bootstrapPending ? '<span class="mm-pill warn">白模待训练</span>' : '') + '</div>' +
    '<div class="mm-meta"><span>Rank ' + esc(ex.rank) + '</span><span>' + (ex.initMode === 'bootstrap' ? '白模 v0' : ex.initMode === 'legacy' ? '既有数据（无损接管）' : '全 0 权重') + '</span><span>睡眠 ' + esc(ex.sleepCount) + ' 次</span><span>创建于 ' + esc(ftime(ex.createdAt)) + '</span><span>' + esc(ex.currentVersion || 'v0') + ' · ' + bytes(ex.sizeBytes) + '</span></div></div>' +
    '<div class="mm-row">' + (ex.active ? '' : '<button class="mm-btn mm-btn-primary" data-act="expert-activate" data-id="' + id + '" ' + (state.busy ? 'disabled' : '') + '>一键切换</button>') +
    '<button class="mm-btn" data-act="expert-toggle" data-id="' + id + '" aria-expanded="' + open + '">' + ico(open ? 'chevUp' : 'chevDown', 'chev-' + ex.id, 'mm-ico-sm') + ' ' + (open ? '收起详情' : '展开详情') + '</button></div></div>' + drawer + '</div>';
}
function pageExperts() {
  const data = state.experts || { experts: [], needsOnboarding: false };
  const showForm = data.needsOnboarding || state.createOpen;
  return '<div class="mm-page-head"><h1>记忆专家</h1><button class="mm-btn mm-btn-primary" data-act="' + (state.createOpen ? 'close-create' : 'open-create') + '">' + ico(state.createOpen ? 'close' : 'plus', 'create-btn', 'mm-ico-sm') + ' ' + (state.createOpen ? '取消' : '创建专家') + '</button></div>' +
    (data.needsOnboarding ? '<div class="mm-banner warn">还没有任何记忆专家。创建一个开始使用吧。</div>' : '') +
    (showForm ? createFormHtml(data.needsOnboarding) : '') +
    (data.experts.length === 0 ? (showForm ? '' : '<div class="mm-empty">暂无专家</div>') : data.experts.map(expertCard).join(''));
}
function pageLedger() {
  const ex = state.status?.activeExpert;
  const q = state.search.trim().toLowerCase();
  const list = state.memories.filter((m) => (state.activeTab === 'all' || m.category === state.activeTab) && (!q || String(m.summary || '').toLowerCase().includes(q) || String(m.detail || '').toLowerCase().includes(q)));
  const body = list.length === 0 ? '<div class="mm-empty">' + (state.memories.length === 0 ? '暂无记忆条目' : '没有匹配的记忆') + '</div>' : '<div class="mm-list">' + list.map((m) => {
    const w = Math.min(100, Math.max(8, Math.round((Number(m.strength || 1) / 3) * 100)));
    const id = esc(m.id);
    return '<div class="mm-item"><div class="mm-item-top"><div class="mm-item-title">' + esc(m.summary) + '</div><div class="mm-row">' +
      '<span class="mm-pill ' + (m.consolidated ? 'ok' : 'warn') + '">' + (m.consolidated ? '已入脑' : '海马体暂存') + '</span><span class="mm-pill">' + esc(m.category) + '</span>' +
      (m.status === 'pending' ? '<button class="mm-btn mm-btn-sm mm-btn-primary" data-act="confirm" data-id="' + id + '">确认内化</button><button class="mm-btn mm-btn-sm mm-btn-danger" data-act="reject" data-id="' + id + '">拒绝</button>' : '') +
      '<button class="mm-btn mm-btn-sm ' + (m.pinned ? 'mm-btn-active' : '') + '" data-act="pin" data-id="' + id + '" data-pinned="' + (m.pinned ? 1 : 0) + '">' + (m.pinned ? '取消固定' : '固定') + '</button>' +
      '<button class="mm-btn mm-btn-sm" data-act="open-edit" data-id="' + id + '">编辑</button><button class="mm-btn mm-btn-sm mm-btn-danger" data-act="forget" data-id="' + id + '">忘记</button></div></div>' +
      (m.detail ? '<div class="mm-item-detail">' + esc(m.detail) + '</div>' : '') +
      '<div class="mm-meta"><span>重要性 ' + esc(m.importance) + '/5</span><span>提及 ×' + esc(m.mentions) + '</span><span>强度 ' + Number(m.strength || 1).toFixed(2) + ' <span class="mm-strength-bar"><span class="mm-strength-fill" style="width:' + w + '%"></span></span></span><span>更新于 ' + esc(ftime(m.updatedAt)) + '</span></div></div>';
  }).join('') + '</div>';
  return '<div class="mm-page-head"><h1>' + esc(ex ? ex.name + '的记忆台账' : '记忆台账') + '</h1><div class="mm-row"><input class="mm-input" style="width:220px" id="ledger-search" placeholder="搜索摘要或详情…" value="' + esc(state.search) + '"><button class="mm-btn mm-btn-primary mm-btn-sm" data-act="open-add" ' + (ex ? '' : 'disabled') + '>+ 新增记忆</button></div></div>' +
    '<div class="mm-tabs">' + ['all', ...CATEGORIES].map((t) => '<button class="mm-tab ' + (state.activeTab === t ? 'active' : '') + '" data-tab="' + esc(t) + '">' + (t === 'all' ? '全部' : esc(t)) + '</button>').join('') + '</div>' +
    '<section class="mm-section">' + body + '</section>';
}
function sw(attr, checked, label) {
  return '<div class="mm-toggle-row"><span>' + label + '</span><input class="mm-switch" type="checkbox" ' + attr + ' ' + (checked ? 'checked' : '') + '></div>';
}
function sel(attr, value, options) {
  return '<select class="mm-select" ' + attr + '>' + options.map(([v, l]) => '<option value="' + v + '" ' + (value === v ? 'selected' : '') + '>' + l + '</option>').join('') + '</select>';
}
function pageSettings() {
  const d = state.draft || {}; const b = state.backupDraft || { dir: '', keep: 10, daily: true, namePattern: '' };
  const vars = ['{expert}', '{expertId}', '{version}', '{rank}', '{date}', '{time}', '{timestamp}'];
  const st = state.status || {};
  return '<div class="mm-page-head"><h1>设置</h1></div>' +
    '<section class="mm-section"><div class="mm-section-head"><h2 class="mm-section-title">网关与策略设置</h2><button class="mm-btn mm-btn-primary mm-btn-sm" data-act="save-config">保存设置</button></div>' +
    '<div class="mm-grid-3">' +
    '<label class="mm-field">写入模式' + sel('data-cfg="writeMode"', d.writeMode, [['auto', '自动写入'], ['mixed', '混合确认'], ['confirm', '全部待确认']]) + '</label>' +
    '<label class="mm-field">全局召回模式' + sel('data-cfg="recallMode"', d.recallMode, [['weight_only', '仅权重'], ['hybrid', '双轨混合'], ['context_fallback', '上下文回退']]) + '</label>' +
    '<label class="mm-field">睡眠期策略 sleepPolicy' + sel('data-cfg="sleepPolicy"', d.sleepPolicy, [['reject', '报错拒绝 (HTTP 503)'], ['wake', '中断唤醒'], ['queue', '排队等待']]) + '</label>' +
    '<label class="mm-field">采集策略 capturePolicy' + sel('data-cfg="capturePolicy"', d.capturePolicy, [['all', '全部采集'], ['chat_only', '仅常规聊天'], ['opt_in', '显式开启']]) + '</label>' +
    '<label class="mm-field">空闲触发（分钟）<input class="mm-input" type="number" min="1" max="1440" data-cfg="idleMinutes" value="' + esc(d.idleMinutes ?? 15) + '"></label>' +
    '<label class="mm-field">定时触发' + sel('data-cfg="scheduled"', d.scheduled, [['off', '关闭'], ['1h', '每 1 小时'], ['6h', '每 6 小时'], ['12h', '每 12 小时'], ['daily', '每天']]) + '</label></div>' +
    '<div class="mm-grid-2" style="margin-top:12px"><label class="mm-field">睡眠拒绝提示文案（503 error.message）<input class="mm-input" data-cfg="sleepRejectMessage" value="' + esc(d.sleepRejectMessage || '') + '"></label>' +
    '<div class="mm-grid-2"><label class="mm-field">排队超时 ms<input class="mm-input" type="number" min="1000" max="600000" data-cfg="sleepQueueTimeoutMs" value="' + esc(d.sleepQueueTimeoutMs ?? 120000) + '"></label>' +
    '<label class="mm-field">每日定时<input class="mm-input" type="time" data-cfg="scheduledTime" value="' + esc(d.scheduledTime || '03:00') + '"></label></div></div>' +
    sw('data-cfg="refineAgentTurns"', d.refineAgentTurns, '精炼超长代码/工具调用的 Agent 轮次内容（refineAgentTurns）') +
    sw('data-live="incognito"', st.incognito, '无痕模式（全局不采集）') + sw('data-live="paused"', st.paused, '暂停自动学习') + '</section>' +
    '<section class="mm-section"><div class="mm-section-head"><h2 class="mm-section-title">备份与命名规则</h2><div class="mm-row"><button class="mm-btn mm-btn-sm" data-act="save-backup">保存备份配置</button><button class="mm-btn mm-btn-sm mm-btn-primary" data-act="run-backup">立即备份</button></div></div>' +
    '<label class="mm-field">备份权重命名规则 backup.namePattern<input class="mm-input" id="name-pattern" value="' + esc(b.namePattern) + '"></label>' +
    '<div class="mm-row" style="margin:8px 0">' + vars.map((v) => '<button class="mm-chip" data-act="insert-var" data-var="' + v + '">' + v + '</button>').join('') + '</div>' +
    '<div class="mm-muted">实时预览：<code id="pattern-preview">' + esc(state.preview) + '</code></div>' +
    '<div class="mm-grid-3" style="margin-top:12px"><label class="mm-field">备份目录（空=专家 backups/）<input class="mm-input" data-bk="dir" value="' + esc(b.dir) + '"></label>' +
    '<label class="mm-field">保留份数<input class="mm-input" type="number" min="1" max="100" data-bk="keep" value="' + esc(b.keep) + '"></label>' +
    '<div class="mm-field">每日自动备份' + sw('data-bk="daily"', b.daily, '启用') + '</div></div>' +
    '<div class="mm-muted">上次备份：' + esc(state.backup?.lastBackupAt || '尚未备份') + '</div></section>' +
    '<section class="mm-section"><details><summary style="cursor:pointer;font-weight:600">高级诊断</summary>' +
    '<div class="mm-row" style="margin:10px 0"><input class="mm-input" style="max-width:340px" type="password" id="gw-token" placeholder="可选 MOEMEM_GATEWAY_TOKEN" value="' + esc(state.token) + '"><button class="mm-btn mm-btn-sm" data-act="save-token">应用令牌</button></div>' +
    '<div class="mm-muted">最近事件</div><pre class="mm-pre">' + esc(state.events.slice(0, 20).map((e) => ftime(e.at) + ' · ' + e.type + ' · ' + (e.detail ? JSON.stringify(e.detail) : '')).join('\n') || '暂无事件') + '</pre>' +
    '<div class="mm-muted">原始状态</div><pre class="mm-pre">' + esc(JSON.stringify(state.status || {}, null, 2)) + '</pre></details></section>';
}
function modalHtml() {
  const m = state.editModal;
  if (!m) return '';
  return '<div class="mm-modal-backdrop"><div class="mm-modal"><h3>' + (m.id ? '编辑记忆' : '新增记忆') + '</h3>' +
    '<label class="mm-field">摘要（必填）<input class="mm-input" id="m-summary" value="' + esc(m.summary) + '"></label>' +
    '<label class="mm-field">详情<textarea class="mm-textarea" id="m-detail">' + esc(m.detail) + '</textarea></label>' +
    '<label class="mm-field">分类<select class="mm-select" id="m-category">' + CATEGORIES.map((c) => '<option value="' + esc(c) + '" ' + (m.category === c ? 'selected' : '') + '>' + esc(c) + '</option>').join('') + '</select></label>' +
    '<div class="mm-row" style="justify-content:flex-end"><button class="mm-btn" data-act="close-modal">取消</button><button class="mm-btn mm-btn-primary" data-act="save-memory">保存</button></div></div></div>';
}
function render() {
  const root = document.getElementById('app');
  if (!root) return;
  if (state.loading && !state.status) {
    root.innerHTML = '<div class="mm-loading-screen">' + SPINNER + '<div>正在加载 MoEMem 网关状态…</div></div>';
    return;
  }
  const active = document.activeElement;
  const focusId = active && active.id ? active.id : null;
  const selStart = focusId && typeof active.selectionStart === 'number' ? active.selectionStart : null;
  const page = route();
  const body = { dashboard: pageDashboard, experts: pageExperts, ledger: pageLedger, settings: pageSettings }[page]();
  const errorBanner = state.error ? '<div class="mm-banner err"><span>错误：' + esc(state.error) + '</span><button class="mm-btn mm-btn-sm" data-act="retry">重试</button></div>' : '';
  const warn = state.status?.warning ? '<div class="mm-banner warn"><span>警告：' + esc(state.status.warning) + '</span></div>' : '';
  root.innerHTML = '<div class="mm-layout"><nav class="mm-nav" aria-label="主导航"><div class="mm-nav-brand">' + ico('brain', null) + '<span>MoEMem v4.1</span></div>' +
    PAGES.map((p) => '<a class="mm-nav-item ' + (p.id === page ? 'active' : '') + '" href="#' + p.id + '" title="' + p.label + '">' + ico(p.icon, null) + '<span>' + p.label + '</span></a>').join('') +
    '<div class="mm-nav-foot">127.0.0.1:8082</div></nav><main class="mm-main">' + errorBanner + warn + body + '</main></div>' +
    modalHtml() + (state.toast ? '<div class="mm-toast ' + (state.toast.isError ? 'err' : '') + '" role="status">' + esc(state.toast.message) + '</div>' : '');
  if (focusId) {
    const el = document.getElementById(focusId);
    if (el) { el.focus(); if (selStart !== null && el.setSelectionRange) try { el.setSelectionRange(selStart, selStart); } catch { /* ignore */ } }
  }
  applyMorphs();
}

/* ---------------- events ---------------- */
function readInput(el) { return el.type === 'checkbox' ? el.checked : (el.type === 'number' ? Number(el.value) : el.value); }
async function withExpert(id, fn, msg, key) {
  return runAction(key, async () => {
    if (state.experts?.activeExpertId !== id) await api('POST', '/experts/' + encodeURIComponent(id) + '/activate', {});
    return fn();
  }, msg);
}
async function loadSnaps(id) {
  try { state.expertSnaps[id] = (await api('GET', '/experts/' + encodeURIComponent(id) + '/snapshots')).items; } catch { /* ignore */ }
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
    if (el.id === 'cf-rank') state.createForm.rank = Number(el.value);
    if (el.id === 'cf-bootstrap') state.createForm.bootstrap = el.checked;
    if (el.dataset.cfg && state.draft) state.draft[el.dataset.cfg] = readInput(el);
    if (el.dataset.bk && state.backupDraft) state.backupDraft[el.dataset.bk] = readInput(el);
    if (el.dataset.live === 'incognito') await runAction('incognito', () => api('POST', '/actions/incognito', { incognito: el.checked }), el.checked ? '已开启无痕' : '已退出无痕');
    if (el.dataset.live === 'paused') await runAction('pause', () => api('POST', '/actions/pause', { paused: el.checked }), el.checked ? '已暂停自动学习' : '已恢复自动学习');
  });
  root.addEventListener('click', async (e) => {
    const tab = e.target.closest('[data-tab]');
    if (tab) { state.activeTab = tab.dataset.tab; render(); return; }
    const el = e.target.closest('[data-act]');
    if (!el) return;
    const act = el.dataset.act; const id = el.dataset.id; const ver = el.dataset.version;
    const eid = id ? encodeURIComponent(id) : '';
    switch (act) {
      case 'toggle-pending': state.pendingExpanded = !state.pendingExpanded; render(); return;
      case 'retry': await refreshAll(); return;
      case 'consolidate': await runAction('consolidate', () => api('POST', '/actions/consolidate', {}), '已触发记忆整理'); return;
      case 'incognito': await runAction('incognito', () => api('POST', '/actions/incognito', { incognito: !state.status?.incognito }), '无痕状态已切换'); return;
      case 'pause': await runAction('pause', () => api('POST', '/actions/pause', { paused: !state.status?.paused }), '学习状态已切换'); return;
      case 'cancel-job': await runAction('cancel', () => api('POST', '/actions/cancel', {}), '已发送取消信号'); return;
      case 'open-create': state.createOpen = true; render(); return;
      case 'close-create': state.createOpen = false; render(); return;
      case 'submit-create': {
        const f = state.createForm;
        if (!f.name.trim()) { showToast('请填写专家名字', true); return; }
        const res = await runAction('create', () => api('POST', '/experts', { name: f.name.trim(), rank: Number(f.rank), initMode: f.bootstrap ? 'bootstrap' : 'zero', activate: true }), '专家已创建并切换生效', { resetDrafts: true });
        if (res) { state.createOpen = false; state.createForm.name = ''; location.hash = '#dashboard'; render(); }
        return;
      }
      case 'expert-toggle':
        state.expanded = state.expanded === id ? null : id;
        if (state.expanded) await loadSnaps(id);
        render(); return;
      case 'expert-activate': await runAction('activate', () => api('POST', '/experts/' + eid + '/activate', {}), '已切换专家', { resetDrafts: true }); return;
      case 'expert-delete':
        if (!window.confirm('确定删除该专家及其全部记忆与权重备份吗？此操作不可撤销。')) return;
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
        await withExpert(id, () => api('POST', '/snapshots/import', { path: p }), '已导入到该专家', 'import'); await loadSnaps(id); render(); return;
      }
      case 'expert-bootstrap': await withExpert(id, () => api('POST', '/actions/bootstrap', {}), '白模 v0 已就绪', 'bootstrap'); await loadSnaps(id); render(); return;
      case 'expert-reset':
        if (!window.confirm('清空该专家的个人记忆并重置到白模 v0？')) return;
        await withExpert(id, () => api('POST', '/actions/reset-bootstrap', {}), '已重置到白模 v0', 'reset'); await loadSnaps(id); render(); return;
      case 'save-config': {
        const d = state.draft; if (!d) return;
        await runAction('config', () => api('POST', '/config', {
          writeMode: d.writeMode, recallMode: d.recallMode, sleepPolicy: d.sleepPolicy, sleepRejectMessage: d.sleepRejectMessage,
          sleepQueueTimeoutMs: Number(d.sleepQueueTimeoutMs), capturePolicy: d.capturePolicy, refineAgentTurns: Boolean(d.refineAgentTurns),
          frequency: { idleMinutes: Number(d.idleMinutes), scheduled: d.scheduled, scheduledTime: d.scheduledTime },
        }), '设置已保存', { resetDrafts: true }); return;
      }
      case 'save-backup': await runAction('backup', () => api('POST', '/backup', state.backupDraft), '备份设置已保存', { resetDrafts: true }); return;
      case 'run-backup': await runAction('backupRun', () => api('POST', '/backup', { ...state.backupDraft, action: 'run' }), '已立即备份', { resetDrafts: true }); return;
      case 'insert-var': {
        if (!state.backupDraft) return;
        const input = document.getElementById('name-pattern');
        const v = el.dataset.var; const cur = state.backupDraft.namePattern || '';
        const pos = input && typeof input.selectionStart === 'number' ? input.selectionStart : cur.length;
        state.backupDraft.namePattern = cur.slice(0, pos) + v + cur.slice(pos);
        updatePreview(); render(); return;
      }
      case 'save-token': {
        state.token = document.getElementById('gw-token')?.value?.trim() || '';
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
        const summary = document.getElementById('m-summary')?.value?.trim() || '';
        if (!summary) { showToast('摘要不能为空', true); return; }
        const payload = { summary, detail: document.getElementById('m-detail')?.value || '', category: document.getElementById('m-category')?.value || CATEGORIES[0] };
        if (state.editModal?.id) payload.id = state.editModal.id;
        state.editModal = null;
        await runAction('saveMem', () => api('POST', '/memories', payload), '记忆已保存'); return;
      }
      default:
    }
  });
  window.addEventListener('hashchange', () => render());
}

bind();
refreshAll();
setInterval(() => { if (!state.editModal && !document.activeElement?.matches?.('input,textarea,select')) refreshAll({ silent: true }); }, 8000);

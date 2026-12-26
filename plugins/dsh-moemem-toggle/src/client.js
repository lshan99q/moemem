/**
 * Ultra-thin DSH composer dock Popover for MoEMem v4.0 (spec §4.3).
 * ONLY 4 controls: 记忆专家开关, 无痕开关, 召回模式下拉, 打开管理面板 (8082/ui) 外链.
 */
const STORAGE_KEY = 'moemem.toggle.v1';
const DEFAULT_UI_URL = 'http://127.0.0.1:8082/ui';

function loadLocalState() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { useMemory: true, incognito: false, recallMode: 'gateway' };
    const obj = JSON.parse(raw);
    return {
      useMemory: typeof obj.useMemory === 'boolean' ? obj.useMemory : true,
      incognito: typeof obj.incognito === 'boolean' ? obj.incognito : false,
      recallMode: ['gateway', 'weight_only', 'hybrid', 'context_fallback', 'off'].includes(obj.recallMode) ? obj.recallMode : 'gateway',
    };
  } catch {
    return { useMemory: true, incognito: false, recallMode: 'gateway' };
  }
}

function saveLocalState(state) {
  try { window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); } catch { /* ignore */ }
}

async function syncHostState(state, sessionId) {
  try {
    await fetch('/api/moemem-toggle/state', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ ...state, sessionId: sessionId || undefined }),
    });
  } catch {
    // Best effort: local state remains authoritative in client.
  }
}

if (typeof globalThis !== 'undefined' && globalThis.__ModuleLoader__ && typeof globalThis.__ModuleLoader__.define === 'function') {
  globalThis.__ModuleLoader__.define({
    id: 'dsh-moemem-toggle/client',
    deps: ['react'],
    factory(React) {
      const { useState, useEffect, useRef } = React;
      const h = React.createElement;
      const NS = 'moememToggle';
      const ZH = {
        'dock.label': '记忆开关',
        'popover.title': 'MoEMem 快捷开关',
        'field.useMemory': '记忆专家',
        'field.incognito': '无痕模式（不采集）',
        'field.recallMode': '召回模式',
        'mode.gateway': '跟随网关',
        'mode.weight_only': '纯权重',
        'mode.hybrid': '双轨',
        'mode.context_fallback': '上下文兜底',
        'mode.off': '全关',
        'link.panel': '打开管理面板 (8082/ui) ↗',
      };
      const EN = {
        'dock.label': 'Memory',
        'popover.title': 'MoEMem Quick Toggle',
        'field.useMemory': 'Memory Expert',
        'field.incognito': 'Incognito (No Record)',
        'field.recallMode': 'Recall Mode',
        'mode.gateway': 'Follow Gateway',
        'mode.weight_only': 'Weight Only',
        'mode.hybrid': 'Hybrid',
        'mode.context_fallback': 'Context Fallback',
        'mode.off': 'Off',
        'link.panel': 'Open Admin Panel (8082/ui) ↗',
      };
      const CSS = [
        '.mmt-wrap{position:relative;display:inline-flex;align-items:center;}',
        '.mmt-btn{display:inline-flex;align-items:center;gap:6px;padding:4px 9px;border-radius:8px;border:1px solid rgba(128,128,128,.3);background:transparent;color:inherit;font-size:12px;cursor:pointer;}',
        '.mmt-dot{width:7px;height:7px;border-radius:50%;display:inline-block;}',
        '.mmt-pop{position:absolute;bottom:calc(100% + 8px);left:0;width:248px;padding:12px;border-radius:10px;border:1px solid rgba(128,128,128,.35);background:var(--bg-elevated,#181b24);color:var(--text-primary,#eef1f7);box-shadow:0 10px 28px rgba(0,0,0,.35);z-index:200;display:flex;flex-direction:column;gap:10px;font-size:12px;}',
        '.mmt-row{display:flex;align-items:center;justify-content:space-between;gap:8px;}',
        '.mmt-select{width:100%;padding:5px 7px;border-radius:6px;border:1px solid rgba(128,128,128,.35);background:rgba(128,128,128,.12);color:inherit;font-size:12px;}',
        '.mmt-link{display:block;text-align:center;padding:6px 8px;border-radius:7px;border:1px solid rgba(108,140,255,.45);color:#6c8cff;text-decoration:none;font-weight:600;}',
      ].join('');

      function ToggleDock(props) {
        const { t, sessionId } = props;
        const [open, setOpen] = useState(false);
        const [st, setSt] = useState(loadLocalState);
        const [uiUrl, setUiUrl] = useState(DEFAULT_UI_URL);
        const wrapRef = useRef(null);

        useEffect(() => {
          syncHostState(st, sessionId);
        }, [st, sessionId]);

        useEffect(() => {
          fetch('/api/moemem-toggle/state').then((r) => r.ok ? r.json() : null).then((d) => {
            if (d && typeof d.gatewayUrl === 'string' && d.gatewayUrl) {
              setUiUrl(d.gatewayUrl.replace(/\/+$/, '') + '/ui');
            }
          }).catch(() => {});
        }, []);

        useEffect(() => {
          if (!open) return undefined;
          const onDoc = (e) => { if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false); };
          document.addEventListener('mousedown', onDoc);
          return () => document.removeEventListener('mousedown', onDoc);
        }, [open]);

        const update = (patch) => {
          setSt((prev) => {
            const next = { ...prev, ...patch };
            saveLocalState(next);
            return next;
          });
        };

        const active = st.useMemory && st.recallMode !== 'off';
        const dotColor = st.incognito ? '#9aa3b8' : (active ? '#38c172' : '#f6ad55');

        return h('div', { className: 'mmt-wrap', ref: wrapRef },
          h('style', null, CSS),
          h('button', {
            type: 'button',
            className: 'mmt-btn',
            'aria-expanded': open,
            onClick: () => setOpen((v) => !v),
          },
            h('span', { className: 'mmt-dot', style: { background: dotColor } }),
            h('span', null, st.incognito ? 'MoEMem · 无痕' : (active ? 'MoEMem' : 'MoEMem · 关'))
          ),
          open ? h('div', { className: 'mmt-pop', role: 'dialog', 'aria-label': t('popover.title') },
            h('strong', null, t('popover.title')),
            h('label', { className: 'mmt-row' },
              h('span', null, t('field.useMemory')),
              h('input', { type: 'checkbox', checked: active, onChange: (e) => update({ useMemory: e.target.checked, ...(e.target.checked && st.recallMode === 'off' ? { recallMode: 'gateway' } : {}) }) })
            ),
            h('label', { className: 'mmt-row' },
              h('span', null, t('field.incognito')),
              h('input', { type: 'checkbox', checked: st.incognito, onChange: (e) => update({ incognito: e.target.checked }) })
            ),
            h('label', null,
              h('div', { style: { marginBottom: '4px' } }, t('field.recallMode')),
              h('select', { className: 'mmt-select', value: st.recallMode, onChange: (e) => update({ recallMode: e.target.value }) },
                ['gateway', 'weight_only', 'hybrid', 'context_fallback', 'off'].map((m) => h('option', { key: m, value: m }, t('mode.' + m)))
              )
            ),
            h('a', { className: 'mmt-link', href: uiUrl, target: '_blank', rel: 'noopener noreferrer' }, t('link.panel'))
          ) : null
        );
      }

      return {
        inject: ['slots', 'locale'],
        apply(ctx) {
          ctx.effect(() => ctx.locale.register(NS, { zh: ZH, en: EN }), 'moemem-toggle: locale');
          const t = ctx.locale.bind(NS);
          ctx.slots.inject('conversation.composer.dock', () => ctx.slots.register({
            name: 'conversation.composer.dock',
            id: 'moemem-toggle',
            order: 30,
          }, (props) => h(ToggleDock, Object.assign({}, props, { t }))));
        },
        __dicts: { zh: ZH, en: EN },
      };
    },
  });
}

export { STORAGE_KEY, DEFAULT_UI_URL, loadLocalState, saveLocalState };

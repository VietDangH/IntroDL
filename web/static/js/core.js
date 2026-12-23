/* Shared constants, formatting and the data layer (live API, or saved outputs when no server runs). */
window.App = {};
{
  const App = window.App;
  const study = window.STUDY;
  App.study = study;
  App.M = study.measurements;
  App.R = study.report;
  App.snapshot = window.SNAPSHOT || null;
  App.SEEDS = [17, 29, 43];
  App.LENGTHS = [128, 256, 384, 512];
  App.MATCHED = ['128', '256', '384', '512'];
  App.LAB = ['B', 'D'];
  App.ALL = [...App.MATCHED, ...App.LAB];
  App.COND = {A: '256', B: 'B', C: '512', D: 'D'};

  // One entry per scored policy. Colours are CSS variables so light and dark themes swap in one place.
  App.POLICIES = [
    {id: 'sinusoidal', label: 'Sinusoidal', family: 'sinusoidal', color: 'var(--sin)', dash: '', marker: 'circle', native: true,
     how: 'Fixed sine and cosine vectors added to the input'},
    {id: 'learned_absolute', label: 'Learned absolute', family: 'learned_absolute', color: 'var(--learned)', dash: '', marker: 'square', native: true,
     how: 'Trained 256-row table added to the input'},
    {id: 'grid', label: 'Learned grid', family: 'learned_absolute', color: 'var(--grid)', dash: '5 4', marker: 'triangle', native: false,
     how: 'Learned table interpolated to 512 rows, u = 255p/511'},
    {id: 'rope', label: 'RoPE', family: 'rope', color: 'var(--rope)', dash: '', marker: 'diamond', native: true,
     how: 'Queries and keys rotated by their positions'},
    {id: 'pi', label: 'RoPE + PI', family: 'rope', color: 'var(--pi)', dash: '5 4', marker: 'down', native: false,
     how: 'Same RoPE weights, positions divided by 2'},
    {id: 'ntk', label: 'RoPE + NTK', family: 'rope', color: 'var(--ntk)', dash: '5 4', marker: 'cross', native: false,
     how: 'Same RoPE weights, base raised to 10000·2^(64/62)'},
  ];
  App.P = Object.fromEntries(App.POLICIES.map(p => [p.id, p]));
  App.FAMILIES = {sinusoidal: 'sinusoidal checkpoints', learned_absolute: 'learned checkpoints', rope: 'RoPE checkpoints'};

  App.$ = id => document.getElementById(id);
  App.esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  App.mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  App.clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
  App.num = (x, d = 0) => x.toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d});
  App.signed = (x, d = 3) => (Math.abs(x) < 0.5 * 10 ** -d ? (0).toFixed(d) : (x > 0 ? '+' : '−') + Math.abs(x).toFixed(d));

  // Probability as HTML: 0.9998, 0.002405, 2.38×10⁻⁷
  App.fmtP = p => {
    if (!(p > 0)) return '0';
    if (p >= 1e-3) return p.toPrecision(4);
    const e = Math.floor(Math.log10(p));
    let m = p / 10 ** e;
    if (m >= 9.995) { m = 1; return `1.00×10<sup>${e + 1 < 0 ? '−' : ''}${Math.abs(e + 1)}</sup>`; }
    return `${m.toFixed(2)}×10<sup>${e < 0 ? '−' : ''}${Math.abs(e)}</sup>`;
  };
  App.fmtPText = p => (p >= 1e-3 ? p.toPrecision(4) : p.toExponential(2));

  // "2.7 times less likely" for a loss change of `delta` nats.
  App.ratio = delta => {
    if (Math.abs(delta) < 0.005) return 'about as likely';
    const f = Math.exp(Math.abs(delta)), sig = x => Number(x.toPrecision(3));
    const n = f < 1000 ? String(sig(f)) : f < 1e6 ? App.num(sig(f)) : f < 1e9 ? `${sig(f / 1e6)} million`
      : f < 1e12 ? `${sig(f / 1e9)} billion` : `about 10<sup>${Math.round(Math.log10(f))}</sup>`;
    return `${n} times ${delta > 0 ? 'less' : 'more'} likely`;
  };

  // A token as visible text: leading space shown as ␣, line breaks as ↵.
  App.tok = t => {
    if (t === '') return '<span class="sp">∅</span>';
    let html = App.esc(t).replace(/\n/g, '<span class="nl">↵</span>').replace(/\t/g, '<span class="nl">⇥</span>');
    if (t.startsWith(' ')) html = '<span class="sp">␣</span>' + html.slice(1);
    return html;
  };
  App.tokText = t => (t.startsWith(' ') ? '␣' + t.slice(1) : t).replace(/\n/g, '↵') || '∅';

  // Series key drawn like its line: colour, dash and marker.
  App.key = (p, w = 26) => {
    const m = App.marker(p.marker, w / 2, 7, 4);
    return `<svg width="${w}" height="14" viewBox="0 0 ${w} 14" aria-hidden="true"><line x1="1" x2="${w - 1}" y1="7" y2="7" stroke="${p.color}" stroke-width="2" stroke-dasharray="${p.dash}"/><path d="${m}" fill="${p.color}"/></svg>`;
  };
  App.marker = (shape, x, y, r) => {
    const f = n => n.toFixed(1);
    switch (shape) {
      case 'square': return `M${f(x - r)} ${f(y - r)}h${f(2 * r)}v${f(2 * r)}h${f(-2 * r)}z`;
      case 'triangle': return `M${f(x)} ${f(y - r * 1.15)}L${f(x + r * 1.1)} ${f(y + r * 0.85)}L${f(x - r * 1.1)} ${f(y + r * 0.85)}z`;
      case 'down': return `M${f(x)} ${f(y + r * 1.15)}L${f(x + r * 1.1)} ${f(y - r * 0.85)}L${f(x - r * 1.1)} ${f(y - r * 0.85)}z`;
      case 'diamond': return `M${f(x)} ${f(y - r * 1.3)}L${f(x + r * 1.3)} ${f(y)}L${f(x)} ${f(y + r * 1.3)}L${f(x - r * 1.3)} ${f(y)}z`;
      case 'cross': {
        const a = r * 0.45;
        return `M${f(x - a)} ${f(y - r)}h${f(2 * a)}v${f(r - a)}h${f(r - a)}v${f(2 * a)}h${f(a - r)}v${f(r - a)}h${f(-2 * a)}v${f(a - r)}h${f(a - r)}v${f(-2 * a)}h${f(r - a)}z`;
      }
      default: return `M${f(x - r)} ${f(y)}a${f(r)} ${f(r)} 0 1 0 ${f(2 * r)} 0a${f(r)} ${f(r)} 0 1 0 ${f(-2 * r)} 0`;
    }
  };

  // Diverging fill for a loss change: blue helped, red hurt, grey at zero; saturates at `full` nats.
  App.heat = (delta, full = 1) => {
    const t = App.clamp(Math.abs(delta) / full, 0, 1);
    const pct = Math.round(8 + 82 * Math.sqrt(t));
    const hue = delta > 0 ? 'var(--worse)' : 'var(--better)';
    return {bg: `color-mix(in oklab, ${hue} ${pct}%, var(--mid))`, hot: pct > 56};
  };

  // Accessible segmented controls: role=radio buttons inside one container.
  App.seg = (el, onChange) => {
    const buttons = [...el.querySelectorAll('button')];
    const set = (b, fire) => {
      buttons.forEach(x => { x.setAttribute('aria-checked', String(x === b)); x.tabIndex = x === b ? 0 : -1; });
      if (fire) onChange(b.dataset.v);
    };
    buttons.forEach((b, i) => {
      b.addEventListener('click', () => set(b, true));
      b.addEventListener('keydown', e => {
        const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
        if (!d) return;
        e.preventDefault();
        const n = buttons[(i + d + buttons.length) % buttons.length];
        n.focus(); set(n, true);
      });
    });
    const current = buttons.find(b => b.getAttribute('aria-checked') === 'true') || buttons[0];
    set(current, false);
    return {value: v => { const b = buttons.find(x => x.dataset.v === String(v)); if (b) set(b, false); }};
  };

  App.toast = msg => {
    const t = App.$('toast');
    t.textContent = msg; t.hidden = false;
    clearTimeout(App.toast.timer);
    App.toast.timer = setTimeout(() => { t.hidden = true; }, 4200);
  };

  // Call fn whenever the element's width changes (and once when observation starts).
  App.onResize = (el, fn) => {
    let width = 0;
    new ResizeObserver(() => { if (el.clientWidth && el.clientWidth !== width) { width = el.clientWidth; fn(); } }).observe(el);
  };
  App.width = (el, fallback) => Math.max(300, Math.round(el.clientWidth || fallback));

  // Run one renderer without letting its failure blank the rest of the page.
  App.safe = (name, fn) => {
    try { return fn(); } catch (error) { console.error(name, error); App.toast(`Could not draw ${name}: ${error.message}`); return null; }
  };

  // ------------------------------------------------------------- data layer
  const api = App.api = {mode: 'offline', status: null, reason: '', listeners: []};
  const timeout = (ms) => {
    const c = new AbortController();
    setTimeout(() => c.abort(), ms);
    return c.signal;
  };
  async function request(path, body, ms = 180000) {
    const init = body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {};
    const r = await fetch(path, {...init, signal: timeout(ms)});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.error || `${r.status} ${r.statusText}`);
    return data;
  }
  api.onChange = fn => api.listeners.push(fn);
  function setMode(mode, status, reason) {
    const changed = mode !== api.mode || (reason || '') !== api.reason;
    api.mode = mode; api.status = status || null; api.reason = reason || '';
    const chip = App.$('mode');
    chip.className = 'mode ' + mode;
    let text = 'Precomputed results only';
    if (mode === 'live') {
      const s = status;
      text = s.ready < s.total ? `Live · loading checkpoints ${s.ready}/${s.total}` : `Live · ${s.total} checkpoints · ${s.device.toUpperCase()}`;
    } else if (mode === 'starting') text = 'Live server starting';
    chip.querySelector('span').textContent = text;
    chip.title = mode === 'offline' ? (reason || 'No live server found. See "Run locally".') : '';
    if (changed) api.listeners.forEach(fn => fn(mode));
  }
  api.check = async () => {
    if (!/^https?:$/.test(location.protocol)) return setMode('offline', null, 'Opened as a file: start web/server.py for live inference');
    let s;
    try { s = await request('/api/status', null, 4000); } catch (e) { return setMode('offline', null, 'No live server responded'); }
    if (s.live) {
      setMode('live', s);
      if (s.ready < s.total && !Object.values(s.checkpoints).some(v => v === 'failed' || v === 'missing')) setTimeout(api.check, 2000);
    } else if (s.starting) {
      setMode('starting', s, s.reason);
      setTimeout(api.check, 1200);
    } else setMode('offline', s, s.reason);
  };
  api.saved = spec => (spec.kind === 'wikitext' && App.snapshot)
    ? App.snapshot.samples[`${spec.split}:${spec.article}:${spec.target}`] || null : null;
  api.sample = async spec => {
    if (api.mode === 'live') return {...await request('/api/sample', {sample: spec}), provenance: 'live'};
    const s = api.saved(spec);
    if (!s) throw new Error(api.mode === 'starting'
      ? 'The live server is still starting; try again in a moment.'
      : 'Without the live server only the report\'s case targets can be scored. Start web/server.py for any token or your own text.');
    return {...s.info, provenance: 'saved'};
  };
  api.score = async (spec, family, seed, conditions) => {
    if (api.mode === 'live') return {...await request('/api/score', {sample: spec, family, seed, conditions}), provenance: 'live'};
    const s = api.saved(spec);
    if (!s) throw new Error('No saved outputs for this sample');
    return {...s.scores[family], provenance: 'saved'};
  };
  api.articles = async split => (api.mode === 'live' ? (await request(`/api/articles?split=${encodeURIComponent(split)}`)).articles : null);
}

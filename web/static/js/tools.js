/* Feature 1: length extrapolation explorer. Feature 2: position shift and context intervention lab.
   Both views share one sample; scores arrive per model family and fill the views as they come. */
{
  const App = window.App;
  const {$, esc, P, POLICIES, MATCHED, LAB, COND} = App;
  const FAMS = ['sinusoidal', 'learned_absolute', 'rope'];
  const NPOL = {sinusoidal: 1, learned_absolute: 2, rope: 3};
  const RANK = {gain: 'largest gain', median: 'median', harm: 'largest harm'};
  const CONDS = ['A', 'B', 'C', 'D'];
  const NAME = {A: 'Suffix at 0–255', B: 'Suffix at 256–511', C: 'Authentic prefix + suffix', D: 'Unrelated prefix + suffix'};
  const CONTRASTS = [
    {a: 'B', b: 'A', key: 'BA', label: 'B − A', what: 'position shift'},
    {a: 'C', b: 'B', key: 'CB', label: 'C − B', what: 'authentic prefix'},
    {a: 'D', b: 'B', key: 'DB', label: 'D − B', what: 'unrelated prefix'},
    {a: 'C', b: 'D', key: 'CD', label: 'C − D', what: 'prefix content'},
  ];
  const S = App.S = {
    source: 'wiki', spec: null, info: null, scores: {}, prov: null, error: null,
    ctx: '512', cond: 'B', policy: 'sinusoidal', seed: 'all', matrix: 'live',
    req: 0, articles: {}, passes: 0, hidden: new Set(),
  };

  App.fmtNll = n => (n >= 0.001 ? n.toFixed(3) : n.toExponential(1).replace('e-', 'e−'));
  App.likely = d => (Math.abs(d) < 0.005 ? 'about as likely as' : App.ratio(d) + ' than');
  const cell = (pid, cond) => S.scores[P[pid].family]?.policies?.[pid]?.[cond];
  const okCell = (pid, cond) => { const c = cell(pid, cond); return c && c.status === 'ok' ? c : null; };
  const diff = (pid, a, b) => { const x = okCell(pid, a), y = okCell(pid, b); return x && y ? x.nll - y.nll : null; };
  const reason = c => (c.status === 'unsupported' ? `Not defined: ${c.reason}.` : `Unavailable: ${c.reason}.`);
  const plain = t => esc(t).replace(/\n/g, '<span class="nl">↵</span>\n');
  const PROV = {live: ['live', 'Live inference'], saved: ['saved', 'Precomputed · saved outputs'], pre: ['pre', 'Precomputed · study'], illus: ['illus', 'Illustration']};
  App.setProv = (el, kind, text) => { el.className = 'prov ' + PROV[kind][0]; el.textContent = text || PROV[kind][1]; };

  // ------------------------------------------------------------------ running
  function status(text, frac, error) {
    $('run-status').classList.toggle('error', !!error);
    $('run-text').textContent = text;
    $('run-bar').style.width = `${Math.round(100 * App.clamp(frac, 0, 1))}%`;
  }

  async function run(spec) {
    const id = ++S.req;
    Object.assign(S, {spec, info: null, scores: {}, error: null, passes: 0});
    status('Reading the sample…', 0.02);
    renderSample(); renderScores();
    let info;
    try { info = await App.api.sample(spec); } catch (e) { if (id === S.req) fail(e); return; }
    if (id !== S.req) return;
    S.info = info; S.prov = info.provenance;
    syncPicker();
    renderSample(); renderScores();
    const live = S.prov === 'live';
    const jobs = live ? [...FAMS.map(f => [f, MATCHED]), ...FAMS.map(f => [f, LAB])] : FAMS.map(f => [f, App.ALL]);
    const weight = ([f, c]) => NPOL[f] * c.length;
    const total = jobs.reduce((s, j) => s + weight(j), 0);
    const seed = S.seed === 'all' ? 'all' : Number(S.seed);
    const started = performance.now();
    let done = 0;
    for (const job of jobs) {
      const [family, conds] = job;
      if (live) status(`Running the ${App.FAMILIES[family]} (${seed === 'all' ? 'three seeds' : `seed ${seed}`}) on ${conds === LAB ? 'conditions B and D' : '128 to 512 tokens'}…`, (done + 0.1 * weight(job)) / total);
      let r;
      try { r = await App.api.score(spec, family, seed, conds); } catch (e) { if (id === S.req) fail(e); return; }
      if (id !== S.req) return;
      merge(r);
      done += weight(job);
      if (!r.cached) S.passes += r.passes || 0;
      renderScores();
    }
    const secs = (performance.now() - started) / 1000;
    const device = (App.api.status && App.api.status.device || 'cpu').toUpperCase();
    const who = seed === 'all' ? 'all nine checkpoints' : `the three seed-${seed} checkpoints`;
    status(live
      ? (S.passes ? `Scored with ${who}: ${App.num(S.passes)} forward passes in ${secs.toFixed(1)} s on ${device}.`
        : `Scored with ${who}; reused from earlier in this server session.`)
      : `Saved outputs of the nine checkpoints for this report case, generated ${App.snapshot.created} with the same engine. ${App.api.mode === 'starting' ? 'The live server is still loading; scores will refresh when it is ready.' : 'Start the server to score any token or your own text.'}`, 1);
  }
  App.run = run;

  function merge(r) {
    const fam = S.scores[r.family] || (S.scores[r.family] = {policies: {}, seeds: r.seeds});
    for (const [pid, conds] of Object.entries(r.policies)) Object.assign(fam.policies[pid] || (fam.policies[pid] = {}), conds);
  }

  function fail(e) {
    S.error = e.message;
    status(e.message, 1, true);
    renderSample(); renderScores();
  }

  function renderSample() {
    App.safe('the context view', renderContext);
    App.safe('the lab sample', renderLabSample);
    App.safe('the condition input', renderCondInput);
  }
  function renderScores() {
    App.safe('the policy cards', renderCards);
    App.safe('the token chart', renderTokenChart);
    App.safe('the matrix', renderMatrix);
    App.safe('the lab table', renderLabTable);
    App.safe('the lab predictions', renderLabPreds);
    App.safe('the contrasts', renderContrasts);
    App.safe('the explanation', renderExplain);
    App.safe('the labels', updateProv);
  }

  function updateProv() {
    const kind = S.prov === 'saved' ? 'saved' : 'live';
    App.setProv($('cards-prov'), kind);
    App.setProv($('matrix-prov'), S.matrix === 'study' ? 'pre' : kind);
    document.querySelectorAll('[data-prov]').forEach(el => App.setProv(el, kind,
      el.dataset.prov === 'tokens' ? (kind === 'live' ? 'Live · tokenizer' : 'Saved · tokenizer') : undefined));
  }

  // ------------------------------------------------------------------ explorer
  function renderContext() {
    const view = $('ctx-view'), ruler = $('ctx-ruler');
    const L = Number(S.ctx);
    $('cards-title').textContent = `Predictions with ${L} tokens of context`;
    if (!S.info) {
      view.innerHTML = `<span class="pending">${S.error ? esc(S.error) : 'Loading the sample…'}</span>`;
      ruler.innerHTML = '';
      return;
    }
    const info = S.info, W = info.window, n = W.length;
    const at = back => 100 * (1 - back / 512);
    let r = '<div class="track"></div>';
    if (info.history < 512) r += `<div class="gap" style="left:0;width:${at(info.history)}%" title="Before the start of the ${info.kind === 'custom' ? 'text' : 'article'}"></div>`;
    r += `<div class="seen" style="left:${at(Math.min(L, info.history))}%;right:0"></div>`;
    for (const b of [384, 256, 128]) r += `<div class="mark" style="left:${at(b)}%"></div>`;
    r += [512, 384, 256, 128].map(b => `<span class="lab${b === 512 ? ' l' : ''}${b === L ? ' on' : ''}" style="left:${at(b)}%">${b}${b === 512 ? ' back' : b === 256 ? ' · trained' : ''}</span>`).join('')
      + '<span class="lab r" style="left:100%">target</span>';
    ruler.innerHTML = r;
    ruler.setAttribute('aria-label', `The model reads the ${Math.min(L, info.history)} tokens before the target`);
    const short = info.history < L;
    $('ctx-sub').textContent = short
      ? `Only ${App.num(info.history)} tokens precede this target, so ${L} tokens of context do not exist for it. The boxed token is the target.`
      : `Highlighted: the ${L} tokens the model reads, at positions 0–${L - 1}. Boxed: the target.${App.api.mode === 'live' ? ' Click any token to predict that one instead.' : ''}`;
    const tokens = W.map(([, t], i) => {
      const back = n - i, inside = back <= L;
      return `<span class="tk ${inside ? 'in' + (i % 2 ? ' alt' : '') : 'out'}" data-i="${info.window_start + i}" title="${back} before the target${inside ? ` · position ${L - back}` : ' · not in the input'}">${plain(t)}</span>`;
    }).join('');
    const before = info.window_start > 0 ? `<span class="more-before">${App.num(info.window_start)} earlier tokens are not shown.</span>\n` : '';
    view.innerHTML = before + tokens + `<span class="tk tgt" title="Target, token ${App.num(info.target)}">${plain(info.target_token[1])}</span>`;
    view.scrollTop = view.scrollHeight;
  }

  function trow(t, p, hit, extra) {
    return `<div class="trow${hit ? ' hit' : ''}${extra ? ' more' : ''}"><span class="tok" title="${esc(App.tokText(t))}">${App.tok(t)}</span><span class="track"><i style="width:${Math.min(100, 100 * p).toFixed(2)}%"></i></span><span class="v">${App.fmtPText(p)}</span></div>`;
  }
  function topk(c, n = 5) {
    const target = S.info.target_token;
    const rows = c.top.slice(0, n);
    const hit = rows.some(([id]) => id === target[0]);
    return `<div class="topk">${rows.map(([id, t, p]) => trow(t, p, id === target[0])).join('')}${hit ? '' : trow(target[1], c.p, true, true)}</div>`;
  }
  function seedLine(c) {
    if (c.seeds) return `<p class="seeds">NLL by seed: ${Object.entries(c.seeds).map(([s, v]) => `${s} → ${App.fmtNll(v)}`).join(' · ')}</p>`;
    return S.seed === 'all' ? '' : `<p class="seeds">Seed ${S.seed} only</p>`;
  }

  function renderCards() {
    const L = S.ctx;
    $('cards').innerHTML = POLICIES.map(p => {
      const c = cell(p.id, L);
      let body;
      if (!c) body = `<div class="${S.error ? 'empty' : 'pending'}">${S.error ? esc(S.error) : 'Scoring…'}</div>`;
      else if (c.status !== 'ok') body = `<div class="empty">${esc(reason(c))}</div>`;
      else {
        const base = okCell(p.id, '256');
        let delta;
        if (L === '256') delta = '<span class="delta flat">Training length: the baseline</span>';
        else if (base) {
          const d = c.nll - base.nll;
          delta = `<span class="delta ${d > 0.005 ? 'up' : d < -0.005 ? 'down' : 'flat'}">${App.signed(d)} nats vs 256</span><p class="why">The target is ${App.likely(d)} with 256 tokens.</p>`;
        } else delta = `<span class="delta flat">No 256-token baseline</span>`;
        body = `<div class="stats"><div class="stat"><span>P(target)</span><b class="big">${App.fmtP(c.p)}</b></div><div class="stat"><span>NLL (nats)</span><b>${App.fmtNll(c.nll)}</b></div><div class="stat"><span>Rank</span><b>${App.num(c.rank)}</b></div></div>${delta}${topk(c)}${seedLine(c)}`;
      }
      return `<article class="pcard"><header><span class="pname">${App.key(p)}${p.label}</span><span class="tag">${p.native ? 'native' : 'inference policy'}</span></header>${body}</article>`;
    }).join('');
  }

  function renderTokenChart() {
    const series = POLICIES.map(p => ({...p, points: MATCHED.map(L => ({L, c: okCell(p.id, L)})).filter(o => o.c).map(({L, c}) => {
      const seeds = c.seeds ? Object.values(c.seeds) : null;
      return {x: Number(L), y: c.nll, lo: seeds ? Math.min(...seeds) : null, hi: seeds ? Math.max(...seeds) : null, c};
    })}));
    if (!$('tok-legend').childElementCount) App.legend($('tok-legend'), POLICIES, S.hidden, renderTokenChart);
    App.lineChart($('tok-chart'), {
      label: 'Target NLL by context length for each policy', series, xs: App.LENGTHS, hidden: S.hidden, height: 300,
      xLabel: 'Context length (tokens)', yLabel: 'NLL (nats)', ref: {x: 256, label: 'training length'}, yMin: 0,
      xFormat: v => v, yFormat: v => (Math.abs(v) < 1e-9 ? '0' : +v.toFixed(2)), head: x => `${x} tokens of context`,
      value: (s, p) => `${App.fmtNll(p.y)} <span class="u">p ${App.fmtPText(p.c.p)}</span>`, missing: 'not defined or not scored', endWidth: 120, bandOpacity: 0.07,
    });
    const rows = POLICIES.map(p => [`${App.key(p, 20)} ${p.label}`, ...MATCHED.map(L => {
      const c = cell(p.id, L);
      return !c ? '…' : c.status !== 'ok' ? '—' : `${App.fmtNll(c.nll)} (p ${App.fmtPText(c.p)})`;
    })]);
    $('tok-table').innerHTML = App.table(['Policy', ...MATCHED.map(L => `${L} tokens`)], rows, {num: [1, 2, 3, 4]});
  }

  function renderMatrix() {
    const study = S.matrix === 'study';
    const split = S.info && S.info.split === 'test' ? 'test' : 'validation';
    const M = App.M.matched[split];
    const mean = k => (M[k] ? App.mean(M[k]) : null);
    $('matrix-sub').textContent = study
      ? `Mean over the ${App.num(App.R.panels[split])} ${split === 'test' ? 'held-out test' : 'validation'} targets and three seeds: matched NLL at that length minus matched NLL at 256. Blue helped, red hurt.`
      : 'Each cell is this token’s NLL at that length minus its NLL at 256 under the same policy. Blue helped, red hurt.';
    const na = (L, why) => `<td class="cell na${L === S.ctx ? ' selcol' : ''}" title="${esc(why)}"><b>—</b><small>not defined</small></td>`;
    const head = `<tr><th>Policy</th>${MATCHED.map(L => `<th class="num${L === S.ctx ? ' selcol' : ''}">${L}${L === '256' ? ' (baseline)' : ''}</th>`).join('')}</tr>`;
    const body = POLICIES.map(p => `<tr><th scope="row"><span class="pname">${App.key(p, 22)}${p.label}</span></th>${MATCHED.map(L => {
      const sel = L === S.ctx ? ' selcol' : '';
      let nll, base;
      if (study) {
        nll = mean(`${p.id}/${L}`); base = mean(`${p.id}/256`);
        if (nll == null) return na(L, 'The learned table has rows only for positions 0–255');
      } else {
        const c = cell(p.id, L);
        if (!c) return `<td class="cell${sel}"><b>…</b><small>${S.error ? 'failed' : 'scoring'}</small></td>`;
        if (c.status !== 'ok') return na(L, reason(c));
        nll = c.nll;
        const b = okCell(p.id, '256');
        base = b ? b.nll : null;
      }
      if (L === '256') return `<td class="cell base${sel}" data-l="${L}" style="background:var(--well)"><b>${App.fmtNll(nll)}</b><small>NLL at 256</small></td>`;
      if (base == null) return `<td class="cell${sel}" data-l="${L}"><b>${App.fmtNll(nll)}</b><small>no baseline</small></td>`;
      const d = nll - base, h = App.heat(d);
      return `<td class="cell${h.hot ? ' hot' : ''}${sel}" data-l="${L}" style="background:${h.bg}" title="${p.label} at ${L} tokens: NLL ${App.fmtNll(nll)}, ${App.signed(d)} nats vs 256"><b>${App.signed(d)}</b><small>NLL ${App.fmtNll(nll)}</small></td>`;
    }).join('')}</tr>`).join('');
    $('matrix').innerHTML = `<table class="mx"><thead>${head}</thead><tbody>${body}</tbody></table>`;
    const stop = d => App.heat(d).bg;
    $('matrix-scale').innerHTML = `<span>−1 nat or less</span><span class="ramp" style="background:linear-gradient(90deg,${stop(-1)},${stop(-0.25)},${stop(0)},${stop(0.25)},${stop(1)})"></span><span>+1 nat or more</span>`;
  }

  // ------------------------------------------------------------------ lab
  function renderLabSample() {
    const el = $('lab-sample');
    if (!S.info) { el.innerHTML = `<span class="pending">${S.error ? esc(S.error) : 'Loading the sample…'}</span>`; return; }
    const i = S.info, d = i.donor;
    const where = i.kind === 'custom' ? `your text, token ${App.num(i.target)}` : `“${esc(i.title)}”, ${i.split} article ${i.article}, token ${App.num(i.target)}`;
    el.innerHTML = `<span>Target</span><span class="tgtbox">${App.tok(i.target_token[1])}</span><span>in ${where}.</span>`
      + `<span class="hint">Unrelated prefix P′: “${esc(d.title)}”, ${d.split} article ${d.article}, tokens ${App.num(d.start)}–${App.num(d.start + 255)}.</span>`
      + '<a class="btn small" href="#explorer">Choose another token</a>';
  }

  function renderCondDiagram() {
    const W = App.width($('cond-diagram'), 620), x0 = 40, x1 = W - 60, rowH = 40, top = 26;
    const narrow = x1 - x0 < 460;
    const X = p => x0 + (p / 512) * (x1 - x0);
    const seg = (row, from, kind) => {
      const y = top + row * rowH, w = X(from + 256) - X(from);
      const look = {S: ['var(--seg-s)', 'var(--accent)', narrow ? 'S' : 'Suffix S'], P: ['var(--seg-p)', 'var(--learned)', narrow ? 'P' : 'Authentic prefix P'], U: ['var(--seg-u)', 'var(--sin)', narrow ? 'P′' : 'Unrelated prefix P′']}[kind];
      if (!look) return `<rect x="${X(from) + 1}" y="${y + 1}" width="${w - 2}" height="${rowH - 12}" rx="6" fill="none" stroke="var(--line-strong)" stroke-dasharray="5 4"/><text class="muted" x="${X(from) + w / 2}" y="${y + rowH / 2 - 1}" text-anchor="middle">${narrow ? 'empty' : 'no tokens'}</text>`;
      return `<rect x="${X(from) + 1}" y="${y + 1}" width="${w - 2}" height="${rowH - 12}" rx="6" fill="${look[0]}" stroke="${look[1]}" stroke-width="1.5"/><text x="${X(from) + w / 2}" y="${y + rowH / 2 - 1}" text-anchor="middle">${look[2]}</text>`;
    };
    const layout = {A: ['S', null], B: [null, 'S'], C: ['P', 'S'], D: ['U', 'S']};
    const rows = CONDS.map((k, r) => {
      const y = top + r * rowH, [left, right] = layout[k];
      const end = k === 'A' ? 256 : 512;
      const sel = k === S.cond;
      return `<g class="row" data-v="${k}">${sel ? `<rect x="2" y="${y - 4}" width="${W - 4}" height="${rowH - 4}" rx="9" fill="var(--well)" stroke="var(--ink)" stroke-width="1.5"/>` : `<rect x="2" y="${y - 4}" width="${W - 4}" height="${rowH - 4}" fill="transparent"/>`}
        <text x="18" y="${y + rowH / 2 - 1}" text-anchor="middle" font-weight="800" font-size="16">${k}</text>
        ${seg(r, 0, left)}${seg(r, 256, right)}
        <path d="M${X(end) + 3} ${y + 13}h14" stroke="var(--ink)" stroke-width="1.5"/><path d="M${X(end) + 17} ${y + 9}l6 4-6 4z" fill="var(--ink)"/>
        <text x="${X(end) + 27}" y="${y + rowH / 2 - 1}" font-style="italic">x<tspan baseline-shift="sub" font-size="10">t</tspan></text></g>`;
    }).join('');
    const axisY = top + 4 * rowH + 2;
    const ticks = [[0, '0'], [256, '256'], [512, '511']].map(([p, t], i) => `<line x1="${X(p)}" x2="${X(p)}" y1="${axisY - 6}" y2="${axisY}" stroke="var(--line-strong)"/><text class="muted" x="${i === 2 ? X(p) - 2 : X(p)}" y="${axisY + 14}" text-anchor="${i === 2 ? 'end' : i ? 'middle' : 'start'}">${t}</text>`).join('');
    $('cond-diagram').innerHTML = `<svg viewBox="0 0 ${W} ${axisY + 22}" role="img" aria-label="Diagram of the four conditions; condition ${S.cond} is selected">
      <text class="muted" x="${X(128)}" y="14" text-anchor="middle">Positions 0–255</text><text class="muted" x="${X(384)}" y="14" text-anchor="middle">Positions 256–511</text>
      ${rows}<line x1="${x0}" x2="${x1}" y1="${axisY}" y2="${axisY}" stroke="var(--line-strong)"/>${ticks}</svg>`;
  }

  function tokenRun(tokens, start) {
    return tokens.map(([, t], i) => `${(start + i) % 64 === 0 ? `<span class="pidx">${start + i}</span>` : ''}${plain(t)}`).join('');
  }

  function renderCondInput() {
    const k = S.cond, el = $('cond-input');
    $('cond-input-title').textContent = `Input under condition ${k}`;
    if (!S.info) { el.innerHTML = `<p class="pending">${S.error ? esc(S.error) : 'Loading the sample…'}</p>`; return; }
    const info = S.info, h = info.history;
    if (h < 256) { el.innerHTML = `<div class="empty">Only ${h} tokens precede this target. Every condition needs the full 256-token suffix S, so the lab cannot run on it. Choose a later token.</div>`; return; }
    const W = info.window, suffix = W.slice(-256), prefix = W.length >= 512 ? W.slice(0, 256) : null, donor = info.donor;
    const of = info.kind === 'custom' ? 'your text' : 'the same article';
    const S_ = start => ({cls: 's', name: 'shared suffix S', toks: suffix, start, src: `Tokens ${App.num(info.target - 256)}–${App.num(info.target - 1)} of ${of}, the 256 just before the target. Small labels are position indices.`, after: true});
    const empty = text => ({cls: 'e', text});
    const halves = {
      A: [S_(0), empty('No tokens. The input ends at position 255.')],
      B: [empty('No tokens and no padding: the suffix simply starts at position 256, so attention sees the same keys as in A.'), S_(256)],
      C: [prefix ? {cls: 'p', name: 'authentic prefix P', toks: prefix, start: 0, src: `Tokens ${App.num(info.target - 512)}–${App.num(info.target - 257)} of ${of}, the 256 that really precede S.`}
        : empty(`Unavailable: only ${App.num(h)} tokens precede the target, so there is no full 256-token authentic prefix.`), S_(256)],
      D: [{cls: 'u', name: 'unrelated prefix P′', toks: donor.tokens, start: 0, src: `“${esc(donor.title)}”, ${donor.split} article ${donor.article}, tokens ${App.num(donor.start)}–${App.num(donor.start + 255)}.`}, S_(256)],
    }[k];
    el.innerHTML = halves.map((half, i) => {
      const range = i ? 'Positions 256–511' : 'Positions 0–255';
      if (half.cls === 'e') return `<div class="half"><h4>${range}<span>empty</span></h4><div class="box e">${half.text}</div></div>`;
      return `<div class="half"><h4>${range}<span>${half.name}</span></h4><div class="box ${half.cls}"${half.after ? ' data-end' : ''}>${tokenRun(half.toks, half.start)}</div><p class="src">${half.src}</p>${half.after ? `<p class="after">then predicts <span class="tgtbox">${App.tok(info.target_token[1])}</span></p>` : ''}</div>`;
    }).join('');
    el.querySelectorAll('[data-end]').forEach(b => { b.scrollTop = b.scrollHeight; });
  }

  function renderLabTable() {
    const head = `<tr><th>Policy</th>${CONDS.map(k => `<th class="num${k === S.cond ? ' selc' : ''}">${k}</th>`).join('')}${CONTRASTS.map(c => `<th class="num">${c.label}<br><small>${c.what}</small></th>`).join('')}</tr>`;
    const body = POLICIES.map(p => {
      const conds = CONDS.map(k => {
        const c = cell(p.id, COND[k]), sel = k === S.cond ? ' selc' : '';
        if (!c) return `<td class="c${sel}">${S.error ? '—' : '…'}</td>`;
        if (c.status !== 'ok') return `<td class="na${sel}" title="${esc(reason(c))}">—</td>`;
        return `<td class="c${sel}">${App.fmtNll(c.nll)}</td>`;
      }).join('');
      const cons = CONTRASTS.map(c => {
        const d = diff(p.id, COND[c.a], COND[c.b]);
        if (d == null) return `<td class="na">${cell(p.id, COND[c.a]) && cell(p.id, COND[c.b]) || S.error ? '—' : '…'}</td>`;
        const h = App.heat(d);
        return `<td class="c${h.hot ? ' hot' : ''}" style="background:${h.bg}">${App.signed(d)}</td>`;
      }).join('');
      return `<tr data-p="${p.id}" class="${p.id === S.policy ? 'sel' : ''}" title="Show ${p.label} below"><th scope="row"><span class="pname">${App.key(p, 22)}${p.label}</span></th>${conds}${cons}</tr>`;
    }).join('');
    $('lab-table').innerHTML = `<table class="lt stack"><thead>${head}</thead><tbody>${body}</tbody></table>`;
  }

  function renderLabPreds() {
    const p = P[S.policy];
    $('lab-preds-title').textContent = `${p.label}: predictions under each condition`;
    $('lab-preds').innerHTML = CONDS.map(k => {
      const c = cell(p.id, COND[k]);
      let body;
      if (!c) body = `<p class="pending">${S.error ? esc(S.error) : 'Scoring…'}</p>`;
      else if (c.status !== 'ok') body = `<div class="empty">${esc(reason(c))}</div>`;
      else {
        const a = okCell(p.id, '256'), d = k !== 'A' && a ? c.nll - a.nll : null;
        body = `<div class="line"><span>P(target)</span><b>${App.fmtP(c.p)}</b></div><div class="line"><span>NLL</span><b>${App.fmtNll(c.nll)}</b></div><div class="line"><span>Rank</span><b>${App.num(c.rank)}</b></div>${d == null ? '<div class="line"><span>vs A</span><b>reference</b></div>' : `<div class="line"><span>vs A</span><b class="delta ${d > 0.005 ? 'up' : d < -0.005 ? 'down' : 'flat'}">${App.signed(d)}</b></div>`}${topk(c)}`;
      }
      return `<div class="ccol${k === S.cond ? ' sel' : ''}"><h4><b>${k}</b>${NAME[k]}</h4>${body}</div>`;
    }).join('');
  }

  function bars(rows, M, fmt) {
    const X = v => 50 + 50 * App.clamp(v / M, -1, 1);
    return rows.map(r => {
      const label = `<span>${r.label}<small>${r.what}</small></span>`;
      if (r.v == null) return `<div class="row${r.total ? ' total' : ''}">${label}<span class="tr"><span class="zero" style="left:50%"></span></span><span class="v muted">${r.na || '—'}</span></div>`;
      const a = X(Math.min(0, r.v)), b = X(Math.max(0, r.v));
      const ci = r.lo != null ? `<span class="ci" style="left:${X(r.lo)}%;width:${Math.max(0.3, X(r.hi) - X(r.lo))}%"></span>` : '';
      const radius = r.v >= 0 ? '0 4px 4px 0' : '4px 0 0 4px';
      return `<div class="row${r.total ? ' total' : ''}" title="${r.title || ''}">${label}<span class="tr"><span class="zero" style="left:50%"></span><span class="b" style="left:${a}%;width:${Math.max(0.4, b - a)}%;background:${r.v > 0 ? 'var(--worse)' : 'var(--better)'};border-radius:${radius}"></span>${ci}</span><span class="v">${fmt(r.v)}</span></div>`;
    }).join('') + `<div class="axis"><span>−${M}</span><span>0</span><span>+${M}</span></div>`;
  }
  const niceMax = v => { const c = [0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 15, 20, 25, 30, 50]; return c.find(x => x >= v) || Math.ceil(v); };

  function renderContrasts() {
    const p = P[S.policy];
    const live = [...CONTRASTS, {a: 'C', b: 'A', key: 'CA', label: 'C − A', what: 'total, 256 → 512', total: true}].map(c => ({...c, v: diff(p.id, COND[c.a], COND[c.b])}));
    const eff = App.M.effects[p.id] || {};
    const study = live.map(c => {
      const e = eff[c.key];
      return e ? {...c, v: e.mean, lo: e.article_ci95[0], hi: e.article_ci95[1], title: `95% article interval ${App.signed(e.article_ci95[0])} to ${App.signed(e.article_ci95[1])}; seed SD ${e.sd.toFixed(3)}`} : {...c, v: null, na: 'not run'};
    });
    const lm = niceMax(Math.max(0.05, ...live.filter(r => r.v != null).map(r => Math.abs(r.v))));
    const anyStudy = study.some(r => r.v != null);
    const sm = niceMax(Math.max(0.05, ...study.filter(r => r.v != null).flatMap(r => [Math.abs(r.lo), Math.abs(r.hi)])));
    const kind = S.prov === 'saved' ? 'saved' : 'live';
    const liveBody = live.some(r => r.v != null) ? bars(live, lm, v => App.signed(v))
      : `<div class="empty">${p.id === 'learned_absolute' ? 'The native learned table has no rows for positions 256–511, so B, C and D cannot be computed.' : S.error ? esc(S.error) : 'Waiting for scores…'}</div>`;
    let studyBody;
    if (anyStudy) studyBody = bars(study, sm, v => App.signed(v));
    else if (p.id === 'learned_absolute') studyBody = '<div class="empty">Not measured: the report applies the interventions to sinusoidal and RoPE only, because the native learned table cannot represent condition B.</div>';
    else studyBody = `<div class="empty">Not measured: the report's intervention study covers sinusoidal and native RoPE. ${p.label} appears only in the matched evaluation, so the numbers on the left have no study average to compare with.</div>`;
    $('lab-contrasts').innerHTML = `<div class="dv"><h4>This token · ${p.label} <span class="prov ${PROV[kind][0]}">${PROV[kind][1]}</span></h4>${liveBody}</div>`
      + `<div class="dv"><h4>Study average · ${p.label} <span class="prov pre">Precomputed · study</span></h4>${anyStudy ? `<p class="sub">Mean over 1,712 validation targets and three seeds, nats; whiskers are 95% article intervals.${p.id === 'grid' ? ' The report measured only the total for the grid.' : ''}</p>` : ''}${studyBody}</div>`;
  }

  function renderExplain() {
    const el = $('lab-explain');
    if (!S.info) { el.innerHTML = ''; return; }
    const p = P[S.policy], k = S.cond, info = S.info;
    const d = (a, b) => diff(p.id, COND[a], COND[b]);
    const n = v => (v == null ? '…' : App.signed(v));
    const ba = d('B', 'A'), cb = d('C', 'B'), db = d('D', 'B'), cd = d('C', 'D'), ca = d('C', 'A');
    const E = App.M.effects;
    const what = {
      A: 'Condition A is the ordinary 256-token input: the suffix S sits at positions 0–255, exactly as in training.',
      B: 'Condition B feeds the same 256 tokens at positions 256–511 with nothing in front of them. Attention sees exactly the same keys as in A; only the position indices change.',
      C: 'Condition C is the ordinary 512-token input: the 256 tokens that really precede S fill positions 0–255.',
      D: `Condition D puts 256 tokens from another article, “${esc(info.donor.title)}”, in front of the same suffix. ${info.kind === 'custom' ? 'For your text the span comes from the validation split, with a seed derived from the text.' : 'The span is the one the study drew for this target, with the same fixed seed.'}`,
    }[k];
    const out = [`<p><b>What condition ${k} tests.</b> ${what}</p>`];
    const shift = ba == null ? '' : ` For this token B − A = ${n(ba)} nats${Math.abs(ba) >= 0.005 ? `: the target is ${App.ratio(ba)} at positions 256–511 than at 0–255` : ''}.`;
    if (p.id === 'learned_absolute') {
      out.push('<p><b>Why nothing can be compared.</b> The native learned table has trained rows only for positions 0–255, so it cannot place a token at 256–511: B, C and D are undefined. This is why the report applies the interventions to sinusoidal and RoPE only. Choose <i>Learned grid</i> to see the same weights with interpolated positions.</p>');
    } else if (p.id === 'sinusoidal') {
      out.push(`<p><b>Position shift.</b> Sinusoidal vectors exist for every position, but the network never saw those for positions 256–511 next to token content during training.${shift} On average the shift alone raises the loss by ${E.sinusoidal.BA.mean.toFixed(3)} nats, more than the whole 256 → 512 change (${App.signed(E.sinusoidal.CA.mean)}).</p>`);
      out.push(`<p><b>Earlier text.</b> Adding the authentic prefix changes the loss by ${n(cb)} here (C − B), for a total of ${n(ca)} from A to C. On average the prefix recovers part of the shift (C − B = ${App.signed(E.sinusoidal.CB.mean)}). Authentic text beats unrelated text by ${(-E.sinusoidal.CD.mean).toFixed(3)} nats on average (C − D; ${n(cd)} here), while unrelated text has no clear average effect (D − B = ${App.signed(E.sinusoidal.DB.mean)}, interval ${App.signed(E.sinusoidal.DB.article_ci95[0])} to ${App.signed(E.sinusoidal.DB.article_ci95[1])}).</p>`);
    } else if (p.family === 'rope') {
      const zero = ba != null && Math.abs(ba) < 1e-4;
      const name = p.id === 'rope' ? 'RoPE' : p.label;
      out.push(`<p><b>Position shift.</b> ${p.id === 'rope' ? 'RoPE rotates each query and key by its position, so an attention score depends only on the distance between them.' : `${name} changes RoPE’s rotation angles but keeps every angle a function of position, so scores still depend only on query–key distance.`} Moving all 256 tokens by 256 positions changes no distance.${ba == null ? '' : ` For this token B − A = ${n(ba)} nats${zero ? ', zero up to floating-point rounding' : ''}.`}${p.id === 'rope' ? ' The study found |B − A| below 10<sup>−6</sup> nats.' : ''}</p>`);
      out.push(`<p><b>Earlier text.</b> So everything that changes at 512 tokens comes from the prefix. Here the authentic prefix changes the loss by ${n(cb)} (C − B) and the unrelated one by ${n(db)} (D − B); C − D = ${n(cd)}.${p.id === 'rope' ? ` On average both prefixes hurt, by ${App.signed(E.rope.CB.mean)} and ${App.signed(E.rope.DB.mean)} nats. Authentic text still beats unrelated text by ${(-E.rope.CD.mean).toFixed(3)} nats, so the model uses the prefix’s content, but of the four conditions it predicts best, on average, from the suffix alone.` : ''}</p>`);
      if (p.id === 'pi') out.push(`<p><b>About PI.</b> Dividing positions by two maps distances up to 511 onto at most 255.5, but it also halves every angle at short contexts: on validation it raised 256-token NLL by ${App.R.selection.pi_cost_256.toFixed(3)} nats. The report did not run the four conditions with PI, so there is no study average for these contrasts.</p>`);
      if (p.id === 'ntk') out.push(`<p><b>About NTK.</b> Raising the base keeps the fastest rotary pair and slows the slowest by up to two times, so the largest angles reached at 512 stay closer to those seen in training. On test it cost ${App.signed(App.R.ntk_vs_rope_256.mean, 4)} nats at 256 and recovered ${(-App.R.ntk_vs_rope_512.mean).toFixed(3)} nats at 512 against native RoPE. The report did not run the four conditions with NTK.</p>`);
    } else if (p.id === 'grid') {
      out.push(`<p><b>Interpolated rows.</b> The learned grid maps position p to row u<sub>p</sub> = 255p/511 and blends the two nearest rows, so every input uses interpolated rows: in A the suffix reads rows 0–127.25, in B rows 127.75–255.${shift}</p>`);
      out.push(`<p><b>Earlier text.</b> The authentic prefix changes the loss by ${n(cb)} (C − B), the unrelated one by ${n(db)} (D − B), and the total from A to C is ${n(ca)}. The report measured only that total for the grid: ${App.signed(E.grid.CA.mean)} nats on validation (interval ${App.signed(E.grid.CA.article_ci95[0])} to ${App.signed(E.grid.CA.article_ci95[1])}).</p>`);
    }
    if (p.id !== 'learned_absolute') out.push('<p class="note">Any prefix, authentic or not, also adds 256 keys that compete for attention, changes the softmax normalization and creates query–key distances above 255, which never occurred in training. The four conditions do not separate these three effects. One token is a noisy sample: compare it with the study average.</p>');
    el.innerHTML = out.join('');
  }

  // ------------------------------------------------------------------ picker
  async function loadArticles(split) {
    if (S.articles[split]) return S.articles[split];
    if (App.api.mode !== 'live') return null;
    const list = await App.api.articles(split);
    list.forEach(a => a.panel.sort((x, y) => x - y));
    S.articles[split] = list;
    return list;
  }
  const savedCases = split => Object.values(App.snapshot ? App.snapshot.samples : {}).map(s => s.info).filter(i => i.split === split);

  function fillArticles(split, selected) {
    const sel = $('article'), list = S.articles[split];
    if (list) sel.innerHTML = list.map(a => `<option value="${a.id}">${a.id} · ${esc(a.title)} · ${App.num(a.tokens)} tokens</option>`).join('');
    else {
      const uniq = [...new Map(savedCases(split).map(i => [i.article, i])).values()].sort((a, b) => a.article - b.article);
      sel.innerHTML = uniq.map(i => `<option value="${i.article}">${i.article} · ${esc(i.title)}</option>`).join('') || '<option value="">No saved samples for this split</option>';
    }
    if (selected != null) sel.value = String(selected);
  }

  function syncPicker() {
    const i = S.info;
    document.querySelectorAll('#presets .chip').forEach(c => c.setAttribute('aria-pressed', String(i.kind === 'wikitext' && c.dataset.key === i.key)));
    if (i.kind !== 'wikitext') {
      $('custom-count').textContent = `${App.num(i.length)} tokens. The target is token ${App.num(i.target)}${i.target === i.length - 1 ? ', the last one' : ''}. Click any token in the context to predict it instead.`;
      return;
    }
    $('split').value = i.split;
    const sel = $('article');
    if (!sel.querySelector(`option[value="${i.article}"]`) || sel.dataset.split !== i.split) { fillArticles(i.split, i.article); sel.dataset.split = i.split; }
    sel.value = String(i.article);
    $('target').value = i.target;
    $('target').max = i.length - 1;
  }

  const wiki = (split, article, target) => ({kind: 'wikitext', split, article, target});
  const needLive = what => { App.toast(`${what} needs the live server. See “Run it locally”.`); return false; };

  function articleEntry() {
    const list = S.articles[$('split').value];
    return list ? list.find(a => a.id === Number($('article').value)) : null;
  }

  function step(dir) {
    if (App.api.mode !== 'live') return needLive('Browsing the panel');
    const a = articleEntry(), t = Number($('target').value);
    if (!a || !a.panel.length) return App.toast('This article has no matched-panel targets');
    const next = dir > 0 ? a.panel.find(x => x > t) : [...a.panel].reverse().find(x => x < t);
    if (next == null) return App.toast(`This is the ${dir > 0 ? 'last' : 'first'} panel target in this article`);
    run(wiki($('split').value, a.id, next));
  }

  function setSource(src) {
    S.source = src;
    $('src-wiki').setAttribute('aria-selected', String(src === 'wiki'));
    $('src-custom').setAttribute('aria-selected', String(src === 'custom'));
    $('wiki-controls').hidden = src !== 'wiki';
    $('custom-controls').hidden = src !== 'custom';
    const box = $('custom-text');
    if (src === 'custom' && !box.value && S.info) {
      box.value = S.info.window.map(([, t]) => t).join('') + S.info.target_token[1];
      countText();
    }
  }
  function countText() {
    const n = $('custom-text').value.length;
    $('custom-count').textContent = `${App.num(n)} of 20,000 characters. The last token is the target; after scoring, click any token in the context to predict that one instead.`;
  }

  function updateControls() {
    const live = App.api.mode === 'live';
    $('target').disabled = !live;
    $('seed').disabled = !live;
    if (!live) { $('seed').value = 'all'; S.seed = 'all'; }
    for (const id of ['target', 'prev-target', 'next-target', 'seed', 'custom-run']) $(id).title = live ? $(id).dataset.title : 'Needs the live server';
    $('random-target').textContent = live ? 'Random panel target' : 'Random report case';
    const note = $('offline-note');
    note.hidden = live;
    note.innerHTML = App.api.mode === 'starting'
      ? 'The live server is loading PyTorch, the corpus and the checkpoints. Until then the nine report cases below show saved outputs.'
      : `No live server is connected${App.api.reason ? ` (${esc(App.api.reason)})` : ''}. The nine report cases below show saved outputs of the real checkpoints; any other token, the seed choice and your own text need <code>python web/server.py</code>.`;
  }

  App.tools = {
    init() {
      // presets
      $('presets').innerHTML = App.study.cases.map(c => {
        const key = `validation:${c.article}:${c.target}`;
        return `<button type="button" class="chip" data-key="${key}" aria-pressed="false">${App.key(P[c.policy], 20)}${P[c.policy].label}: ${RANK[c.rank]} <code>${App.tok(c.token)}</code></button>`;
      }).join('');
      $('presets').addEventListener('click', e => {
        const b = e.target.closest('.chip');
        if (!b) return;
        const [split, article, target] = b.dataset.key.split(':');
        setSource('wiki');
        run(wiki(split, Number(article), Number(target)));
      });
      for (const id of ['target', 'prev-target', 'next-target', 'seed', 'custom-run']) $(id).dataset.title = $(id).title || '';
      fillArticles('validation', 13);
      $('article').dataset.split = 'validation';

      $('src-wiki').addEventListener('click', () => setSource('wiki'));
      $('src-custom').addEventListener('click', () => setSource('custom'));
      $('custom-text').addEventListener('input', countText);
      $('custom-run').addEventListener('click', () => {
        const text = $('custom-text').value;
        if (!text.trim()) return App.toast('Enter some text first');
        if (App.api.mode !== 'live') return needLive('Scoring your own text');
        run({kind: 'custom', text, target: null});
      });
      $('split').addEventListener('change', async () => {
        const split = $('split').value;
        if (App.api.mode !== 'live') {
          const cases = savedCases(split);
          if (!cases.length) { $('split').value = S.info ? S.info.split : 'validation'; return needLive('The test split'); }
        }
        const list = await loadArticles(split).catch(e => { App.toast(e.message); return null; });
        fillArticles(split); $('article').dataset.split = split;
        if (list) { const a = list.find(x => x.panel.length) || list[0]; $('article').value = String(a.id); run(wiki(split, a.id, a.panel[0] ?? Math.min(512, a.tokens - 1))); }
        else { const c = savedCases(split)[0]; run(wiki(split, c.article, c.target)); }
      });
      $('article').addEventListener('change', () => {
        const split = $('split').value, id = Number($('article').value);
        const a = articleEntry();
        if (a) return run(wiki(split, id, a.panel[0] ?? Math.min(512, a.tokens - 1)));
        const c = savedCases(split).find(i => i.article === id);
        if (c) run(wiki(split, id, c.target));
      });
      $('target').addEventListener('change', () => {
        if (App.api.mode !== 'live') return needLive('Choosing any token');
        const a = articleEntry(), max = a ? a.tokens - 1 : Number($('target').max) || 1e9;
        const t = App.clamp(Math.round(Number($('target').value) || 1), 1, max);
        $('target').value = t;
        run(wiki($('split').value, Number($('article').value), t));
      });
      $('prev-target').addEventListener('click', () => step(-1));
      $('next-target').addEventListener('click', () => step(1));
      $('random-target').addEventListener('click', () => {
        if (App.api.mode !== 'live') {
          const cases = savedCases('validation').filter(i => !S.info || i.key !== S.info.key);
          const c = cases[Math.floor(Math.random() * cases.length)];
          return run(wiki('validation', c.article, c.target));
        }
        const list = S.articles[$('split').value];
        if (!list) return;
        const all = list.flatMap(a => a.panel.map(t => [a.id, t]));
        const [a, t] = all[Math.floor(Math.random() * all.length)];
        run(wiki($('split').value, a, t));
      });
      $('seed').addEventListener('change', () => { S.seed = $('seed').value; if (S.spec) run(S.spec); });
      $('ctx-view').addEventListener('click', e => {
        const t = e.target.closest('.tk[data-i]');
        if (!t || !S.spec) return;
        const i = Number(t.dataset.i);
        if (i < 1) return App.toast('The first token has no history to predict it from');
        if (App.api.mode !== 'live') return needLive('Predicting another token');
        run({...S.spec, target: i});
      });

      const pickCtx = v => {
        S.ctx = v; ctxSeg.value(v);
        App.safe('the context view', renderContext); App.safe('the cards', renderCards); App.safe('the matrix', renderMatrix);
      };
      const ctxSeg = App.seg($('ctx-len'), pickCtx);
      App.seg($('matrix-mode'), v => { S.matrix = v; App.safe('the matrix', renderMatrix); updateProv(); });
      $('matrix').addEventListener('click', e => { const td = e.target.closest('td[data-l]'); if (td) pickCtx(td.dataset.l); });

      // lab
      const pickCond = v => {
        S.cond = v; condSeg.value(v);
        App.safe('the diagram', renderCondDiagram); App.safe('the condition input', renderCondInput);
        App.safe('the lab table', renderLabTable); App.safe('the lab predictions', renderLabPreds); App.safe('the explanation', renderExplain);
      };
      const condSeg = App.seg($('cond-buttons'), pickCond);
      $('cond-diagram').addEventListener('click', e => { const g = e.target.closest('.row[data-v]'); if (g) pickCond(g.dataset.v); });
      $('lab-policy').innerHTML = POLICIES.map(p => `<button type="button" class="chip" role="radio" data-v="${p.id}" aria-checked="${p.id === S.policy}">${App.key(p, 22)}${p.label}</button>`).join('');
      const pickPolicy = v => {
        S.policy = v; policySeg.value(v);
        App.safe('the lab table', renderLabTable); App.safe('the lab predictions', renderLabPreds);
        App.safe('the contrasts', renderContrasts); App.safe('the explanation', renderExplain);
      };
      const policySeg = App.seg($('lab-policy'), pickPolicy);
      $('lab-table').addEventListener('click', e => { const tr = e.target.closest('tr[data-p]'); if (tr) pickPolicy(tr.dataset.p); });

      App.api.onChange(mode => {
        updateControls();
        if (mode === 'live') {
          loadArticles($('split').value).then(() => { if (S.info && S.info.kind === 'wikitext') { fillArticles(S.info.split, S.info.article); $('article').dataset.split = S.info.split; } }).catch(() => {});
          if (S.spec && S.prov !== 'live') run(S.spec);
        } else if (S.prov === 'live' && App.api.mode === 'offline') App.toast('The live server stopped responding; showing saved outputs where available.');
      });
      updateControls();
      App.onResize($('cond-diagram'), () => App.safe('the diagram', renderCondDiagram));
    },
    defaultSample: () => wiki('validation', 13, 2304),
  };
}

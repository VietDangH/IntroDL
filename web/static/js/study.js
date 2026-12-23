/* Overview, mechanism illustrations (formulas only) and the precomputed study results. */
{
  const App = window.App;
  const {$, esc, P, M, R} = App;
  const mean = App.mean;
  const pct = (a, b) => 100 * (Math.exp(a - b) - 1);
  const matched = (split, pid, L) => M.matched[split][`${pid}/${L}`];
  const pplOf = nlls => Math.exp(mean(nlls));
  const f1 = x => x.toFixed(1), f2 = x => x.toFixed(2), f3 = x => x.toFixed(3);
  const sgnPct = x => `${x >= 0 ? '+' : '−'}${Math.abs(x).toFixed(1)}%`;
  const deg = rad => rad * 180 / Math.PI;
  const TAU = 2 * Math.PI;
  const NATIVE = ['sinusoidal', 'learned_absolute', 'rope'];

  // ------------------------------------------------------------------ overview
  function heroFigures() {
    const ch = (pid, split = 'test') => pct(mean(matched(split, pid, 512)), mean(matched(split, pid, 256)));
    const ci = M.test_change_ci;
    const fig = (value, color, text) => `<div class="fig"><b>${value}</b><span>${color ? `<i class="key" style="background:${color}"></i>` : ''}${text}</span></div>`;
    $('hero-figures').innerHTML = [
      fig(sgnPct(ch('sinusoidal')), 'var(--sin)', `Sinusoidal perplexity, 256 → 512 tokens (95% interval ${f1(ci.sinusoidal[0])} to ${f1(ci.sinusoidal[1])}%)`),
      fig(sgnPct(ch('rope')), 'var(--rope)', `RoPE perplexity, 256 → 512 tokens (${f1(ci.rope[0])} to ${f1(ci.rope[1])}%)`),
      fig(`${App.signed(R.primary.mean)}<em> nats</em>`, '', `RoPE’s loss change minus sinusoidal’s, per target (${App.signed(R.primary.ci[0])} to ${App.signed(R.primary.ci[1])})`),
      fig(`${App.signed(R.ntk_vs_rope_512.mean)}<em> nats</em>`, 'var(--ntk)', `Static NTK instead of native RoPE at 512 tokens, with no retraining (${App.signed(R.ntk_vs_rope_512.ci[0])} to ${App.signed(R.ntk_vs_rope_512.ci[1])})`),
    ].join('');
  }

  const heroHidden = new Set();
  let heroSplit = 'test';
  function heroChart() {
    const series = App.POLICIES.map(p => ({...p, points: App.LENGTHS.map(L => {
      const v = matched(heroSplit, p.id, L);
      if (!v) return null;
      const per = v.map(Math.exp);
      return {x: L, y: pplOf(v), lo: Math.min(...per), hi: Math.max(...per)};
    }).filter(Boolean)}));
    App.lineChart($('hero-chart'), {
      label: `Matched ${heroSplit} perplexity by context length for six policies`, series, xs: App.LENGTHS, hidden: heroHidden, height: 340,
      xLabel: 'Context length (tokens)', yLabel: 'Perplexity', ref: {x: 256, label: 'training length'},
      yFormat: v => v, head: x => `${x} tokens · ${heroSplit === 'test' ? 'held-out test' : 'validation'}`,
      value: (s, p) => `${f2(p.y)} <span class="u">${f1(p.lo)}–${f1(p.hi)}</span>`, missing: 'no rows past 255', endWidth: 124,
    });
    const rows = App.POLICIES.map(p => {
      const v = L => matched(heroSplit, p.id, L);
      const cells = App.LENGTHS.map(L => (v(L) ? f2(pplOf(v(L))) : '—'));
      const change = v(512) ? sgnPct(pct(mean(v(512)), mean(v(256)))) : '—';
      return [`${App.key(p, 20)} ${p.label}`, ...cells, change];
    });
    $('hero-table').innerHTML = App.table(['Policy', '128', '256', '384', '512', '256 → 512'], rows, {num: [1, 2, 3, 4, 5]});
  }

  // ------------------------------------------------------------------ mechanisms
  const theta = r => 10000 ** (-2 * (r - 1) / 64);              // rotary pair r = 1..32, head width 64
  const thetaFor = (policy, r) => (policy === 'pi' ? theta(r) / 2 : policy === 'ntk' ? theta(r) * 2 ** (-(r - 1) / 31) : theta(r));

  function dial() {
    const r = Number($('dial-pair').value), d = Number($('dial-dist').value), s = Number($('dial-shift').value);
    $('dial-pair-out').textContent = r; $('dial-dist-out').textContent = d; $('dial-shift-out').textContent = s;
    const th = theta(r), k = s, q = s + d;
    const ak = (k * th) % TAU, aq = (q * th) % TAU, rel = (d * th) % TAU;
    const C = 150, R0 = 112;
    const pt = (a, rad) => [C + rad * Math.cos(a), C - rad * Math.sin(a)];
    const arrow = (a, color, label, len = R0 - 8) => {
      const [x, y] = pt(a, len), [hx1, hy1] = pt(a - 0.09, len - 14), [hx2, hy2] = pt(a + 0.09, len - 14), [lx, ly] = pt(a, R0 + 22);
      return `<line x1="${C}" y1="${C}" x2="${x}" y2="${y}" stroke="${color}" stroke-width="3" stroke-linecap="round"/><path d="M${x} ${y}L${hx1} ${hy1}L${hx2} ${hy2}z" fill="${color}"/><text x="${lx}" y="${ly + 4}" text-anchor="middle" class="dl">${label}</text>`;
    };
    const arc = (a0, a1, rad) => {
      const span = ((a1 - a0) % TAU + TAU) % TAU;
      if (span < 1e-6) return '';
      const [x0, y0] = pt(a0, rad), [x1, y1] = pt(a0 + span, rad);
      return `M${x0} ${y0}A${rad} ${rad} 0 ${span > Math.PI ? 1 : 0} 0 ${x1} ${y1}`;
    };
    const trained = Math.min(TAU, 255 * th);
    const covered = trained >= TAU - 1e-9;
    const seen = covered || rel <= 255 * th + 1e-9;
    const relPath = arc(ak, aq, 46);
    $('dial').innerHTML = `<svg viewBox="0 0 300 300" role="img" aria-label="Rotary pair ${r}: key at ${k}, query at ${q}, angle between them ${f1(deg(rel))} degrees">
      <circle cx="${C}" cy="${C}" r="${R0}" fill="none" stroke="var(--line-strong)" stroke-width="1.5"/>
      ${covered ? `<circle cx="${C}" cy="${C}" r="${R0}" fill="none" stroke="var(--muted)" stroke-opacity=".45" stroke-width="7"/>` : `<path d="${arc(ak, ak + trained, R0)}" fill="none" stroke="var(--muted)" stroke-opacity=".45" stroke-width="7"/>`}
      ${relPath ? `<path d="${relPath}" fill="none" stroke="var(--accent)" stroke-width="2.5"/>` : ''}
      ${arrow(ak, 'var(--muted)', `key ${k}`)}${arrow(aq, 'var(--accent)', `query ${q}`)}
      <circle cx="${C}" cy="${C}" r="4" fill="var(--ink)"/>
      <text x="${C}" y="${C + 26}" text-anchor="middle" class="dl b">${f1(deg(rel))}°</text></svg>`;
    const turn = TAU / th;
    let novelty = '';
    if (d > 255) novelty = covered ? ` Distance ${d} never occurred in training, but this pair already turns a full circle within 255 positions, so the angle itself is familiar.`
      : seen ? ` Distance ${d} never occurred in training; the angle has wrapped around into the range distances 0–255 produced.`
        : ` Distance ${d} never occurred in training, and this pair never reached this angle at distances 0–255 (grey arc).`;
    $('dial-read').innerHTML = `Pair ${r} turns by θ = ${th < 0.01 ? th.toExponential(2) : th.toFixed(4)} rad per position, one full turn every ${App.num(turn, turn < 100 ? 1 : 0)} positions. Key at ${k}: ${f1(deg(ak))}°, query at ${q}: ${f1(deg(aq))}°. The angle between them is ${f1(deg(rel))}°${s ? `, the same as with no shift` : ''}.${novelty}`;
  }

  let freqPolicy = 'rope';
  function freq() {
    const W = App.width($('freq-chart'), 560), left = 58, right = 14, rowH = 10, top = 20;
    const X = a => left + (a / TAU) * (W - left - right);
    const H = top + 32 * rowH + 30;
    const color = P[freqPolicy].color;
    let bars = '', pairs = 0, extra = 0, extraNative = 0;
    for (let r = 1; r <= 32; r++) {
      const y = top + (r - 1) * rowH, th = theta(r);
      const trained = Math.min(TAU, 255 * th);
      const reach = Math.min(TAU, 511 * thetaFor(freqPolicy, r));
      bars += `<rect x="${X(0)}" y="${y}" width="${X(TAU) - X(0)}" height="${rowH - 3}" fill="var(--well)"/>`;
      bars += `<rect x="${X(0)}" y="${y}" width="${X(trained) - X(0)}" height="${rowH - 3}" fill="var(--muted)" opacity=".45"/>`;
      if (trained < TAU) extraNative += Math.min(TAU, 511 * th) - trained;
      if (trained < TAU && reach > trained) {
        pairs++; extra += reach - trained;
        bars += `<rect x="${X(trained)}" y="${y}" width="${Math.max(1.5, X(reach) - X(trained))}" height="${rowH - 3}" fill="${color}"/>`;
      }
      if ([1, 8, 16, 24, 32].includes(r)) bars += `<text class="tick" x="${left - 8}" y="${y + 7}" text-anchor="end">${r}</text>`;
    }
    const ticks = [0, 90, 180, 270, 360].map(a => `<text class="tick" x="${X(a / 180 * Math.PI)}" y="${H - 8}" text-anchor="middle">${a}°</text><line x1="${X(a / 180 * Math.PI)}" x2="${X(a / 180 * Math.PI)}" y1="${top + 32 * rowH}" y2="${top + 32 * rowH + 5}" stroke="var(--line-strong)"/>`).join('');
    $('freq-chart').innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Relative rotation angles reached by each rotary pair">
      <text class="title" x="${left - 8}" y="12" text-anchor="end">pair</text><text class="title" x="${X(0)}" y="12">relative angle, one full turn</text>${bars}${ticks}</svg>`;
    const fast = 32 - [...Array(32).keys()].filter(i => 255 * theta(i + 1) < TAU).length;
    const text = {
      rope: `Native RoPE: ${pairs} of 32 pairs reach angles at distances 256–511 that distances 0–255 never produced, ${App.num(deg(extra))}° in total. The ${fast} fastest pairs already turn a full circle within 255 positions.`,
      pi: `RoPE + PI: halving every angle maps distances up to 511 onto at most 255.5 steps, so the out-of-range angles shrink from ${App.num(deg(extraNative))}° to ${App.num(deg(extra), 1)}°. But all angles change, including at 256 tokens, which raised 256-token validation NLL by ${R.selection.pi_cost_256.toFixed(3)} nats.`,
      ntk: `RoPE + NTK: the fastest pair keeps its frequency and the slowest is halved, so the out-of-range angles shrink from ${App.num(deg(extraNative))}° to ${App.num(deg(extra))}° over ${pairs} pairs, while short-distance angles barely move. At 256 tokens it cost ${App.signed(R.ntk_vs_rope_256.mean, 4)} nats on test.`,
    }[freqPolicy];
    $('freq-read').innerHTML = `<span class="swatch" style="background:${color}"></span>${text}`;
  }

  // Sinusoidal coordinates: sin(p·ω_i) in 0–191 and cos(p·ω_i) in 192–383, with ω_i = 10000^(−i/192).
  const omega = i => 10000 ** (-i / 192);
  const coord = (c, p) => (c < 192 ? Math.sin(p * omega(c)) : Math.cos(p * omega(c - 192)));
  const range = (() => {
    const out = [];
    for (let c = 0; c < 384; c++) {
      let lo = Infinity, hi = -Infinity;
      for (let p = 0; p < 256; p++) { const v = coord(c, p); lo = Math.min(lo, v); hi = Math.max(hi, v); }
      out.push([lo, hi]);
    }
    return out;
  })();
  const WAVES = [48, 72, 96, 120];

  function positions() {
    const p = Number($('pos-p').value);
    $('pos-p-out').textContent = p;
    // waves
    const W = App.width($('pos-waves'), 560), left = 112, right = 10, rowH = 46, top = 8;
    const X = v => left + (v / 511) * (W - left - right);
    const H = top + WAVES.length * rowH + 22;
    let g = `<rect x="${X(0)}" y="${top - 4}" width="${X(255) - X(0)}" height="${WAVES.length * rowH}" fill="var(--well)"/>`
      + `<text class="title" x="${X(127.5)}" y="${H - 6}" text-anchor="middle">trained positions 0–255</text><text class="title" x="${X(383.5)}" y="${H - 6}" text-anchor="middle">new positions 256–511</text>`;
    WAVES.forEach((i, row) => {
      const cy = top + row * rowH + rowH / 2 - 4, amp = rowH / 2 - 8;
      const Y = v => cy - v * amp;
      const [lo, hi] = range[i];
      let d = '';
      for (let x = 0; x <= 511; x += 2) d += `${x ? 'L' : 'M'}${X(x).toFixed(1)} ${Y(Math.sin(x * omega(i))).toFixed(1)}`;
      const v = Math.sin(p * omega(i)), fresh = v < lo - 1e-9 || v > hi + 1e-9;
      g += `<rect x="${X(0)}" y="${Y(hi)}" width="${X(511) - X(0)}" height="${Math.max(1, Y(lo) - Y(hi))}" fill="var(--accent)" opacity=".08"/>`
        + `<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="1.6"/>`
        + `<text class="tick" x="4" y="${cy - 2}">coordinate ${i}</text><text class="tick" x="4" y="${cy + 13}">period ${App.num(TAU / omega(i))}</text>`
        + `<circle cx="${X(p)}" cy="${Y(v)}" r="5" fill="${fresh ? 'var(--worse)' : 'var(--accent)'}" stroke="var(--surface)" stroke-width="2"/>`;
    });
    g += `<line x1="${X(p)}" x2="${X(p)}" y1="${top - 4}" y2="${top + WAVES.length * rowH - 4}" stroke="var(--ink)" stroke-dasharray="3 3"/>`;
    $('pos-waves').innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Four sinusoidal coordinates across positions 0 to 511, with position ${p} marked">${g}</svg>`;
    // all 384 coordinates
    let fresh = 0;
    $('pos-strip').innerHTML = Array.from({length: 384}, (_, c) => {
      const v = coord(c, p), [lo, hi] = range[c], isNew = v < lo - 1e-9 || v > hi + 1e-9;
      if (isNew) fresh++;
      const t = Math.round(100 * Math.min(1, Math.abs(v)));
      return `<i class="${isNew ? 'new' : ''}" style="background:color-mix(in oklab,${v >= 0 ? 'var(--div-pos)' : 'var(--div-neg)'} ${t}%,var(--mid))"></i>`;
    }).join('');
    $('pos-sin-read').innerHTML = p <= 255
      ? `Position ${p} is inside the training range: every coordinate takes a value the model saw during training. The strip shows all 384 coordinates (sine half, then cosine half), teal positive and purple negative.`
      : `At position ${p}, <b>${fresh} of the 384 coordinates</b> take values that positions 0–255 never produced (outlined in red; red dots in the waves above). They are the slow ones: fast coordinates repeat within 255 positions. The vector is well defined, but the network never saw it next to token content.`;
    // learned table and grid
    const TW = App.width($('pos-table'), 560), tl = 14, tr = 14, yTop = 26, yBot = 110;
    const PX = v => tl + (v / 511) * (TW - tl - tr);
    const u = 255 * p / 511, lo = Math.floor(u), hi = Math.min(255, lo + 1), w = u - lo;
    const native = p <= 255;
    const t = `<text class="title" x="${tl}" y="14">position p</text><line x1="${PX(0)}" x2="${PX(511)}" y1="${yTop}" y2="${yTop}" stroke="var(--line-strong)" stroke-width="6" stroke-linecap="round"/>
      <rect x="${PX(0)}" y="${yBot - 7}" width="${PX(255) - PX(0)}" height="14" rx="4" fill="color-mix(in oklab,var(--learned) 22%,var(--card))" stroke="var(--learned)"/>
      <rect x="${PX(256)}" y="${yBot - 7}" width="${PX(511) - PX(256)}" height="14" rx="4" fill="none" stroke="var(--line-strong)" stroke-dasharray="4 3"/>
      <text class="title" x="${tl}" y="${yBot + 26}">learned rows 0–255</text><text class="title" x="${PX(511)}" y="${yBot + 26}" text-anchor="end">no rows past 255</text>
      <path d="M${PX(p)} ${yTop + 4}L${PX(p)} ${yBot - 9}" stroke="${native ? 'var(--learned)' : 'var(--worse)'}" stroke-width="2" ${native ? '' : 'stroke-dasharray="4 3"'}/>
      ${native ? '' : `<text x="${PX(p) + (p > 440 ? -6 : 6)}" y="${yBot - 16}" text-anchor="${p > 440 ? 'end' : 'start'}" class="dl" fill="var(--worse)">native: no row</text>`}
      <path d="M${PX(p)} ${yTop + 4}L${PX(u)} ${yBot - 9}" stroke="var(--grid)" stroke-width="2" stroke-dasharray="5 4"/>
      <circle cx="${PX(p)}" cy="${yTop}" r="6" fill="var(--ink)" stroke="var(--surface)" stroke-width="2"/>
      <circle cx="${PX(u)}" cy="${yBot}" r="6" fill="var(--grid)" stroke="var(--surface)" stroke-width="2"/>
      ${native ? `<circle cx="${PX(p)}" cy="${yBot}" r="6" fill="var(--learned)" stroke="var(--surface)" stroke-width="2"/>` : ''}`;
    $('pos-table').innerHTML = `<svg viewBox="0 0 ${TW} ${yBot + 34}" role="img" aria-label="Which learned rows position ${p} uses">${t}</svg>`;
    $('pos-learned-read').innerHTML = `${native ? `Native learned: position ${p} reads row ${p}.` : `Native learned: position ${p} has <b>no row</b>, so the model cannot run at this length.`} Learned grid: u<sub>p</sub> = ${u.toFixed(2)}, a blend of row ${lo} (${Math.round(100 * (1 - w))}%) and row ${hi} (${Math.round(100 * w)}%). The grid also moves every position inside 0–255: position 255 reads row 127.25.`;
  }

  // ------------------------------------------------------------------ results
  function waterfall() {
    const E = M.effects;
    const groups = [['sinusoidal', 'Sinusoidal'], ['rope', 'RoPE']];
    const rowsFor = e => [
      {k: 'BA', label: 'B − A', what: 'move S to 256–511', from: 0, v: e.BA},
      {k: 'CB', label: 'C − B', what: 'add the authentic prefix', from: e.BA.mean, v: e.CB},
      {k: 'CA', label: 'C − A', what: 'total, 256 → 512', from: 0, v: e.CA, total: true},
      {k: 'DB', label: 'D − B', what: 'unrelated prefix instead', from: 0, v: e.DB},
      {k: 'CD', label: 'C − D', what: 'authentic minus unrelated', from: 0, v: e.CD},
    ];
    let lo = 0, hi = 0;
    for (const [id] of groups) for (const r of rowsFor(E[id])) {
      lo = Math.min(lo, r.from + r.v.article_ci95[0], r.from + r.v.mean);
      hi = Math.max(hi, r.from + r.v.article_ci95[1], r.from);
    }
    const {ticks, X} = domain(lo, hi, 5);
    let html = '';
    for (const [id, name] of groups) {
      html += `<h4><span class="pname">${App.key(P[id])}${name}</span></h4>`;
      for (const r of rowsFor(E[id])) {
        const a = r.from, b = r.from + r.v.mean;
        const ci = [r.from + r.v.article_ci95[0], r.from + r.v.article_ci95[1]];
        const tiny = Math.abs(r.v.mean) < 1e-4;
        html += `<div class="row${r.total ? ' total' : ''}" title="95% article interval ${App.signed(r.v.article_ci95[0])} to ${App.signed(r.v.article_ci95[1])}; seeds ${r.v.seeds.map(f3).join(', ')}"><span class="lbl">${r.label}<small>${r.what}</small></span><span class="tr"><span class="zero" style="left:${X(0)}%"></span>${tiny ? '' : `<span class="b" style="left:${X(Math.min(a, b))}%;width:${Math.max(0.5, Math.abs(X(b) - X(a)))}%;background:${r.v.mean > 0 ? 'var(--worse)' : 'var(--better)'}"></span>`}<span class="ci" style="left:${X(ci[0])}%;width:${Math.max(0.3, X(ci[1]) - X(ci[0]))}%"></span>${r.k === 'CB' ? `<span class="link" style="left:${X(a)}%"></span>` : ''}</span><span class="v">${tiny ? '0.000' : App.signed(r.v.mean)}</span></div>`;
      }
    }
    html += axis(ticks, X, t => `${t > 0 ? '+' : t < 0 ? '−' : ''}${Math.abs(t)}`);
    $('ablation-chart').innerHTML = `<div class="wf">${html}</div><p class="note">Red bars raise the loss and blue bars lower it; whiskers are 95% article intervals. C − B starts where B − A ends, so the two add up to the total. RoPE’s B − A is below 10<sup>−6</sup> nats.</p>`;
    const rows = [];
    for (const [id, name] of groups) for (const r of rowsFor(E[id])) rows.push([`${name} ${r.label}`, App.signed(r.v.mean), `${App.signed(r.v.article_ci95[0])} to ${App.signed(r.v.article_ci95[1])}`, ...r.v.seeds.map(s => App.signed(s)), r.v.sd.toFixed(3)]);
    rows.push(['Learned grid C − A', App.signed(E.grid.CA.mean), `${App.signed(E.grid.CA.article_ci95[0])} to ${App.signed(E.grid.CA.article_ci95[1])}`, ...E.grid.CA.seeds.map(s => App.signed(s)), E.grid.CA.sd.toFixed(3)]);
    $('ablation-table').innerHTML = App.table(['Contrast', 'Mean', '95% interval', 'Seed 17', 'Seed 29', 'Seed 43', 'Seed SD'], rows, {num: [1, 3, 4, 5, 6]});
  }

  // A value axis whose ends fall on ticks; X maps a value to a percentage of the track.
  function domain(lo, hi, count) {
    const {step} = App.niceTicks(lo, hi, count);
    const a = Math.floor(lo / step + 1e-9) * step, b = Math.ceil(hi / step - 1e-9) * step;
    const ticks = [];
    for (let v = a; v <= b + step * 1e-6; v += step) ticks.push(+v.toFixed(10));
    return {ticks, X: v => 100 * (v - a) / (b - a || 1)};
  }
  const axis = (ticks, X, fmt = t => t) => `<div class="axis abs">${ticks.map(t => `<span style="left:${X(t)}%">${fmt(t)}</span>`).join('')}</div>`;

  function dumbbells(el, rows, {fmt = f2, key = ['256 tokens', '512 tokens']} = {}) {
    const vals = rows.flatMap(r => [r.a, r.b].filter(v => v != null));
    const {ticks, X} = domain(Math.min(...vals), Math.max(...vals), 4);
    const html = rows.map(r => {
      const p = r.policy;
      const seg = r.b != null ? `<span class="seg-l" style="left:${Math.min(X(r.a), X(r.b))}%;width:${Math.abs(X(r.b) - X(r.a))}%;background:${p.color}"></span>` : '';
      return `<div class="row" title="${p.label}: ${fmt(r.a)}${r.b != null ? ` → ${fmt(r.b)}` : ''}"><span class="pname">${App.key(p, 22)}${p.label}</span><span class="tr">${seg}<span class="dot open" style="left:${X(r.a)}%;border-color:${p.color}"></span>${r.b != null ? `<span class="dot" style="left:${X(r.b)}%;background:${p.color}"></span>` : ''}</span><span class="v">${fmt(r.a)}${r.b != null ? ` → ${fmt(r.b)}` : ''}</span></div>`;
    }).join('');
    el.innerHTML = `<div class="db">${html}${axis(ticks, X)}</div><div class="dbkey"><span><i class="open"></i>${key[0]}</span><span><i></i>${key[1]}</span></div>`;
  }

  function extensions() {
    const t = (pid, L) => pplOf(matched('test', pid, L));
    dumbbells($('ext-chart'), ['rope', 'pi', 'ntk'].map(id => ({policy: P[id], a: t(id, 256), b: t(id, 512)})));
    const sw = id => sgnPct(pct(mean(matched('test', id, 512)), mean(matched('test', 'rope', 256))));
    $('ext-note').innerHTML = `Against native RoPE at 512 tokens, static NTK lowers NLL by ${f3(-R.ntk_vs_rope_512.mean)} nats (95% interval ${App.signed(R.ntk_vs_rope_512.ci[0])} to ${App.signed(R.ntk_vs_rope_512.ci[1])}, a gain in all three seeds) and costs ${App.signed(R.ntk_vs_rope_256.mean, 4)} at 256. PI’s gain at 512 is uncertain (${App.signed(R.pi_vs_rope_512.mean)}, interval ${App.signed(R.pi_vs_rope_512.ci[0])} to ${App.signed(R.pi_vs_rope_512.ci[1])}), and its halved angles raise 256-token perplexity from ${f2(t('rope', 256))} to ${f2(t('pi', 256))}. Switching from native RoPE at 256 to an extension at 512 still costs ${sw('ntk')} with NTK and ${sw('pi')} with PI.`;
  }

  function blocks() {
    const b = (pid, L) => (M.blocks[`${pid}/${L}`] ? pplOf(M.blocks[`${pid}/${L}`]) : null);
    dumbbells($('blocks-chart'), ['sinusoidal', 'learned_absolute', 'grid', 'rope'].map(id => ({policy: P[id], a: b(id, 256), b: b(id, 512)})), {key: ['256-token blocks', '512-token blocks']});
  }

  function primary() {
    const p = R.primary;
    const X = v => 100 * (v + 0.6) / 0.6;
    $('primary').innerHTML = `<div class="hero-num">${App.signed(p.mean)}</div>
      <p><b>nats per target.</b> From 256 to 512 tokens RoPE’s loss rose ${f3(-p.mean)} nats less than the sinusoidal model’s, on the 1,626 held-out test targets.</p>
      <div class="pbar" role="img" aria-label="Estimate ${App.signed(p.mean)} with 95% interval ${App.signed(p.ci[0])} to ${App.signed(p.ci[1])}"><span class="zero" style="left:${X(0)}%"></span><span class="ci" style="left:${X(p.ci[0])}%;width:${X(p.ci[1]) - X(p.ci[0])}%"></span><span class="pt" style="left:${X(p.mean)}%"></span></div>
      <div class="axis"><span>−0.6</span><span>−0.4</span><span>−0.2</span><span>0</span></div>
      <p class="note">95% paired article interval ${App.signed(p.ci[0])} to ${App.signed(p.ci[1])}; standard deviation across seeds ${f3(p.sd)}. On validation the same contrast is ${App.signed(p.validation_original)} on the original panel and ${App.signed(p.validation_offgrid)} on an off-grid panel.</p>`;
  }

  function cases() {
    const lo = -7, hi = 0;
    const X = p => 100 * (Math.log10(p) - lo) / (hi - lo);
    const RANK = {gain: 'Largest gain', median: 'Median', harm: 'Largest harm'};
    const html = App.study.cases.map(c => {
      const p = P[c.policy], a = X(c.p256), b = X(c.p512);
      const note = R.case_notes[`${c.policy}/${c.rank}`];
      return `<div class="case"><span class="who">${App.key(p, 22)}<span>${p.label}<br><span class="rk">${RANK[c.rank]}</span></span></span><span class="tokc"><code class="tok">${App.tok(c.token)}</code></span>
        <span class="tr" title="p at 256 = ${App.fmtPText(c.p256)}, at 512 = ${App.fmtPText(c.p512)}"><span class="arrow" style="left:${Math.min(a, b)}%;width:${Math.abs(b - a)}%;background:${p.color}"></span><span class="dot open" style="left:${a}%;border-color:${p.color}"></span><span class="dot" style="left:${b}%;background:${p.color}"></span></span>
        <span class="v">${App.signed(c.delta)}</span><button type="button" class="btn small" data-case="${c.article}:${c.target}">Open</button>${note ? `<p class="cnote">${esc(note)}</p>` : ''}</div>`;
    }).join('');
    const ticks = [-7, -6, -5, -4, -3, -2, -1, 0].map(e => `<span style="left:${X(10 ** e)}%">${e ? `10<sup>${e < 0 ? '−' : ''}${Math.abs(e)}</sup>` : '1'}</span>`).join('');
    $('cases-chart').innerHTML = `<div class="case head"><span>Policy</span><span>Target</span><span>Probability of the target: ○ 256 tokens, ● 512 tokens</span><span class="v">Δℓ</span><span></span></div>${html}<div class="caxis">${ticks}</div><p class="note">Δℓ = ℓ<sub>512</sub> − ℓ<sub>256</sub> in nats, averaged over seeds. “Open” loads the token into the explorer and the lab, live when the server runs.</p>`;
    $('cases-chart').addEventListener('click', e => {
      const btn = e.target.closest('[data-case]');
      if (!btn) return;
      const [article, target] = btn.dataset.case.split(':').map(Number);
      App.run({kind: 'wikitext', split: 'validation', article, target});
      document.getElementById('explorer').scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
    });
  }

  const trainHidden = new Set();
  let trainMode = 'validation';
  function training() {
    const H = M.history, steps = H['17/rope'][trainMode].map((_, i) => (i + 1) * M.training.validate_every);
    const series = NATIVE.map(id => ({...P[id], points: steps.map((x, i) => {
      const v = M.seeds.map(s => H[`${s}/${id}`][trainMode][i]);
      return {x, y: mean(v), lo: Math.min(...v), hi: Math.max(...v)};
    })}));
    App.lineChart($('train-chart'), {
      label: `${trainMode === 'validation' ? 'Validation' : 'Training'} NLL during training for the three native methods`, series, xs: steps, xTicks: [256, 1024, 2048, 3072, 4096],
      hidden: trainHidden, height: 320, xLabel: 'Update', yLabel: 'NLL (nats)', xFormat: v => App.num(v), yFormat: v => +v.toFixed(2), head: x => `Update ${App.num(x)}`,
      value: (s, p) => `${f3(p.y)} <span class="u">${f3(p.lo)}–${f3(p.hi)}</span>`, endWidth: 126,
    });
    const rows = NATIVE.map(id => {
      const fin = k => mean(M.seeds.map(s => H[`${s}/${id}`][k].at(-1)));
      const mins = mean(M.seeds.map(s => H[`${s}/${id}`].seconds)) / 60;
      return [`${App.key(P[id], 20)} ${P[id].label}`, f3(fin('validation')), f3(fin('train')), f1(mins)];
    });
    $('train-table').innerHTML = App.table(['Method', 'Final validation NLL', 'Final training NLL', 'Minutes per run'], rows, {num: [1, 2, 3]});
  }

  function tables() {
    $('sens-table').innerHTML = App.table(['Policy', 'NLL 256 (0.99 / 0.999)', 'NLL 512', 'Change'], R.beta2.map(r => [
      `${App.key(P[r.policy], 20)} ${P[r.policy].label}`, `${f3(r.nll256[0])} / ${f3(r.nll256[1])}`, `${f3(r.nll512[0])} / ${f3(r.nll512[1])}`, `${App.signed(r.delta[0])} / ${App.signed(r.delta[1])}`]), {num: [1, 2, 3]});
    const h = R.historical;
    $('hist-sub').textContent = h.note;
    $('hist-table').innerHTML = App.table(['Method', 'Perplexity at 128 · 256 · 384 · 512', '256 → 512', 'Older-half attention'], h.rows.map(r => [
      r.method, r.ppl.map(f1).join(' · '), `${sgnPct(r.change)}<br><small class="muted">${f2(r.ci[0])} to ${f2(r.ci[1])}</small>`, `${f1(r.older_half)}%`]), {num: [1, 2, 3]});
    const t = M.training, m = M.models[0];
    const sci = x => { const e = Math.floor(Math.log10(x) + 1e-9), k = +(x / 10 ** e).toPrecision(3); return `${k === 1 ? '' : `${k}×`}10<sup>−${-e}</sup>`; };
    const items = [
      ['Model', `${m.layers}-layer decoder, width ${m.width}, ${m.heads} heads of ${m.width / m.heads}, dropout ${m.dropout}`],
      ['Vocabulary', `${App.num(m.vocab_size)} tokens`],
      ['Training', `${App.num(t.updates)} updates × ${App.num(t.targets_per_update)} targets, ${m.train_context}-token windows`],
      ['Optimizer', `AdamW, β = (${M.betas.join(', ')}), ε = ${sci(M.eps)}, weight decay ${M.decay}, gradient clip ${M.clip}`],
      ['Learning rate', `linear warm-up to ${sci(t.peak_lr)} over ${t.warmup} updates, then cosine decay to ${sci(M.min_lr)}`],
      ['Precision', t.precision.toUpperCase() + ' mixed precision'],
      ['Seeds', `${M.seeds.join(', ')}, each shared by the three methods`],
      ['Parameters', `${(R.parameters.backbone / 1e6).toFixed(2)} M shared backbone; the learned table adds ${App.num(R.parameters.learned_table)}`],
      ['Compute', `${R.compute.training_minutes} min of training for the nine runs and ${R.compute.test_minutes} min of test scoring on a ${R.compute.gpu}`],
    ];
    $('recipe').innerHTML = `<table class="stack"><tbody>${items.map(([k, v]) => `<tr><th scope="row">${k}</th><td>${v}</td></tr>`).join('')}</tbody></table>`;
  }

  App.studyViews = {
    init() {
      App.safe('the headline figures', heroFigures);
      App.legend($('hero-legend'), App.POLICIES, heroHidden, () => App.safe('the matched chart', heroChart));
      App.seg($('hero-split'), v => { heroSplit = v; App.safe('the matched chart', heroChart); });
      App.safe('the matched chart', heroChart);
      for (const id of ['dial-pair', 'dial-dist', 'dial-shift']) $(id).addEventListener('input', () => App.safe('the RoPE dial', dial));
      App.safe('the RoPE dial', dial);
      App.seg($('freq-policy'), v => { freqPolicy = v; App.safe('the frequency chart', freq); });
      App.onResize($('freq-chart'), () => App.safe('the frequency chart', freq));
      $('pos-p').addEventListener('input', () => App.safe('the position panel', positions));
      App.onResize($('pos-waves'), () => App.safe('the position panel', positions));
      App.safe('the ablation chart', waterfall);
      App.safe('the extension chart', extensions);
      App.safe('the block chart', blocks);
      App.safe('the primary contrast', primary);
      App.safe('the case chart', cases);
      App.legend($('train-legend'), NATIVE.map(id => P[id]), trainHidden, () => App.safe('the training chart', training));
      App.seg($('train-mode'), v => { trainMode = v; App.safe('the training chart', training); });
      App.safe('the training chart', training);
      App.safe('the tables', tables);
    },
  };
}

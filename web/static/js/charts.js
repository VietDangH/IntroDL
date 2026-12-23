/* Line chart with bands, markers, end labels, a crosshair tooltip and legend toggles. */
{
  const App = window.App;

  App.niceTicks = (lo, hi, count = 5) => {
    const span = hi - lo || 1;
    const raw = span / count;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= count) || 10 * mag;
    const start = Math.ceil(lo / step - 1e-9) * step;
    const ticks = [];
    for (let v = start; v <= hi + 1e-9 * step; v += step) ticks.push(+v.toFixed(10));
    return {ticks, step};
  };

  // Push labels apart vertically so none overlap, keeping them inside [top, bottom].
  App.spread = (items, gap, top, bottom) => {
    const sorted = [...items].sort((a, b) => a.y - b.y);
    for (let pass = 0; pass < 60; pass++) {
      let moved = false;
      for (let i = 1; i < sorted.length; i++) {
        const d = sorted[i].ly - sorted[i - 1].ly;
        if (d < gap - 0.01) {
          const push = (gap - d) / 2;
          sorted[i - 1].ly -= push; sorted[i].ly += push; moved = true;
        }
      }
      sorted.forEach(s => { s.ly = App.clamp(s.ly, top, bottom); });
      if (!moved) break;
    }
    return sorted;
  };

  App.legend = (el, series, hidden, onToggle) => {
    el.innerHTML = series.map(s => `<button type="button" class="lg" data-id="${s.id}" aria-pressed="${!hidden.has(s.id)}">${App.key(s)}<span>${App.esc(s.label)}</span></button>`).join('');
    el.querySelectorAll('.lg').forEach(b => b.addEventListener('click', () => {
      const id = b.dataset.id;
      if (!hidden.has(id) && series.filter(s => !hidden.has(s.id)).length === 1) return App.toast('At least one series stays visible');
      if (hidden.has(id)) hidden.delete(id); else hidden.add(id);
      b.setAttribute('aria-pressed', String(!hidden.has(id)));
      onToggle();
    }));
  };

  /**
   * App.lineChart(el, cfg) draws, or redraws in place when called again on the same element.
   * cfg: {series:[{id,label,color,dash,marker,points:[{x,y,lo,hi}]}], xs (hover stops), xTicks, xFormat, yFormat,
   *       xLabel, yLabel, ref:{x,label}, height, hidden:Set, value:(series,point)=>html, head:x=>html, endLabels, label}
   */
  App.lineChart = (el, cfg) => {
    if (el._chart) { el._chart.cfg = cfg; el._chart.redraw(); return el._chart; }
    const chart = el._chart = {cfg, index: null};
    el.innerHTML = '';
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('role', 'img');
    const tip = document.createElement('div');
    tip.className = 'tip'; tip.hidden = true;
    const hit = document.createElement('div');
    hit.className = 'hit'; hit.tabIndex = 0;
    el.append(svg, tip, hit);

    let geom = null;
    const draw = () => {
      const c = chart.cfg;
      svg.setAttribute('aria-label', c.label || 'Line chart');
      hit.setAttribute('aria-label', `${c.label || 'Chart'}. Use the left and right arrow keys to read the values.`);
      const width = Math.max(260, el.clientWidth);
      const narrow = width < 520;
      const height = c.height || 320;
      const visible = c.series.filter(s => s.points.length && !(c.hidden && c.hidden.has(s.id)));
      const ends = c.endLabels !== false && !narrow;
      const m = {top: 26, right: ends ? (c.endWidth || 118) : 16, bottom: 46, left: 54};
      const xs = c.xs, x0 = Math.min(...xs), x1 = Math.max(...xs);
      const pad = (x1 - x0) * 0.04;
      const X = v => m.left + ((v - (x0 - pad)) / (x1 - x0 + 2 * pad)) * (width - m.left - m.right);
      let lo = Infinity, hi = -Infinity;
      for (const s of visible) for (const p of s.points) {
        lo = Math.min(lo, p.lo ?? p.y, p.y); hi = Math.max(hi, p.hi ?? p.y, p.y);
      }
      if (!isFinite(lo)) { lo = 0; hi = 1; }
      if (c.yMin != null) lo = Math.min(lo, c.yMin);
      const span = hi - lo || Math.abs(hi) || 1;
      lo -= span * 0.08; hi += span * 0.08;
      if (c.yMin != null && c.yMin >= 0) lo = Math.max(lo, c.yMin - span * 0.02);
      const {ticks} = App.niceTicks(lo, hi, narrow ? 4 : 5);
      const Y = v => m.top + (1 - (v - lo) / (hi - lo)) * (height - m.top - m.bottom);
      const f = n => n.toFixed(1);
      const parts = [];
      for (const t of ticks) {
        if (t < lo || t > hi) continue;
        parts.push(`<line class="grid" x1="${m.left}" x2="${width - m.right}" y1="${f(Y(t))}" y2="${f(Y(t))}"/>`,
          `<text class="tick" x="${m.left - 8}" y="${f(Y(t) + 4)}" text-anchor="end">${c.yFormat ? c.yFormat(t) : t}</text>`);
      }
      for (const t of c.xTicks || xs) {
        parts.push(`<text class="tick" x="${f(X(t))}" y="${height - m.bottom + 20}" text-anchor="middle">${c.xFormat ? c.xFormat(t) : t}</text>`);
      }
      parts.push(`<line class="axis" x1="${m.left}" x2="${width - m.right}" y1="${height - m.bottom}" y2="${height - m.bottom}"/>`);
      if (c.xLabel) parts.push(`<text class="title" x="${f((m.left + width - m.right) / 2)}" y="${height - 6}" text-anchor="middle">${c.xLabel}</text>`);
      if (c.yLabel) parts.push(`<text class="title" x="${m.left - 44}" y="${m.top - 12}">${c.yLabel}</text>`);
      if (c.ref) {
        const rx = X(c.ref.x);
        parts.push(`<line class="ref" x1="${f(rx)}" x2="${f(rx)}" y1="${m.top - 6}" y2="${height - m.bottom}"/>`,
          `<text class="title" x="${f(rx + 6)}" y="${m.top - 12}">${c.ref.label}</text>`);
      }
      for (const s of visible) {
        const pts = s.points;
        if (pts.length > 1 && pts.every(p => p.lo != null)) {
          const up = pts.map(p => `${f(X(p.x))},${f(Y(p.hi))}`).join(' ');
          const down = [...pts].reverse().map(p => `${f(X(p.x))},${f(Y(p.lo))}`).join(' ');
          parts.push(`<polygon points="${up} ${down}" fill="${s.color}" opacity="${c.bandOpacity ?? 0.13}"/>`);
        }
      }
      for (const s of visible) {
        const d = s.points.map((p, i) => `${i ? 'L' : 'M'}${f(X(p.x))} ${f(Y(p.y))}`).join('');
        parts.push(`<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-dasharray="${s.dash || ''}" stroke-linejoin="round" stroke-linecap="round"/>`);
      }
      const dot = (s, p, r) => `<path d="${App.marker(s.marker, X(p.x), Y(p.y), r)}" fill="${s.color}" stroke="var(--surface)" stroke-width="2" paint-order="stroke"/>`;
      if (c.markers !== false) for (const s of visible) for (const p of s.points) parts.push(dot(s, p, 4.5));
      if (ends) {
        const last = visible.filter(s => s.points[s.points.length - 1].x === x1)
          .map(s => { const p = s.points[s.points.length - 1]; return {s, y: Y(p.y), ly: Y(p.y)}; });
        for (const it of App.spread(last, 17, m.top, height - m.bottom)) {
          const px = X(x1) + 8, lx = X(x1) + 20;
          if (Math.abs(it.ly - it.y) > 2) parts.push(`<path d="M${f(px)} ${f(it.y)}L${f(lx - 3)} ${f(it.ly)}" stroke="var(--muted)" fill="none" stroke-width="1"/>`);
          parts.push(`<text class="endlab" x="${f(lx)}" y="${f(it.ly + 4)}">${App.esc(it.s.label)}</text>`);
        }
      }
      parts.push('<g class="hover"></g>');
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
      svg.setAttribute('height', height);
      svg.innerHTML = parts.join('');
      geom = {X, m, width, height, visible, dot, Y};
      if (chart.index != null) show(Math.min(chart.index, c.xs.length - 1));
    };

    const show = i => {
      const c = chart.cfg;
      if (!geom) return;
      chart.index = i;
      const xv = c.xs[i];
      const {X, m, height, visible, dot} = geom;
      const rows = visible.map(s => ({s, p: s.points.find(p => p.x === xv)})).filter(r => r.p);
      svg.querySelector('.hover').innerHTML = `<line class="cross" x1="${X(xv)}" x2="${X(xv)}" y1="${m.top - 6}" y2="${height - m.bottom}"/>` + rows.map(r => dot(r.s, r.p, 6.5)).join('');
      rows.sort((a, b) => b.p.y - a.p.y);
      const missing = visible.filter(s => !rows.some(r => r.s === s));
      tip.innerHTML = `<h5>${c.head ? c.head(xv) : xv}</h5>` + rows.map(r => `<div class="r">${App.key(r.s, 16)}<span>${App.esc(r.s.label)}</span><b>${c.value ? c.value(r.s, r.p) : r.p.y}</b></div>`).join('')
        + (missing.length ? `<p class="miss">${missing.map(s => App.esc(s.label)).join(', ')}: ${c.missing || 'no value'}</p>` : '');
      tip.hidden = false;
      const w = el.clientWidth, tw = tip.offsetWidth, px = X(xv) / geom.width * w;
      let left = px + 14;
      if (left + tw > w) left = px - tw - 14;
      tip.style.left = `${Math.max(0, left)}px`;
      tip.style.top = `${m.top}px`;
    };
    const hide = () => { chart.index = null; tip.hidden = true; const g = svg.querySelector('.hover'); if (g) g.innerHTML = ''; };
    const nearest = clientX => {
      const box = svg.getBoundingClientRect();
      const x = (clientX - box.left) / box.width * geom.width;
      const xs = chart.cfg.xs;
      let best = 0;
      xs.forEach((v, i) => { if (Math.abs(geom.X(v) - x) < Math.abs(geom.X(xs[best]) - x)) best = i; });
      return best;
    };
    hit.addEventListener('pointermove', e => { if (geom) show(nearest(e.clientX)); });
    hit.addEventListener('pointerdown', e => { if (geom) show(nearest(e.clientX)); });
    hit.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') hide(); });
    hit.addEventListener('blur', hide);
    hit.addEventListener('keydown', e => {
      const n = chart.cfg.xs.length;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const step = e.key === 'ArrowRight' ? 1 : -1;
        show(chart.index == null ? (step > 0 ? 0 : n - 1) : App.clamp(chart.index + step, 0, n - 1));
      } else if (e.key === 'Escape') hide();
    });

    let lastWidth = 0;
    new ResizeObserver(() => { if (el.clientWidth !== lastWidth) { lastWidth = el.clientWidth; draw(); } }).observe(el);
    chart.redraw = draw;
    draw();
    return chart;
  };

  // HTML table. `num` lists numeric columns; the first column of each row is a row header.
  App.table = (head, rows, {num = [], cls = 'stack'} = {}) =>
    `<table class="${cls}"><thead><tr>${head.map((h, i) => `<th${num.includes(i) ? ' class="num"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${
      rows.map(r => `<tr>${r.map((c, i) => `<td${num.includes(i) ? ' class="num"' : ''}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}

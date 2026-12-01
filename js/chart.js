// Two small SVG charts with hover/focus tooltips:
//   lineChart: one series over time (sustained load)
//   barChart:  one value per thread
// Colours come from CSS classes (see style.css), never from the data.
const NS = 'http://www.w3.org/2000/svg';

function s(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (parent) parent.append(e);
  return e;
}

function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}

function ticks(max, n = 4) {
  const step = max / n;
  return Array.from({ length: n + 1 }, (_, i) => i * step);
}

function tipBox(host) {
  let tip = host.querySelector('.ch-tip');
  if (!tip) {
    tip = document.createElement('div');
    tip.className = 'ch-tip';
    tip.setAttribute('role', 'status');
    tip.hidden = true;
    const v = document.createElement('strong');
    const l = document.createElement('span');
    tip.append(v, l);
    host.append(tip);
  }
  return {
    show(x, y, value, label) {
      tip.firstChild.textContent = value;
      tip.lastChild.textContent = label;
      tip.hidden = false;
      const hw = host.clientWidth;
      const tw = tip.offsetWidth;
      tip.style.left = `${Math.min(Math.max(0, x - tw / 2), hw - tw)}px`;
      tip.style.top = `${Math.max(0, y - tip.offsetHeight - 10)}px`;
    },
    hide() { tip.hidden = true; },
  };
}

// opts: { values, fmtY(v) -> string, labelX(i) -> string, height }
export function lineChart(host, opts) {
  const { values, fmtY, labelX, height = 180 } = opts;
  host.classList.add('ch');
  host.querySelector('svg')?.remove();
  const W = Math.max(260, host.clientWidth || 320);
  const H = height;
  const n = values.length;
  const endText = n ? fmtY(values[n - 1]) : '';
  const m = { l: 44, r: Math.max(24, endText.length * 7 + 14), t: 12, b: 26 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const max = niceMax(Math.max(...values, 0.001) * 1.08);
  const x = (i) => m.l + (n <= 1 ? iw / 2 : (i / (n - 1)) * iw);
  const y = (v) => m.t + ih - (v / max) * ih;

  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': opts.title || '' });
  for (const tv of ticks(max)) {
    s('line', { class: tv === 0 ? 'ch-axis' : 'ch-grid', x1: m.l, x2: m.l + iw, y1: y(tv), y2: y(tv) }, svg);
    const lab = s('text', { class: 'ch-tick', x: m.l - 6, y: y(tv), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, svg);
    lab.textContent = fmtY(tv, true);
  }
  // x ticks: start, middle, end
  const xt = n > 2 ? [0, Math.floor((n - 1) / 2), n - 1] : [...Array(n).keys()];
  for (const i of xt) {
    const lab = s('text', { class: 'ch-tick', x: x(i), y: H - 6, 'text-anchor': i === 0 ? 'start' : i === n - 1 ? 'end' : 'middle' }, svg);
    lab.textContent = labelX(i, true);
  }
  if (n > 0) {
    const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`);
    if (n > 1) {
      s('path', { class: 'ch-area', d: `M${x(0)},${y(0)} L${pts.join(' L')} L${x(n - 1)},${y(0)} Z` }, svg);
      s('path', { class: 'ch-line', d: `M${pts.join(' L')}` }, svg);
    }
    const last = n - 1;
    s('circle', { class: 'ch-dot', cx: x(last), cy: y(values[last]), r: 4 }, svg);
    const endLab = s('text', { class: 'ch-label', x: x(last) + 8, y: y(values[last]), 'dominant-baseline': 'middle' }, svg);
    endLab.textContent = endText;
  }
  const cross = s('line', { class: 'ch-cross', x1: 0, x2: 0, y1: m.t, y2: m.t + ih, visibility: 'hidden' }, svg);
  const hot = s('circle', { class: 'ch-dot', r: 4, visibility: 'hidden' }, svg);
  const hit = s('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent', tabindex: 0 }, svg);
  host.prepend(svg);
  const tip = tipBox(host);
  const at = (i) => {
    i = Math.max(0, Math.min(n - 1, i));
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i));
    cross.setAttribute('visibility', 'visible');
    hot.setAttribute('cx', x(i)); hot.setAttribute('cy', y(values[i]));
    hot.setAttribute('visibility', 'visible');
    const r = svg.getBoundingClientRect();
    const k = r.width / W;
    tip.show(x(i) * k, y(values[i]) * k, fmtY(values[i]), labelX(i));
    return i;
  };
  const off = () => { cross.setAttribute('visibility', 'hidden'); hot.setAttribute('visibility', 'hidden'); tip.hide(); };
  let cur = n - 1;
  hit.addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    cur = at(Math.round(((px - m.l) / iw) * (n - 1)));
  });
  hit.addEventListener('pointerleave', off);
  hit.addEventListener('focus', () => { cur = at(cur); });
  hit.addEventListener('blur', off);
  hit.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { cur = at(cur - 1); e.preventDefault(); }
    if (e.key === 'ArrowRight') { cur = at(cur + 1); e.preventDefault(); }
  });
}

// opts: { values, labels, fmtV(v) -> string, height }
export function barChart(host, opts) {
  const { values, labels, fmtV, height = 160 } = opts;
  host.classList.add('ch');
  host.querySelector('svg')?.remove();
  const W = Math.max(260, host.clientWidth || 320);
  const H = height;
  const m = { l: 44, r: 8, t: 18, b: 22 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const n = values.length;
  const max = niceMax(Math.max(...values, 0.001) * 1.05);
  const band = iw / n;
  const bw = Math.max(3, Math.min(24, band - 2)); // capped thickness, >= 2px surface gap
  const y = (v) => m.t + ih - (v / max) * ih;
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: 'img', 'aria-label': opts.title || '' });
  for (const tv of ticks(max, 3)) {
    s('line', { class: tv === 0 ? 'ch-axis' : 'ch-grid', x1: m.l, x2: m.l + iw, y1: y(tv), y2: y(tv) }, svg);
    const lab = s('text', { class: 'ch-tick', x: m.l - 6, y: y(tv), 'text-anchor': 'end', 'dominant-baseline': 'middle' }, svg);
    lab.textContent = fmtV(tv, true);
  }
  const iMax = values.indexOf(Math.max(...values));
  const iMin = values.indexOf(Math.min(...values));
  const tip = tipBox(host);
  values.forEach((v, i) => {
    const cx = m.l + band * i + band / 2;
    const top = y(v);
    const h = Math.max(0, y(0) - top);
    const r = Math.min(4, bw / 2, h);
    const x0 = cx - bw / 2, x1 = cx + bw / 2, base = y(0);
    // rounded data end, square at the baseline
    const d = `M${x0},${base} L${x0},${top + r} Q${x0},${top} ${x0 + r},${top} L${x1 - r},${top} Q${x1},${top} ${x1},${top + r} L${x1},${base} Z`;
    const g = s('g', { class: 'ch-barg', tabindex: 0, role: 'img', 'aria-label': `${labels[i]}: ${fmtV(v)}` }, svg);
    s('rect', { x: m.l + band * i, y: m.t, width: band, height: ih, fill: 'transparent' }, g);
    s('path', { class: 'ch-bar', d }, g);
    const show = () => {
      const rr = svg.getBoundingClientRect();
      const k = rr.width / W;
      tip.show(cx * k, top * k, fmtV(v), labels[i]);
    };
    g.addEventListener('pointerenter', show);
    g.addEventListener('pointerleave', () => tip.hide());
    g.addEventListener('focus', show);
    g.addEventListener('blur', () => tip.hide());
    if ((i === iMax || i === iMin) && n > 1 && values[iMax] !== values[iMin]) {
      const lab = s('text', { class: 'ch-label', x: cx, y: top - 5, 'text-anchor': 'middle' }, svg);
      lab.textContent = fmtV(v);
    }
  });
  if (n <= 16) {
    values.forEach((_, i) => {
      const lab = s('text', { class: 'ch-tick', x: m.l + band * i + band / 2, y: H - 6, 'text-anchor': 'middle' }, svg);
      lab.textContent = String(i + 1);
    });
  }
  host.prepend(svg);
}

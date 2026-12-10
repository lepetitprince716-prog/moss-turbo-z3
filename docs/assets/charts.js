/* MOSS-Image-Base Turbo v1 — chart renderers (SVG). */
(function () {
"use strict";
const NS = {};
(function partCore(NS) {
  const P = { paper: '#090E0C', plate: '#121C17', ink: '#ECF3ED', ink2: '#8FA899', grid: '#1B2B23', axis: '#3C5447', turbo: '#7DE08A', zero: '#65BBD0', base: '#62786C', te: '#283931', dark: '#C5DACB', white: '#090E0C' };
  const FAM = { base: P.base, zero: P.zero, turbo: P.turbo };
  const TYPE = {
    web: { tick: 12, label: 13, small: 12, title: 14, big: 15, line: 1, dot: 4.5, bar: 22, gap: 2 },
    card: { tick: 17, label: 19, small: 16, title: 21, big: 22, line: 1.5, dot: 6, bar: 30, gap: 3 },
  };
  let mctx = null;
  const tw = (text, size, weight) => {
    if (!mctx) mctx = document.createElement('canvas').getContext('2d');
    mctx.font = (weight || 400) + ' ' + size + 'px Inter';
    return mctx.measureText(String(text)).width;
  };
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const f = (v, d) => (+v).toFixed(d);
  const r1 = v => Math.round(v * 10) / 10;
  const lin = (d0, d1, a, b) => v => a + (v - d0) / (d1 - d0) * (b - a);
  const logS = (d0, d1, a, b) => v => a + (Math.log(v) - Math.log(d0)) / (Math.log(d1) - Math.log(d0)) * (b - a);
  const attrs = o => Object.entries(o).filter(([, v]) => v !== undefined && v !== null && v !== false).map(([k, v]) => ' ' + k + '="' + esc(v) + '"').join('');
  const el = (tag, o, inner) => inner === undefined ? '<' + tag + attrs(o || {}) + '/>' : '<' + tag + attrs(o || {}) + '>' + inner + '</' + tag + '>';
  const txt = (x, y, s, o) => {
    o = o || {};
    const a = { x: r1(x), y: r1(y), 'font-size': o.size || 12, 'font-weight': o.weight || 400, fill: o.fill || P.ink, 'text-anchor': o.anchor || 'start', 'dominant-baseline': o.base || 'alphabetic', 'font-family': o.family || 'Inter', class: o.cls };
    if (o.tnum) a['font-variant-numeric'] = 'tabular-nums';
    if (o.halo) Object.assign(a, { stroke: P.paper, 'stroke-width': o.halo, 'paint-order': 'stroke', 'stroke-linejoin': 'round' });
    return el('text', a, esc(s));
  };
  const line = (x1, y1, x2, y2, stroke, w, o) => el('line', Object.assign({ x1: r1(x1), y1: r1(y1), x2: r1(x2), y2: r1(y2), stroke, 'stroke-width': w || 1, 'shape-rendering': (x1 === x2 || y1 === y2) ? 'crispEdges' : undefined }, o || {}));
  const tip = (mode, v, l, d) => mode === 'card' ? {} : { 'data-tip': JSON.stringify({ v, l, d: d || '' }), tabindex: 0, class: 'mark' };
  const colBar = (x, y0, wdt, y1, r) => {
    const top = Math.min(y0, y1), h = Math.abs(y1 - y0);
    if (h <= 0.5) return 'M' + r1(x) + ' ' + r1(y0) + 'h' + r1(wdt);
    const rr = Math.min(r, h, wdt / 2);
    return 'M' + r1(x) + ' ' + r1(y0) + 'V' + r1(top + rr) + 'Q' + r1(x) + ' ' + r1(top) + ' ' + r1(x + rr) + ' ' + r1(top) + 'H' + r1(x + wdt - rr) + 'Q' + r1(x + wdt) + ' ' + r1(top) + ' ' + r1(x + wdt) + ' ' + r1(top + rr) + 'V' + r1(y0) + 'Z';
  };
  const rowBar = (x0, y, x1, hgt, r) => {
    const w = x1 - x0;
    if (w <= 0.5) return 'M' + r1(x0) + ' ' + r1(y) + 'v' + r1(hgt);
    const rr = Math.min(r, w, hgt / 2);
    return 'M' + r1(x0) + ' ' + r1(y) + 'H' + r1(x1 - rr) + 'Q' + r1(x1) + ' ' + r1(y) + ' ' + r1(x1) + ' ' + r1(y + rr) + 'V' + r1(y + hgt - rr) + 'Q' + r1(x1) + ' ' + r1(y + hgt) + ' ' + r1(x1 - rr) + ' ' + r1(y + hgt) + 'H' + r1(x0) + 'Z';
  };
  const ticksNice = (d0, d1, n) => {
    const span = d1 - d0, step0 = span / Math.max(1, n), mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const err = step0 / mag, step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
    const out = []; for (let v = Math.ceil(d0 / step - 1e-9) * step; v <= d1 + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  };
  const placer = (bounds) => {
    const boxes = [];
    const hit = (b) => boxes.some(o => !(b.x + b.w + 3 <= o.x || o.x + o.w + 3 <= b.x || b.y + b.h + 2 <= o.y || o.y + o.h + 2 <= b.y));
    const inside = b => b.x >= bounds.x && b.y >= bounds.y && b.x + b.w <= bounds.x + bounds.w && b.y + b.h <= bounds.y + bounds.h;
    return {
      block: (b) => boxes.push(b),
      place: (cands) => { for (const c of cands) if (inside(c) && !hit(c)) { boxes.push(c); return c; } return null; },
      boxes,
    };
  };
  const svgWrap = (w, h, inner, o) => el('svg', Object.assign({ xmlns: 'http://www.w3.org/2000/svg', viewBox: '0 0 ' + w + ' ' + h, width: w, height: h, role: 'img', 'font-family': 'Inter' }, o || {}), inner);
  Object.assign(NS, { P, FAM, TYPE, tw, esc, f, r1, lin, logS, el, txt, line, tip, colBar, rowBar, ticksNice, placer, svgWrap, attrs });
})(NS);
(function partUtil(NS) {
  const byWords = (s, maxW, size, weight) => {
    const lines = []; let cur = '';
    for (const w of String(s).split(' ')) { const t = cur ? cur + ' ' + w : w; if (cur && NS.tw(t, size, weight) > maxW) { lines.push(cur); cur = w; } else cur = t; }
    if (cur) lines.push(cur);
    return lines;
  };
  NS.wrapText = (s, maxW, size, weight) => {
    s = String(s);
    if (NS.tw(s, size, weight) <= maxW || !s.includes(' · ')) return byWords(s, maxW, size, weight);
    const lines = []; let cur = '';
    for (const ch of s.split(' · ')) {
      const t = cur ? cur + ' · ' + ch : ch;
      if (NS.tw(t, size, weight) <= maxW) { cur = t; continue; }
      if (cur) lines.push(cur);
      if (NS.tw(ch, size, weight) <= maxW) cur = ch; else { const ws = byWords(ch, maxW, size, weight); cur = ws.pop(); lines.push(...ws); }
    }
    if (cur) lines.push(cur);
    return lines;
  };
})(NS);
(function partLabels(NS) {
  const { P, tw, txt, line } = NS;
  NS.labelPoints = (items, pl, T) => {
    let out = '';
    const inBox = (x, y, o, m) => x >= o.x - m && x <= o.x + o.w + m && y >= o.y - m && y <= o.y + o.h + m;
    const segFree = (ax, ay, bx, by, skip) => {
      const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 3));
      for (let s = 0; s <= n; s++) { const x = ax + (bx - ax) * s / n, y = ay + (by - ay) * s / n; for (const o of pl.boxes) if (!skip(o) && inBox(x, y, o, 1)) return false; }
      return true;
    };
    for (const it of items) {
      const w = tw(it.text, T.label, it.weight || 500), h = T.label + 2, d = T.dot + 5;
      const cands = [];
      for (const k of [0, 1, 2, 3, 4, 5]) {
        const dd = d + k * (T.label + 4), dx = d + k * 8;
        cands.push({ x: it.x + dx, y: it.y - h / 2, w, h }, { x: it.x - dx - w, y: it.y - h / 2, w, h }, { x: it.x - w / 2, y: it.y - dd - h, w, h }, { x: it.x - w / 2, y: it.y + dd, w, h }, { x: it.x + 4, y: it.y + dd, w, h }, { x: it.x - w - 4, y: it.y + dd, w, h }, { x: it.x + 4, y: it.y - dd - h, w, h }, { x: it.x - w - 4, y: it.y - dd - h, w, h });
      }
      let b = null, lead = null;
      for (const c of cands) {
        if (pl.place([c]) !== c) continue;
        const nx = Math.max(c.x, Math.min(it.x, c.x + c.w)), ny = Math.max(c.y, Math.min(it.y, c.y + c.h));
        const gap = Math.hypot(nx - it.x, ny - it.y);
        if (gap <= d + 6) { b = c; break; }
        const ang = Math.atan2(ny - it.y, nx - it.x);
        const sx = it.x + Math.cos(ang) * (T.dot + 3), sy = it.y + Math.sin(ang) * (T.dot + 3), ex = nx - Math.cos(ang) * 3, ey = ny - Math.sin(ang) * 3;
        if (segFree(sx, sy, ex, ey, o => o === c || inBox(it.x, it.y, o, 1))) { b = c; lead = [sx, sy, ex, ey]; break; }
        pl.boxes.pop();
      }
      if (!b) continue;
      if (lead) out += line(lead[0], lead[1], lead[2], lead[3], P.axis, 1);
      out += txt(b.x, b.y + b.h - 4, it.text, { size: T.label, weight: it.weight || 500, fill: P.ink });
    }
    return out;
  };
})(NS);
(function partPareto(NS) {
  const { P, FAM, TYPE, tw, f, lin, logS, el, txt, line, tip, placer, ticksNice } = NS;
  NS.legend = (items, x, y, T, maxW) => {
    let cx = x, cy = y, out = '';
    for (const it of items) {
      const lw = tw(it.label, T.small, 500) + 22;
      if (cx + lw > x + maxW && cx > x) { cx = x; cy += T.small + 10; }
      const sw = it.kind === 'line' ? line(cx, cy - T.small * 0.32, cx + 14, cy - T.small * 0.32, it.color, 2.5) : it.kind === 'rect' ? el('rect', { x: cx, y: cy - T.small * 0.78, width: 12, height: T.small * 0.9, rx: 2, fill: it.color }) : el('circle', { cx: cx + 6, cy: cy - T.small * 0.34, r: T.dot * 0.95, fill: it.color });
      out += sw + txt(cx + 20, cy, it.label, { size: T.small, weight: 500, fill: P.ink2 });
      cx += lw + 16;
    }
    return { svg: out, bottom: cy + 6 };
  };
  NS.pareto = (D, W, H, mode) => {
    const T = TYPE[mode];
    const Q = D.quality, cold = r => r.cold;
    const panels = [
      { key: 'sigImg', title: 'Semantic similarity · SigLIP2 image', dom: [0.925, 1.005], ticks: [0.94, 0.96, 0.98, 1.0] },
      { key: 'dino', title: 'Structural similarity · DINOv2', dom: [0.72, 1.01], ticks: [0.75, 0.8, 0.85, 0.9, 0.95, 1.0] },
      { key: 'sigTxt', title: 'Prompt alignment · SigLIP2 text', dom: [0.18, 0.222], ticks: [0.18, 0.19, 0.2, 0.21, 0.22] },
    ];
    const wide = W >= 860;
    let out = '';
    const lg = NS.legend([{ label: 'Base 50-step INT8 (reference)', color: FAM.base }, { label: 'Zero-training schedules', color: FAM.zero }, { label: 'Turbo v1', color: FAM.turbo }], 0, T.small + 2, T, W);
    out += lg.svg;
    const top = lg.bottom + (mode === 'card' ? 22 : 16);
    const gapX = mode === 'card' ? 56 : 40, gapY = 34;
    const cols = wide ? 3 : 1;
    const pw = (W - gapX * (cols - 1)) / cols;
    const xTitleH = T.tick + 14;
    const ph = wide ? (H - top - xTitleH) : Math.max(220, (H - top - xTitleH - gapY * 2) / 3);
    const ml = tw('0.000', T.tick) + 10, mr = 8, mt = T.title + 16, mb = T.tick + 14;
    panels.forEach((pn, i) => {
      const ox = wide ? i * (pw + gapX) : 0, oy = top + (wide ? 0 : i * (ph + gapY));
      const x0 = ox + ml, x1 = ox + pw - mr, y0 = oy + ph - mb, y1 = oy + mt;
      const X = logS(2, 20, x0, x1), Y = lin(pn.dom[0], pn.dom[1], y0, y1);
      out += txt(ox, oy + T.title, pn.title, { size: T.title, weight: 600 });
      for (const t of pn.ticks) { const y = Y(t); out += line(x0, y, x1, y, P.grid, 1) + txt(x0 - 8, y + T.tick * 0.35, t.toFixed(pn.key === 'dino' ? 2 : 2), { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
      out += line(x0, y0, x1, y0, P.axis, 1);
      for (const t of [2, 3, 5, 10, 20]) { const x = X(t); out += line(x, y0, x, y0 + 4, P.axis, 1) + txt(x, y0 + T.tick + 6, String(t), { size: T.tick, fill: P.ink2, anchor: 'middle', tnum: true }); }
      if (pn.key === 'sigTxt') { const b = Q[0].sigTxt.v, y = Y(b); out += line(x0, y, x1, y, P.base, 1.5, { 'stroke-dasharray': null }); out += txt(x1, y - 7, 'Base 50-step ' + b.toFixed(4), { size: T.small, fill: P.ink2, anchor: 'end' }); }
      const zs = Q.filter(r => r.group === 'zero').sort((a, b) => a.cold - b.cold);
      out += el('polyline', { points: zs.map(r => NS.r1(X(r.cold)) + ',' + NS.r1(Y(r[pn.key].v))).join(' '), fill: 'none', stroke: FAM.zero, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round', opacity: 0.55 });
      const pl = placer({ x: x0 + 2, y: y1 - 6, w: x1 - x0 - 2, h: y0 - y1 + 2 });
      const pts = Q.map(r => ({ r, x: X(r.cold), y: Y(r[pn.key].v) }));
      for (const p of pts) { pl.block({ x: p.x - T.dot - 2, y: p.y - T.dot - 2, w: T.dot * 2 + 4, h: T.dot * 2 + 4 }); const m = p.r[pn.key]; if (m.lo !== undefined && !(p.r.group === 'base' && pn.key !== 'sigTxt')) pl.block({ x: p.x - 2, y: Y(m.hi), w: 4, h: Y(m.lo) - Y(m.hi) }); }
      for (const p of pts) {
        const r = p.r, m = r[pn.key], c = FAM[r.group];
        if (m.lo !== undefined && !(r.group === 'base' && pn.key !== 'sigTxt')) out += line(p.x, Y(m.lo), p.x, Y(m.hi), c, mode === 'card' ? 2.5 : 1.75, { 'stroke-linecap': 'round', opacity: 0.85 });
      }
      for (const p of pts) {
        const r = p.r, m = r[pn.key], c = FAM[r.group];
        const ci = (m.lo !== undefined && !(r.group === 'base' && pn.key !== 'sigTxt')) ? ' · 95% CI ' + m.lo.toFixed(4) + '–' + m.hi.toFixed(4) : '';
        out += el('circle', Object.assign({ cx: NS.r1(p.x), cy: NS.r1(p.y), r: T.dot, fill: c, stroke: P.paper, 'stroke-width': 2 }, tip(mode, m.v.toFixed(4), r.label, r.cold.toFixed(2) + ' s cold · ' + r.nfe + ' NFE' + ci)));
      }
      if (i === 0) {
        const names = { 'Base 50-step INT8': 'Base 50-step', 'tcfg_20': 'tcfg_20', 'tcfg_15 + AB2': 'tcfg_15 + AB2', 'tcfg_15_reuse20': 'tcfg_15_reuse20', 'Turbo v1 · INT8': '10 steps', 'Turbo v1 · INT8 + W4A8 text encoder': '10 steps + W4A8 TE', 'Turbo v1 · INT8 · 8 steps': '8 steps' };
        const order = ['Base 50-step INT8', 'tcfg_15_reuse20', 'tcfg_15 + AB2', 'tcfg_20', 'Turbo v1 · INT8 · 8 steps', 'Turbo v1 · INT8 + W4A8 text encoder', 'Turbo v1 · INT8'];
        out += NS.labelPoints(order.map(lab => { const p = pts.find(q => q.r.label === lab); return { x: p.x, y: p.y, text: names[lab] }; }), pl, T);
      }
    });
    const axY = wide ? (H - 4) : (top + 3 * ph + 2 * gapY + T.tick + 6);
    out += txt(W / 2, axY, 'Cold-prompt latency on RTX 5080, seconds (log scale)', { size: T.small, fill: P.ink2, anchor: 'middle' });
    return { svg: out, h: wide ? H : axY + 6 };
  };
})(NS);
(function partWaterfall(NS) {
  const { P, FAM, TYPE, tw, lin, el, txt, line, tip, colBar, rowBar } = NS;
  NS.waterfallSteps = (D) => {
    const L = D.lat5080, by = k => L.find(r => r.label === k);
    const b = by('Base 50-step BF16');
    const steps = [
      { name: 'Base 50-step', sub: 'BF16 · 100 NFE', v: b.cold, fam: 'base' },
      { name: 'INT8 weights', sub: 'Hadamard-rotated · 100 NFE', v: by('Base 50-step INT8').cold, fam: 'base' },
      { name: 'Zero-training schedule', sub: 'tcfg_15 + AB2 · 24 NFE', v: by('tcfg_15 + AB2').cold, fam: 'zero' },
      { name: 'Turbo v1 distillation', sub: 'INT8 · 10 NFE · CFG 1.0', v: by('Turbo v1 · INT8').cold, fam: 'turbo' },
      { name: 'Slim text encoder', sub: 'W4A8 Qwen3.5-9B · 10 NFE', v: by('Turbo v1 · INT8 + W4A8 text encoder').cold, fam: 'turbo' },
    ];
    steps.forEach((s, i) => { s.x = i === 0 ? '1.0×' : (b.cold / s.v).toFixed(1) + '×'; s.delta = i ? +(steps[i - 1].v - s.v).toFixed(2) : 0; });
    steps[4].x = D.headline.speedup.toFixed(1) + '×';
    const warm = { name: 'Repeat prompt', sub: 'text encoding cached · 8 NFE', v: D.headline.warm8, fam: 'turbo', x: D.headline.warm8x.toFixed(1) + '×', vs: 'vs 49.28 s cold' };
    return { steps, warm };
  };
  NS.waterfall = (D, W, H, mode) => {
    const T = TYPE[mode];
    const { steps, warm } = NS.waterfallSteps(D);
    const cols = steps.concat([warm]), last = steps.length - 1;
    let out = '';
    if (W >= 640) {
      const left = tw('50 s', T.tick) + 14, gapSlot = 0.6, slotW = (W - left) / (cols.length + gapSlot);
      const L = cols.map(s => ({ name: NS.wrapText(s.name, slotW - 12, T.label, 600), sub: NS.wrapText(s.sub, slotW - 12, T.small, 400) }));
      const nL = Math.max(...L.map(l => l.name.length)), sL = Math.max(...L.map(l => l.sub.length));
      const lh = T.label + 5, sh = T.small + 5;
      const nameH = 12 + T.label + (nL - 1) * lh + sL * sh + T.big + 10 + T.small + 10;
      const top = T.label + 18, bottom = H - nameH;
      const Y = lin(0, 52, bottom, top);
      for (const t of [0, 10, 20, 30, 40, 50]) { const y = Y(t); out += line(left, y, W, y, t ? P.grid : P.axis, 1) + txt(left - 8, y + T.tick * 0.35, t + (t === 50 ? ' s' : ''), { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
      const bw = Math.min(mode === 'card' ? 64 : 44, slotW * 0.42);
      cols.forEach((s, i) => {
        const isWarm = i === steps.length;
        const cx = left + slotW * (i + 0.5 + (isWarm ? gapSlot : 0)), x = cx - bw / 2, c = FAM[s.fam];
        if (isWarm) { const sx = cx - slotW * (0.5 + gapSlot / 2); out += line(sx, top, sx, bottom, P.grid, 1); }
        if (i > 0 && !isWarm) {
          const yPrev = Y(steps[i - 1].v), yCur = Y(s.v);
          out += el('rect', { x: NS.r1(x), y: NS.r1(yPrev), width: NS.r1(bw), height: NS.r1(yCur - yPrev - 2), rx: 3, fill: P.plate });
          const dl = '−' + s.delta.toFixed(2) + ' s';
          if (yCur - yPrev > T.small + 12) out += txt(cx, (yPrev + yCur) / 2 + T.small * 0.35, dl, { size: T.small, weight: 600, fill: P.ink2, anchor: 'middle', tnum: true });
          else out += txt(cx, yPrev - 8, dl, { size: T.small, weight: 600, fill: P.ink2, anchor: 'middle', tnum: true });
        }
        out += el('path', Object.assign({ d: colBar(x, bottom, bw, Y(s.v), 4), fill: c }, tip(mode, s.v.toFixed(2) + ' s', s.name, s.sub + ' · ' + s.x + (isWarm ? ' vs 49.28 s cold' : ' vs Base 50-step BF16'))));
        if (i === 0 || isWarm) out += txt(cx, Y(s.v) - 8, s.v.toFixed(2) + ' s', { size: T.label, weight: 600, anchor: 'middle', tnum: true });
        else out += txt(cx + bw / 2 + 6, Y(s.v) + T.label * 0.35 - (bottom - Y(s.v) < 10 ? 6 : 0), s.v.toFixed(2) + ' s', { size: T.label, weight: 600, tnum: true });
        let ty = bottom + 12 + T.label;
        L[i].name.forEach((l, k) => out += txt(cx, ty + k * lh, l, { size: T.label, weight: 600, anchor: 'middle' }));
        ty += (nL - 1) * lh + sh;
        L[i].sub.forEach((l, k) => out += txt(cx, ty + k * sh, l, { size: T.small, fill: P.ink2, anchor: 'middle' }));
        ty += (sL - 1) * sh + T.big + 10;
        out += txt(cx, ty, s.x, { size: T.big, weight: 700, anchor: 'middle', fill: i === last ? P.turbo : P.ink });
        if (isWarm) out += txt(cx, ty + T.small + 8, s.vs, { size: T.small, fill: P.ink2, anchor: 'middle' });
      });
      return { svg: out, h: H };
    }
    const rowH = T.label + T.small + 48, top = 4, right = W - (tw('49.28 s', T.label, 600) + 10);
    const X = lin(0, 50, 0, right);
    cols.forEach((s, i) => {
      const isWarm = i === steps.length;
      const y = top + i * rowH + (isWarm ? 14 : 0);
      if (isWarm) out += line(0, y - 10, W, y - 10, P.grid, 1);
      out += txt(0, y + T.label, s.name, { size: T.label, weight: 600 }) + txt(W, y + T.label, s.x, { size: T.label, weight: 700, anchor: 'end', fill: i === last ? P.turbo : P.ink });
      const by = y + T.label + 8, bh = 12;
      if (i > 0 && !isWarm) out += el('rect', { x: NS.r1(X(s.v) + 2), y: by, width: NS.r1(X(steps[i - 1].v) - X(s.v) - 2), height: bh, rx: 3, fill: P.plate });
      out += el('path', Object.assign({ d: rowBar(0, by, X(s.v), bh, 3), fill: FAM[s.fam] }, tip(mode, s.v.toFixed(2) + ' s', s.name, s.sub)));
      out += txt(X(i > 0 && !isWarm ? steps[i - 1].v : s.v) + 6, by + bh - 1, s.v.toFixed(2) + ' s', { size: T.small, weight: 600, tnum: true });
      out += txt(0, by + bh + T.small + 6, isWarm ? s.sub + ' · ' + s.vs : s.sub, { size: T.small, fill: P.ink2 });
    });
    return { svg: out, h: top + cols.length * rowH + 20 };
  };
  NS.ablation = (D, W, H, mode) => {
    const T = TYPE[mode];
    const te = D.te, ld = D.loraDelivery, cp = D.compile;
    const dual = ld.filter(r => r.case !== '1 style LoRA');
    const groups = [
      { title: 'Text encoder · cold prompt, 10 steps', rows: [{ l: 'BF16 Qwen3.5-9B', v: te[0].cold, d: te[0].vram.toFixed(2) + ' GiB peak' }, { l: 'Row-W8A16 slim', v: te[1].cold, d: te[1].vram.toFixed(2) + ' GiB peak' }, { l: 'W4A8 slim', v: te[2].cold, d: te[2].vram.toFixed(2) + ' GiB peak', win: true }] },
      { title: 'Two LoRAs · cold prompt, 10 steps', rows: [{ l: 'LoraLoaderModelOnly', v: dual[0].cold, d: 'native ComfyUI 0.46 loader', win: true }, { l: 'Parallel hook · packed BF16', v: dual[1].cold, d: 'MOSSQuantLoRADelivery' }, { l: 'Parallel hook · FP32 reference', v: dual[2].cold, d: 'MOSSQuantLoRADelivery' }] },
      { title: 'torch.compile · BF16 + Fused-QKV LoRA, repeat prompt', rows: [{ l: 'Eager', v: cp.bf16Eager.warm, d: cp.bf16Eager.cold.toFixed(2) + ' s cold' }, { l: 'Compiled', v: cp.bf16Compiled.warm, d: cp.bf16Compiled.cold.toFixed(2) + ' s cold · ' + cp.bf16Compiled.warmup.toFixed(2) + ' s warm-up', win: true }] },
    ];
    const narrow = W < 420;
    const labW = narrow ? 0 : Math.max(...groups.flatMap(g => g.rows.map(r => tw(r.l, T.label, 600)))) + 14;
    const x0 = labW, x1 = W - (tw('23.35 s', T.label, 600) + 10), X = lin(0, 24, x0, x1);
    let out = '', y = 0;
    const bh0 = narrow ? 12 : Math.min(T.bar, 24), rh = narrow ? T.label + bh0 + 18 : Math.max(bh0, T.label + 8) + 8;
    for (const g of groups) {
      NS.wrapText(g.title, W, T.title, 600).forEach(l => { out += txt(0, y + T.title, l, { size: T.title, weight: 600 }); y += T.title + 6; });
      y += 8;
      for (const r of g.rows) {
        let by = y + (rh - bh0) / 2;
        if (narrow) { out += txt(0, y + T.label, r.l, { size: T.label, weight: r.win ? 600 : 400, fill: r.win ? P.ink : P.ink2 }); by = y + T.label + 6; }
        else out += txt(x0 - 12, by + bh0 / 2 + T.label * 0.35, r.l, { size: T.label, weight: r.win ? 600 : 400, anchor: 'end', fill: r.win ? P.ink : P.ink2 });
        out += el('path', Object.assign({ d: rowBar(x0, by, X(r.v), bh0, 4), fill: r.win ? P.turbo : P.base }, tip(mode, r.v.toFixed(2) + ' s', r.l, r.d)));
        out += txt(X(r.v) + 8, by + bh0 / 2 + T.label * 0.35, r.v.toFixed(2) + ' s', { size: T.label, weight: 600, tnum: true });
        y += rh;
      }
      y += mode === 'card' ? 20 : 16;
    }
    return { svg: out, h: y - 12 };
  };
})(NS);
(function partGpu(NS) {
  const { P, FAM, TYPE, tw, lin, el, txt, line, tip, rowBar } = NS;
  NS.gpuStages = (D, W, H, mode) => {
    const T = TYPE[mode];
    const g4 = D.lat4060, g5 = D.lat5080;
    const by = (L, k) => L.find(r => r.label === k);
    const groups = [
      { name: 'RTX 4060 Ti 16GB', sub: 'ComfyUI 0.42.1, no custom nodes', rows: ['Base 50-step BF16', 'Base 50-step INT8', 'Turbo v1 · BF16', 'Turbo v1 · INT8', 'Turbo v1 · INT8 · 8 steps'].map(k => by(g4, k)) },
      { name: 'RTX 5080 16GB', sub: 'ComfyUI 0.46.0', rows: ['Base 50-step BF16', 'Base 50-step INT8', 'Turbo v1 · INT8', 'Turbo v1 · INT8 · 8 steps', 'Turbo v1 · INT8 + W4A8 text encoder'].map(k => by(g5, k)) },
    ];
    const short = { 'Base 50-step BF16': 'Base 50-step · BF16', 'Base 50-step INT8': 'Base 50-step · INT8', 'Turbo v1 · BF16': 'Turbo v1 · BF16', 'Turbo v1 · INT8': 'Turbo v1 · INT8', 'Turbo v1 · INT8 · 8 steps': 'Turbo v1 · INT8 · 8 steps', 'Turbo v1 · INT8 + W4A8 text encoder': 'Turbo v1 · INT8 + W4A8 TE' };
    const narrow = W < 640;
    const labW = narrow ? 0 : Math.max(...Object.values(short).map(s => tw(s, T.label, 500))) + 16;
    const valW = tw('130.57 s', T.label, 600) + 10;
    const x0 = labW, x1 = W - valW, X = lin(0, 135, x0, x1);
    const lg = NS.legend([{ label: 'Text encoding', color: P.te, kind: 'rect' }, { label: 'Diffusion (Base)', color: P.base, kind: 'rect' }, { label: 'Diffusion (Turbo v1)', color: P.turbo, kind: 'rect' }, { label: 'Decode + overhead', color: P.dark, kind: 'rect' }], 0, T.small + 2, T, W);
    let out = lg.svg, y = lg.bottom + 14;
    const bh = narrow ? 12 : Math.min(T.bar, 24), rh = narrow ? (T.label + bh + 22) : bh + 12;
    for (const g of groups) {
      out += txt(0, y + T.title, g.name, { size: T.title, weight: 600 }) + txt(tw(g.name, T.title, 600) + 10, y + T.title, g.sub, { size: T.small, fill: P.ink2 });
      y += T.title + 14;
      g.y0 = y - 4;
      for (const r of g.rows) {
        const lab = short[r.label];
        let by0 = y;
        if (narrow) { out += txt(0, y + T.label, lab, { size: T.label, weight: 500 }); by0 = y + T.label + 6; }
        else out += txt(x0 - 12, y + bh / 2 + T.label * 0.35, lab, { size: T.label, weight: 500, anchor: 'end', fill: r.group === 'turbo' ? P.ink : P.ink2 });
        const segs = [{ v: r.te, c: P.te, n: 'Text encoding' }, { v: r.dit, c: FAM[r.group], n: 'Diffusion' }, { v: Math.max(0, +(r.cold - r.te - r.dit).toFixed(2)), c: P.dark, n: 'Decode + overhead' }];
        let cx = 0;
        segs.forEach((s, i) => {
          const a = X(cx), b = X(cx + s.v);
          const last = i === segs.length - 1;
          const w = b - a - (last ? 0 : 1.5);
          if (w > 0.4) out += el(last ? 'path' : 'rect', Object.assign(last ? { d: rowBar(a, by0, Math.max(a + 0.6, b), bh, 3), fill: s.c } : { x: NS.r1(a), y: NS.r1(by0), width: NS.r1(Math.max(0.6, w)), height: bh, fill: s.c }, tip(mode, s.v.toFixed(2) + ' s', s.n, short[r.label] + ' · ' + g.name)));
          cx += s.v;
        });
        out += el('rect', Object.assign({ x: NS.r1(x0), y: NS.r1(by0 - 2), width: NS.r1(Math.max(4, X(r.cold) - x0)), height: bh + 4, fill: 'transparent' }, tip(mode, r.cold.toFixed(2) + ' s', short[r.label] + ' · ' + g.name, 'text ' + r.te.toFixed(2) + ' s · diffusion ' + r.dit.toFixed(2) + ' s · decode ' + r.vae.toFixed(2) + ' s')));
        out += txt(X(r.cold) + 8, by0 + bh / 2 + T.label * 0.35, r.cold.toFixed(2) + ' s', { size: T.label, weight: 600, tnum: true });
        y += rh;
      }
      g.y1 = y - (narrow ? 0 : 4);
      y += mode === 'card' ? 18 : 14;
    }
    let grid = '';
    for (const t of [0, 25, 50, 75, 100, 125]) { const x = X(t); for (const g of groups) grid += line(x, g.y0, x, g.y1, t ? P.grid : P.axis, 1); out += txt(x, y + T.tick - 4, t + (t === 125 ? ' s' : ''), { size: T.tick, fill: P.ink2, anchor: 'middle', tnum: true }); }
    return { svg: grid + out, h: y + T.tick + 8 };
  };
  NS.gpuLora = (D, W, H, mode) => {
    const T = TYPE[mode];
    const L = D.lora;
    const cfg = [{ k: 'baseCold', n: 'Base 50-step INT8', c: P.base }, { k: 'ab2Cold', n: 'tcfg_15 + AB2', c: P.zero }, { k: 'turboCold', n: 'Turbo v1 INT8', c: P.turbo }];
    const lg = NS.legend(cfg.map(c => ({ label: c.n, color: c.c, kind: 'rect' })), 0, T.small + 2, T, W);
    let out = lg.svg, y = lg.bottom + 12;
    const labW = Math.max(...L.map(r => tw(r.mode, T.label, 500))) + 14;
    const narrow = W < 520;
    const x0 = narrow ? 0 : labW, x1 = W - tw('18.40 s', T.label, 600) - 10, X = lin(0, 20, x0, x1);
    const bh = Math.max(8, Math.round(T.bar * 0.55)), gap = 3;
    for (const r of L) {
      if (narrow) { out += txt(0, y + T.label, r.mode, { size: T.label, weight: 600 }); y += T.label + 8; }
      else out += txt(x0 - 12, y + (bh * 3 + gap * 2) / 2 + T.label * 0.35, r.mode, { size: T.label, weight: 500, anchor: 'end' });
      cfg.forEach((c, i) => {
        const by = y + i * (bh + gap);
        out += el('path', Object.assign({ d: rowBar(x0, by, X(r[c.k]), bh, 3), fill: c.c }, tip(mode, r[c.k].toFixed(2) + ' s', c.n + ' · ' + r.mode, 'cold prompt, RTX 5080')));
        out += txt(X(r[c.k]) + 6, by + bh / 2 + T.small * 0.35, r[c.k].toFixed(2) + ' s', { size: T.small, weight: c.k === 'turboCold' ? 600 : 400, fill: c.k === 'turboCold' ? P.ink : P.ink2, tnum: true });
      });
      y += bh * 3 + gap * 2 + (mode === 'card' ? 18 : 14);
    }
    out += txt(0, y + T.small, 'Turbo v1 with the prompt cached: ' + L.map(r => r.turboWarm.toFixed(2)).join(' · ') + ' s', { size: T.small, weight: 600, fill: P.ink });
    return { svg: out, h: y + T.small + 6 };
  };
  NS.gpuVram = (D, W, H, mode) => {
    const T = TYPE[mode];
    const g5 = D.lat5080, g4 = D.lat4060, te = D.te, cap5 = D.meta.gpus.r5.vramGiB, cap4 = D.meta.gpus.r4.vramGiB;
    const rows = [
      { l: 'Base 50-step · BF16', v: g5[0].vram, c: P.base, cap: cap5, g: 'RTX 5080' },
      { l: 'Turbo v1 · BF16 text encoder', v: te[0].vram, c: P.turbo, cap: cap5, g: 'RTX 5080' },
      { l: 'Turbo v1 · Row-W8A16 text encoder', v: te[1].vram, c: P.turbo, cap: cap5, g: 'RTX 5080' },
      { l: 'Turbo v1 · W4A8 text encoder', v: te[2].vram, c: P.turbo, cap: cap5, g: 'RTX 5080', win: true },
      { l: 'Turbo v1 · INT8 on RTX 4060 Ti', v: g4.find(r => r.label === 'Turbo v1 · INT8').vram, c: P.turbo, cap: cap4, g: 'RTX 4060 Ti' },
    ];
    const narrow = W < 520;
    const labW = narrow ? 0 : Math.max(...rows.map(r => tw(r.l, T.label, 500))) + 14;
    const x0 = labW, x1 = W - tw('15.16 GiB', T.label, 600) - 12, X = lin(0, 16, x0, x1);
    let out = '', y = 0;
    const bh = narrow ? 12 : T.bar, rh = narrow ? T.label + bh + 18 : bh + (mode === 'card' ? 14 : 10);
    for (const r of rows) {
      let by = y;
      if (narrow) { out += txt(0, y + T.label, r.l, { size: T.label, weight: r.win ? 600 : 500 }); by = y + T.label + 6; }
      else out += txt(x0 - 12, y + bh / 2 + T.label * 0.35, r.l, { size: T.label, weight: r.win ? 600 : 500, anchor: 'end', fill: r.win ? P.ink : P.ink2 });
      out += el('path', { d: NS.rowBar(x0, by, X(r.cap), bh, 4), fill: P.plate });
      out += el('path', Object.assign({ d: rowBar(x0, by, X(r.v), bh, 4), fill: r.c }, tip(mode, r.v.toFixed(2) + ' GiB', r.l, 'peak VRAM at 1024×1024 · ' + r.g + ' usable ' + r.cap.toFixed(2) + ' GiB')));
      out += txt(X(r.cap) + 10, by + bh / 2 + T.label * 0.35, r.v.toFixed(2) + ' GiB', { size: T.label, weight: 600, tnum: true });
      y += rh;
    }
    const note = 'Full track = usable VRAM: RTX 5080 ' + cap5.toFixed(2) + ' GiB, RTX 4060 Ti ' + cap4.toFixed(2) + ' GiB';
    const nx = tw(note, T.small) + x0 <= W ? x0 : 0;
    if (tw(note, T.small) <= W) out += txt(nx, y + T.small + 2, note, { size: T.small, fill: P.ink2 });
    else { out += txt(0, y + T.small + 2, 'Full track = usable VRAM', { size: T.small, fill: P.ink2 }) + txt(0, y + T.small * 2 + 8, 'RTX 5080 ' + cap5.toFixed(2) + ' GiB, RTX 4060 Ti ' + cap4.toFixed(2) + ' GiB', { size: T.small, fill: P.ink2 }); y += T.small + 6; }
    return { svg: out, h: y + T.small + 8 };
  };
})(NS);
(function partInt8(NS) {
  const { P, FAM, TYPE, tw, lin, el, txt, line, tip } = NS;
  const PN = { qkv: 'Attention QKV', o: 'Attention out', ffn_up_gate: 'FFN up/gate', ffn_down: 'FFN down' };
  NS.int8Layers = (D, W, H, mode) => {
    const T = TYPE[mode], Q = D.quant;
    const lg = NS.legend([{ label: 'Naive per-row INT8', color: P.base, kind: 'line' }, { label: 'Hadamard-rotated INT8 (shipped)', color: P.turbo, kind: 'line' }], 0, T.small + 2, T, W);
    let out = lg.svg, y = lg.bottom + 12;
    const labW = tw('1.5%', T.tick) + 10;
    const x0 = labW, x1 = W - 4, X = lin(0, 41, x0 + 6, x1 - 6);
    const rowH = Math.max(mode === 'card' ? 96 : 86, (H - y - T.tick * 2 - 24) / 4 - 6);
    const Y0 = 0.80, Y1 = 1.52;
    for (const p of ['qkv', 'o', 'ffn_up_gate', 'ffn_down']) {
      const ls = Q.layers.filter(l => l.p === p).sort((a, b) => a.b - b.b);
      const top = y + T.title + 18, bot = y + rowH - 6, Y = lin(Y0, Y1, bot, top);
      const bp = D.quant.byProj.find(r => r.key === p);
      out += txt(0, y + T.title, PN[p], { size: T.title, weight: 600 }) + txt(tw(PN[p], T.title, 600) + 10, y + T.title, 'max ' + bp.convMax.toFixed(3) + '% rotated · ' + bp.naiveMax.toFixed(3) + '% naive', { size: T.small, fill: P.ink2 });
      for (const t of [1.0, 1.5]) { const yy = Y(t); out += line(x0, yy, x1, yy, t === 1 ? P.axis : P.grid, 1) + txt(x0 - 6, yy + T.tick * 0.35, t.toFixed(1) + '%', { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
      const path = k => ls.map((l, i) => (i ? 'L' : 'M') + NS.r1(X(l.b)) + ' ' + NS.r1(Y(Math.min(Y1, l[k])))).join('');
      out += el('path', { d: path('naive'), fill: 'none', stroke: P.base, 'stroke-width': mode === 'card' ? 2.5 : 1.75, 'stroke-linejoin': 'round' });
      out += el('path', { d: path('conv'), fill: 'none', stroke: P.turbo, 'stroke-width': mode === 'card' ? 3 : 2, 'stroke-linejoin': 'round' });
      if (mode !== 'card') for (const l of ls) out += el('rect', Object.assign({ x: NS.r1(X(l.b) - (X(1) - X(0)) / 2), y: NS.r1(top), width: NS.r1(X(1) - X(0)), height: NS.r1(bot - top), fill: 'transparent' }, tip(mode, l.conv.toFixed(3) + '% rotated · ' + l.naive.toFixed(3) + '% naive', 'Block ' + l.b + ' · ' + PN[p], 'kurtosis ' + l.kurtO.toFixed(2) + ' to ' + l.kurtR.toFixed(2) + ' · crest ' + l.crestO.toFixed(2) + ' to ' + l.crestR.toFixed(2))));
      y += rowH + 6;
    }
    for (const t of [0, 10, 20, 30, 41]) out += txt(X(t), y + T.tick - 2, String(t), { size: T.tick, fill: P.ink2, anchor: 'middle', tnum: true });
    out += txt((x0 + x1) / 2, y + T.tick * 2 + 6, 'Transformer block (42 blocks, 168 linear layers)', { size: T.small, fill: P.ink2, anchor: 'middle' });
    return { svg: out, h: y + T.tick * 2 + 12 };
  };
  NS.int8Cdf = (D, W, H, mode) => {
    const T = TYPE[mode], Q = D.quant;
    const conv = Q.layers.map(l => l.conv).sort((a, b) => a - b), naive = Q.layers.map(l => l.naive).sort((a, b) => a - b);
    const ml = tw('100%', T.tick) + 10, mb = T.tick * 2 + 18;
    const x0 = ml, x1 = W - 6, y0 = H - mb, y1 = T.small + T.label + 26;
    const X = lin(0.8, 1.5, x0, x1), Y = lin(0, 1, y0, y1);
    let out = '';
    for (const t of [0, 0.25, 0.5, 0.75, 1]) { const yy = Y(t); out += line(x0, yy, x1, yy, t ? P.grid : P.axis, 1) + txt(x0 - 6, yy + T.tick * 0.35, Math.round(t * 100) + '%', { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
    for (const t of [1.0, 1.2, 1.4]) out += txt(X(t), y0 + T.tick + 6, t.toFixed(1) + '%', { size: T.tick, fill: P.ink2, anchor: 'middle', tnum: true });
    out += txt((x0 + x1) / 2, y0 + T.tick * 2 + 12, 'Relative weight error per layer', { size: T.small, fill: P.ink2, anchor: 'middle' });
    const step = (arr) => { let d = 'M' + NS.r1(X(0.8)) + ' ' + NS.r1(Y(0)); arr.forEach((v, i) => { d += 'H' + NS.r1(X(v)) + 'V' + NS.r1(Y((i + 1) / arr.length)); }); return d + 'H' + NS.r1(x1); };
    const xr = X(1.0);
    out += line(xr, y1, xr, y0, P.ink2, 1);
    out += el('path', { d: step(naive), fill: 'none', stroke: P.base, 'stroke-width': mode === 'card' ? 2.5 : 2 });
    out += el('path', { d: step(conv), fill: 'none', stroke: P.turbo, 'stroke-width': mode === 'card' ? 3 : 2.25 });
    const nb = Q.naive.below1, cb = Q.convBelow1, n = Q.n;
    out += el('circle', Object.assign({ cx: NS.r1(xr), cy: NS.r1(Y(cb / n)), r: T.dot, fill: P.turbo, stroke: P.paper, 'stroke-width': 2 }, tip(mode, cb + ' of ' + n + ' layers', 'Hadamard-rotated INT8 under 1.0%', 'max ' + Q.conv.max.toFixed(3) + '%')));
    out += el('circle', Object.assign({ cx: NS.r1(xr), cy: NS.r1(Y(nb / n)), r: T.dot, fill: P.base, stroke: P.paper, 'stroke-width': 2 }, tip(mode, nb + ' of ' + n + ' layers', 'Naive per-row INT8 under 1.0%', 'max ' + Q.naive.max.toFixed(3) + '%')));
    out += txt(xr + 10, Y(cb / n) - 10, cb + ' of ' + n + ' under 1%', { size: T.label, weight: 600 });
    out += txt(xr + 12, Y(nb / n) + T.label + 10, nb + ' of ' + n + ' under 1%', { size: T.label, weight: 600, fill: P.ink2 });
    out += txt(x0, T.small, 'Share of layers at or below each error', { size: T.small, fill: P.ink2 });
    return { svg: out, h: H };
  };
  NS.int8Crest = (D, W, H, mode) => {
    const T = TYPE[mode], C = D.quant.crestBy;
    const labW = Math.max(...Object.values(PN).map(s => tw(s, T.label, 500))) + 14;
    const x0 = labW, x1 = W - tw('112.71', T.small, 600) - 6, X = lin(0, 120, x0, x1);
    let out = txt(0, T.small, 'Max weight crest factor before and after rotation', { size: T.small, fill: P.ink2 });
    let y = T.small + 26;
    const rh = mode === 'card' ? 46 : 40;
    for (const p of ['qkv', 'o', 'ffn_up_gate', 'ffn_down']) {
      const c = C[p], cy = y + rh / 2;
      out += txt(x0 - 12, cy + T.label * 0.35, PN[p], { size: T.label, weight: 500, anchor: 'end' });
      out += line(X(c.maxR), cy, X(c.maxO), cy, P.axis, mode === 'card' ? 3 : 2, { 'stroke-linecap': 'round' });
      out += el('circle', Object.assign({ cx: NS.r1(X(c.maxO)), cy: NS.r1(cy), r: T.dot, fill: P.base, stroke: P.paper, 'stroke-width': 2 }, tip(mode, c.maxO.toFixed(2), PN[p] + ' · max crest factor before rotation', 'mean ' + c.meanO.toFixed(2))));
      out += el('circle', Object.assign({ cx: NS.r1(X(c.maxR)), cy: NS.r1(cy), r: T.dot, fill: P.turbo, stroke: P.paper, 'stroke-width': 2 }, tip(mode, c.maxR.toFixed(2), PN[p] + ' · max crest factor after rotation', 'mean ' + c.meanR.toFixed(2))));
      out += txt(X(c.maxO) + T.dot + 6, cy + T.small * 0.35, c.maxO.toFixed(2), { size: T.small, weight: 600, fill: P.ink2, tnum: true });
      out += txt(X(c.maxR), cy - T.dot - 6, c.maxR.toFixed(2), { size: T.small, weight: 600, anchor: 'middle', tnum: true });
      y += rh;
    }
    for (const t of [0, 40, 80, 120]) out += txt(X(t), y + T.tick + 4, String(t), { size: T.tick, fill: P.ink2, anchor: 'middle', tnum: true });
    return { svg: out, h: y + T.tick + 10 };
  };
})(NS);
(function partTraining(NS) {
  const { P, TYPE, tw, lin, el, txt, line, tip } = NS;
  const blockPath = (pl, pts, step) => {
    for (let k = 1; k < pts.length; k++) {
      const [ax, ay] = pts[k - 1], [bx, by] = pts[k];
      const n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / step));
      for (let s = 0; s <= n; s++) { const x = ax + (bx - ax) * s / n, y = ay + (by - ay) * s / n; pl.block({ x: x - 2, y: y - 2, w: 4, h: 4 }); }
    }
  };
  NS.blockPath = blockPath;
  NS.trainTimeline = (D, W, H, mode) => {
    const T = TYPE[mode], R = D.training;
    const short = ['Warm-up', 'Matching', 'Polish'];
    const ml = tw('1.5e-5', T.tick) + 10;
    const x0 = ml, x1 = W - 8, X = lin(0, 950, x0, x1);
    const lg = NS.legend([{ label: 'Stage 1 flow-matching loss', color: P.base, kind: 'line' }, { label: 'Stage 2 student loss', color: P.turbo, kind: 'line' }], 0, T.small + 2, T, W);
    let out = lg.svg;
    const bandTop = lg.bottom + 12, ckBase = bandTop + T.small * 2 + 14, lossTop = ckBase + 8;
    const lossH = Math.max(110, (H - lossTop - T.tick * 2 - 40) * 0.7), lossBot = lossTop + lossH;
    const lrTop = lossBot + T.small + 22, lrBot = Math.max(lrTop + 44, H - T.tick * 2 - 26);
    const Y = lin(0, 0.18, lossBot, lossTop), YL = lin(0, 1.5, lrBot, lrTop);
    for (const [a, b] of R.unlogged) out += el('rect', { x: NS.r1(X(a)), y: NS.r1(lossTop), width: NS.r1(X(b) - X(a)), height: NS.r1(lossBot - lossTop), fill: P.plate });
    const g = R.unlogged[1], gl = 'steps ' + g[0] + '–' + g[1] + ' not logged';
    if (X(g[1]) - X(g[0]) > tw(gl, T.small) + 16) out += txt((X(g[0]) + X(g[1])) / 2, (lossTop + lossBot) / 2 + T.small * 0.35, gl, { size: T.small, fill: P.ink2, anchor: 'middle' });
    for (const t of [0, 0.05, 0.1, 0.15]) { const y = Y(t); out += line(x0, y, x1, y, t ? P.grid : P.axis, 1) + txt(x0 - 6, y + T.tick * 0.35, t.toFixed(2), { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
    const lvl = Math.max(...R.stages.map((s, i) => { const xa = X(s.from - 1), xb = i < R.stages.length - 1 ? X(R.stages[i + 1].from - 1) : x1, room = xb - xa - (i ? 8 : 0) - 10; return tw(s.name + ' · ' + s.from + '–' + s.to, T.small, 600) <= room ? 0 : tw(short[i] + ' · ' + s.from + '–' + s.to, T.small, 600) <= room ? 1 : 2; }));
    R.stages.forEach((s, i) => {
      const xa = X(s.from - 1), xb = i < R.stages.length - 1 ? X(R.stages[i + 1].from - 1) : x1, room = xb - xa - (i ? 8 : 0) - 10;
      if (i) out += line(xa, bandTop, xa, lrBot, P.axis, 1);
      const full = s.name + ' · ' + s.from + '–' + s.to, mid = short[i] + ' · ' + s.from + '–' + s.to;
      const lab = [full, mid, short[i]][lvl];
      out += txt(xa + (i ? 8 : 0), bandTop + T.small, lab, { size: T.small, weight: 600 });
    });
    const seg = (pts) => { let d = '', prev = null; for (const [s, v] of pts) { const brk = prev !== null && R.unlogged.some(([a, b]) => prev < a && s > b); d += (d === '' || brk ? 'M' : 'L') + NS.r1(X(s)) + ' ' + NS.r1(Y(Math.min(0.18, v))); prev = s; } return d; };
    out += el('path', { d: seg(R.stage1), fill: 'none', stroke: P.base, 'stroke-width': mode === 'card' ? 2 : 1.5, 'stroke-linejoin': 'round' });
    out += el('path', { d: seg(R.stage2), fill: 'none', stroke: P.turbo, 'stroke-width': mode === 'card' ? 2 : 1.5, 'stroke-linejoin': 'round' });
    if (mode !== 'card') for (const [s, v] of R.stage1.concat(R.stage2)) out += el('circle', Object.assign({ cx: NS.r1(X(s)), cy: NS.r1(Y(Math.min(0.18, v))), r: 4, fill: 'transparent' }, tip(mode, v.toFixed(4), 'Step ' + s, s <= 250 ? 'Stage 1 flow-matching loss' : 'Stage 2 student loss')));
    out += txt(x0, lrTop - 8, 'Learning rate', { size: T.small, fill: P.ink2 });
    for (const t of [0, 1, 1.5]) { const y = YL(t); out += line(x0, y, x1, y, t ? P.grid : P.axis, 1) + txt(x0 - 6, y + T.tick * 0.35, t ? t.toFixed(1) + 'e-5' : '0', { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true }); }
    out += el('path', { d: R.lr.map(([s, v], i) => (i ? 'L' : 'M') + NS.r1(X(s)) + ' ' + NS.r1(YL(v))).join(''), fill: 'none', stroke: P.ink, 'stroke-width': mode === 'card' ? 2 : 1.5, 'stroke-linejoin': 'round' });
    for (const c of R.checkpoints) { const x = X(c.step); out += line(x, ckBase + 4, x, lrBot, P.ink, 1); out += txt(x - 6, ckBase, c.step === 950 ? '950 · v1' : String(c.step), { size: T.small, weight: 700, anchor: 'end', tnum: true }); }
    for (const t of [0, 250, 650, 950]) out += txt(X(t), lrBot + T.tick + 8, String(t), { size: T.tick, fill: P.ink2, anchor: t === 950 ? 'end' : t ? 'middle' : 'start', tnum: true });
    out += txt((x0 + x1) / 2, lrBot + T.tick * 2 + 16, 'Training step', { size: T.small, fill: P.ink2, anchor: 'middle' });
    return { svg: out, h: lrBot + T.tick * 2 + 22 };
  };
  NS.trainMultiples = (D, W, H, mode) => {
    const T = TYPE[mode], C = D.training.checkpoints;
    const panels = [
      { t: 'Seed diversity', s: 'pixel RMSE across seeds, tcfg_15 + AB2 = 1.000', a: 'div', target: 1, dom: [0.6, 1.05], d: 3 },
      { t: 'Lightness shift', s: 'median OKLab lightness vs Base 50-step, target 0', a: 'dLAll', b: 'dLHold', target: 0, dom: [-2, 11.5], d: 2, sign: true },
      { t: 'Chroma ratio', s: 'median vs Base 50-step, target 1.000', a: 'chromaAll', b: 'chromaHold', target: 1, dom: [0.8, 1.1], d: 3 },
      { t: 'Sharpness ratio', s: 'median Laplacian vs Base 50-step, target 1.000', a: 'lapAll', b: 'lapHold', target: 1, dom: [0.8, 1.5], d: 3 },
    ];
    const cols = W >= 1200 ? 4 : W >= 520 ? 2 : 1;
    const gx = mode === 'card' ? 44 : 32, gy = 28;
    const pw = (W - gx * (cols - 1)) / cols;
    const lg = NS.legend([{ label: 'All 7 validation prompts', color: P.turbo }, { label: '4 prompts with unseen style LoRAs', color: P.dark }], 0, T.small + 2, T, W);
    let out = lg.svg; const top = lg.bottom + 16;
    const rowsN = Math.ceil(panels.length / cols), ph = mode === 'card' ? (H - top - (rowsN - 1) * gy) / rowsN : (cols === 1 ? 210 : 236);
    const subMax = Math.max(...panels.map(pn => NS.wrapText(pn.s, pw, T.small, 400).length));
    panels.forEach((pn, i) => {
      const ox = (i % cols) * (pw + gx), oy = top + Math.floor(i / cols) * (ph + gy);
      out += txt(ox, oy + T.title, pn.t, { size: T.title, weight: 600 });
      const subL = NS.wrapText(pn.s, pw, T.small, 400);
      subL.forEach((l, k) => out += txt(ox, oy + T.title + T.small + 8 + k * (T.small + 5), l, { size: T.small, fill: P.ink2 }));
      const lw = tw('+10.00', mode === 'card' ? T.small : T.label, 600), ml = tw('1.00', T.tick) + 10;
      const x0 = ox + ml, x1 = ox + pw - 2, padL = lw / 2 + 8, padR = lw + T.dot + 14;
      const X = j => x0 + padL + (x1 - x0 - padL - padR) * j / 2;
      const y1 = oy + T.title + T.small + 34 + T.label + (subMax - 1) * (T.small + 5), y0 = oy + ph - T.tick - 18;
      const Y = lin(pn.dom[0], pn.dom[1], y0, y1);
      const pl = NS.placer({ x: x0, y: y1 - T.label - 10, w: x1 - x0, h: y0 - y1 + T.label + 18 });
      const ty = Y(pn.target);
      out += line(x0, ty, X(2) + T.dot + 4, ty, P.ink2, 1) + txt(x0 - 6, ty + T.tick * 0.35, pn.sign ? '0' : pn.target.toFixed(2), { size: T.tick, fill: P.ink2, anchor: 'end', tnum: true });
      C.forEach((c, j) => out += txt(X(j), y0 + T.tick + 12, String(c.step), { size: T.tick, fill: c.step === 950 ? P.ink : P.ink2, weight: c.step === 950 ? 600 : 400, anchor: 'middle', tnum: true }));
      const fmtv = v => (pn.sign && v > 0 ? '+' : '') + v.toFixed(pn.d);
      const series = [{ k: pn.a, c: P.turbo, ink: P.ink, w: 600, who: 'all 7 prompts' }].concat(pn.b ? [{ k: pn.b, c: P.dark, ink: P.ink2, w: 500, who: '4 unseen-LoRA prompts' }] : []);
      for (const s of series) {
        s.pts = C.map((c, j) => [X(j), Y(c[s.k])]);
        for (const [x, y] of s.pts) pl.block({ x: x - T.dot - 2, y: y - T.dot - 2, w: T.dot * 2 + 4, h: T.dot * 2 + 4 });
      }
      for (const s of series.slice().reverse()) out += el('polyline', { points: s.pts.map(p => NS.r1(p[0]) + ',' + NS.r1(p[1])).join(' '), fill: 'none', stroke: s.c, 'stroke-width': mode === 'card' ? 2.5 : 2, 'stroke-linejoin': 'round' });
      for (const s of series) C.forEach((c, j) => out += el('circle', Object.assign({ cx: NS.r1(s.pts[j][0]), cy: NS.r1(s.pts[j][1]), r: T.dot, fill: s.c, stroke: P.paper, 'stroke-width': 2 }, tip(mode, fmtv(c[s.k]), pn.t + ' · step ' + c.step, s.who))));
      const allPts = series.flatMap(s => s.pts.map((p, j) => ({ s, j, x: p[0], y: p[1] })));
      const LS = mode === 'card' ? T.small : T.label;
      for (const j of [2, 1, 0]) {
        const pair = series.map(s => ({ s, x: s.pts[j][0], y: s.pts[j][1] })).sort((a, b) => a.y - b.y);
        pair.forEach((q, idx) => {
          const v = fmtv(C[j][q.s.k]), w = tw(v, LS, q.s.w), h = LS + 2, d = T.dot + 4;
          const above = { x: q.x - w / 2, y: q.y - d - h, w, h }, below = { x: q.x - w / 2, y: q.y + d, w, h }, right = { x: q.x + d + 2, y: q.y - h / 2, w, h };
          const vert = pair.length > 1 && idx === pair.length - 1 ? [below, above] : [above, below];
          const dist = (c, px, py) => Math.hypot(Math.max(c.x - px, 0, px - (c.x + c.w)), Math.max(c.y - py, 0, py - (c.y + c.h)));
          const cands = (j === 2 ? [right] : []).concat(vert).filter(c => { const own = dist(c, q.x, q.y); return allPts.every(o => (o.s === q.s && o.j === j) || dist(c, o.x, o.y) > own + 3); });
          const b = pl.place(cands);
          if (b) out += txt(b.x, b.y + b.h - 4, v, { size: LS, weight: q.s.w, fill: q.s.ink, tnum: true, halo: mode === 'card' ? 4 : 3.5 });
        });
      }
    });
    const rows = Math.ceil(panels.length / cols);
    return { svg: out, h: top + rows * ph + (rows - 1) * gy };
  };
})(NS);
window.TurboCharts = NS;
})();

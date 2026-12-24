(() => {
  'use strict';
  const D = window.TURBO, C = window.TurboCharts;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const STATIC = location.hash === '#static' || new URLSearchParams(location.search).has('static');
  const CALM = STATIC || window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (STATIC) document.documentElement.classList.add('static');
  const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  const race = () => {
    const root = $('#race');
    if (!root) return;
    const lanes = ['base', 'turbo'].map(k => {
      const el = $('.lane[data-lane="' + k + '"]', root);
      return { r: D.race[k], el, cells: $$('.cells i', el), pass: $('.lane-pass', el), clock: $('.lane-clock', el), k: -1 };
    });
    const end = Math.max(...lanes.map(L => L.r.total));
    let t0 = 0, raf = 0;
    const draw = t => {
      for (const L of lanes) {
        const r = L.r, n = r.nfe, done = t >= r.total;
        const k = done ? n : Math.max(0, Math.min(n, Math.floor((t - r.te) / (r.dit / n))));
        if (k !== L.k) {
          L.cells.forEach((c, i) => c.classList.toggle('on', i < k));
          L.pass.textContent = k + ' of ' + n + ' passes';
          L.k = k;
        }
        L.clock.textContent = (done ? r.total : Math.max(0, t)).toFixed(2) + ' s';
        L.el.classList.toggle('done', done);
      }
    };
    const tick = now => { const t = (now - t0) / 1000; draw(t); raf = t < end ? requestAnimationFrame(tick) : 0; };
    const play = () => { cancelAnimationFrame(raf); lanes.forEach(L => { L.k = -1; }); t0 = performance.now(); draw(0); raf = requestAnimationFrame(tick); };
    $('#replay').addEventListener('click', play);
    if (CALM) { draw(Infinity); return; }
    draw(0);
    if (!('IntersectionObserver' in window)) { play(); return; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); play(); } }, { threshold: 0.25 });
    io.observe(root);
  };

  const compare = () => {
    const box = $('.cmp-box'), stage = $('.cmp-stage');
    if (!stage) return;
    const P = D.pairs, A = $('.cmp-a'), B = $('.cmp-b'), fx = $('.cmp-fx'), lp = $('.loupe'), handle = $('.cmp-handle'), btn = $('#loupeBtn');
    const tabs = $$('#pairTabs [role="tab"]');
    const src = (p, side) => 'assets/img/' + p.src + '-' + side + '.webp';
    let pos = 50, cur = 0, token = 0, loupeOn = false, dragging = false;
    const setPos = v => {
      pos = Math.max(0, Math.min(100, v));
      stage.style.setProperty('--pos', pos + '%');
      handle.setAttribute('aria-valuenow', String(Math.round(pos)));
      handle.setAttribute('aria-valuetext', Math.round(pos) + '% Base 50-step, ' + (100 - Math.round(pos)) + '% Turbo v1');
    };
    setPos(50);
    const xPct = e => { const r = stage.getBoundingClientRect(); return (e.clientX - r.left) / r.width * 100; };
    const ZOOM = 2;
    const drawLoupe = e => {
      const r = stage.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
      if (x < 0 || y < 0 || x > r.width || y > r.height || !A.naturalWidth) { lp.hidden = true; return; }
      lp.hidden = false;
      const S = lp.offsetWidth, dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.round(S * dpr);
      if (lp.width !== W) { lp.width = W; lp.height = W; }
      lp.style.transform = 'translate(' + (x - S / 2) + 'px,' + (y - S / 2) + 'px)';
      const k = A.naturalWidth / r.width, sw = S / ZOOM * k, sx = x * k - sw / 2, sy = y * k - sw / 2;
      const ctx = lp.getContext('2d');
      ctx.imageSmoothingQuality = 'high';
      ctx.fillStyle = '#EAE5DA';
      ctx.fillRect(0, 0, W, W);
      const cut = Math.max(0, Math.min(W, ((pos / 100) * r.width * k - sx) / sw * W));
      const part = (img, a, b) => { if (b <= a) return; ctx.save(); ctx.beginPath(); ctx.rect(a, 0, b - a, W); ctx.clip(); ctx.drawImage(img, sx, sy, sw, sw, 0, 0, W, W); ctx.restore(); };
      part(A, 0, cut);
      part(B, cut, W);
      if (cut > 0 && cut < W) { ctx.fillStyle = '#F5F2EA'; ctx.fillRect(cut - dpr, 0, 2 * dpr, W); }
    };
    stage.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      const onHandle = !!e.target.closest('.cmp-handle');
      if (loupeOn && !onHandle) { drawLoupe(e); return; }
      dragging = true;
      stage.setPointerCapture(e.pointerId);
      setPos(xPct(e));
      e.preventDefault();
    });
    stage.addEventListener('pointermove', e => { if (dragging) setPos(xPct(e)); else if (loupeOn) drawLoupe(e); });
    const stop = () => { dragging = false; };
    stage.addEventListener('pointerup', stop);
    stage.addEventListener('pointercancel', stop);
    stage.addEventListener('pointerleave', () => { if (loupeOn) lp.hidden = true; });
    handle.addEventListener('keydown', e => {
      const s = e.shiftKey ? 10 : 2, m = { ArrowLeft: -s, ArrowDown: -s, ArrowRight: s, ArrowUp: s, PageDown: -10, PageUp: 10 };
      if (e.key in m) setPos(pos + m[e.key]);
      else if (e.key === 'Home') setPos(0);
      else if (e.key === 'End') setPos(100);
      else return;
      e.preventDefault();
    });
    btn.addEventListener('click', () => {
      loupeOn = !loupeOn;
      btn.setAttribute('aria-pressed', String(loupeOn));
      stage.classList.toggle('zoom', loupeOn);
      if (!loupeOn) lp.hidden = true;
    });

    const cache = new Map();
    const get = s => {
      if (!cache.has(s)) cache.set(s, new Promise(res => {
        const im = new Image();
        im.onload = () => (im.decode ? im.decode().catch(() => {}) : Promise.resolve()).then(() => res(im));
        im.onerror = () => res(null);
        im.src = s;
      }));
      return cache.get(s);
    };
    const prefetch = i => { const p = P[(i + P.length) % P.length]; get(src(p, 'base')); get(src(p, 'turbo')); };
    const resolve = (a, b, p, alive) => new Promise(done => {
      const r = stage.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1);
      const W = Math.round(r.width * dpr), H = Math.round(r.height * dpr);
      fx.width = W; fx.height = H; fx.hidden = false;
      const ctx = fx.getContext('2d');
      const N = 16, gx = Math.ceil(p.w / N), gy = Math.ceil(p.h / N), sc = W / p.w, cut = pos / 100 * p.w;
      let seed = (P.indexOf(p) + 1) * 2654435761 >>> 0;
      const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
      const off = new Float32Array(gx * gy * 2).map(() => rand() * 2 - 1);
      const tile = Math.ceil(N * sc) + 1;
      let step = 0;
      const frame = () => {
        if (!alive()) { done(false); return; }
        const amp = Math.pow(1 - (step + 1) / 10, 2) * 0.35;
        for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
          const q = (j * gx + i) * 2, x = i * N, y = j * N;
          const sx = Math.max(0, Math.min(p.w - N, x + off[q] * amp * p.w)), sy = Math.max(0, Math.min(p.h - N, y + off[q + 1] * amp * p.h));
          ctx.drawImage(x + N / 2 < cut ? a : b, sx, sy, N, N, Math.floor(x * sc), Math.floor(y * sc), tile, tile);
        }
        step += 1;
        if (step < 10) setTimeout(() => requestAnimationFrame(frame), 55); else done(true);
      };
      requestAnimationFrame(frame);
    });
    const select = async (i, focusTab) => {
      tabs.forEach((t, j) => { t.setAttribute('aria-selected', String(j === i)); t.tabIndex = j === i ? 0 : -1; });
      if (focusTab) tabs[i].focus();
      if (i === cur) return;
      const p = P[i], my = ++token, alive = () => my === token;
      const [a, b] = await Promise.all([get(src(p, 'base')), get(src(p, 'turbo'))]);
      if (!alive() || !a || !b) return;
      box.style.setProperty('--ar', p.w + ' / ' + p.h);
      if (!CALM && !(await resolve(a, b, p, alive))) return;
      cur = i;
      A.src = a.src; B.src = b.src;
      A.width = B.width = p.w; A.height = B.height = p.h;
      A.alt = 'Base 50-step render: ' + p.title;
      B.alt = 'Turbo v1 render: ' + p.title;
      $('#cmpKind').textContent = p.kind;
      $('#cmpRes').textContent = p.w + '×' + p.h;
      $('#cmp').setAttribute('aria-labelledby', tabs[i].id);
      requestAnimationFrame(() => { if (alive()) fx.hidden = true; });
      prefetch(i + 1);
    };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => select(i));
      t.addEventListener('keydown', e => {
        const n = tabs.length, m = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 };
        if (e.key in m) { e.preventDefault(); select(m[e.key], true); }
      });
    });
    const warm = () => prefetch(1);
    if (A.complete) warm(); else A.addEventListener('load', warm, { once: true });
  };

  const charts = () => {
    const els = $$('.chart[data-chart]'), tipEl = $('#tip');
    const render = el => {
      const w = Math.floor(el.clientWidth), fn = C[el.dataset.chart];
      if (!w || el._w === w || !fn) return;
      el._w = w;
      const h = +el.dataset.h || 420, r = fn(D, w, h, 'web');
      el.innerHTML = C.svgWrap(w, r.h || h, r.svg, { role: 'group', 'aria-label': el.dataset.label || '' });
      const marks = $$('.mark', el), dense = marks.length > 40;
      marks.forEach(m => {
        const t = JSON.parse(m.getAttribute('data-tip'));
        m.setAttribute('role', 'img');
        m.setAttribute('aria-label', t.l + ': ' + t.v + (t.d ? ', ' + t.d : ''));
        if (dense) m.setAttribute('tabindex', '-1');
      });
    };
    els.forEach(render);
    let tm = 0;
    window.addEventListener('resize', () => { clearTimeout(tm); tm = setTimeout(() => els.forEach(render), 150); });
    if (!CALM && window.gsap && 'IntersectionObserver' in window) {
      const hide = el => { const s = $('svg', el); if (s) s.style.clipPath = 'inset(0% 100% 0% 0%)'; };
      els.forEach(hide);
      const io = new IntersectionObserver(es => es.forEach(e => {
        if (!e.isIntersecting) return;
        io.unobserve(e.target);
        const s = $('svg', e.target);
        if (s) window.gsap.fromTo(s, { clipPath: 'inset(0% 100% 0% 0%)' }, { clipPath: 'inset(0% 0% 0% 0%)', duration: 0.6, ease: 'steps(10)', clearProps: 'clipPath' });
      }), { threshold: 0.15 });
      els.forEach(el => io.observe(el));
      window.addEventListener('beforeprint', () => els.forEach(el => { const s = $('svg', el); if (s) s.style.clipPath = ''; }));
    }
    const place = (x, y) => {
      const r = tipEl.getBoundingClientRect();
      let L = x + 14, T = y - r.height - 12;
      if (L + r.width > window.innerWidth - 8) L = Math.max(8, x - r.width - 14);
      if (T < 8) T = y + 18;
      tipEl.style.transform = 'translate(' + Math.round(L) + 'px,' + Math.round(T) + 'px)';
    };
    const show = (m, x, y) => {
      const t = JSON.parse(m.getAttribute('data-tip'));
      tipEl.replaceChildren(mk('b', null, t.v), mk('span', null, t.l));
      if (t.d) tipEl.append(mk('span', 'd', t.d));
      tipEl.hidden = false;
      place(x, y);
    };
    const markOf = e => (e.target && e.target.closest) ? e.target.closest('.mark') : null;
    document.addEventListener('pointerover', e => { const m = markOf(e); if (m) show(m, e.clientX, e.clientY); });
    document.addEventListener('pointermove', e => { if (!tipEl.hidden && markOf(e)) place(e.clientX, e.clientY); });
    document.addEventListener('pointerout', e => { const m = markOf(e); if (m && !(e.relatedTarget && m.contains(e.relatedTarget))) tipEl.hidden = true; });
    document.addEventListener('focusin', e => { const m = markOf(e); if (m) { const r = m.getBoundingClientRect(); show(m, r.left + r.width / 2, r.top); } });
    document.addEventListener('focusout', e => { if (markOf(e)) tipEl.hidden = true; });
    window.addEventListener('scroll', () => { tipEl.hidden = true; }, { passive: true });
  };

  const tablist = list => {
    const tabs = $$('[role="tab"]', list);
    const sel = (i, focus) => {
      tabs.forEach((t, j) => { const on = j === i; t.setAttribute('aria-selected', String(on)); t.tabIndex = on ? 0 : -1; document.getElementById(t.getAttribute('aria-controls')).hidden = !on; });
      if (focus) tabs[i].focus();
    };
    tabs.forEach((t, i) => {
      t.addEventListener('click', () => sel(i));
      t.addEventListener('keydown', e => {
        const n = tabs.length, m = { ArrowRight: (i + 1) % n, ArrowLeft: (i - 1 + n) % n, Home: 0, End: n - 1 };
        if (e.key in m) { e.preventDefault(); sel(m[e.key], true); }
      });
    });
  };

  const copyText = async text => {
    try { await navigator.clipboard.writeText(text); return true; } catch (err) {
      const ta = mk('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
      document.body.append(ta);
      ta.select();
      let ok = false;
      try { ok = document.execCommand('copy'); } catch (e2) { ok = false; }
      ta.remove();
      return ok;
    }
  };
  document.addEventListener('click', async e => {
    const b = e.target.closest && e.target.closest('[data-copy]');
    if (!b) return;
    const text = $('code', b.closest('.code')).textContent;
    const ok = await copyText(text);
    const idle = b.dataset.idle || b.textContent;
    b.dataset.idle = idle;
    b.textContent = ok ? (b.dataset.done || 'Copied') : (b.dataset.fail || 'Copy failed');
    clearTimeout(b._t);
    b._t = setTimeout(() => { b.textContent = idle; }, 1600);
  });

  race();
  compare();
  charts();
  $$('.qs-tabs').forEach(tablist);
})();

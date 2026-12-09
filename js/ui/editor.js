// Drag-to-edit data distribution p_0 (1D: bumps, 2D: ellipses).

import { prep, box, linear, drawAxes, clipTo, rampImage } from './plot.js';
import { makeMixture, prepare, pdf2 } from '../core/gmm.js';
import { squareBox } from './views.js';

const SQRT2PI = Math.sqrt(2 * Math.PI);
const R1 = [-4.5, 4.5];
const R2 = [-4.5, 4.5];
const clamp = (v, a, b) => Math.min(Math.max(v, a), b);

function eig2(cov) {
  const [a, b, c] = cov;
  const m = (a + c) / 2, d = Math.sqrt(((a - c) / 2) ** 2 + b * b);
  const l1 = m + d, l2 = Math.max(m - d, 1e-6);
  const th = 0.5 * Math.atan2(2 * b, a - c);
  return { s1: Math.sqrt(l1), s2: Math.sqrt(l2), th };
}

function covFrom(s1, s2, th) {
  const c = Math.cos(th), s = Math.sin(th);
  return [c * c * s1 * s1 + s * s * s2 * s2, c * s * (s1 * s1 - s2 * s2), s * s * s1 * s1 + c * c * s2 * s2];
}

/**
 * opts: { get: () => ({dim, comps}), set: (comps, phase) => void, theme: () => th }
 * phase is 'drag' while the pointer moves and 'end' on release.
 */
export function createEditor(canvas, opts) {
  let selected = 0;
  let drag = null;
  let geom = null;
  let ymaxFixed = null;
  let densCache = { key: '', img: null };

  const normW = (comps) => {
    const W = comps.reduce((s, c) => s + Math.max(c.w, 1e-9), 0);
    return comps.map((c) => Math.max(c.w, 1e-9) / W);
  };

  function draw() {
    const { dim, comps } = opts.get();
    const th = opts.theme();
    const { ctx, w, h } = prep(canvas);
    selected = Math.min(selected, comps.length - 1);
    if (dim === 1) draw1(ctx, w, h, comps, th);
    else draw2(ctx, w, h, comps, th);
  }

  function draw1(ctx, w, h, comps, th) {
    const B = box(w, h, { l: 12, r: 12, t: 12, b: 24 });
    const sx = linear(R1[0], R1[1], B.x0, B.x1);
    const ws = normW(comps);
    const n = 300;
    const xs = [], ys = [];
    let ymax = 0;
    for (let i = 0; i < n; i++) {
      const x = R1[0] + ((R1[1] - R1[0]) * i) / (n - 1);
      let s = 0;
      comps.forEach((c, k) => { const z = (x - c.mu) / c.sd; s += (ws[k] * Math.exp(-0.5 * z * z)) / (c.sd * SQRT2PI); });
      xs.push(x); ys.push(s); ymax = Math.max(ymax, s);
    }
    comps.forEach((c, k) => { ymax = Math.max(ymax, ws[k] / (c.sd * SQRT2PI)); });
    const top = ymaxFixed ?? ymax * 1.18;
    const sy = linear(0, top, B.y1, B.y0);
    drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 6, yTickValues: [] });
    clipTo(ctx, B);
    ctx.beginPath(); ctx.moveTo(sx(xs[0]), sy(0));
    xs.forEach((x, i) => ctx.lineTo(sx(x), sy(ys[i])));
    ctx.lineTo(sx(xs[n - 1]), sy(0)); ctx.closePath();
    ctx.fillStyle = th.exactFill; ctx.fill();
    ctx.strokeStyle = th.ink2; ctx.lineWidth = 1.5; ctx.stroke();
    const handles = [];
    comps.forEach((c, k) => {
      const pk = ws[k] / (c.sd * SQRT2PI);
      // component curve
      ctx.setLineDash([3, 3]); ctx.strokeStyle = k === selected ? th.ink : th.muted; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i < 120; i++) {
        const x = c.mu - 4 * c.sd + (8 * c.sd * i) / 119;
        const y = pk * Math.exp(-0.5 * ((x - c.mu) / c.sd) ** 2);
        (i ? ctx.lineTo : ctx.moveTo).call(ctx, sx(x), sy(y));
      }
      ctx.stroke(); ctx.setLineDash([]);
      const hc = { k, kind: 'center', x: sx(c.mu), y: sy(pk) };
      const hw = { k, kind: 'width', x: sx(c.mu + c.sd), y: sy(pk * Math.exp(-0.5)) };
      handles.push(hc, hw);
    });
    ctx.restore();
    for (const H of handles) {
      const sel = H.k === selected;
      ctx.fillStyle = sel ? th.ink : th.surface;
      ctx.strokeStyle = th.ink; ctx.lineWidth = 1.5;
      ctx.beginPath();
      if (H.kind === 'center') ctx.arc(H.x, H.y, 6, 0, 2 * Math.PI);
      else { ctx.moveTo(H.x, H.y - 5); ctx.lineTo(H.x + 5, H.y); ctx.lineTo(H.x, H.y + 5); ctx.lineTo(H.x - 5, H.y); ctx.closePath(); }
      ctx.fill(); ctx.stroke();
    }
    geom = { dim: 1, sx, sy, handles, top };
  }

  function draw2(ctx, w, h, comps, th) {
    const B = squareBox(w, h, { l: 12, r: 12, t: 10, b: 22 });
    const sx = linear(R2[0], R2[1], B.x0, B.x1), sy = linear(R2[0], R2[1], B.y1, B.y0);
    const key = JSON.stringify(comps) + th.heat1 + th.heat0;
    if (densCache.key !== key) {
      const P = prepare(makeMixture(2, comps), 1, 0);
      const n = 90, vals = new Float64Array(n * n);
      let mx = 0;
      for (let r = 0; r < n; r++)
        for (let c = 0; c < n; c++) {
          const x = R2[0] + ((c + 0.5) / n) * (R2[1] - R2[0]);
          const y = R2[1] - ((r + 0.5) / n) * (R2[1] - R2[0]);
          const v = pdf2(P, x, y);
          vals[r * n + c] = v; mx = Math.max(mx, v);
        }
      for (let i = 0; i < vals.length; i++) vals[i] /= mx;
      densCache = { key, img: rampImage(vals, n, n, th, 0.6) };
    }
    ctx.drawImage(densCache.img, B.x0, B.y0, B.w, B.h);
    drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 4, yTickValues: [] });
    const ws = normW(comps);
    const handles = [];
    clipTo(ctx, B);
    comps.forEach((c, k) => {
      const { s1, s2, th: ang } = eig2(c.cov);
      const sel = k === selected;
      const cx = sx(c.mu[0]), cy = sy(c.mu[1]);
      const px = B.w / (R2[1] - R2[0]);
      ctx.save();
      ctx.translate(cx, cy); ctx.rotate(-ang);
      ctx.strokeStyle = sel ? th.ink : th.ink2; ctx.lineWidth = sel ? 1.5 : 1;
      ctx.setLineDash(sel ? [] : [3, 3]);
      ctx.beginPath(); ctx.ellipse(0, 0, 1.5 * s1 * px, 1.5 * s2 * px, 0, 0, 2 * Math.PI); ctx.stroke();
      ctx.restore();
      const a1 = { k, kind: 'ax1', x: cx + 1.5 * s1 * px * Math.cos(ang), y: cy - 1.5 * s1 * px * Math.sin(ang) };
      const a2 = { k, kind: 'ax2', x: cx - 1.5 * s2 * px * Math.sin(ang), y: cy - 1.5 * s2 * px * Math.cos(ang) };
      handles.push({ k, kind: 'center', x: cx, y: cy, r: 4 + 8 * Math.sqrt(ws[k]) }, a1, a2);
    });
    ctx.restore();
    for (const H of handles) {
      const sel = H.k === selected;
      if (H.kind !== 'center' && !sel) continue;
      ctx.fillStyle = sel ? th.ink : th.surface;
      ctx.strokeStyle = th.ink; ctx.lineWidth = 1.5;
      ctx.beginPath();
      if (H.kind === 'center') ctx.arc(H.x, H.y, H.r, 0, 2 * Math.PI);
      else { ctx.moveTo(H.x, H.y - 5); ctx.lineTo(H.x + 5, H.y); ctx.lineTo(H.x, H.y + 5); ctx.lineTo(H.x - 5, H.y); ctx.closePath(); }
      if (H.kind === 'center') { ctx.globalAlpha = sel ? 0.9 : 0.75; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke(); }
      else { ctx.fill(); ctx.stroke(); }
    }
    geom = { dim: 2, sx, sy, handles };
  }

  function hit(px, py) {
    if (!geom) return null;
    let best = null, bd = Infinity;
    for (const H of geom.handles) {
      if (geom.dim === 2 && H.kind !== 'center' && H.k !== selected) continue;
      const d = Math.hypot(H.x - px, H.y - py);
      const rad = H.kind === 'center' ? Math.max(H.r ?? 6, 9) : 9;
      // prefer the small axis handles over a big center disc
      const score = d - (H.kind === 'center' ? 0 : 4);
      if (d <= rad + 2 && score < bd) { bd = score; best = H; }
    }
    return best;
  }

  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };

  canvas.addEventListener('pointerdown', (e) => {
    const [px, py] = local(e);
    const H = hit(px, py);
    if (!H) return;
    e.preventDefault();
    selected = H.k;
    canvas.setPointerCapture(e.pointerId);
    drag = { ...H };
    if (geom.dim === 1) ymaxFixed = geom.top;
    draw();
  });

  canvas.addEventListener('pointermove', (e) => {
    const [px, py] = local(e);
    if (!drag) {
      canvas.style.cursor = hit(px, py) ? 'grab' : 'default';
      return;
    }
    canvas.style.cursor = 'grabbing';
    const { dim, comps } = opts.get();
    const next = JSON.parse(JSON.stringify(comps));
    const c = next[drag.k];
    if (dim === 1) {
      const x = clamp(geom.sx.inv(px), R1[0] + 0.3, R1[1] - 0.3);
      if (drag.kind === 'center') {
        c.mu = x;
        if (next.length > 1) {
          // vertical position sets this component's (normalized) peak height
          const peak = Math.max(geom.sy.inv(py), 0);
          const q = clamp(peak * c.sd * SQRT2PI, 0.03, 0.95);
          const others = next.reduce((s, o, j) => (j === drag.k ? s : s + o.w), 0);
          c.w = (q * others) / (1 - q);
        }
      } else {
        c.sd = clamp(Math.abs(x - c.mu), 0.08, 2.5);
      }
    } else {
      const x = clamp(geom.sx.inv(px), R2[0] + 0.2, R2[1] - 0.2), y = clamp(geom.sy.inv(py), R2[0] + 0.2, R2[1] - 0.2);
      if (drag.kind === 'center') c.mu = [x, y];
      else {
        const { s1, s2, th } = eig2(c.cov);
        const vx = x - c.mu[0], vy = y - c.mu[1];
        if (drag.kind === 'ax1') {
          const ns1 = clamp(Math.hypot(vx, vy) / 1.5, 0.08, 2.5);
          c.cov = covFrom(ns1, Math.min(s2, ns1), Math.atan2(vy, vx));
        } else {
          const ns2 = clamp(Math.abs(-Math.sin(th) * vx + Math.cos(th) * vy) / 1.5, 0.08, s1);
          c.cov = covFrom(s1, ns2, th);
        }
      }
    }
    opts.set(next, 'drag');
  });

  const end = (e) => {
    if (!drag) return;
    drag = null;
    ymaxFixed = null;
    canvas.style.cursor = 'default';
    try { canvas.releasePointerCapture(e.pointerId); } catch { /* ignore */ }
    opts.set(opts.get().comps, 'end');
  };
  canvas.addEventListener('pointerup', end);
  canvas.addEventListener('pointercancel', end);

  canvas.addEventListener('wheel', (e) => {
    const { dim, comps } = opts.get();
    if (dim !== 2) return;
    const [px, py] = local(e);
    const H = hit(px, py);
    if (!H || H.kind !== 'center') return;
    e.preventDefault();
    const next = JSON.parse(JSON.stringify(comps));
    next[H.k].w = clamp(next[H.k].w * Math.exp(-e.deltaY * 0.0015), 0.02, 50);
    selected = H.k;
    opts.set(next, 'end');
  }, { passive: false });

  canvas.addEventListener('dblclick', (e) => {
    const [px, py] = local(e);
    const H = hit(px, py);
    if (H) { selected = H.k; removeSelected(); }
  });

  function addComponent() {
    const { dim, comps } = opts.get();
    if (comps.length >= 12) return;
    const wAvg = comps.reduce((s, c) => s + c.w, 0) / comps.length;
    const next = JSON.parse(JSON.stringify(comps));
    if (dim === 1) next.push({ w: wAvg, mu: (Math.random() * 6 - 3), sd: 0.35 });
    else next.push({ w: wAvg, mu: [Math.random() * 5 - 2.5, Math.random() * 5 - 2.5], cov: [0.16, 0, 0.16] });
    selected = next.length - 1;
    opts.set(next, 'end');
  }

  function removeSelected() {
    const { comps } = opts.get();
    if (comps.length <= 1) return;
    const next = JSON.parse(JSON.stringify(comps));
    next.splice(selected, 1);
    selected = Math.max(0, selected - 1);
    opts.set(next, 'end');
  }

  return { draw, addComponent, removeSelected };
}

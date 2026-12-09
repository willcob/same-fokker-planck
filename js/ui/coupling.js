// Coupling view: same marginals, different joint laws of (x_{t0}, x_0).

import { prep, box, linear, drawAxes, clipTo, vline, centerText, rampImage } from './plot.js';
import { prepare, posteriorMixture, marginalAt, project, pdf2 } from '../core/gmm.js';
import { squareBox } from './views.js';

const SQRT2PI = Math.sqrt(2 * Math.PI);
const M_COND = 2000;
const M_JOINT = 1200;

function curve(pr, lo, hi, n = 300) {
  const xs = [], ys = [];
  let mx = 0;
  for (let i = 0; i < n; i++) {
    const x = lo + ((hi - lo) * i) / (n - 1);
    let s = 0;
    for (let k = 0; k < pr.K; k++) {
      const z = (x - pr.m[k]) / pr.sd[k];
      s += (pr.w[k] * Math.exp(-0.5 * z * z)) / (pr.sd[k] * SQRT2PI);
    }
    xs.push(x); ys.push(s); mx = Math.max(mx, s);
  }
  return { xs, ys, mx };
}

function fillCurve(ctx, c, sx, sy, fill, line, dash) {
  ctx.beginPath();
  ctx.moveTo(sx(c.xs[0]), sy(0));
  c.xs.forEach((x, i) => ctx.lineTo(sx(x), sy(c.ys[i])));
  ctx.lineTo(sx(c.xs[c.xs.length - 1]), sy(0));
  ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  if (line) {
    ctx.save();
    if (dash) ctx.setLineDash(dash);
    ctx.strokeStyle = line; ctx.lineWidth = 1.5;
    ctx.beginPath();
    c.xs.forEach((x, i) => (i ? ctx.lineTo(sx(x), sy(c.ys[i])) : ctx.moveTo(sx(x), sy(c.ys[i]))));
    ctx.stroke();
    ctx.restore();
  }
}

function densityImage(P, range, n, th) {
  const [x0, x1, y0, y1] = range;
  const vals = new Float64Array(n * n);
  let mx = 0;
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const v = pdf2(P, x0 + ((c + 0.5) / n) * (x1 - x0), y1 - ((r + 0.5) / n) * (y1 - y0));
      vals[r * n + c] = v; mx = Math.max(mx, v);
    }
  for (let i = 0; i < vals.length; i++) vals[i] /= mx || 1;
  return rampImage(vals, n, n, th, 0.6);
}

/**
 * ctx: { el, state(), setCoupling(patch), world(), lanes(), runner, theme(), requestRender(), viewRange1(t), viewRange2(t) }
 */
export function setupCoupling(C) {
  const el = C.el;
  const cvPick = el.querySelector('#cv-pick');
  const cvCond = el.querySelector('#cv-cond');
  const cvJoint = el.querySelector('#cv-joint');
  const t0In = el.querySelector('#coupling-t0');
  const t0Out = el.querySelector('#coupling-t0-out');
  const status = el.querySelector('#coupling-status');
  let res = null, resKey = '', pendingKey = '', geomPick = null;
  let jointCache = { key: '', img: null };

  t0In.addEventListener('input', () => {
    C.setCoupling({ t0: Number(t0In.value) / 100 });
  });
  el.querySelector('#coupling-resample').addEventListener('click', () => {
    C.setCoupling({ nonce: (C.state().coupling.nonce || 0) + 1 });
  });
  cvPick.addEventListener('pointerdown', (e) => {
    if (!geomPick) return;
    const r = cvPick.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    if (C.state().dim === 1) C.setCoupling({ x1: geomPick.sx.inv(px) });
    else C.setCoupling({ x2: [geomPick.sx.inv(px), geomPick.sy.inv(py)] });
  });

  function job() {
    const s = C.state();
    // lanes on another noise path than the schedule panel's have a different p_t0: not shown here
    const lanes = C.lanes().filter((L) => L.lane.on && L.path === s.schedule.type).map((L) => ({ idx: L.idx, lane: L.lane }));
    return {
      dim: s.dim, comps: s.comps[s.dim], schedule: s.schedule, brk: s.brk,
      t0: s.coupling.t0, point: s.dim === 1 ? s.coupling.x1 : s.coupling.x2,
      M: M_COND, Mj: s.dim === 1 ? M_JOINT : 0, seed: (s.seed * 7919 + (s.coupling.nonce || 0)) >>> 0, lanes,
    };
  }

  function statusText() {
    const s = C.state();
    const other = C.lanes().filter((L) => L.lane.on && L.path !== s.schedule.type).map((L) => L.name);
    return `${M_COND.toLocaleString()} paths from the chosen x_t₀ per sampler` +
      (other.length ? ` · lane ${other.join(', ')} not shown (another noise path)` : '');
  }

  function refresh() {
    const j = job();
    const key = JSON.stringify(j);
    if (key === resKey) {
      // back to the result on screen: a run still going for other settings must not replace it
      if (pendingKey) { C.runner.cancel(); pendingKey = ''; status.textContent = statusText(); }
      return;
    }
    if (key === pendingKey) return;
    pendingKey = key;
    status.textContent = 'simulating…';
    C.runner.run('coupling', j).then((r) => {
      if (pendingKey !== key) return;
      res = r; resKey = key; pendingKey = '';
      status.textContent = statusText();
      C.requestRender();
    }).catch((e) => {
      if ((e && e.cancelled) || pendingKey !== key) return;
      pendingKey = '';
      status.textContent = 'simulation failed';
      console.error(e);
    });
  }

  function render() {
    const s = C.state();
    const th = C.theme();
    const W = C.world();
    const t0 = s.coupling.t0;
    t0In.value = Math.round(t0 * 100);
    t0Out.textContent = t0.toFixed(2);
    const P0 = marginalAt(W.mix, W.sched, t0);
    const a = W.sched.alpha(t0), s2 = W.sched.sigma2(t0);
    const laneInfo = C.lanes();
    const byIdx = new Map((res ? res.lanes : []).map((L) => [L.idx, L]));
    const fresh = res && resKey === JSON.stringify(job());

    if (s.dim === 1) {
      cvJoint.parentElement.hidden = false;
      // ---- 1. pick x_{t0}
      {
        const { ctx, w, h } = prep(cvPick);
        const B = box(w, h, { l: 14, r: 12, t: 12, b: 40 });
        const [lo, hi] = C.viewRange1(t0);
        const sx = linear(lo, hi, B.x0, B.x1);
        const cu = curve(project(P0, 1, 0), lo, hi);
        const sy = linear(0, cu.mx * 1.15, B.y1, B.y0);
        drawAxes(ctx, th, B, sx, sy, { grid: 'none', xLabel: `x at t₀ = ${t0.toFixed(2)}  (click to choose)`, yTickValues: [] });
        clipTo(ctx, B);
        fillCurve(ctx, cu, sx, sy, th.exactFill, th.ink2);
        ctx.restore();
        vline(ctx, sx(s.coupling.x1), B, th.ink, null, 2);
        ctx.fillStyle = th.ink; ctx.font = th.fontBold; ctx.textAlign = 'center';
        ctx.fillText(`x_t₀ = ${s.coupling.x1.toFixed(2)}`, Math.min(Math.max(sx(s.coupling.x1), B.x0 + 40), B.x1 - 40), B.y0 + 4);
        geomPick = { sx };
      }
      // ---- 2. x_0 | x_{t0}
      {
        const { ctx, w, h } = prep(cvCond);
        const B = box(w, h, { l: 44, r: 12, t: 12, b: 40 });
        const [lo, hi] = C.viewRange1(0);
        const sx = linear(lo, hi, B.x0, B.x1);
        const post = prepare(posteriorMixture(W.mix, a, s2, s.coupling.x1), 1, 0);
        const cu = curve(project(post, 1, 0), lo, hi);
        const nb = 70, dx = (hi - lo) / nb;
        const hists = [], spikes = [];
        let ymax = cu.mx;
        for (const L of laneInfo) {
          const R = byIdx.get(L.idx);
          if (!L.lane.on || !R) continue;
          let mn = Infinity, mxv = -Infinity;
          for (const v of R.cond) { if (v < mn) mn = v; if (v > mxv) mxv = v; }
          if (mxv - mn < 1e-6 * (hi - lo)) { spikes.push({ color: L.color, x: mn, name: L.name }); continue; }
          const d = new Float64Array(nb);
          for (const v of R.cond) { const b = Math.floor((v - lo) / dx); if (b >= 0 && b < nb) d[b]++; }
          for (let b = 0; b < nb; b++) { d[b] /= R.cond.length * dx; ymax = Math.max(ymax, Math.min(d[b], 2 * cu.mx)); }
          hists.push({ color: L.color, d });
        }
        const sy = linear(0, ymax * 1.15, B.y1, B.y0);
        drawAxes(ctx, th, B, sx, sy, { xLabel: 'x₀', yLabel: 'density', yTicks: 3 });
        clipTo(ctx, B);
        fillCurve(ctx, cu, sx, sy, th.exactFill, null);
        ctx.lineWidth = 1.6;
        for (const H of hists) {
          ctx.strokeStyle = H.color;
          ctx.beginPath(); ctx.moveTo(sx(lo), sy(0));
          for (let b = 0; b < nb; b++) { ctx.lineTo(sx(lo + b * dx), sy(H.d[b])); ctx.lineTo(sx(lo + (b + 1) * dx), sy(H.d[b])); }
          ctx.stroke();
        }
        fillCurve(ctx, cu, sx, sy, null, th.exactLine, [5, 4]);
        ctx.restore();
        spikes.forEach((S, i) => {
          vline(ctx, sx(S.x), B, S.color, null, 2.5);
          ctx.fillStyle = th.ink2; ctx.font = th.font; ctx.textAlign = sx(S.x) > (B.x0 + B.x1) / 2 ? 'right' : 'left';
          const dxl = ctx.textAlign === 'right' ? -6 : 6;
          ctx.fillText(`${S.name}: all ${M_COND.toLocaleString()} paths → one x₀`, sx(S.x) + dxl, B.y0 + 12 + 14 * i);
        });
        if (!fresh) centerText(ctx, th, B, res ? '' : 'simulating…');
      }
      // ---- 3. joint scatter, one small multiple per lane
      {
        const { ctx, w, h } = prep(cvJoint);
        const lanes = laneInfo.filter((L) => L.lane.on && L.path === s.schedule.type);
        const n = Math.max(lanes.length, 1);
        const [xlo, xhi] = C.viewRange1(t0);
        const [ylo, yhi] = C.viewRange1(0);
        // exact joint density p(x_t0, x_0) = p_0(x_0) N(x_t0; a x_0, s2) as backdrop
        const jk = JSON.stringify([W.key, t0, xlo, xhi, ylo, yhi, th.heat1]);
        if (jointCache.key !== jk) {
          const p0 = project(prepare(W.mix, 1, 0), 1, 0);
          const nn = 80, vals = new Float64Array(nn * nn);
          let mx = 0;
          for (let r = 0; r < nn; r++) {
            const y0 = yhi - ((r + 0.5) / nn) * (yhi - ylo);
            let py = 0;
            for (let k = 0; k < p0.K; k++) { const z = (y0 - p0.m[k]) / p0.sd[k]; py += (p0.w[k] * Math.exp(-0.5 * z * z)) / p0.sd[k]; }
            for (let c = 0; c < nn; c++) {
              const xt = xlo + ((c + 0.5) / nn) * (xhi - xlo);
              const v = py * Math.exp((-0.5 * (xt - a * y0) ** 2) / s2);
              vals[r * nn + c] = v; mx = Math.max(mx, v);
            }
          }
          for (let i = 0; i < vals.length; i++) vals[i] /= mx || 1;
          jointCache = { key: jk, img: rampImage(vals, nn, nn, th, 0.5) };
        }
        const gap = 14, cw = (w - 40 - gap * (n - 1)) / n;
        lanes.forEach((L, i) => {
          const B = { x0: 40 + i * (cw + gap), y0: 12, x1: 40 + i * (cw + gap) + cw, y1: h - 40 };
          B.w = B.x1 - B.x0; B.h = B.y1 - B.y0;
          const sx = linear(xlo, xhi, B.x0, B.x1), sy = linear(ylo, yhi, B.y1, B.y0);
          ctx.drawImage(jointCache.img, B.x0, B.y0, B.w, B.h);
          drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 3, yTicks: 4, xLabel: 'x_t₀', yLabel: i === 0 ? 'x₀' : '', yLabelOffset: 28, yFmt: i === 0 ? undefined : () => '' });
          const R = byIdx.get(L.idx);
          if (R && R.jStart) {
            clipTo(ctx, B);
            ctx.fillStyle = L.color; ctx.globalAlpha = 0.45;
            for (let j = 0; j < R.jStart.length; j++) {
              const px = sx(R.jStart[j]), py = sy(R.jEnd[j]);
              if (Number.isFinite(py)) ctx.fillRect(px - 1.1, py - 1.1, 2.2, 2.2);
            }
            ctx.restore();
          }
          ctx.save(); ctx.font = th.fontBold; ctx.fillStyle = th.ink; ctx.textAlign = 'left';
          ctx.fillText(L.name, B.x0 + 6, B.y0 + 14);
          ctx.restore();
        });
      }
    } else {
      // ---- 2D: pick on p_t0, then cloud of x_0 over the exact posterior
      cvJoint.parentElement.hidden = true;
      {
        const { ctx, w, h } = prep(cvPick);
        const B = squareBox(w, h, { l: 30, r: 10, t: 10, b: 26 });
        const R = C.viewRange2(t0);
        const sx = linear(R[0], R[1], B.x0, B.x1), sy = linear(R[2], R[3], B.y1, B.y0);
        ctx.drawImage(densityImage(P0, R, 90, th), B.x0, B.y0, B.w, B.h);
        drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 4, yTicks: 4 });
        const [px, py] = s.coupling.x2;
        ctx.strokeStyle = th.ink; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(sx(px), sy(py), 7, 0, 2 * Math.PI); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(sx(px) - 11, sy(py)); ctx.lineTo(sx(px) + 11, sy(py)); ctx.moveTo(sx(px), sy(py) - 11); ctx.lineTo(sx(px), sy(py) + 11); ctx.stroke();
        geomPick = { sx, sy };
      }
      {
        const { ctx, w, h } = prep(cvCond);
        const B = squareBox(w, h, { l: 30, r: 10, t: 10, b: 26 });
        const R = C.viewRange2(0);
        const sx = linear(R[0], R[1], B.x0, B.x1), sy = linear(R[2], R[3], B.y1, B.y0);
        const post = prepare(posteriorMixture(W.mix, a, s2, s.coupling.x2), 1, 0);
        ctx.drawImage(densityImage(post, R, 90, th), B.x0, B.y0, B.w, B.h);
        drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 4, yTicks: 4 });
        clipTo(ctx, B);
        const points = [];
        for (const L of laneInfo) {
          const Rr = byIdx.get(L.idx);
          if (!L.lane.on || !Rr) continue;
          // a deterministic lane collapses to a single point: mark it on top afterwards
          if (Math.abs(Rr.cond[0] - Rr.cond[2]) + Math.abs(Rr.cond[1] - Rr.cond[3]) < 1e-9) { points.push({ L, x: Rr.cond[0], y: Rr.cond[1] }); continue; }
          ctx.fillStyle = L.color; ctx.globalAlpha = 0.5;
          for (let j = 0; j < Rr.cond.length / 2; j++) ctx.fillRect(sx(Rr.cond[2 * j]) - 1, sy(Rr.cond[2 * j + 1]) - 1, 2, 2);
          ctx.globalAlpha = 1;
        }
        for (const p of points) {
          ctx.fillStyle = p.L.color; ctx.strokeStyle = th.surface; ctx.lineWidth = 2.5;
          ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 7, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
          ctx.font = th.fontBold; ctx.fillStyle = th.ink; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
          ctx.fillText(`${p.L.name}: all paths → this point`, sx(p.x) + 12, sy(p.y));
        }
        ctx.restore();
      }
    }
  }

  return { refresh, render };
}

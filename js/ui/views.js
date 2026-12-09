// Main views: per-lane panels (animated particle cloud, or x–t heatmap + paths in 1D),
// histograms vs the exact p_t, and the distance-vs-time plot.

import { prep, box, linear, drawAxes, clipTo, vline, centerText, alpha, fmtNum, hexToRgb } from './plot.js';
import { project } from '../core/gmm.js';

const SQRT2PI = Math.sqrt(2 * Math.PI);

export function nearestFrame(r, t) {
  let best = 0, bd = Infinity;
  for (let f = 0; f < r.nF; f++) {
    const d = Math.abs(r.frameT[f] - t);
    if (d < bd) { bd = d; best = f; }
  }
  return best;
}

/** Number of stored trajectory points already reached at time t. */
function reached(r, t, dir) {
  let k = 0;
  if (dir === 'reverse') while (k < r.nTP && r.trajT[k] >= t - 1e-9) k++;
  else while (k < r.nTP && r.trajT[k] <= t + 1e-9) k++;
  return k;
}

export function timeScale(dir, T, x0, x1) {
  return dir === 'reverse' ? linear(T, 0, x0, x1) : linear(0, T, x0, x1);
}

function laneStatus(ctx, th, B, m) {
  if (m.skipped) { centerText(ctx, th, B, 'Not defined in this direction', m.skipped); return true; }
  if (m.error) { centerText(ctx, th, B, 'Simulation failed', m.error.slice(0, 80)); return true; }
  if (!m.r) { centerText(ctx, th, B, 'computing…'); return true; }
  return false;
}

// ---------------------------------------------------------------- 1D lane: x–t

export function drawLane1D(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  const th = m.th;
  const B = box(w, h, { l: 34, r: 8, t: 8, b: 34 });
  const tx = timeScale(m.dir, m.T, B.x0, B.x1);
  const sy = linear(m.yr[0], m.yr[1], B.y1, B.y0);
  ctx.fillStyle = th.surface;
  ctx.fillRect(B.x0, B.y0, B.w, B.h);
  if (m.heat) {
    ctx.save();
    ctx.imageSmoothingEnabled = true;
    if (m.dir === 'reverse') { ctx.translate(B.x1, 0); ctx.scale(-1, 1); ctx.drawImage(m.heat, 0, B.y0, B.w, B.h); }
    else ctx.drawImage(m.heat, B.x0, B.y0, B.w, B.h);
    ctx.restore();
  }
  drawAxes(ctx, th, B, tx, sy, { grid: 'none', xLabel: m.dir === 'reverse' ? 'time t  (sampling: T → 0)' : 'time t  (noising: 0 → T)', yTicks: 4 });
  const r = m.r;
  if (!laneStatus(ctx, th, B, m)) {
    const { traj, trajT, nTP, nTraj } = r;
    const kNow = reached(r, m.t, m.dir);
    clipTo(ctx, B);
    ctx.lineWidth = 1;
    ctx.strokeStyle = m.color;
    ctx.lineJoin = 'round';
    const Y = (v) => (Number.isFinite(v) ? Math.max(-1e4, Math.min(1e4, sy(v))) : NaN);
    const path = (p, a, b) => {
      ctx.beginPath();
      let pen = false;
      for (let k = a; k < b; k++) {
        const y = Y(traj[k * nTraj + p]);
        if (Number.isNaN(y)) { pen = false; continue; }
        const x = tx(trajT[k]);
        if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
      }
      ctx.stroke();
    };
    ctx.globalAlpha = 0.16;
    for (let p = 0; p < nTraj; p++) path(p, Math.max(kNow - 1, 0), nTP);
    ctx.globalAlpha = 0.9;
    for (let p = 0; p < nTraj; p++) path(p, 0, kNow);
    if (m.follow != null && m.follow < r.nShow) {
      const fr = frameAt(r, m.t), i = m.follow, n = r.nShow;
      ctx.globalAlpha = 1; ctx.lineWidth = 2.5; ctx.strokeStyle = th.ink;
      ctx.beginPath();
      for (let f = 0; f <= fr.f0; f++) {
        const y = Y(r.pts[f * n + i]);
        if (Number.isNaN(y)) continue;
        (f ? ctx.lineTo : ctx.moveTo).call(ctx, tx(r.frameT[f]), y);
      }
      ctx.stroke();
    }
    // current positions
    if (kNow > 0) {
      const k = kNow - 1;
      ctx.globalAlpha = 1;
      ctx.fillStyle = m.color;
      ctx.strokeStyle = th.surface;
      ctx.lineWidth = 1.5;
      for (let p = 0; p < nTraj; p++) {
        const y = Y(traj[k * nTraj + p]);
        if (Number.isNaN(y)) continue;
        ctx.beginPath(); ctx.arc(tx(trajT[k]), y, 2.4, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
    }
    ctx.restore();
  }
  vline(ctx, tx(m.t), B, th.ink2, [3, 3]);
  return { B, tx, sy };
}

// ---------------------------------------------------------------- animated particle clouds

const NSHADE = 15;
const MID = (NSHADE - 1) / 2; // the middle bucket is the plain lane color (used when shading is off)   // shade buckets (one fill/stroke call per bucket)
const TAIL = 0.03;   // motion tail length, as a fraction of T

/** Stored frames bracketing time t, with the interpolation weight (frames run T → 0 or 0 → T). */
export function frameAt(r, t) {
  const n = r.nF, T = r.frameT;
  if (n < 2) return { f0: 0, f1: 0, w: 0 };
  const dec = T[0] > T[n - 1];
  const reachedBy = (k) => (dec ? T[k] >= t : T[k] <= t);
  if (!reachedBy(0)) return { f0: 0, f1: 0, w: 0 };
  if (reachedBy(n - 1)) return { f0: n - 1, f1: n - 1, w: 0 };
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (reachedBy(mid)) lo = mid; else hi = mid;
  }
  const a = T[lo], b = T[hi];
  return { f0: lo, f1: hi, w: b === a ? 0 : (t - a) / (b - a) };
}

/** Coordinate c of shown particle i, linearly interpolated between the bracketing frames. */
function posAt(r, fr, i, c) {
  const n = r.nShow, d = r.dim;
  const a = r.pts[(fr.f0 * n + i) * d + c];
  if (!fr.w) return a;
  return a + (r.pts[(fr.f1 * n + i) * d + c] - a) * fr.w;
}

/** Shade in [0, 1] for every shown particle: the rank of where it is at t = 0 (along `axis` in 2D). */
function shadeOf(r, axis) {
  const key = axis ? axis.join() : '1d';
  if (r._shade && r._shadeKey === key) return r._shade;
  const n = r.nShow, d = r.dim;
  const f = r.frameT[0] <= r.frameT[r.nF - 1] ? 0 : r.nF - 1; // the frame at t = 0
  const v = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const o = (f * n + i) * d;
    v[i] = d === 1 ? r.pts[o] : r.pts[o] * axis[0] + r.pts[o + 1] * axis[1];
  }
  const idx = [];
  for (let i = 0; i < n; i++) if (Number.isFinite(v[i])) idx.push(i);
  idx.sort((a, b) => v[a] - v[b]);
  const shade = new Float32Array(n).fill(0.5);
  idx.forEach((i, k) => { shade[i] = idx.length > 1 ? k / (idx.length - 1) : 0.5; });
  r._shade = shade;
  r._shadeKey = key;
  return shade;
}

/** One-hue ramp around the lane color: toward the surface at 0, toward the ink at 1. */
function shadeRamp(color, th) {
  const c = hexToRgb(color), s = hexToRgb(th.surface), k = hexToRgb(th.ink);
  const out = [];
  for (let j = 0; j < NSHADE; j++) {
    const u = j / (NSHADE - 1);
    const [tgt, a] = u < 0.5 ? [s, 0.45 * (1 - 2 * u)] : [k, 0.5 * (2 * u - 1)];
    out.push(`rgb(${c.map((x, q) => Math.round(x + (tgt[q] - x) * a)).join(',')})`);
  }
  return out;
}

/** Smoothed density of the full-N histogram at frame f (cached on the result). */
function frameDensity(r, f) {
  if (!r._dens) r._dens = new Array(r.nF);
  if (r._dens[f]) return r._dens[f];
  const B = r.B, o = f * B, dx = (r.histHi[f] - r.histLo[f]) / B;
  const K = [1, 4, 6, 4, 1];
  const d = new Float32Array(B);
  for (let b = 0; b < B; b++) {
    let acc = 0;
    for (let j = -2; j <= 2; j++) { const q = b + j; if (q >= 0 && q < B) acc += K[j + 2] * r.hist[o + q]; }
    d[b] = acc / 16 / dx;
  }
  return (r._dens[f] = d);
}

function densityAt(r, f, x) {
  const d = frameDensity(r, f), lo = r.histLo[f], hi = r.histHi[f], B = r.B;
  const u = ((x - lo) / (hi - lo)) * B - 0.5;
  if (!(u > -1 && u < B)) return 0;
  const k = Math.floor(u), w = u - k;
  const a = k >= 0 ? d[k] : 0, b = k + 1 < B ? d[k + 1] : 0;
  return a + (b - a) * w;
}

function densityLerp(r, fr, x) {
  const a = densityAt(r, fr.f0, x);
  return fr.w ? a + (densityAt(r, fr.f1, x) - a) * fr.w : a;
}

/** Fixed vertical jitter per particle (a low-discrepancy sequence, so the cloud looks even). */
const jitter = (i) => 0.04 + 0.92 * ((i * 0.6180339887498949 + 0.31) % 1);
const DOT_BAND = 0.84; // dots fill the lower part of a 1D lane; the top is left for a followed particle's start
const clampPx = (v) => Math.max(-4000, Math.min(4000, v));

const TAIL_MAX_PX = 12; // longer tails (large SDE jumps) are cut to this length: they show direction only

/** buckets[j] = flat [x, y, xPrev, yPrev, …] in pixels. Draws short motion tails, then the dots. */
function drawCloud(ctx, buckets, ramp, rad) {
  ctx.lineWidth = 1;
  ctx.lineCap = 'round';
  ctx.globalAlpha = 0.3;
  for (let j = 0; j < buckets.length; j++) {
    const a = buckets[j];
    if (!a.length) continue;
    ctx.strokeStyle = ramp[j];
    ctx.beginPath();
    for (let q = 0; q < a.length; q += 4) {
      if (!Number.isFinite(a[q + 2]) || !Number.isFinite(a[q + 3])) continue;
      let dx = a[q + 2] - a[q], dy = a[q + 3] - a[q + 1];
      const len = Math.hypot(dx, dy);
      if (len < 1.5) continue;
      if (len > TAIL_MAX_PX) { dx *= TAIL_MAX_PX / len; dy *= TAIL_MAX_PX / len; }
      ctx.moveTo(a[q] + dx, a[q + 1] + dy);
      ctx.lineTo(a[q], a[q + 1]);
    }
    ctx.stroke();
  }
  ctx.globalAlpha = 0.92;
  for (let j = 0; j < buckets.length; j++) {
    const a = buckets[j];
    if (!a.length) continue;
    ctx.fillStyle = ramp[j];
    ctx.beginPath();
    for (let q = 0; q < a.length; q += 4) {
      ctx.moveTo(a[q] + rad, a[q + 1]);
      ctx.arc(a[q], a[q + 1], rad, 0, 2 * Math.PI);
    }
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

/** "← 40% off-view" note when a visible share of the cloud has left the plotted range. */
function offNote(ctx, th, B, off, n, side) {
  if (off < Math.max(2, 0.005 * n)) return;
  const pct = (100 * off) / n;
  const p = pct < 1 ? '<1' : String(Math.round(pct));
  ctx.save();
  ctx.font = th.fontBold;
  ctx.fillStyle = th.ink2;
  ctx.textBaseline = 'top';
  if (side === 'left') { ctx.textAlign = 'left'; ctx.fillText(`← ${p}% off view`, B.x0 + 4, B.y0 + 4); }
  else { ctx.textAlign = 'right'; ctx.fillText(`${p}% off view →`, B.x1 - 4, B.y0 + 4); }
  ctx.restore();
}

function tailTime(m) {
  const tp = m.t + (m.dir === 'reverse' ? 1 : -1) * TAIL * m.T;
  return Math.min(m.T, Math.max(0, tp));
}

/**
 * 1D particle view: every shown particle is a dot at its current x. Its height means nothing: it is
 * fixed per particle (the same in every lane and at every t), so dots move only sideways and all lanes
 * show the same picture at the start. Solid line: the cloud's own (full-N) histogram; dashed: the
 * exact p_t. Shade = where the particle is at t = 0. A followed particle is drawn against time instead:
 * from its start (top, the same x in every lane) down to its end (bottom).
 */
export function drawLane1DParticles(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  let pos = null;
  const th = m.th;
  const B = box(w, h, { l: 12, r: 12, t: 10, b: 34 });
  const [lo, hi] = m.xr;
  const sx = linear(lo, hi, B.x0, B.x1);
  const ex = exactCurve(m.P, lo, hi, 320);
  let top = 0;
  for (const v of ex.ys) top = Math.max(top, v);
  top = top * 1.15 || 1;
  const sy = linear(0, top, B.y1, B.y0);
  const outline = () => {
    ctx.beginPath();
    for (let i = 0; i < ex.xs.length; i++) {
      const X = sx(ex.xs[i]), Y = sy(ex.ys[i]);
      if (i) ctx.lineTo(X, Y); else ctx.moveTo(X, Y);
    }
  };
  ctx.fillStyle = th.surface;
  ctx.fillRect(B.x0, B.y0, B.w, B.h);
  clipTo(ctx, B);
  outline();
  ctx.lineTo(B.x1, B.y1); ctx.lineTo(B.x0, B.y1); ctx.closePath();
  ctx.fillStyle = th.exactFill;
  ctx.globalAlpha = 0.6;
  ctx.fill();
  ctx.restore();
  drawAxes(ctx, th, B, sx, sy, { grid: 'none', xLabel: 'x', yTickValues: [] });

  if (!laneStatus(ctx, th, B, m)) {
    const r = m.r, n = r.nShow;
    const tp = tailTime(m);
    const fr = frameAt(r, m.t), fp = frameAt(r, tp);
    // m.scaleAt(t): display coordinate factor (1/α_t on the noise-level clock), 1 otherwise
    const k = m.scaleAt ? m.scaleAt(m.t) : 1, kp = m.scaleAt ? m.scaleAt(tp) : 1;
    const shade = m.shade === false ? null : shadeOf(r);
    const buckets = Array.from({ length: NSHADE }, () => []);
    pos = new Float32Array(2 * n).fill(NaN);
    const fol = m.follow != null && m.follow < n ? m.follow : null;
    let offL = 0, offR = 0;
    for (let i = 0; i < n; i++) {
      const xr = posAt(r, fr, i, 0);
      if (!Number.isFinite(xr)) continue;
      const x = xr * k;
      if (x < lo) offL++; else if (x > hi) offR++;
      // only x is real: the height is fixed per particle (the same in every lane), so tails are horizontal
      const y = B.y1 - jitter(i) * DOT_BAND * B.h;
      pos[2 * i] = clampPx(sx(x)); pos[2 * i + 1] = y;
      if (i === fol) continue; // drawn on its own below
      buckets[shade ? Math.round(shade[i] * (NSHADE - 1)) : MID].push(clampPx(sx(x)), y, clampPx(sx(posAt(r, fp, i, 0) * kp)), y);
    }
    clipTo(ctx, B);
    drawCloud(ctx, buckets, shadeRamp(m.color, th), 1.6);
    // the cloud's own histogram (all N particles), on the density scale of the exact p_t
    ctx.beginPath();
    for (let q = 0; q <= 200; q++) {
      const x = lo + ((hi - lo) * q) / 200, Y = sy(Math.min(densityLerp(r, fr, x / k) / k, top));
      if (q) ctx.lineTo(sx(x), Y); else ctx.moveTo(sx(x), Y);
    }
    ctx.lineJoin = 'round';
    ctx.globalAlpha = 0.85; ctx.strokeStyle = th.surface; ctx.lineWidth = 3.5; ctx.stroke();
    ctx.globalAlpha = 1; ctx.strokeStyle = m.color; ctx.lineWidth = 1.6; ctx.stroke();
    if (fol != null) {
      // the followed particle against time: top = its start (the same x in every lane), bottom = its end
      const i = fol, d = r.dim;
      const kAt = (f) => (m.scaleAt ? m.scaleAt(r.frameT[f]) : 1);
      const t0 = r.frameT[0], t1 = r.frameT[r.nF - 1];
      const yTop = B.y0 + 20, yBot = B.y1 - 8; // room above yTop for the start label
      const yAt = (t) => yTop + (yBot - yTop) * (t1 === t0 ? 1 : Math.min(Math.max((t0 - t) / (t0 - t1), 0), 1));
      const trail = [];
      for (let f = 0; f <= fr.f0; f++) {
        const xr = r.pts[(f * n + i) * d];
        if (Number.isFinite(xr)) trail.push(clampPx(sx(xr * kAt(f))), yAt(r.frameT[f]));
      }
      if (Number.isFinite(pos[2 * i])) { pos[2 * i + 1] = yAt(m.t); trail.push(pos[2 * i], pos[2 * i + 1]); }
      const xs0 = r.pts[i * d] * kAt(0), xe = r.pts[((r.nF - 1) * n + i) * d] * kAt(r.nF - 1);
      followMark(ctx, th, m.color, trail, Number.isFinite(xe) ? [clampPx(sx(xe)), yBot] : null, {
        B, start: Number.isFinite(xs0) ? [clampPx(sx(xs0)), yTop] : null, guide: true,
        startText: `start x = ${fmtX(xs0)}`, endText: `end ${fmtX(xe)}`,
      });
    }
    ctx.restore();
    offNote(ctx, th, B, offL, n, 'left');
    offNote(ctx, th, B, offR, n, 'right');
  }

  clipTo(ctx, B);
  outline();
  ctx.strokeStyle = th.exactLine;
  ctx.lineWidth = 1.25;
  ctx.setLineDash([4, 3]);
  ctx.stroke();
  ctx.restore();
  if (m.gate != null) gateLine(ctx, th, B, sx(m.gate), true);
  return { B, sx, pos };
}

const fmtX = (v) => (Number.isFinite(v) ? (Math.abs(v) < 0.005 ? 0 : v).toFixed(2).replace('-', '\u2212') : ''); // no "−0.00"

/** A label with a surface-colored halo, kept inside the plot box. */
function haloText(ctx, th, txt, x, y, B, mode = 'above') {
  ctx.font = th.fontBold;
  ctx.textBaseline = mode === 'side' ? 'middle' : 'bottom';
  const w = ctx.measureText(txt).width;
  let X = x - w / 2;
  if (mode === 'side') X = B && x + 10 + w > B.x1 - 2 ? x - 10 - w : x + 10; // right of the point, or left near the edge
  if (B) X = Math.min(Math.max(X, B.x0 + 2), B.x1 - w - 2);
  ctx.textAlign = 'left';
  ctx.lineWidth = 3; ctx.strokeStyle = th.surface; ctx.lineJoin = 'round'; ctx.globalAlpha = 0.9;
  ctx.strokeText(txt, X, y);
  ctx.globalAlpha = 1; ctx.fillStyle = th.ink;
  ctx.fillText(txt, X, y);
}

/**
 * Trail (flat [x, y, …] in pixels) and current position of a followed particle, a ring where it ends,
 * and (opt.start) a hollow marker where it starts, which is the same point in every lane.
 */
function followMark(ctx, th, color, trail, end, opt = {}) {
  const nP = trail.length / 2;
  ctx.save();
  const start = opt.start || (nP ? [trail[0], trail[1]] : null);
  if (start) {
    if (opt.guide && opt.B) {
      ctx.strokeStyle = th.muted; ctx.lineWidth = 1; ctx.setLineDash([2, 3]); ctx.globalAlpha = 0.8;
      ctx.beginPath(); ctx.moveTo(Math.round(start[0]) + 0.5, start[1]); ctx.lineTo(Math.round(start[0]) + 0.5, opt.B.y1); ctx.stroke();
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    ctx.fillStyle = th.surface; ctx.strokeStyle = th.ink; ctx.lineWidth = 1.75;
    ctx.beginPath(); ctx.arc(start[0], start[1], 4.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  }
  if (end) {
    ctx.strokeStyle = th.ink; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(end[0], end[1], 5, 0, 2 * Math.PI); ctx.stroke();
  }
  if (nP > 1) {
    ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    ctx.strokeStyle = th.surface; ctx.lineWidth = 4.5; ctx.globalAlpha = 0.9;
    ctx.beginPath();
    for (let q = 0; q < nP; q++) (q ? ctx.lineTo : ctx.moveTo).call(ctx, trail[2 * q], trail[2 * q + 1]);
    ctx.stroke();
    ctx.strokeStyle = th.ink; ctx.lineWidth = 1.6; ctx.globalAlpha = 0.85;
    ctx.stroke();
  }
  if (nP > 0) {
    ctx.globalAlpha = 1;
    ctx.fillStyle = color; ctx.strokeStyle = th.ink; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(trail[2 * nP - 2], trail[2 * nP - 1], 5.5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
  }
  // labels last, on top of the trail: start above its marker, end beside its ring
  if (start) haloText(ctx, th, opt.startText || 'start', start[0], start[1] - 7, opt.B);
  if (end) haloText(ctx, th, opt.endText || 'end', end[0], end[1], opt.B, 'side');
  ctx.restore();
}

/** The crossing-counter gate: a dashed vertical line, labelled at the top. */
function gateLine(ctx, th, B, x, label) {
  if (x < B.x0 || x > B.x1) return;
  ctx.save();
  ctx.strokeStyle = th.ink;
  ctx.lineWidth = 1.25;
  ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(Math.round(x) + 0.5, B.y0); ctx.lineTo(Math.round(x) + 0.5, B.y1); ctx.stroke();
  if (label) {
    ctx.setLineDash([]);
    ctx.font = th.fontBold;
    ctx.fillStyle = th.ink;
    ctx.textBaseline = 'top';
    ctx.textAlign = x > (B.x0 + B.x1) / 2 ? 'right' : 'left';
    ctx.fillText('gate', x + (ctx.textAlign === 'right' ? -5 : 5), B.y0 + 2);
  }
  ctx.restore();
}

// ---------------------------------------------------------------- 1D flux strip

/**
 * Probability flux at the current t under a 1D cloud (same x range and margins as the particle view).
 * m: { th, color, xr, xs, F: {drift, diff, total, exact} | null, yMax, gate, note }
 * Colored area: flux carried by the drift; gray area: flux carried by the noise; black line: total.
 * If the total differs from the flux p_t needs (a broken lane), the latter is drawn red and dashed.
 */
export function drawFlux(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  const th = m.th;
  const B = box(w, h, { l: 12, r: 12, t: 6, b: 8 });
  const [lo, hi] = m.xr;
  const sx = linear(lo, hi, B.x0, B.x1);
  const sy = linear(-m.yMax, m.yMax, B.y1, B.y0);
  ctx.fillStyle = th.surface;
  ctx.fillRect(B.x0, B.y0, B.w, B.h);
  // direction labels and the zero line
  ctx.save();
  ctx.font = th.font;
  ctx.fillStyle = th.muted;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillText('→ flux to the right', B.x0 + 2, B.y0 + 1);
  ctx.textBaseline = 'bottom';
  ctx.fillText('← to the left', B.x0 + 2, B.y1 - 1);
  ctx.strokeStyle = th.axis;
  ctx.lineWidth = 1;
  const y0 = Math.round(sy(0)) + 0.5;
  ctx.beginPath(); ctx.moveTo(B.x0, y0); ctx.lineTo(B.x1, y0); ctx.stroke();
  ctx.restore();
  if (!m.F) {
    if (m.note) centerText(ctx, th, B, m.note);
    if (m.gate != null) gateLine(ctx, th, B, sx(m.gate), false);
    return { B, sx };
  }
  const { xs, F } = m;
  const n = xs.length;
  const area = (v, fill) => {
    ctx.beginPath();
    ctx.moveTo(sx(xs[0]), sy(0));
    for (let i = 0; i < n; i++) ctx.lineTo(sx(xs[i]), sy(v[i]));
    ctx.lineTo(sx(xs[n - 1]), sy(0));
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
  };
  const line = (v, color, width, dash) => {
    ctx.beginPath();
    for (let i = 0; i < n; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, sx(xs[i]), sy(v[i]));
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash || []);
    ctx.stroke();
  };
  // m.hi ('drift' | 'noise' | 'total'): that part stands out, the others fade
  const hl = m.hi, dim = (part) => hl && hl !== part;
  clipTo(ctx, B);
  ctx.globalAlpha = dim('drift') ? 0.1 : hl === 'drift' ? 0.7 : 0.42;
  area(F.drift, m.color);
  ctx.globalAlpha = dim('noise') ? 0.1 : hl === 'noise' ? 0.65 : 0.38;
  area(F.diff, th.muted);
  ctx.globalAlpha = dim('drift') ? 0.25 : 1;
  line(F.drift, m.color, hl === 'drift' ? 2.25 : 1.25);
  if (hl === 'noise') { ctx.globalAlpha = 1; line(F.diff, th.ink2, 2); }
  ctx.globalAlpha = dim('total') ? 0.3 : 1;
  line(F.total, th.surface, 5); // halo, so the total reads on top of the fills
  line(F.total, th.ink, hl === 'total' ? 3.25 : 2.25);
  ctx.globalAlpha = 1;
  let dev = 0;
  for (let i = 0; i < n; i++) dev = Math.max(dev, Math.abs(F.total[i] - F.exact[i]));
  if (dev > 0.02 * m.yMax) line(F.exact, th.broken, 1.75, [5, 4]);
  ctx.restore();
  if (m.gate != null) gateLine(ctx, th, B, sx(m.gate), false);
  return { B, sx };
}

// ---------------------------------------------------------------- 2D lane: cloud

export function squareBox(w, h, m) {
  const size = Math.max(10, Math.min(w - m.l - m.r, h - m.t - m.b));
  const x0 = m.l + (w - m.l - m.r - size) / 2;
  return { x0, y0: m.t, x1: x0 + size, y1: m.t + size, w: size, h: size };
}

export function drawLane2D(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  let pos = null;
  const th = m.th;
  const B = squareBox(w, h, { l: 34, r: 10, t: 8, b: 26 });
  const [x0, x1, y0, y1] = m.range;
  const sx = linear(x0, x1, B.x0, B.x1), sy = linear(y0, y1, B.y1, B.y0);
  ctx.fillStyle = th.surface;
  ctx.fillRect(B.x0, B.y0, B.w, B.h);
  if (m.dens) ctx.drawImage(m.dens, B.x0, B.y0, B.w, B.h);
  drawAxes(ctx, th, B, sx, sy, { grid: 'none', xTicks: 4, yTicks: 4 });
  if (!laneStatus(ctx, th, B, m)) {
    const r = m.r, n = r.nShow;
    const tp = tailTime(m);
    const fr = frameAt(r, m.t), fp = frameAt(r, tp);
    const k = m.scaleAt ? m.scaleAt(m.t) : 1, kp = m.scaleAt ? m.scaleAt(tp) : 1;
    const shade = m.shade === false ? null : shadeOf(r, m.axis);
    const buckets = Array.from({ length: NSHADE }, () => []);
    pos = new Float32Array(2 * n).fill(NaN);
    let off = 0;
    for (let i = 0; i < n; i++) {
      const X = posAt(r, fr, i, 0) * k, Y = posAt(r, fr, i, 1) * k;
      if (!Number.isFinite(X) || !Number.isFinite(Y)) continue;
      pos[2 * i] = clampPx(sx(X)); pos[2 * i + 1] = clampPx(sy(Y));
      if (X < x0 || X > x1 || Y < y0 || Y > y1) off++;
      buckets[shade ? Math.round(shade[i] * (NSHADE - 1)) : MID].push(
        clampPx(sx(X)), clampPx(sy(Y)), clampPx(sx(posAt(r, fp, i, 0) * kp)), clampPx(sy(posAt(r, fp, i, 1) * kp)));
    }
    clipTo(ctx, B);
    drawCloud(ctx, buckets, shadeRamp(m.color, th), 1.35);
    if (m.follow != null && m.follow < n) {
      const i = m.follow;
      const kAt = (f) => (m.scaleAt ? m.scaleAt(r.frameT[f]) : 1);
      const trail = [];
      for (let f = 0; f <= fr.f0; f++) {
        const o = (f * n + i) * 2, kf = kAt(f);
        if (Number.isFinite(r.pts[o]) && Number.isFinite(r.pts[o + 1])) trail.push(clampPx(sx(r.pts[o] * kf)), clampPx(sy(r.pts[o + 1] * kf)));
      }
      if (Number.isFinite(pos[2 * i])) trail.push(pos[2 * i], pos[2 * i + 1]);
      const o = ((r.nF - 1) * n + i) * 2, ke = kAt(r.nF - 1);
      const end = Number.isFinite(r.pts[o]) ? [clampPx(sx(r.pts[o] * ke)), clampPx(sy(r.pts[o + 1] * ke))] : null;
      followMark(ctx, th, m.color, trail, end, { B });
    }
    ctx.restore();
    offNote(ctx, th, B, off, n, 'right');
  }
  return { B, sx, sy, pos };
}

// ---------------------------------------------------------------- histograms

/** Density of the x₁-marginal of P on a grid. */
function exactCurve(P, lo, hi, n) {
  const pr = project(P, 1, 0);
  const xs = new Float64Array(n), ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = lo + ((hi - lo) * i) / (n - 1);
    let s = 0;
    for (let k = 0; k < pr.K; k++) {
      const z = (x - pr.m[k]) / pr.sd[k];
      s += (pr.w[k] * Math.exp(-0.5 * z * z)) / (pr.sd[k] * SQRT2PI);
    }
    xs[i] = x; ys[i] = s;
  }
  return { xs, ys };
}

export function drawHist(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  const th = m.th;
  const B = box(w, h, { l: 58, r: 12, t: 12, b: 40 });
  const [lo, hi] = m.xr;
  const sx = linear(lo, hi, B.x0, B.x1);
  if (m.note) {
    drawAxes(ctx, th, B, sx, linear(0, 1, B.y1, B.y0), { xLabel: m.xLabel, yLabel: 'density', yTickValues: [], yLabelOffset: 44 });
    centerText(ctx, th, B, m.note[0], m.note[1]);
    return { B, sx };
  }
  const ex = exactCurve(m.P, lo, hi, 400);
  let ymax = 0;
  for (const v of ex.ys) ymax = Math.max(ymax, v);
  const exMax = ymax;
  const hs = [];
  for (const L of m.lanes) {
    if (!L.r || L.skipped) continue;
    // L.t: the lane's own time; L.k: display factor (1/α_t on the noise-level clock)
    const r = L.r, fi = nearestFrame(r, L.t ?? m.t), k = L.k ?? 1;
    const hlo = r.histLo[fi] * k, hhi = r.histHi[fi] * k, dx = (hhi - hlo) / r.B;
    const d = new Float64Array(r.B);
    for (let b = 0; b < r.B; b++) {
      d[b] = r.hist[fi * r.B + b] / dx;
      ymax = Math.max(ymax, Math.min(d[b], 1.6 * exMax));
    }
    // a lane with a reference of its own (annealed Langevin: its level's target) gets it drawn in its color
    const own = L.P ? exactCurve(L.P, lo, hi, 300) : null;
    if (own) for (const v of own.ys) ymax = Math.max(ymax, v);
    hs.push({ color: L.color, lo: hlo, dx, d, own });
  }
  const sy = linear(0, ymax * 1.12 || 1, B.y1, B.y0);
  drawAxes(ctx, th, B, sx, sy, { xLabel: m.xLabel, yLabel: 'density', yTicks: 4, yLabelOffset: 44 });
  clipTo(ctx, B);
  // exact p_t
  ctx.beginPath();
  ctx.moveTo(sx(ex.xs[0]), sy(0));
  for (let i = 0; i < ex.xs.length; i++) ctx.lineTo(sx(ex.xs[i]), sy(ex.ys[i]));
  ctx.lineTo(sx(ex.xs[ex.xs.length - 1]), sy(0));
  ctx.closePath();
  ctx.fillStyle = th.exactFill;
  ctx.fill();
  // lanes as step outlines
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'miter';
  for (const H of hs) {
    ctx.strokeStyle = H.color;
    ctx.beginPath();
    ctx.moveTo(sx(H.lo), sy(0));
    for (let b = 0; b < H.d.length; b++) {
      const y = sy(H.d[b]);
      ctx.lineTo(sx(H.lo + b * H.dx), y);
      ctx.lineTo(sx(H.lo + (b + 1) * H.dx), y);
    }
    ctx.lineTo(sx(H.lo + H.d.length * H.dx), sy(0));
    ctx.stroke();
  }
  ctx.setLineDash([2, 3]);
  ctx.lineWidth = 1.4;
  for (const H of hs) {
    if (!H.own) continue;
    ctx.strokeStyle = H.color;
    ctx.beginPath();
    for (let i = 0; i < H.own.xs.length; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, sx(H.own.xs[i]), sy(H.own.ys[i]));
    ctx.stroke();
  }
  // exact outline on top, dashed
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = th.exactLine;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < ex.xs.length; i++) (i ? ctx.lineTo : ctx.moveTo).call(ctx, sx(ex.xs[i]), sy(ex.ys[i]));
  ctx.stroke();
  ctx.restore();
  // key
  ctx.save();
  ctx.font = th.font;
  ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  ctx.fillStyle = th.ink2;
  const label = m.label || `exact p_t at t = ${m.t.toFixed(3)}`;
  ctx.fillText(label, B.x1 - 4, B.y0 + 8);
  const tw = ctx.measureText(label).width;
  ctx.setLineDash([5, 4]); ctx.strokeStyle = th.exactLine; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(B.x1 - tw - 30, B.y0 + 8); ctx.lineTo(B.x1 - tw - 10, B.y0 + 8); ctx.stroke();
  ctx.restore();
  return { B, sx, sy };
}

// ---------------------------------------------------------------- distance vs time

/**
 * m.x (optional): { of(L, f) → x of frame f, scale(x0px, x1px), ticks, fmt, label } for an x axis other
 * than time t; m.cur and m.hoverX are then in that coordinate.
 */
export function drawError(canvas, m) {
  const { ctx, w, h } = prep(canvas);
  const th = m.th;
  const B = box(w, h, { l: 62, r: 14, t: 12, b: 40 });
  const X = m.x || null;
  const xOf = X ? X.of : (L, f) => L.r.frameT[f];
  const tx = X ? X.scale(B.x0, B.x1) : timeScale(m.dir, m.T, B.x0, B.x1);
  let ymax = 0;
  const live = m.lanes.filter((L) => L.r && !L.skipped);
  // m.partial: draw each curve only up to the current time (the x axis runs in playback order)
  const xCut = m.partial ? tx(m.cur ?? m.t) + 0.5 : Infinity;
  // Sliced W₁ grows with the spread of p_t, so at very high noise (VE) it dwarfs everything else.
  // The y range is therefore set by the frames whose noise floor is within 3× the lane's median
  // floor; the rest may leave the top of the plot. (TV's floor is about constant: nothing is cut.)
  for (const L of live) {
    const fl = Array.from(L.r.floor).filter(Number.isFinite).sort((a, b) => a - b);
    const cap = 3 * (fl[fl.length >> 1] || Infinity);
    for (let f = 0; f < L.r.nF; f++) {
      const v = L.r.dist[f];
      if (Number.isFinite(v) && L.r.floor[f] <= cap && tx(xOf(L, f)) <= xCut) ymax = Math.max(ymax, v, L.r.floor[f]);
    }
  }
  const sy = linear(0, ymax * 1.15 || 0.05, B.y1, B.y0);
  drawAxes(ctx, th, B, tx, sy, {
    xLabel: X ? X.label : 'time t', xTickValues: X ? X.ticks : undefined, xFmt: X ? X.fmt : undefined,
    yLabel: m.metric + ' to exact p_t', yTicks: 4, yLabelOffset: 48,
  });
  clipTo(ctx, B);
  // noise floor band (all lanes share N, so use the first)
  if (live.length) {
    const L0 = live[0], r = L0.r;
    ctx.beginPath();
    ctx.moveTo(tx(xOf(L0, 0)), sy(0));
    for (let f = 0; f < r.nF; f++) ctx.lineTo(tx(xOf(L0, f)), sy(r.floor[f]));
    ctx.lineTo(tx(xOf(L0, r.nF - 1)), sy(0));
    ctx.closePath();
    ctx.fillStyle = th.floor;
    ctx.fill();
  }
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  for (const L of live) {
    const r = L.r;
    ctx.strokeStyle = L.color;
    ctx.beginPath();
    let pen = false;
    for (let f = 0; f < r.nF; f++) {
      const v = r.dist[f];
      if (!Number.isFinite(v) || tx(xOf(L, f)) > xCut) { pen = false; continue; }
      const x = tx(xOf(L, f)), y = sy(v);
      if (pen) ctx.lineTo(x, y); else { ctx.moveTo(x, y); pen = true; }
    }
    ctx.stroke();
    if (r.nF <= 40) {
      ctx.fillStyle = L.color;
      for (let f = 0; f < r.nF; f++) {
        if (!Number.isFinite(r.dist[f]) || tx(xOf(L, f)) > xCut) continue;
        ctx.beginPath(); ctx.arc(tx(xOf(L, f)), sy(r.dist[f]), 3, 0, 2 * Math.PI); ctx.fill();
      }
    }
  }
  ctx.restore();
  if (live.length) {
    ctx.save();
    ctx.font = th.font; ctx.fillStyle = th.muted;
    ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    const L0 = live[0], r = L0.r;
    const mid = Math.floor(r.nF * 0.06);
    ctx.textBaseline = 'middle';
    ctx.fillText('Monte-Carlo noise floor', Math.min(tx(xOf(L0, mid)), tx(xOf(L0, r.nF - 1))) + 6, sy(r.floor[mid] * 0.45));
    ctx.restore();
  }
  vline(ctx, tx(m.cur ?? m.t), B, th.ink2, [3, 3]);
  if (m.hoverX != null) vline(ctx, tx(m.hoverX), B, th.muted);
  return { B, tx, sy };
}

/** m: {lanes, metric, x?: {of, head(x)}} with x in the distance plot's coordinate. */
export function errorTooltip(m, x) {
  const xOf = m.x ? m.x.of : (L, f) => L.r.frameT[f];
  const near = (L) => {
    let best = 0, bd = Infinity;
    for (let f = 0; f < L.r.nF; f++) { const d = Math.abs(xOf(L, f) - x); if (d < bd) { bd = d; best = f; } }
    return best;
  };
  const live = m.lanes.filter((L) => L.r && !L.skipped);
  if (!live.length) return '';
  const rows = live.map((L) => `<div class="tip-row"><span class="sw" style="background:${L.color}"></span>${L.name}<b>${fmtNum(L.r.dist[near(L)])}</b></div>`);
  rows.push(`<div class="tip-row muted">noise floor<b>${fmtNum(live[0].r.floor[near(live[0])])}</b></div>`);
  const head = m.x ? m.x.head(x) : `t = ${x.toFixed(3)}`;
  return `<div class="tip-head">${head} · ${m.metric}</div>${rows.join('')}`;
}

export { alpha };

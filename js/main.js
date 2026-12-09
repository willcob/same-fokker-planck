// Orchestration: state ↔ controls, background simulations, rendering, playback.

import { alsTargetTime, alsLevels } from './core/samplers.js';
import { makeMixture, marginalAt, prepare, project, projRange, pdf2, mixCdf } from './core/gmm.js';
import { laneFlux } from './core/flux.js';
import { makeSchedule, snr, tAtSnr } from './core/schedules.js';
import { Runner } from './runner.js';
import { LANE_NAMES, MAX_LANES, makeLane, PREVIEW_N, PRESETS, CHAPTERS, chapterOf, applyVariant, defaultState, encodeState, decodeState } from './state.js';
import { readTheme, rampImage, showTip, hideTip, linear } from './ui/plot.js';
import { drawLane1D, drawLane1DParticles, drawLane2D, drawHist, drawError, errorTooltip, drawFlux, frameAt } from './ui/views.js';
import { createEditor } from './ui/editor.js';
import { tex, renderStatic, katexReady, familyTex, fpTex, laneTitle, laneSub, PATHS } from './ui/equations.js';
import { setupCoupling } from './ui/coupling.js';

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const clone = (o) => JSON.parse(JSON.stringify(o));
const PLAY_SECONDS = 8;

let state = decodeState(location.hash) || (() => { const d = defaultState(); return applyVariant(d.chapter, d.variant); })();
const chapter = () => chapterOf(state.chapter);

// ====================================================================== derived world

let W = { key: '' };
function world() {
  const comps = state.comps[state.dim];
  const key = JSON.stringify([state.dim, comps, state.schedule]);
  if (key !== W.key) {
    const mix = makeMixture(state.dim, comps);
    const sched = makeSchedule(state.schedule);
    W = { key, mix, sched, T: sched.T, paths: new Map() };
    const v = pathView(state.schedule.type);
    W.yr1 = v.yr1;
    if (state.dim === 2) { W.sq2 = v.sq2; W.axis2 = principalAxis(comps); }
  }
  return W;
}

/** A noise path (VP / VE / FM) with the current parameters, and its fixed view ranges over all t. */
function pathView(type) {
  const w = W.key ? W : world();
  let v = w.paths.get(type);
  if (v) return v;
  const sched = makeSchedule({ ...state.schedule, type });
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i <= 40; i++) {
    const P = marginalAt(w.mix, sched, (i / 40) * sched.T);
    const [a, b] = projRange(project(P, 1, 0), 3.2);
    x0 = Math.min(x0, a); x1 = Math.max(x1, b);
    if (state.dim === 2) {
      const [c, d] = projRange(project(P, 0, 1), 3.2);
      y0 = Math.min(y0, c); y1 = Math.max(y1, d);
    }
  }
  v = { type, sched, key: `${w.key}|${type}`, zoom: type === 'VE', yr1: [x0, x1], sq2: state.dim === 2 ? square(x0, x1, y0, y1) : null };
  w.paths.set(type, v);
  return v;
}

const lanePath = (i) => state.lanes[i].path || state.schedule.type;
// lanes: 1 to MAX_LANES; each keeps its color slot (name and color) when others are added or removed
const nLanes = () => state.lanes.length;
const laneIdx = () => state.lanes.map((_, i) => i);
const slotOf = (i) => state.lanes[i].slot ?? i;
const laneName = (i) => LANE_NAMES[slotOf(i)];
const laneColor = (th, i) => th.series[slotOf(i)];
const laneView = (i) => pathView(lanePath(i));

/**
 * Lanes on different noise paths all start at the same noise level σ_t/α_t, the lowest end level
 * among them, so they share the same x/α at the start (exact draws with common random numbers).
 */
function startPlan() {
  const on = laneIdx().filter((i) => state.lanes[i].on);
  const types = [...new Set(on.map(lanePath))];
  if (types.length <= 1) {
    const S = pathView(types[0] || state.schedule.type).sched;
    return { mixed: false, common: types[0] || state.schedule.type, sTop: snr(S, S.T), tStart: state.lanes.map(() => null) };
  }
  const sTop = Math.min(...on.map((i) => { const S = laneView(i).sched; return snr(S, S.T); }));
  return { mixed: true, common: null, sTop, tStart: laneIdx().map((i) => (state.lanes[i].on ? tAtSnr(laneView(i).sched, sTop) : null)) };
}

/** Main axis of the 2D data (top eigenvector of its covariance); used to shade particles by destination. */
function principalAxis(comps) {
  const tot = comps.reduce((s, c) => s + c.w, 0) || 1;
  let mx = 0, my = 0;
  for (const c of comps) { mx += (c.w * c.mu[0]) / tot; my += (c.w * c.mu[1]) / tot; }
  let a = 0, b = 0, d = 0;
  for (const c of comps) {
    const p = c.w / tot, dx = c.mu[0] - mx, dy = c.mu[1] - my;
    a += p * (c.cov[0] + dx * dx); b += p * (c.cov[1] + dx * dy); d += p * (c.cov[2] + dy * dy);
  }
  if (Math.abs(a - d) < 1e-6 * (a + d) && Math.abs(b) < 1e-6 * (a + d)) return [1, 0]; // isotropic
  const ang = 0.5 * Math.atan2(2 * b, a - d);
  return [Math.cos(ang), Math.sin(ang)];
}

function square(x0, x1, y0, y1) {
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, r = Math.max(x1 - x0, y1 - y0) / 2;
  return [cx - r, cx + r, cy - r, cy + r];
}

/** View range of a marginal that zooms with it. */
const zoom1 = (P) => projRange(project(P, 1, 0), 3.5);
function zoom2(P) {
  const [a, b] = projRange(project(P, 1, 0), 3.5);
  const [c, d] = projRange(project(P, 0, 1), 3.5);
  return square(a, b, c, d);
}

/** View ranges at time t on a path: fixed for VP and the linear path, zooming with t for VE. */
const rangeOn1 = (v, t) => (v.zoom ? zoom1(marginalAt(world().mix, v.sched, t)) : v.yr1);
const rangeOn2 = (v, t) => (v.zoom ? zoom2(marginalAt(world().mix, v.sched, t)) : v.sq2);
const viewRange1 = (t) => rangeOn1(pathView(state.schedule.type), t);
const viewRange2 = (t) => rangeOn2(pathView(state.schedule.type), t);

const currentT = () => (state.dir === 'reverse' ? world().T * (1 - state.progress) : world().T * state.progress);
const progressOf = (t) => Math.min(1, Math.max(0, state.dir === 'reverse' ? 1 - t / world().T : t / world().T));
function setProgress(p) {
  state.progress = Math.min(1, Math.max(0, p));
  saveHashSoon();
  requestRender(true);
}
const setT = (t) => setProgress(progressOf(t));

// ---- the crossing-counter gate (1D): where the user put it, or where the most probability crosses
let gateCache = { key: '', x: 0 };
function autoGate() {
  const w = world();
  if (gateCache.key === w.key) return gateCache.x;
  const pT = project(marginalAt(w.mix, w.sched, w.T), 1, 0), p0 = project(marginalAt(w.mix, w.sched, 0), 1, 0);
  const [lo, hi] = w.yr1;
  let best = -1, bx = 0;
  for (let k = 0; k <= 400; k++) {
    const x = lo + ((hi - lo) * k) / 400;
    const d = Math.abs(mixCdf(pT.K, pT.w, pT.m, pT.sd, x) - mixCdf(p0.K, p0.w, p0.m, p0.sd, x));
    if (d > best) { best = d; bx = x; }
  }
  gateCache = { key: w.key, x: Math.round(bx * 100) / 100 };
  return gateCache.x;
}
const gateX = () => (state.gate == null ? autoGate() : state.gate);
/**
 * What is on screen. The playground layout is the base for every scene: all panels, views and tabs.
 * A scene only sets the values (its variant); it keeps its own dot shading, and the gate counter is
 * left to free exploration.
 */
const PLAY = chapterOf('play');
function ui() {
  const ch = chapter();
  return {
    panels: PLAY.panels, tabs: PLAY.tabs, laneDetail: 'full', lanePaths: true, live: true, shade: ch.shade,
    parts: ch.num ? PLAY.parts.filter((p) => p !== 'gate') : PLAY.parts,
  };
}
const gateOn = () => ui().parts.includes('gate') && state.dim === 1;

/** P(x_t > g) on a lane's path. */
function massRight(S, t, g) {
  const pr = project(marginalAt(world().mix, S, t), 1, 0);
  return 1 - mixCdf(pr.K, pr.w, pr.m, pr.sd, g);
}

/**
 * The time whose p_t lane i is compared with at time t: t itself, or, for annealed Langevin, the target
 * of its current noise level (it has no continuous-time marginal in between).
 */
function refTime(i, t, plan = startPlan()) {
  const ln = state.lanes[i];
  if (ln.type !== 'als' || state.dir !== 'reverse') return t;
  const t0 = plan.tStart[i] ?? laneView(i).sched.T;
  return alsTargetTime(ln, Math.max(1, Math.round(ln.steps)), t0, 0, Math.min(t, t0));
}
/** Annealed Langevin: "level i/L, target σ/α" for the lane subtitle. */
function alsLevelText(i, t, plan) {
  const ln = state.lanes[i], S = laneView(i).sched;
  const t0 = plan.tStart[i] ?? S.T, tr = refTime(i, t, plan);
  const Lv = alsLevels(ln, Math.max(1, Math.round(ln.steps)));
  const lev = Math.round(((t0 - tr) / t0) * Lv);
  return lev ? ` · level ${lev}/${Lv}, target σ/α = ${fmtNoise(snr(S, tr))}` : ' · start';
}

// ---- the noise-level clock: progress runs evenly in atan(σ̃), σ̃ = σ_t/α_t, from the common start level
const clockMode = () => (ui().parts.includes('clock') && state.clock === 'noise' ? 'noise' : 't');
function noiseAt(p, plan) {
  const top = Math.atan(plan.sTop);
  return Math.tan(state.dir === 'reverse' ? top * (1 - p) : top * p);
}
function progressOfNoise(sn, plan) {
  const u = Math.atan(sn) / Math.atan(plan.sTop);
  return Math.min(1, Math.max(0, state.dir === 'reverse' ? 1 - u : u));
}
const fmtNoise = (v) => (v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v.toFixed(3));

// ====================================================================== simulations

const laneRunners = Array.from({ length: MAX_LANES }, () => new Runner()); // workers start on first use
const aux = { coupling: new Runner() };
const freshL = () => ({ result: null, key: '', want: '', error: null, preview: false, meta: null });
const L = Array.from({ length: MAX_LANES }, freshL);

const laneSchedule = (i) => ({ ...state.schedule, type: lanePath(i) });
function laneSpec(ln) {
  const o = { type: ln.type, lambda: ln.lambda, eta: ln.eta, solver: ln.solver, steps: ln.steps };
  if (ln.type === 'als') { o.K = ln.K; o.eps = ln.eps; }
  return o;
}

function laneJob(i, N, plan = startPlan()) {
  const ln = state.lanes[i];
  const job = {
    dim: state.dim, comps: state.comps[state.dim], schedule: laneSchedule(i), dir: state.dir, brk: state.brk,
    N, seed: state.seed, nTraj: 30, nShow: state.dim === 1 ? 1200 : 1500, lane: laneSpec(ln),
  };
  if (plan.mixed && state.dir === 'reverse') job.tStart = plan.tStart[i];
  if (gateOn()) job.gate = gateX();
  return job;
}

function recompute(preview) {
  const plan = startPlan();
  for (let i = 0; i < MAX_LANES; i++) {
    if (!state.lanes[i] || !state.lanes[i].on) { laneRunners[i].cancel(); L[i].want = ''; continue; }
    const N = preview ? Math.min(state.N, PREVIEW_N) : state.N;
    const job = laneJob(i, N, plan);
    const key = JSON.stringify(job);
    // back to the configuration already on screen: drop a run still going for another one, or its late
    // result would replace the right one (e.g. a scene left and re-entered before its run finished)
    if (key === L[i].key) { if (L[i].want) { laneRunners[i].cancel(); L[i].want = ''; } continue; }
    if (key === L[i].want) continue;
    // never let a late preview cancel (or replace) the full-N run of the same configuration
    const fullKey = JSON.stringify(laneJob(i, state.N, plan));
    if (preview && (L[i].key === fullKey || L[i].want === fullKey)) continue;
    // the entry (not the index) receives the result, so it stays with its lane if an earlier lane is removed
    const entry = L[i];
    entry.want = key;
    entry.error = null;
    const meta = { dim: state.dim, dir: state.dir, path: lanePath(i) };
    laneRunners[i].run('lane', job).then((res) => {
      if (entry.want !== key) return;
      Object.assign(entry, { result: res, key, want: '', preview: N < state.N, meta });
      requestRender(true);
    }).catch((e) => {
      if (e && e.cancelled) return;
      if (entry.want === key) { entry.want = ''; entry.error = String((e && e.message) || e); console.error(e); requestRender(true); }
    });
  }
  requestRender(true);
}

/** A lane's result if it matches the current dimension, direction and noise path. */
function laneResult(i) {
  const l = L[i];
  if (!l.result || !l.meta || l.meta.dim !== state.dim || l.meta.dir !== state.dir || l.meta.path !== lanePath(i)) return null;
  return l.result;
}

let fullTimer = 0, previewTimer = 0, couplingTimer = 0;
/** Call after every state change. preview = cheap low-N rerun while a control is being dragged. */
function changed({ preview = false } = {}) {
  autoPlayPending = false;
  saveHashSoon();
  if (preview) {
    if (!previewTimer) previewTimer = setTimeout(() => { previewTimer = 0; recompute(true); }, 70);
    clearTimeout(fullTimer);
    fullTimer = setTimeout(() => recompute(false), 500);
  } else {
    clearTimeout(previewTimer);
    previewTimer = 0;
    clearTimeout(fullTimer);
    fullTimer = setTimeout(() => recompute(false), 20);
  }
  if (state.tab === 'coupling') {
    clearTimeout(couplingTimer);
    couplingTimer = setTimeout(() => coupling.refresh(), preview ? 250 : 30);
  }
  syncControls();
  requestRender(false);
}

// ====================================================================== rendering

let rq = 0, rqFull = false;
function requestRender(timeOnly = false) {
  if (!timeOnly) rqFull = true;
  if (rq) return;
  rq = requestAnimationFrame(() => {
    rq = 0;
    const full = rqFull;
    rqFull = false;
    render(full);
  });
}

const heatCache = new Map();
function heat1D(th, v) {
  const w = world();
  const key = v.key + th.heat0 + th.heat1;
  const hit = heatCache.get(v.type);
  if (hit && hit.key === key) return hit.img;
  const nt = 220, ny = 170;
  const [lo, hi] = v.yr1;
  const vals = new Float64Array(nt * ny);
  for (let c = 0; c < nt; c++) {
    const P = marginalAt(w.mix, v.sched, ((c + 0.5) / nt) * v.sched.T);
    const pr = project(P, 1, 0);
    let mx = 0;
    for (let r = 0; r < ny; r++) {
      const y = hi - ((r + 0.5) / ny) * (hi - lo);
      let s = 0;
      for (let k = 0; k < pr.K; k++) { const z = (y - pr.m[k]) / pr.sd[k]; s += (pr.w[k] * Math.exp(-0.5 * z * z)) / pr.sd[k]; }
      vals[r * nt + c] = s;
      mx = Math.max(mx, s);
    }
    for (let r = 0; r < ny; r++) vals[r * nt + c] /= mx || 1;
  }
  const img = rampImage(vals, nt, ny, th);
  heatCache.set(v.type, { key, img });
  return img;
}

/** Density image of P over the square R; pkey identifies P. A few recent images are kept (one per lane). */
const densCache = new Map();
function dens2D(th, P, pkey, R) {
  const key = world().key + pkey + R.join() + th.heat1;
  if (densCache.has(key)) return densCache.get(key);
  const n = 110, vals = new Float64Array(n * n);
  let mx = 0;
  for (let r = 0; r < n; r++)
    for (let c = 0; c < n; c++) {
      const v = pdf2(P, R[0] + ((c + 0.5) / n) * (R[1] - R[0]), R[3] - ((r + 0.5) / n) * (R[3] - R[2]));
      vals[r * n + c] = v; mx = Math.max(mx, v);
    }
  for (let i = 0; i < vals.length; i++) vals[i] /= mx || 1;
  const img = rampImage(vals, n, n, th, 0.6);
  densCache.set(key, img);
  if (densCache.size > 6) densCache.delete(densCache.keys().next().value);
  return img;
}

function laneInfo(th = readTheme()) {
  const plan = startPlan();
  return state.lanes.map((lane, idx) => ({
    idx, lane, color: laneColor(th, idx), name: laneName(idx), title: laneTitle(lane, state.dir),
    sub: lane.type === 'sde' ? (lane.solver === 'heun' ? 'Heun' : lane.lambda === 0 ? 'Euler' : 'Euler–Maruyama') : lane.type === 'als' ? `${lane.K ?? 100} steps per level` : 'discrete',
    path: lanePath(idx), schedule: laneSchedule(idx), tStart: plan.mixed && state.dir === 'reverse' ? plan.tStart[idx] : null,
  }));
}

/** x position of every frame of a result on the noise-level axis (cached on the result). */
function noiseXs(r, S, plan) {
  const key = `${plan.sTop}|${state.dir}|${S.type}`;
  if (r._nxKey === key) return r._nx;
  const xs = new Float64Array(r.nF);
  for (let f = 0; f < r.nF; f++) xs[f] = progressOfNoise(snr(S, r.frameT[f]), plan);
  r._nx = xs; r._nxKey = key;
  return xs;
}

/** The distance plot's x axis on the noise-level clock. */
function noiseAxis(plan) {
  const levels = [plan.sTop, 10, 3, 1, 0.3, 0].filter((v, i) => i === 0 || v < plan.sTop * 0.6);
  return {
    of: (L, f) => noiseXs(L.r, L.v.sched, plan)[f],
    scale: (x0, x1) => linear(0, 1, x0, x1),
    ticks: levels.map((v) => progressOfNoise(v, plan)),
    fmt: (p) => String(+noiseAt(p, plan).toPrecision(2)),
    label: 'noise level σ_t / α_t',
    head: (p) => `σ/α = ${fmtNoise(noiseAt(p, plan))}`,
  };
}

/** Mean distance between the final positions of the same particle in two lanes (lanes share x_T/α_T). */
let agreeCache = { key: '', html: '' };
function agreement() {
  const live = laneIdx().filter((i) => state.lanes[i].on && laneResult(i) && !laneResult(i).skipped);
  const key = live.map((i) => L[i].key).join('|');
  if (agreeCache.key === key) return agreeCache.html;
  let html = '';
  if (live.length >= 2) {
    const fin = (r) => r.pts.subarray((r.nF - 1) * r.nShow * r.dim, r.nF * r.nShow * r.dim);
    const parts = [];
    // every pair for up to three lanes; with more, each lane against the first
    for (let a = 0; a < (live.length > 3 ? 1 : live.length); a++)
      for (let b = a + 1; b < live.length; b++) {
        const ra = laneResult(live[a]), rb = laneResult(live[b]);
        const A = fin(ra), B = fin(rb), d = ra.dim, n = Math.min(ra.nShow, rb.nShow);
        let sum = 0, cnt = 0;
        for (let i = 0; i < n; i++) {
          let q = 0;
          for (let c = 0; c < d; c++) q += (A[i * d + c] - B[i * d + c]) ** 2;
          if (Number.isFinite(q)) { sum += Math.sqrt(q); cnt++; }
        }
        const v = cnt ? sum / cnt : NaN;
        parts.push(`${laneName(live[a])}–${laneName(live[b])} <b>${v < 0.001 ? v.toExponential(1) : v.toFixed(3)}</b>`);
      }
    html = `Every lane starts from the same x/α at σ/α = ${fmtNoise(startPlan().sTop)}. Average distance between where the <em>same</em> particle ends up at t = 0: ${parts.join(', ')} (data spread: sd ≈ ${dataSd().toFixed(2)}).`;
  }
  agreeCache = { key, html };
  return html;
}

function dataSd() {
  const P = prepare(world().mix, 1, 0);
  const pr = project(P, 1, 0);
  let m = 0, m2 = 0;
  for (let k = 0; k < pr.K; k++) { m += pr.w[k] * pr.m[k]; m2 += pr.w[k] * (pr.sd[k] ** 2 + pr.m[k] ** 2); }
  return Math.sqrt(Math.max(m2 - m * m, 0));
}

const laneGeom = new Array(MAX_LANES).fill(null), fluxGeom = new Array(MAX_LANES).fill(null);
let follow = null; // index of the followed particle among the shown ones (the same start in every lane)
let autoFollow = false; // pick a particle to follow once the lanes are computed (scenes with follow: true)

/**
 * A particle worth following when a scene opens: it starts near the middle of the cloud (every lane starts
 * it at the same x_T) and the lanes send it to the most different places.
 */
function pickFollow() {
  const rs = state.lanes.map((ln, i) => (ln.on ? laneResult(i) : null)).filter(Boolean);
  if (rs.length < 2) return null;
  const d = rs[0].dim, n = Math.min(...rs.map((r) => r.nShow));
  const pt = (r, f, i) => { const o = (f * r.nShow + i) * d; return Array.from(r.pts.subarray(o, o + d)); };
  const ok = (p) => p.every(Number.isFinite);
  const dist = (a, b) => Math.hypot(...a.map((v, c) => v - b[c]));
  // centre and rms radius of the start cloud (the same in every lane)
  const mu = new Array(d).fill(0);
  let c = 0;
  for (let i = 0; i < n; i++) { const p = pt(rs[0], 0, i); if (ok(p)) { p.forEach((v, k) => { mu[k] += v; }); c++; } }
  if (!c) return null;
  mu.forEach((v, k) => { mu[k] = v / c; });
  let ms = 0;
  for (let i = 0; i < n; i++) { const p = pt(rs[0], 0, i); if (ok(p)) ms += dist(p, mu) ** 2; }
  const rms = Math.sqrt(ms / c);
  let best = null, bestSpread = 0;
  for (let i = 0; i < n; i++) {
    const s = pt(rs[0], 0, i);
    if (!ok(s) || !(dist(s, mu) < 0.8 * rms)) continue;
    const ends = rs.map((r) => pt(r, r.nF - 1, i));
    if (!ends.every(ok)) continue;
    let spread = 0; // the largest distance between two lanes' end points
    for (let a = 0; a < ends.length; a++) for (let b = a + 1; b < ends.length; b++) spread = Math.max(spread, dist(ends[a], ends[b]));
    if (spread > bestSpread) { bestSpread = spread; best = i; }
  }
  return best;
}

/** The first shown lane's result: its frame 0 holds every shown particle's start, the same in every lane on its path. */
function followBase() {
  const i = state.lanes.findIndex((ln, k) => ln.on && laneResult(k));
  return i < 0 ? null : laneResult(i);
}

/** Range of the shown particles' starts, for the start-x control. */
function startRange() {
  const r = followBase();
  let lo = Infinity, hi = -Infinity;
  if (r) for (let i = 0; i < r.nShow; i++) { const x = r.pts[i * r.dim]; if (Number.isFinite(x)) { lo = Math.min(lo, x); hi = Math.max(hi, x); } }
  return lo < hi ? [Math.floor(lo * 10) / 10, Math.ceil(hi * 10) / 10] : [-4, 4];
}

/** Follow the shown particle whose start is closest to x (1D). */
function followStartAt(x) {
  const r = followBase();
  if (!r || !Number.isFinite(x)) return;
  let best = -1, bd = Infinity;
  for (let i = 0; i < r.nShow; i++) { const d = Math.abs(r.pts[i * r.dim] - x); if (d < bd) { bd = d; best = i; } }
  if (best < 0) return;
  follow = best;
  autoFollow = false;
  requestRender(false);
}

/** The start-x control: shown for 1D clouds whose lanes all start from the same x; shows the followed start. */
function syncFollowCtl(show) {
  const ctl = $('#follow-ctl');
  const r = show ? followBase() : null;
  ctl.hidden = !r;
  if (!r) return;
  const inp = $('#follow-x'), out = $('#follow-x-out');
  const [lo, hi] = startRange();
  if (inp.min !== String(lo)) inp.min = lo;
  if (inp.max !== String(hi)) inp.max = hi;
  const xs = follow != null && follow < r.nShow ? r.pts[follow * r.dim] : null;
  if (xs != null && document.activeElement !== inp) inp.value = xs; // while off it keeps the last value
  setText(out, xs == null ? '–' : (Math.abs(xs) < 0.005 ? 0 : xs).toFixed(2)); // no "-0.00"
  const on = String(xs != null);
  const tg = $('#follow-toggle');
  if (tg.getAttribute('aria-pressed') !== on) tg.setAttribute('aria-pressed', on);
}

/** Once every shown lane has its full result, follow the picked particle (once per scene entry). */
function maybeAutoFollow() {
  if (!autoFollow) return;
  if (state.lanes.some((ln, i) => ln.on && (L[i].want !== '' || L[i].preview || !laneResult(i)))) return;
  autoFollow = false;
  if (follow == null) { follow = pickFollow(); if (follow != null) requestRender(false); } // a full render: the key text names it
}
let errGeom = null, errModel = null, hoverX = null, eqKey = '';

function render(full) {
  maybeAutoFollow();
  const th = readTheme();
  const w = world();
  const ch = chapter();
  const plan = startPlan();
  const clock = clockMode();
  const t = currentT();
  const sNow = clock === 'noise' ? noiseAt(state.progress, plan) : null;
  document.body.classList.toggle('dim-2', state.dim === 2);

  // ---- time bar
  $('#in-progress').value = Math.round(state.progress * 1000);
  if (clock === 'noise') {
    $('#out-t').textContent = `σ/α = ${fmtNoise(sNow)}`;
    const top = `σ/α = ${fmtNoise(plan.sTop)}  (noise)`, bot = 'σ/α = 0  (data)';
    $('#tb-left').textContent = state.dir === 'reverse' ? top : bot;
    $('#tb-right').textContent = state.dir === 'reverse' ? bot : top;
  } else {
    $('#out-t').textContent = `t = ${t.toFixed(3)}`;
    $('#tb-left').textContent = state.dir === 'reverse' ? 't = T  (noise)' : 't = 0  (data)';
    $('#tb-right').textContent = state.dir === 'reverse' ? 't = 0  (data)' : 't = T  (noise)';
  }

  // ---- lanes. On the noise-level clock every lane is at its own t with σ_t/α_t = sNow and is drawn
  // as x/α, whose exact law Pn is the same on every path.
  const Pn = clock === 'noise' ? prepare(w.mix, 1, sNow * sNow) : null;
  const U = ui();
  const particles = state.dim === 2 || state.laneView !== 'paths' || !U.parts.includes('views') || clock === 'noise';
  $('#lanes').classList.toggle('view-particles', particles);
  const showTimes = plan.mixed || clock === 'noise';

  // flux strips: computed for all lanes first so that they share one y scale at this t
  const fluxOn = U.parts.includes('flux') && state.dim === 1 && clock === 't' && particles;
  const gate = gateOn() ? gateX() : null;
  const flux = new Array(MAX_LANES).fill(null);
  let fluxMax = 0;
  if (fluxOn)
    for (let i = 0; i < nLanes(); i++) {
      const ln = state.lanes[i];
      if (!ln.on) continue;
      const v = laneView(i), xr = rangeOn1(v, t);
      const xs = Float64Array.from({ length: 241 }, (_, k) => xr[0] + ((xr[1] - xr[0]) * k) / 240);
      if (ln.type !== 'sde') { flux[i] = { xr, xs, F: null }; continue; }
      const F = laneFlux(w.mix, v.sched, t, xs, ln, state.dir, state.brk);
      for (const a of [F.drift, F.diff, F.total, F.exact]) for (const q of a) if (Math.abs(q) > fluxMax) fluxMax = Math.abs(q);
      flux[i] = { xr, xs, F };
    }

  const lanesModel = [];
  for (let i = nLanes(); i < MAX_LANES; i++) laneCards[i].hidden = true;
  for (let i = 0; i < nLanes(); i++) {
    const ln = state.lanes[i];
    const card = laneCards[i];
    card.hidden = false;
    card.classList.toggle('lane-off', !ln.on); // an off lane keeps its card (and its switch), without plots
    const v = laneView(i), S = v.sched;
    const ti = clock === 'noise' ? tAtSnr(S, sNow) : t;
    const res = laneResult(i);
    // the law this lane should have now: p_t (x/α on the noise clock), or annealed Langevin's level target
    const tr = refTime(i, ti, plan), own = tr !== ti || ln.type === 'als';
    const Pi = !own ? (Pn || marginalAt(w.mix, S, ti)) : Pn ? prepare(w.mix, 1, snr(S, tr) ** 2) : marginalAt(w.mix, S, tr);
    lanesModel.push({
      r: res && !res.skipped ? res : null, skipped: res && res.skipped, color: laneColor(th, i), name: laneName(i), on: ln.on,
      t: ti, k: clock === 'noise' ? 1 / S.alpha(ti) : 1, v, P: own ? Pi : null,
    });
    if (!ln.on) {
      setText($('.lane-title', card), `${laneName(i)} · off`);
      setText($('.lane-sub', card), 'Tick “on” to run this lane.');
      setText($('.lane-status', card), '');
      continue;
    }
    setText($('.lane-title', card), `${laneName(i)} · ${laneTitle(ln, state.dir)}`);
    const when = !showTimes ? '' : clock === 'noise'
      ? ` · t = ${ti.toFixed(3)}`
      : ` · σ/α = ${fmtNoise(snr(S, Math.min(ti, plan.tStart[i] ?? S.T)))}`;
    setText($('.lane-sub', card), laneSub(ln) + when + (ln.type === 'als' && state.dir === 'reverse' ? alsLevelText(i, ti, plan) : ''));
    const st = $('.lane-status', card);
    let status = '', warn = false;
    const vd = quizOpen() ? null : quiz ? laneVerdict(i) : null;
    if (L[i].want) status = 'updating…';
    else if (vd) { status = vd.off ? 'off p₀' : '✓ on p₀'; warn = vd.off; }
    else if (quizOpen()) status = '';
    else if (res && res.diverged > 0) { status = `${res.diverged.toLocaleString()} particles diverged`; warn = true; }
    else if (L[i].preview) status = `preview, N = ${PREVIEW_N.toLocaleString()}`;
    setText(st, status);
    st.classList.toggle('warn', warn);
    const m = {
      th, r: lanesModel[i].r, skipped: lanesModel[i].skipped, error: L[i].error,
      color: laneColor(th, i), dir: state.dir, T: S.T, t: ti, shade: U.shade,
      scaleAt: clock === 'noise' ? (u) => 1 / S.alpha(u) : null,
      gate: clock === 't' ? gate : null,
      follow,
    };
    const cv = $('.cv-lane', card);
    if (state.dim === 2) {
      const R = Pn ? zoom2(Pn) : rangeOn2(v, ti);
      const pk = Pn ? `n${(own ? snr(S, tr) : sNow).toPrecision(7)}` : `${v.type}${tr.toFixed(4)}`;
      laneGeom[i] = drawLane2D(cv, { ...m, range: R, dens: dens2D(th, Pi, pk, R), axis: w.axis2 });
    } else if (particles) {
      laneGeom[i] = drawLane1DParticles(cv, { ...m, xr: Pn ? zoom1(Pn) : rangeOn1(v, ti), P: Pi });
    } else laneGeom[i] = drawLane1D(cv, { ...m, heat: heat1D(th, v), yr: v.yr1 });

    card.classList.toggle('with-flux', fluxOn);
    const fcv = $('.cv-flux', card);
    fcv.hidden = !fluxOn;
    if (fluxOn) {
      const fx = flux[i];
      fluxGeom[i] = drawFlux(fcv, {
        th, color: laneColor(th, i), xr: fx.xr, xs: fx.xs, F: fx.F, yMax: 1.12 * fluxMax || 1, gate, hi: fluxHi,
        note: fx.F ? '' : 'Flux strip: continuous λ-family lanes only',
      });
      fcv.style.cursor = gate != null ? 'ew-resize' : 'default';
    }
    const gEl = $('.lane-gate', card);
    const gr = gate != null && clock === 't' && res && res.gateR ? gateText(i, res, ti, S, plan) : '';
    gEl.hidden = !gr;
    if (gEl.innerHTML !== gr) gEl.innerHTML = gr;
  }
  syncQuiz();
  const agree = plan.mixed && state.dir === 'reverse' ? agreement() : '';
  const ag = $('#lanes-agree');
  ag.hidden = !agree;
  if (ag.innerHTML !== agree) ag.innerHTML = agree;

  // ---- histogram + distance (only when this chapter shows them)
  const live = lanesModel.filter((x) => x.on);
  if (U.parts.includes('hist')) {
    const xLabel = (state.dim === 1 ? 'x' : 'x₁  (first coordinate)') + (clock === 'noise' ? '  ÷ α_t' : '');
    let hm;
    if (clock === 'noise') {
      hm = { lanes: live, P: Pn, xr: state.dim === 1 ? zoom1(Pn) : zoom2(Pn).slice(0, 2), label: `exact law of x/α at σ/α = ${fmtNoise(sNow)}` };
    } else if (plan.mixed) {
      hm = {
        lanes: [], xr: state.dim === 1 ? w.yr1 : w.sq2.slice(0, 2),
        note: ['The lanes are on different noise paths, so their p_t differ at the same t.', 'Switch to “Same noise level” above the lanes to compare them on one axis.'],
      };
    } else {
      const v = pathView(plan.common);
      hm = { lanes: live, P: marginalAt(w.mix, v.sched, t), xr: state.dim === 1 ? rangeOn1(v, t) : rangeOn2(v, t).slice(0, 2) };
    }
    drawHist($('#cv-hist'), { th, t, xLabel, ...hm });
  }
  if (U.parts.includes('err')) {
    errModel = { lanes: live, metric: state.dim === 1 ? 'TV' : 'sliced W₁', x: clock === 'noise' ? noiseAxis(plan) : null };
    errGeom = drawError($('#cv-err'), {
      th, ...errModel, dir: state.dir, T: w.T, t, cur: clock === 'noise' ? state.progress : t, hoverX, partial: quizOpen(),
    });
  }

  // start x: 1D particle clouds on the t clock, all shown lanes on one noise path (so one start per particle)
  const onPaths = new Set(state.lanes.map((ln, i) => (ln.on ? lanePath(i) : null)).filter(Boolean));
  const followCtlOn = state.dim === 1 && particles && clock !== 'noise' && onPaths.size === 1;
  syncFollowCtl(followCtlOn);
  if (!full) return;

  // ---- equation & notes
  const ek = JSON.stringify([state.dir, state.brk, th.broken, ch.id, quizOpen()]);
  if (ek !== eqKey) {
    eqKey = ek;
    const ownEq = typeof ch.eq === 'function' ? ch.eq(state) : ch.eq; // a scene's own equation replaces both lines
    tex($('#eq-family'), ownEq || familyTex(state, th.broken), true);
    $('#eq-rows').classList.toggle('single', !!ownEq);
    $('#eq-fp-row').hidden = !!ownEq;
    if (!ownEq) {
      tex($('#eq-fp'), fpTex(state, th.broken), true);
      $('#eq-fp-time').textContent = state.dir === 'reverse' ? 'τ = T − t' : '';
    }
    const notes = [];
    if (state.brk.dropCorrection) notes.push('<b>Broken:</b> the drift λ²/2 · g² ∇log p_t no longer cancels the extra noise λ g dw, so for λ > 0 the Fokker–Planck equation changes and the marginals leave p_t.');
    if (state.brk.scoreErr.on && state.brk.scoreErr.delta !== 0) notes.push(`<b>Broken:</b> the score is replaced by an inexact s̃ (${state.brk.scoreErr.kind === 'scale' ? `∇log p_t × ${(1 + state.brk.scoreErr.delta).toFixed(2)}` : 'smooth additive error field'}${state.brk.scoreErr.window === 'early' ? ', only for t > T/2' : ''}). Exact-transition lanes ignore it.`);
    if (state.brk.prior.on && state.brk.prior.scale !== 1 && state.dir === 'reverse') notes.push(`<b>Broken:</b> x_T is drawn with its spread scaled by ×${state.brk.prior.scale.toFixed(2)}, so the initial condition no longer matches p_T.`);
    const bn = $('#broken-note');
    bn.hidden = !notes.length || quizOpen(); // it would give the answer away before a reveal
    bn.innerHTML = notes.join('<br>');
  }
  $('#hist-title').textContent = clock === 'noise'
    ? (state.dim === 1 ? 'Histograms of x_t/α_t at the current noise level vs. exact' : 'x₁/α_t histograms at the current noise level vs. exact')
    : state.dim === 1 ? 'Histograms at time t vs. exact p_t' : 'x₁-marginal histograms at time t vs. exact';
  const vs = (clock === 'noise' ? ', plotted against the noise level σ_t/α_t' : plan.mixed ? ', each against its own p_t' : '') +
    (state.lanes.some((x) => x.on && x.type === 'als') && state.dir === 'reverse' ? '; annealed Langevin against the target of its current noise level' : '');
  $('#err-sub').textContent = state.dim === 1
    ? `Total variation between each sampler’s histogram and p_t (100 bins)${vs}. Shaded: Monte-Carlo noise floor for N = ${state.N.toLocaleString()}. Hover for values, click to jump.`
    : `Sliced Wasserstein-1 between each sampler’s cloud and p_t (12 directions)${vs}. Shaded: Monte-Carlo noise floor for N = ${state.N.toLocaleString()}.`;

  const shadeKey = '<span class="shade-key"><span>left</span><i></i><span>right</span></span>';
  const shadeText = U.shade ? ` Shade: where the particle is at t = 0${state.dim === 2 ? ', along the data’s main axis' : ''}: ${shadeKey}` : '';
  const fluxKey = U.parts.includes('flux') && state.dim === 1 && clock === 't' && particles
    ? ' Below each cloud: the probability flux at the current t on the exact p<sub>t</sub> (the scale follows t), and the terms it is made of.' +
      (gateOn() ? ' Dotted line: the gate; drag it in a flux plot, double-click for its automatic place.' : '')
    : '';
  const key = clock === 'noise'
    ? `Each dot is one particle, drawn as x<sub>t</sub>/α<sub>t</sub> at the current noise level σ<sub>t</sub>/α<sub>t</sub> (each lane at its own t). ${state.dim === 2 ? 'Gray' : 'Dashed'}: the exact law of x<sub>t</sub>/α<sub>t</sub>, the same on every path.${shadeText}`
    : state.dim === 2
      ? `Each dot is one particle at the current t, over the exact density p<sub>t</sub>${plan.mixed ? ' of the lane’s own path' : ''} (gray).${shadeText}`
      : particles
        ? `Each dot is one particle at the current t. Only its left–right position x means anything: its height is fixed per particle and the same in every lane, so all lanes start from the same picture. Solid line: the histogram of all N particles; dashed: exact p<sub>t</sub>${plan.mixed ? ' of the lane’s own path' : ''}.${shadeText}${fluxKey}`
        : 'Gray: exact p<sub>t</sub> at every time (each column normalized). Lines: 30 sample paths; dots: their positions at the current t. Click or drag to scrub time.';
  const followKey = clock === 'noise' || particles || state.dim === 2
    ? (follow != null
      ? ` <b>Following particle #${follow + 1}:</b> it starts at the same point in every lane (the same x<sub>T</sub> and the same noise draws), only the sampler differs.${state.dim === 1 && (particles || clock === 'noise') ? ' Its line runs down with time: start at the top, end at the bottom.' : ''}${followCtlOn ? ' Press <b>start x</b>, click it again or click empty space to stop.' : ' Click it again or click empty space to stop.'}`
      : ` Click a dot${followCtlOn ? ' (or set <b>start x</b> above)' : ''} to follow it in every lane.`)
    : '';
  const keyFull = key + followKey;
  const keyEl = $('#lanes-key');
  if (keyEl.innerHTML !== keyFull) keyEl.innerHTML = keyFull;

  const leg = laneInfo(th).filter((x) => x.lane.on)
    .map((x) => `<span class="key"><span class="sw" style="background:${x.color}"></span>${x.name} · ${x.title}</span>`).join('');
  $$('.lanes-legend').forEach((el) => { if (el.innerHTML !== leg) el.innerHTML = leg; });

  editor.draw();
  if (state.tab === 'coupling') coupling.render();
}

function setText(el, s) { if (el.textContent !== s) el.textContent = s; }

/**
 * The λ-dependent part of a lane's flux, as coefficients of g²∂ₓp_t (using p_t ∂ₓlog p_t = ∂ₓp_t):
 * drift a, noise b, total a + b, and what p_t needs (±½). The f-part is the same everywhere.
 */
function fluxCoefs(ln) {
  const rev = state.dir === 'reverse', lam = ln.lambda;
  const c = state.brk.dropCorrection ? 0.5 : rev ? (1 + lam * lam) / 2 : (1 - lam * lam) / 2;
  const a = rev ? c : -c, b = -(lam * lam) / 2;
  return { rev, a, b, tot: a + b, need: rev ? 0.5 : -0.5 };
}

// ---- live flux table (chapters with `live`): one row per λ-family lane with a box to type its λ; hovering
// a column lights that part up in every flux strip.
let fluxHi = null; // 'drift' | 'noise' | 'total' | null
let liveStruct = '';

function liveTerms(ln) {
  const k = fluxCoefs(ln);
  const wrong = state.brk.scoreErr.on && state.brk.scoreErr.delta !== 0;
  const cf = (v) => String(+Math.abs(v).toFixed(2));
  const fp = k.rev ? '-f\\,p' : 'f\\,p';
  const term = (v, lead) => {
    if (Math.abs(v) < 1e-9) return lead ? '0' : '';
    const c = cf(v);
    return `${v < 0 ? '-' : lead ? '' : '+'}${c === '1' ? '' : c + '\\,'}g^2\\partial_x p`;
  };
  return {
    k, wrong,
    drift: wrong ? (Math.abs(k.a) < 1e-9 ? fp : `${fp} ${k.a < 0 ? '-' : '+'} ${cf(k.a)}\\,g^2\\,\\tilde s\\,p`) : `${fp} ${term(k.a)}`,
    noise: term(k.b, true),
    total: wrong ? '\\ne\\ \\text{needed}' : `${fp} ${term(k.tot)}`,
    need: `${fp} ${term(k.need)}`,
  };
}

function renderLive() {
  const el = $('#eq-live');
  const ch = chapter();
  const lanes = laneIdx().filter((i) => state.lanes[i].on && state.lanes[i].type === 'sde');
  el.hidden = !ui().live || state.dim !== 1 || !lanes.length;
  if (el.hidden) { liveStruct = ''; return; }
  const rev = state.dir === 'reverse', drop = state.brk.dropCorrection;
  const wrong = state.brk.scoreErr.on && state.brk.scoreErr.delta !== 0;
  const th = readTheme();
  const struct = JSON.stringify([ch.id, rev, drop, wrong, lanes, lanes.map(slotOf), !!window.katex, th.series]);
  if (struct !== liveStruct) {
    liveStruct = struct;
    const c = drop ? '\\tfrac12' : rev ? '\\tfrac{1+\\lambda^2}{2}' : '\\tfrac{1-\\lambda^2}{2}';
    const gen = {
      drift: rev ? `\\big(-f + ${c}\\,g^2\\partial_x\\log p\\big)\\,p` : `\\big(f - ${c}\\,g^2\\partial_x\\log p\\big)\\,p`,
      noise: '-\\tfrac{\\lambda^2}{2}\\,g^2\\partial_x p',
      total: 'J = \\text{drift} + \\text{noise}',
    };
    const head = (col, name, sw) =>
      `<div class="lv-h" data-col="${col}"><span class="lv-name"><i class="lv-sw lv-${col}"${sw ? ` style="${sw}"` : ''}></i>${name}</span><span class="lv-gen" data-tex="${gen[col]}"></span></div>`;
    let html = `<div class="lv-grid"><div class="lv-h lv-corner"></div><div class="lv-h lv-lamh">λ</div>` +
      head('drift', 'drift', `background:linear-gradient(90deg, ${lanes.map((i) => laneColor(th, i)).join(', ')})`) + head('noise', 'noise') + head('total', 'total') +
      `<div class="lv-h lv-barh">coefficient of <span data-tex="g^2\\partial_x p"></span></div>`;
    for (const i of lanes)
      html += `<div class="lv-lane" data-lane="${i}"><i style="background:${laneColor(th, i)}"></i>${laneName(i)}</div>` +
        `<label class="lv-num" style="--lane:var(--s${slotOf(i) + 1})"><input type="number" min="0" max="3" step="0.05" inputmode="decimal" aria-label="λ of lane ${laneName(i)}" data-lane="${i}"></label>` +
        `<div class="lv-c" data-col="drift" data-lane="${i}"></div><div class="lv-c" data-col="noise" data-lane="${i}"></div><div class="lv-c" data-col="total" data-lane="${i}"></div>` +
        `<div class="lv-bar" data-lane="${i}"></div>`;
    html += `</div><div class="lv-need" hidden></div>`;
    el.innerHTML = html;
    renderStatic(el);
    // typed λ: applied on Enter, on leaving the box, or with the spinner arrows; kept within [0, 3]
    $$('.lv-num input', el).forEach((inp) => {
      const i = Number(inp.dataset.lane);
      const apply = () => {
        const v = Number(inp.value);
        if (inp.value.trim() === '' || !Number.isFinite(v)) { inp.value = state.lanes[i].lambda.toFixed(2); return; }
        const c = Math.round(Math.min(3, Math.max(0, v)) * 100) / 100;
        inp.value = c.toFixed(2);
        if (c !== state.lanes[i].lambda) { state.lanes[i].lambda = c; changed(); }
      };
      inp.addEventListener('change', apply);
      inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') { apply(); inp.select(); } });
      inp.addEventListener('focus', () => inp.select());
    });
    el.dataset.vals = '';
  }
  // values
  const T = lanes.map((i) => [i, liveTerms(state.lanes[i])]);
  const vals = JSON.stringify(T.map(([i, x]) => [i, state.lanes[i].lambda, x.drift, x.noise, x.total]));
  if (el.dataset.vals === vals) return;
  el.dataset.vals = vals;
  let lo = 0, hi = 0;
  for (const [, x] of T) for (const v of [x.k.a, x.k.tot, x.k.need]) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const pos = (v) => (100 * (v - lo)) / (hi - lo || 1);
  const bar = (from, to, style) => {
    const l = pos(Math.min(from, to)), r = pos(Math.max(from, to));
    return `<b style="left:${l.toFixed(2)}%;width:${Math.max(r - l, 0.8).toFixed(2)}%;${style}"></b>`;
  };
  let anyOff = false, need = '';
  for (const [i, x] of T) {
    const off = x.wrong || Math.abs(x.k.tot - x.k.need) > 1e-9;
    anyOff = anyOff || off;
    need = x.need;
    const inp = $(`.lv-num input[data-lane="${i}"]`, el);
    if (document.activeElement !== inp) inp.value = state.lanes[i].lambda.toFixed(2);
    for (const col of ['drift', 'noise', 'total']) {
      const cell = $(`.lv-c[data-col="${col}"][data-lane="${i}"]`, el);
      tex(cell, x[col]);
      cell.classList.toggle('off', col === 'total' && off);
    }
    const color = laneColor(readTheme(), i);
    $(`.lv-bar[data-lane="${i}"]`, el).innerHTML = x.wrong ? '' :
      `<i class="lv-zero" style="left:${pos(0).toFixed(2)}%"></i><i class="lv-end" style="left:${pos(x.k.need).toFixed(2)}%"></i>` +
      bar(0, x.k.a, `top:1px;height:5px;background:${color};opacity:.75`) +
      bar(x.k.a, x.k.tot, 'top:6px;height:5px;background:var(--muted);opacity:.7') +
      bar(0, x.k.tot, `top:12px;height:3px;background:${off ? 'var(--broken)' : 'var(--ink)'}`);
  }
  const nd = $('.lv-need', el);
  nd.hidden = !anyOff;
  if (anyOff) {
    nd.innerHTML = `<span class="lv-sw" style="background:var(--broken)"></span>what pₜ needs: <span class="lv-needtex"></span> <span class="muted">(dashed tick in the bars)</span>`;
    tex($('.lv-needtex', nd), need);
  }
}

function bindLive() {
  const el = $('#eq-live');
  const setHi = (col, lane) => {
    if (fluxHi !== col) { fluxHi = col; el.dataset.hi = col || ''; requestRender(true); }
    laneCards.forEach((c, j) => c.classList.toggle('lane-hl', lane != null && j === lane));
  };
  el.addEventListener('pointerover', (e) => {
    const c = e.target.closest('[data-col], [data-lane]');
    if (!c || !el.contains(c)) return;
    setHi(c.dataset.col || null, c.dataset.lane != null ? Number(c.dataset.lane) : null);
  });
  el.addEventListener('pointerleave', () => setHi(null, null));
}

// ---- predict, then reveal (variants with `quiz`): no spoilers until the playback has run once
let quiz = null; // { key, phase: 'ask' | 'run' | 'done', picks: Set }
const quizKey = () => `${state.chapter}|${state.variant}`;
const quizOpen = () => !!quiz && quiz.key === quizKey() && quiz.phase !== 'done';

/** Did this lane end off p₀? (final distance above 1.6× the noise floor, or particles diverged) */
function laneVerdict(i) {
  if (!state.lanes[i].on || L[i].want) return null;
  const r = laneResult(i);
  if (!r || r.skipped) return null;
  const f = r.nF - 1;
  return { off: r.diverged > 0.005 * r.N || !(r.dist[f] < 1.6 * r.floor[f]), d: r.dist[f], diverged: r.diverged };
}

let quizHTMLKey = '';
function syncQuiz() {
  const el = $('#ch-quiz');
  const v = chapter().variants.find((x) => x.id === state.variant);
  const active = quiz && quiz.key === quizKey() && v && v.quiz;
  if (!active) { if (!el.hidden) { el.hidden = true; el.innerHTML = ''; quizHTMLKey = ''; } return; }
  el.hidden = false;
  const th = readTheme();
  const on = laneIdx().filter((i) => state.lanes[i].on);
  const verdicts = on.map((i) => [i, laneVerdict(i)]);
  const key = JSON.stringify([quiz.key, quiz.phase, [...quiz.picks], verdicts, th.series]);
  if (key === quizHTMLKey) return;
  quizHTMLKey = key;
  const chip = (i) => {
    const picked = quiz.picks.has(i);
    return `<button class="qz-lane" data-lane="${i}" aria-pressed="${picked}" ${quiz.phase === 'ask' ? '' : 'disabled'}><i style="background:${laneColor(th, i)}"></i>${laneName(i)}</button>`;
  };
  let html = `<div class="qz-q"><b>Predict:</b> ${v.quiz}</div><div class="qz-row">${on.map(chip).join('')}`;
  if (quiz.phase === 'ask') html += `<button class="btn small qz-run">Run ▶</button><button class="qz-skip">show me</button>`;
  else if (quiz.phase === 'run') html += '<span class="qz-wait">watching…</span>';
  html += '</div>';
  if (quiz.phase === 'done') {
    if (verdicts.some(([, x]) => !x)) html += '<div class="qz-res muted">computing…</div>';
    else {
      const offs = verdicts.filter(([, x]) => x.off).map(([i]) => i);
      const same = offs.length === quiz.picks.size && offs.every((i) => quiz.picks.has(i));
      const names = (a) => (a.length ? a.map((i) => laneName(i)).join(', ') : 'none');
      html += `<div class="qz-res ${same ? 'ok' : 'miss'}">${same ? '✓' : '✗'} Off p₀: <b>${names(offs)}</b>. You said: ${names([...quiz.picks].sort())}.</div>`;
    }
  }
  el.innerHTML = html;
  renderStatic(el);
}

function bindQuiz() {
  const el = $('#ch-quiz');
  el.addEventListener('click', (e) => {
    if (!quiz) return;
    const b = e.target.closest('button');
    if (!b) return;
    if (b.classList.contains('qz-lane') && quiz.phase === 'ask') {
      const i = Number(b.dataset.lane);
      if (quiz.picks.has(i)) quiz.picks.delete(i); else quiz.picks.add(i);
      syncQuiz();
    } else if (b.classList.contains('qz-run')) {
      quiz.phase = 'run';
      syncQuiz();
      state.progress = 0;
      autoPlaySoon();
      if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) revealQuiz();
    } else if (b.classList.contains('qz-skip')) revealQuiz();
  });
}

function revealQuiz() {
  if (!quiz || quiz.phase === 'done') return;
  quiz.phase = 'done';
  syncControls();
  requestRender(false);
}

/** Gate counter of a lane at its current frame: gross crossings each way, net, and the exact net. */
function gateText(i, r, t, S, plan) {
  const f = frameAt(r, t).f0;
  const R = r.gateR[f], Lc = r.gateL[f], net = R - Lc;
  const t0 = state.dir === 'reverse' ? (plan.tStart[i] ?? S.T) : 0;
  const Pt = massRight(S, r.frameT[f], r.gate), P0 = massRight(S, t0, r.gate);
  // sampling noise of the net count if x_t and x_T were independent (the SDEs come close to that)
  const ex = r.N * (Pt - P0), sd = Math.sqrt(r.N * (Pt * (1 - Pt) + P0 * (1 - P0)));
  const fmtN = (v) => Math.round(Math.abs(v)).toLocaleString();
  const arrow = (v) => (v < 0 ? '←' : '→');
  return `<span>crossed: → ${fmtN(R)} · ← ${fmtN(Lc)}</span> <b>net ${arrow(net)} ${fmtN(net)}</b> ` +
    `<span class="muted">exact ${arrow(ex)} ${fmtN(ex)} (sampling noise ± ${Math.max(1, Math.round(sd)).toLocaleString()})</span>`;
}

// ====================================================================== DOM: lanes

/** Add a sampler: a copy of the last one with λ a bit larger, in the first free color slot. */
function addLane() {
  if (state.lanes.length >= MAX_LANES) return;
  const used = new Set(state.lanes.map((l) => l.slot));
  const slot = [...Array(MAX_LANES).keys()].find((k) => !used.has(k));
  const ln = { ...makeLane(), ...clone(state.lanes[state.lanes.length - 1]), on: true, slot };
  if (ln.type === 'sde') ln.lambda = Math.min(3, Math.round((ln.lambda + 0.5) * 100) / 100);
  state.lanes.push(ln);
  changed();
}

/** Remove sampler i. The others keep their names, colors and finished runs. */
function removeLane(i) {
  if (state.lanes.length <= 1) return;
  state.lanes.splice(i, 1);
  L.splice(i, 1); L.push(freshL());
  const [r] = laneRunners.splice(i, 1); r.cancel(); laneRunners.push(r);
  laneGeom.splice(i, 1); laneGeom.push(null);
  fluxGeom.splice(i, 1); fluxGeom.push(null);
  if (quiz) quiz.picks = new Set([...quiz.picks].filter((k) => k !== i).map((k) => (k > i ? k - 1 : k)));
  changed();
}

const laneCards = [];
function buildLanes() {
  const host = $('#lanes');
  for (let i = 0; i < MAX_LANES; i++) {
    const card = document.createElement('article');
    card.className = 'card lane-card';
    card.style.setProperty('--lane', `var(--s${i + 1})`);
    card.innerHTML = `<header class="lane-head"><span class="sw"></span><div><div class="lane-title"></div><div class="lane-sub"></div></div><span class="lane-status"></span><button type="button" class="lane-x" title="Remove this sampler" aria-label="Remove this sampler">×</button></header><canvas class="cv cv-lane"></canvas><canvas class="cv cv-flux" hidden></canvas><div class="lane-gate" hidden></div>`;
    host.appendChild(card);
    laneCards.push(card);
    const cv = $('.cv-lane', card);
    // click or drag in the flux strip to move the gate; double-click returns it to its automatic place
    const fcv = $('.cv-flux', card);
    const moveGate = (e, final) => {
      const g = fluxGeom[i];
      if (!g || !gateOn()) return;
      const r = fcv.getBoundingClientRect();
      state.gate = Math.round(g.sx.inv(e.clientX - r.left) * 100) / 100;
      changed({ preview: !final });
    };
    fcv.addEventListener('pointerdown', (e) => { fcv.setPointerCapture(e.pointerId); moveGate(e, false); });
    fcv.addEventListener('pointermove', (e) => { if (e.buttons & 1) moveGate(e, false); });
    fcv.addEventListener('pointerup', (e) => moveGate(e, true));
    fcv.addEventListener('dblclick', () => { if (gateOn()) { state.gate = null; changed(); } });
    const scrub = (e) => {
      const g = laneGeom[i];
      if (state.dim !== 1 || !g || !g.tx) return;
      const r = cv.getBoundingClientRect();
      pause();
      setT(Math.min(Math.max(g.tx.inv(e.clientX - r.left), 0), world().T));
    };
    cv.addEventListener('pointerdown', (e) => {
      const g = laneGeom[i];
      if (g && g.tx) { cv.setPointerCapture(e.pointerId); scrub(e); return; }
      if (!g || !g.pos) return;
      const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
      let best = -1, bd = 14 * 14;
      for (let k = 0; k < g.pos.length / 2; k++) {
        const dx = g.pos[2 * k] - px, dy = g.pos[2 * k + 1] - py, d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = k; }
      }
      follow = best >= 0 && best !== follow ? best : null; // the followed particle again: stop
      requestRender(false);
    });
    cv.addEventListener('pointermove', (e) => { if (e.buttons & 1) scrub(e); });

    const c = document.createElement('div');
    c.className = 'lane-ctl';
    c.dataset.lane = i;
    c.style.setProperty('--lane', `var(--s${i + 1})`);
    c.innerHTML = `
      <div class="lane-ctl-head">
        <label class="check" title="Show or hide this lane"><input type="checkbox" class="l-on" aria-label="Show this lane"><span>on</span></label>
        <select class="l-type" aria-label="Sampler type">
          <option value="sde">λ-family (SDE/ODE)</option><option value="ddim">DDIM-η</option><option value="exact">exact transitions</option><option value="als">annealed Langevin</option>
        </select>
      </div>
      <div class="lane-body">
        <label class="ctl l-pathrow"><span>path</span><select class="l-path" aria-label="Noise path">
          <option value="">schedule panel</option><option value="VP">VP (DDPM)</option><option value="VE">VE (NCSN)</option><option value="FM">Linear (flow matching)</option>
        </select></label>
        <label class="ctl l-lam"><span>λ</span><input type="range" class="l-lambda" min="0" max="3" step="0.05"><output></output></label>
        <label class="ctl l-etarow"><span>η</span><input type="range" class="l-eta" min="0" max="2" step="0.05"><output></output></label>
        <label class="ctl l-sol"><span>solver</span><select class="l-solver"><option value="em">Euler–Maruyama</option><option value="heun">Heun</option></select></label>
        <label class="ctl l-stepsrow"><span>steps</span><input type="range" class="l-steps" min="0" max="100" step="1"><output></output></label>
        <label class="ctl l-alsrow"><span>per level</span><input type="range" class="l-K" min="1" max="200" step="1"><output></output></label>
        <label class="ctl l-alsrow"><span>ε</span><input type="range" class="l-eps" min="0.02" max="1" step="0.02"><output></output></label>
      </div>`;
    card.insertBefore(c, cv); // the lane's own settings sit in its card, above its cloud
    $('.lane-x', card).addEventListener('click', () => removeLane(i));
    if (i === 0) $('#btn-add-lane').addEventListener('click', addLane);
    const ln = () => state.lanes[i];
    $('.l-on', c).addEventListener('change', (e) => { ln().on = e.target.checked; changed(); });
    $('.l-type', c).addEventListener('change', (e) => { ln().type = e.target.value; changed(); });
    $('.l-path', c).addEventListener('change', (e) => { ln().path = e.target.value; changed(); });
    bindRange($('.l-K', c), (v) => { ln().K = v; }, { int: true });
    bindRange($('.l-eps', c), (v) => { ln().eps = v; });
    bindRange($('.l-lambda', c), (v) => { ln().lambda = v; });
    bindRange($('.l-eta', c), (v) => { ln().eta = v; });
    $('.l-solver', c).addEventListener('change', (e) => { ln().solver = e.target.value; changed(); });
    bindRange($('.l-steps', c), (v) => { ln().steps = sliderToSteps(v); },
      { set: (n) => { ln().steps = n; }, min: STEPS_MIN, max: STEPS_MAX, int: true });
  }
}

const STEPS_MIN = 2, STEPS_MAX = 2000;
const sliderToSteps = (v) => Math.round(Math.exp(Math.log(STEPS_MIN) + (v / 100) * (Math.log(STEPS_MAX) - Math.log(STEPS_MIN))));
const stepsToSlider = (s) => Math.round((100 * (Math.log(s) - Math.log(STEPS_MIN))) / (Math.log(STEPS_MAX) - Math.log(STEPS_MIN)));

/** Range input: live low-N preview while dragging, full run on release.
 *  The number next to it can be clicked to type an exact value: opts.set applies it
 *  (default: the slider's own apply), clamped to opts.min..opts.max (default: the slider's range). */
function bindRange(input, apply, opts = {}) {
  input.addEventListener('input', () => { apply(Number(input.value)); changed({ preview: true }); });
  input.addEventListener('change', () => { apply(Number(input.value)); changed(); });
  const out = input.parentElement.querySelector('output');
  if (out) {
    makeEditable(out, {
      set: opts.set || apply, int: !!opts.int,
      min: opts.min ?? Number(input.min), max: opts.max ?? Number(input.max),
      name: input.parentElement.querySelector('span')?.textContent || 'value',
    });
  }
}

/** Click (or Enter on) a slider's number to type a value; Enter or leaving the box applies it, Esc cancels. */
function makeEditable(out, { set, min, max, int, name }) {
  // min / max may be functions, for limits that depend on the current state
  const lo = () => (typeof min === 'function' ? min() : min), hi = () => (typeof max === 'function' ? max() : max);
  out.tabIndex = 0;
  out.classList.add('num');
  out.setAttribute('role', 'button');
  out.title = typeof min === 'function' ? 'Click to type a value' : `Click to type a value (${min}–${max})`;
  const start = (e) => {
    e.preventDefault(); // inside a <label>: keep the click from focusing the slider instead
    e.stopPropagation(); // and keep space/Enter away from the play/pause shortcut
    if (out.hidden) return;
    const ed = document.createElement('input');
    ed.type = 'text';
    ed.className = 'num-edit';
    ed.inputMode = lo() < 0 ? 'text' : 'decimal';
    ed.setAttribute('aria-label', `${name} (${lo()} to ${hi()})`);
    ed.value = out.textContent.replace(/[^0-9.\-]/g, '');
    out.hidden = true;
    out.after(ed);
    ed.focus();
    ed.select();
    let done = false;
    const finish = (commit, refocus) => {
      if (done) return;
      done = true;
      const v = parseFloat(ed.value.replace(',', '.').replace('−', '-'));
      ed.remove();
      out.hidden = false;
      if (refocus) out.focus();
      if (!commit || !Number.isFinite(v)) return;
      let x = Math.min(hi(), Math.max(lo(), v));
      if (int) x = Math.round(x);
      set(x);
      changed();
    };
    ed.addEventListener('keydown', (k) => {
      if (k.key === 'Enter') { k.preventDefault(); finish(true, true); }
      else if (k.key === 'Escape') { k.preventDefault(); finish(false, true); }
    });
    ed.addEventListener('blur', () => finish(true, false));
  };
  out.addEventListener('click', start);
  out.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') start(e); });
}

// ====================================================================== DOM: controls

function syncControls() {
  const s = state;
  syncChapter();
  renderLive();
  syncQuiz();
  $$('#seg-dim button').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.v) === s.dim)));
  $$('#seg-sched button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === s.schedule.type)));
  $$('#seg-dir button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === s.dir)));
  $$('#seg-view button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === (s.laneView || 'particles'))));
  $('#seg-view').hidden = s.dim !== 1 || !ui().parts.includes('views') || clockMode() === 'noise';
  $$('#seg-clock button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === clockMode())));

  // data presets as buttons with a small picture of each distribution; "Custom" appears once edited
  const cur = s.preset[s.dim];
  const items = Object.entries(PRESETS[s.dim]).map(([k, p]) => ({ k, label: p.short || p.label, title: p.label, comps: p.comps }));
  const mine = cur === 'custom' ? s.comps[s.dim] : s.custom[s.dim];
  items.push({
    k: 'custom', label: 'Custom', comps: mine,
    title: mine ? 'Your own distribution (drag the handles below to edit it)' : 'Make your own: starts from the current data, then drag the handles below',
  });
  const presetHTML = items.map((it) =>
    `<button type="button" class="preset${it.k === 'custom' ? ' custom' : ''}" role="radio" aria-checked="${it.k === cur}" data-v="${it.k}" title="${it.title}">` +
    `${it.comps ? presetThumb(s.dim, it.comps) : PENCIL}<span>${it.label}</span></button>`).join('');
  const ps = $('#presets');
  if (ps.dataset.html !== presetHTML) { ps.innerHTML = presetHTML; ps.dataset.html = presetHTML; }
  $('#editor-hint').textContent = s.dim === 1
    ? 'Drag ● to move a mode (up/down sets its weight) and ◆ to change its width. Double-click a handle to remove that mode.'
    : 'Drag a disc to move a mode, the ◆ handles to stretch or rotate it, and scroll over a disc to change its weight. Double-click to remove.';

  // one-line summaries, shown next to a folded panel's title
  const sum = (id, txt) => { const el = $(id); setText(el, txt); if (el.title !== txt) el.title = txt; };
  sum('#sum-data', cur === 'custom' ? 'Custom' : (PRESETS[s.dim][cur] || {}).label || '');
  sum('#sum-proc', `${s.dir === 'reverse' ? 'T → 0' : '0 → T'} · N ${s.N / 1000}k`);
  const b = s.brk, broken = [];
  if (b.dropCorrection) broken.push('correction dropped');
  if (b.scoreErr.on) broken.push(`score ${b.scoreErr.kind === 'scale' ? 'scaled' : 'error'}, δ = ${b.scoreErr.delta}${b.scoreErr.window === 'early' ? ', t > T/2' : ''}`);
  if (b.prior.on) broken.push(`x_T spread ×${b.prior.scale}`);
  sum('#sum-break', broken.length ? broken.join(' · ') : 'nothing broken');
  $('#sum-break').classList.toggle('warn', broken.length > 0);

  $('#sched-vp').hidden = s.schedule.type !== 'VP';
  $('#sched-ve').hidden = s.schedule.type !== 'VE';
  $('#sched-fm').hidden = s.schedule.type !== 'FM';
  setRange('#in-bmin', s.schedule.betaMin, (v) => v.toFixed(2));
  setRange('#in-bmax', s.schedule.betaMax, (v) => v.toFixed(1));
  setRange('#in-smin', s.schedule.sigmaMin, (v) => v.toFixed(3));
  setRange('#in-smax', s.schedule.sigmaMax, (v) => v.toFixed(1));
  const sch = makeSchedule(s.schedule);
  const schTex = s.schedule.type === 'VE'
    ? `\\alpha_t = 1,\\ \\sigma_T = ${Math.sqrt(sch.sigma2(1)).toFixed(2)}`
    : `\\alpha_T = ${sch.alpha(1).toFixed(4)},\\ \\sigma_T = ${Math.sqrt(sch.sigma2(1)).toFixed(3)},\\ \\sigma_T/\\alpha_T = ${snr(sch, 1).toFixed(1)}`;
  const st = $('#sched-tex');
  if (st.dataset.src !== schTex) { st.dataset.src = schTex; tex(st, schTex); }

  const full = ui().laneDetail === 'full';
  const stepsCtl = full || ui().laneDetail === 'steps'; // solver and number of steps per lane
  const shared = `panel (${PATHS[s.schedule.type].short})`; // follows the Noise path panel
  $('#btn-add-lane').disabled = s.lanes.length >= MAX_LANES;
  for (let i = 0; i < MAX_LANES; i++) {
    const c = $(`.lane-ctl[data-lane="${i}"]`);
    const ln = s.lanes[i];
    if (!ln) { laneCards[i].hidden = true; continue; }
    const col = `var(--s${slotOf(i) + 1})`;
    laneCards[i].style.setProperty('--lane', col);
    c.style.setProperty('--lane', col);
    $('.lane-x', laneCards[i]).hidden = s.lanes.length <= 1;
    c.classList.toggle('off', !ln.on);
    $('.l-on', c).checked = ln.on;
    $('.l-type', c).value = ln.type;
    $('.l-type', c).hidden = !full;
    const ps = $('.l-path', c);
    if (ps.options[0].textContent !== shared) ps.options[0].textContent = shared;
    ps.value = ln.path || '';
    $('.l-pathrow', c).hidden = !ui().lanePaths;
    $('.l-lam', c).hidden = ln.type !== 'sde';
    $('.l-etarow', c).hidden = ln.type === 'sde' || ln.type === 'als';
    $('.l-sol', c).hidden = !stepsCtl || ln.type !== 'sde';
    $('.l-stepsrow', c).hidden = !stepsCtl;
    $$('.l-alsrow', c).forEach((r) => { r.hidden = ln.type !== 'als'; });
    setRangeEl($('.l-K', c), ln.K ?? 100, (v) => String(Math.round(v)));
    setRangeEl($('.l-eps', c), ln.eps ?? 0.2, (v) => v.toFixed(2));
    setRangeEl($('.l-lambda', c), ln.lambda, (v) => v.toFixed(2));
    setRangeEl($('.l-eta', c), ln.eta, (v) => v.toFixed(2));
    $('.l-solver', c).value = ln.solver;
    setRangeEl($('.l-steps', c), stepsToSlider(ln.steps), () => String(ln.steps));
  }

  $('#sel-N').value = String(s.N);
  $('#seed-out').textContent = `seed ${s.seed}`;
  $('#chk-drop').checked = s.brk.dropCorrection;
  $('#chk-score').checked = s.brk.scoreErr.on;
  $('#score-opts').classList.toggle('off', !s.brk.scoreErr.on);
  $('#sel-err-kind').value = s.brk.scoreErr.kind;
  setRange('#in-err-delta', s.brk.scoreErr.delta, (v) => (v > 0 ? '+' : '') + v.toFixed(2));
  $('#sel-err-window').value = s.brk.scoreErr.window;
  $('#chk-prior').checked = s.brk.prior.on;
  $('#prior-opts').classList.toggle('off', !s.brk.prior.on);
  setRange('#in-prior', s.brk.prior.scale, (v) => '×' + v.toFixed(2));

  $$('#tabs .tablist button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === s.tab)));
  $$('#tabs .tabpanel').forEach((p) => { p.hidden = p.id !== `tab-${s.tab}`; });
}

function setRange(sel, v, fmt) { setRangeEl($(sel), v, fmt); }

const PENCIL = '<svg viewBox="0 0 64 28" aria-hidden="true"><path d="M27 21l1.5-5 9-9 3.5 3.5-9 9z M36 8.5l3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round"/><path d="M20 24h24" stroke="currentColor" stroke-width="1.2" stroke-dasharray="2 2"/></svg>';

/** Small SVG picture of a mixture: its density curve (1D), or its components as ellipses (2D). */
function presetThumb(dim, comps) {
  if (!comps.length) return `<svg viewBox="0 0 ${dim === 1 ? '64 28' : '32 32'}" aria-hidden="true"></svg>`;
  const wsum = comps.reduce((a, c) => a + Math.max(c.w, 1e-9), 0);
  if (dim === 1) {
    let lo = Infinity, hi = -Infinity;
    for (const c of comps) { lo = Math.min(lo, c.mu - 3.2 * c.sd); hi = Math.max(hi, c.mu + 3.2 * c.sd); }
    const n = 64, ys = [];
    let mx = 0;
    for (let k = 0; k < n; k++) {
      const x = lo + ((hi - lo) * k) / (n - 1);
      let p = 0;
      for (const c of comps) { const z = (x - c.mu) / c.sd; p += ((Math.max(c.w, 1e-9) / wsum) * Math.exp(-0.5 * z * z)) / c.sd; }
      ys.push(p); mx = Math.max(mx, p);
    }
    const pts = ys.map((p, k) => `${(2 + (60 * k) / (n - 1)).toFixed(1)},${(26 - (22 * p) / (mx || 1)).toFixed(1)}`);
    return `<svg viewBox="0 0 64 28" aria-hidden="true"><path d="M2,26 L${pts.join(' L')} L62,26 Z" fill="currentColor" fill-opacity=".18" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>`;
  }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const c of comps) {
    const sx = Math.sqrt(c.cov[0]), sy = Math.sqrt(c.cov[2]);
    x0 = Math.min(x0, c.mu[0] - 2 * sx); x1 = Math.max(x1, c.mu[0] + 2 * sx);
    y0 = Math.min(y0, c.mu[1] - 2 * sy); y1 = Math.max(y1, c.mu[1] + 2 * sy);
  }
  const r = Math.max(x1 - x0, y1 - y0) / 2 || 1, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, S = 14 / r;
  const wmax = Math.max(...comps.map((c) => c.w)) || 1;
  const els = comps.map((c) => {
    const [a, b, d] = c.cov;
    const tr = (a + d) / 2, q = Math.sqrt(Math.max(((a - d) / 2) ** 2 + b * b, 0));
    const l1 = tr + q, l2 = Math.max(tr - q, 1e-9);
    const ang = (0.5 * Math.atan2(2 * b, a - d) * 180) / Math.PI;
    const ex = (16 + (c.mu[0] - cx) * S).toFixed(1), ey = (16 - (c.mu[1] - cy) * S).toFixed(1);
    return `<ellipse cx="${ex}" cy="${ey}" rx="${Math.max(1.4, 2 * Math.sqrt(l1) * S).toFixed(1)}" ry="${Math.max(1.4, 2 * Math.sqrt(l2) * S).toFixed(1)}" ` +
      `transform="rotate(${(-ang).toFixed(1)} ${ex} ${ey})" fill="currentColor" fill-opacity="${(0.3 + (0.55 * c.w) / wmax).toFixed(2)}"/>`;
  }).join('');
  return `<svg viewBox="0 0 32 32" aria-hidden="true">${els}</svg>`;
}
function setRangeEl(input, v, fmt) {
  if (document.activeElement !== input || input.value === '') input.value = v;
  const out = input.parentElement.querySelector('output');
  if (out) out.textContent = fmt(Number(v));
}

function bindControls() {
  $$('#seg-dim button').forEach((b) => b.addEventListener('click', () => { state.dim = Number(b.dataset.v); changed(); }));
  $$('#seg-sched button').forEach((b) => b.addEventListener('click', () => { state.schedule.type = b.dataset.v; changed(); }));
  $$('#seg-dir button').forEach((b) => b.addEventListener('click', () => { state.dir = b.dataset.v; changed(); }));
  $$('#seg-view button').forEach((b) => b.addEventListener('click', () => {
    state.laneView = b.dataset.v;
    syncControls();
    saveHashSoon();
    requestRender(false);
  }));
  $$('#seg-clock button').forEach((b) => b.addEventListener('click', () => {
    state.clock = b.dataset.v;
    syncControls();
    saveHashSoon();
    requestRender(false);
  }));
  $('#presets').addEventListener('click', (e) => {
    const b = e.target.closest('.preset');
    const v = b && b.dataset.v;
    if (v === 'custom') {
      // back to the user's own distribution, or start one from the current data
      if (state.preset[state.dim] === 'custom') return;
      state.comps[state.dim] = clone(state.custom[state.dim] || state.comps[state.dim]);
      state.custom[state.dim] = clone(state.comps[state.dim]);
      state.preset[state.dim] = 'custom';
      changed();
      return;
    }
    if (!v || !PRESETS[state.dim][v]) return;
    state.preset[state.dim] = v;
    state.comps[state.dim] = clone(PRESETS[state.dim][v].comps);
    changed();
  });
  $('#btn-add').addEventListener('click', () => editor.addComponent());
  $('#btn-del').addEventListener('click', () => editor.removeSelected());

  bindRange($('#in-bmin'), (v) => { state.schedule.betaMin = v; });
  bindRange($('#in-bmax'), (v) => { state.schedule.betaMax = v; });
  bindRange($('#in-smin'), (v) => { state.schedule.sigmaMin = v; });
  bindRange($('#in-smax'), (v) => { state.schedule.sigmaMax = v; });

  $('#sel-N').addEventListener('change', (e) => { state.N = Number(e.target.value); changed(); });
  $('#btn-noise').addEventListener('click', () => { state.seed += 1; changed(); });

  $('#chk-drop').addEventListener('change', (e) => { state.brk.dropCorrection = e.target.checked; changed(); });
  $('#chk-score').addEventListener('change', (e) => { state.brk.scoreErr.on = e.target.checked; changed(); });
  $('#sel-err-kind').addEventListener('change', (e) => { state.brk.scoreErr.kind = e.target.value; changed(); });
  bindRange($('#in-err-delta'), (v) => { state.brk.scoreErr.delta = v; });
  $('#sel-err-window').addEventListener('change', (e) => { state.brk.scoreErr.window = e.target.value; changed(); });
  $('#chk-prior').addEventListener('change', (e) => { state.brk.prior.on = e.target.checked; changed(); });
  bindRange($('#in-prior'), (v) => { state.brk.prior.scale = v; });

  // time
  const prog = $('#in-progress');
  prog.addEventListener('input', () => { autoPlayPending = false; pause(); state.progress = Number(prog.value) / 1000; saveHashSoon(); requestRender(true); });
  $('#btn-play').addEventListener('click', () => { autoPlayPending = false; if (playing) pause(); else play(); });

  // distance plot: hover tooltip + click to jump
  const ce = $('#cv-err');
  ce.addEventListener('pointermove', (e) => {
    if (!errGeom) return;
    const r = ce.getBoundingClientRect();
    const px = e.clientX - r.left;
    if (px < errGeom.B.x0 || px > errGeom.B.x1 || !errModel) { hoverX = null; hideTip(); requestRender(true); return; }
    // x is the time t, or the playback position on the noise-level clock
    hoverX = Math.min(Math.max(errGeom.tx.inv(px), 0), errModel.x ? 1 : world().T);
    const html = errorTooltip(errModel, hoverX);
    if (html) showTip(html, e.clientX, e.clientY);
    requestRender(true);
  });
  ce.addEventListener('pointerleave', () => { hoverX = null; hideTip(); requestRender(true); });
  ce.addEventListener('pointerdown', () => {
    if (hoverX == null) return;
    pause();
    if (errModel && errModel.x) setProgress(hoverX); else setT(hoverX);
  });

  // settings panels fold to their title row (remembered in this browser)
  let folded = [];
  try { folded = JSON.parse(localStorage.getItem('fpviz-folded') || '[]'); } catch { folded = []; }
  $$('.ctl-bar [data-fold]').forEach((p) => {
    const btn = $('.fold', p);
    const setFold = (f) => { p.classList.toggle('folded', f); btn.setAttribute('aria-expanded', String(!f)); };
    setFold(Array.isArray(folded) && folded.includes(p.dataset.fold));
    btn.addEventListener('click', () => {
      setFold(!p.classList.contains('folded'));
      try { localStorage.setItem('fpviz-folded', JSON.stringify($$('.ctl-bar [data-fold].folded').map((x) => x.dataset.fold))); } catch { /* not remembered */ }
      requestRender(false); // the data editor needs a redraw once it is visible again
    });
  });

  // start x: follow the particle that starts closest to the chosen x
  const followX = $('#follow-x');
  followX.addEventListener('input', () => followStartAt(Number(followX.value)));
  $('#follow-toggle').addEventListener('click', () => {
    if (follow != null) { follow = null; autoFollow = false; requestRender(false); }
    else followStartAt(Number(followX.value));
  });
  makeEditable($('#follow-x-out'), { set: followStartAt, min: () => startRange()[0], max: () => startRange()[1], name: 'start x' });

  // tabs
  $$('#tabs .tablist button').forEach((b) => b.addEventListener('click', () => {
    state.tab = b.dataset.tab;
    syncControls();
    if (state.tab === 'coupling') coupling.refresh();
    saveHashSoon();
    requestRender(false);
  }));

  // share & theme
  $('#btn-share').addEventListener('click', async () => {
    saveHashNow();
    const b = $('#btn-share');
    try { await navigator.clipboard.writeText(location.href); b.textContent = 'Copied ✓'; }
    catch { b.textContent = 'Link is in the address bar'; }
    setTimeout(() => { b.textContent = 'Copy link'; }, 1600);
  });
  $('#btn-theme').addEventListener('click', () => setTheme(themeMode === 'light' ? 'space' : 'light'));

  // keyboard: space = play/pause, ←/→ = step in time, PgDn/PgUp = next/previous scene (presentation clickers)
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toLowerCase();
    if (['input', 'select', 'textarea'].includes(tag)) return;
    if (e.key === 'PageDown' || e.key === 'PageUp') { e.preventDefault(); goScene(e.key === 'PageDown' ? 1 : -1, false); return; }
    if (tag === 'button') return;
    if (e.key === ' ') { e.preventDefault(); playing ? pause() : play(); }
    else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault(); pause();
      state.progress = Math.min(1, Math.max(0, state.progress + (e.key === 'ArrowRight' ? 0.01 : -0.01)));
      requestRender(true);
    }
  });

  new ResizeObserver(() => requestRender(false)).observe($('.main'));
}

// ====================================================================== chapters

const chapterName = (c) => (c.num ? `${c.num} · ${c.label}` : c.label);
/** Every scene in panel order: free exploration first, then each variant of each step. */
const SCENES = [...CHAPTERS.filter((c) => !c.num), ...CHAPTERS.filter((c) => c.num)].flatMap((c) => (c.num ? c.variants.map((v) => ({ ch: c.id, v: v.id, label: v.label })) : [{ ch: c.id, v: '', label: c.label }]));
const sceneName = (sc) => { const c = chapterOf(sc.ch); return c.num ? `${c.num} · ${sc.label.replace(/\s+/g, ' ')}` : sc.label; };
const sceneAt = (d) => {
  const i = SCENES.findIndex((x) => x.ch === state.chapter && (x.ch === 'play' || x.v === state.variant));
  return SCENES[i < 0 ? 0 : i + d] || null;
};
function goScene(d, scroll) {
  const sc = sceneAt(d);
  if (!sc) return;
  selectChapter(sc.ch, sc.v || undefined);
  if (scroll) $('#chapter-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

/** The scene panel: one button per scene, grouped by step, for jumping straight to what to show. */
function buildChapters() {
  const el = $('#scenes');
  const groups = CHAPTERS.filter((c) => c.num).map((c) =>
    `<div class="sc-group" role="group" aria-label="${c.label}"><div class="sc-gt"><span class="ch-num">${c.num}</span>${c.label}</div>` +
    c.variants.map((v) => `<button class="sc-btn" data-ch="${c.id}" data-v="${v.id}" aria-pressed="false"${v.quiz ? ' title="Asks for a prediction first"' : ''}>` +
      `<span>${v.label}</span>${v.quiz ? '<i class="sc-q" aria-hidden="true">?</i>' : ''}</button>`).join('') +
    '</div>').join('');
  el.innerHTML = '<div class="sc-head"><span>Scenes</span><span class="sc-keys">PgUp / PgDn</span></div>' +
    '<button class="sc-btn sc-play" data-ch="play" data-v="" aria-pressed="false"><span>Free exploration</span></button>' +
    groups + '<p class="sc-foot"><i class="sc-q" aria-hidden="true">?</i>asks for a prediction first</p>';
  el.addEventListener('click', (e) => {
    const b = e.target.closest('.sc-btn');
    if (b) selectChapter(b.dataset.ch, b.dataset.v || undefined);
  });
  $('#ch-next-b').addEventListener('click', () => goScene(1, true));
  $('#ch-prev-b').addEventListener('click', () => goScene(-1, true));
}

/** The settings a scene can change, per settings panel (and per lane), to show which ones it changed. */
const settingsSnapshot = () => ({
  data: String(state.dim), sched: JSON.stringify(state.schedule), dir: state.dir, n: String(state.N), break: JSON.stringify(state.brk),
  lanes: state.lanes.map((l) => JSON.stringify(l)),
});
function flashChanged(before) {
  const now = settingsSnapshot(), els = [];
  for (const k of ['data', 'sched', 'dir', 'n', 'break']) if (now[k] !== before[k]) els.push($(`[data-panel="${k}"]`));
  now.lanes.forEach((x, i) => { if (x !== before.lanes[i]) els.push($(`.lane-ctl[data-lane="${i}"]`)); });
  for (const el of els) {
    if (!el) continue;
    el.classList.remove('flash');
    void el.offsetWidth; // restart the animation
    el.classList.add('flash');
    setTimeout(() => el.classList.remove('flash'), 1600);
  }
}

/**
 * A scene loads its settings into the playground (the controls it changes flash) and replays the
 * sampling. Free exploration keeps whatever is set.
 */
function selectChapter(id, variantId) {
  pause();
  const ch = chapterOf(id);
  if (!ch.num) {
    state.chapter = ch.id;
    state.variant = '';
    if (!ui().tabs.includes(state.tab)) state.tab = ui().tabs[0];
    changed();
    return;
  }
  // The data the user picked or edited (both dimensions) stays across scenes; the scene still decides
  // everything else, including whether it is 1D or 2D. The view and clock toggles stay within a step.
  const before = settingsSnapshot();
  const same = state.chapter === ch.id, view = state.laneView, clock = state.clock;
  const data = { preset: clone(state.preset), comps: clone(state.comps), custom: clone(state.custom) };
  state = applyVariant(ch.id, variantId);
  state.preset = data.preset;
  state.comps = data.comps;
  state.custom = data.custom;
  if (same) { state.laneView = view; state.clock = clock; }
  follow = null;
  const v = ch.variants.find((x) => x.id === state.variant);
  quiz = v && v.quiz ? { key: quizKey(), phase: 'ask', picks: new Set() } : null;
  autoFollow = !!(v && v.follow) && !quiz;
  if (quiz) state.progress = 0;
  changed();
  flashChanged(before);
  if (!quiz) autoPlaySoon();
}

let chapterKey = '', noteKey = '';
function syncChapter() {
  const ch = chapter(), U = ui();
  $$('[data-panel]').forEach((el) => { el.hidden = !U.panels.includes(el.dataset.panel); });
  $$('[data-part]').forEach((el) => { el.hidden = !U.parts.includes(el.dataset.part); });
  $('#grid-dist').hidden = !U.parts.includes('hist') && !U.parts.includes('err');
  $$('#tabs .tablist button').forEach((b) => { b.hidden = !U.tabs.includes(b.dataset.tab); });
  $$('#scenes .sc-btn').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.ch === ch.id && (ch.id === 'play' || b.dataset.v === state.variant))));

  const card = $('#chapter-card');
  if (chapterKey !== ch.id) {
    chapterKey = ch.id;
    $('#ch-title').textContent = ch.title;
    $('#ch-body').innerHTML = ch.body;
    $('#ch-look').innerHTML = ch.look.map((x) => `<li>${x}</li>`).join('');
    $('#ch-look').hidden = !ch.look.length;
    $('#ch-hint').innerHTML = ch.hint ? `<b>Try:</b> ${ch.hint}` : '';
    $('#ch-hint').hidden = !ch.hint;
    renderStatic(card);
  }
  const v = ch.variants.find((x) => x.id === state.variant);
  const hideNote = quizOpen(); // a variant's explanation is its answer: shown after the reveal
  const nk = ch.id + '|' + state.variant + '|' + hideNote;
  if (noteKey !== nk) {
    noteKey = nk;
    $('#ch-kicker').textContent = ch.num ? `${chapterName(ch)}${v ? ` · ${v.label.replace(/\s+/g, ' ')}` : ''}` : 'Free exploration';
    const next = sceneAt(1), prev = sceneAt(-1);
    $('#ch-next-b').hidden = !next;
    $('#ch-next-b').textContent = next ? `Next: ${sceneName(next)} →` : '';
    $('#ch-prev-b').hidden = !prev;
    $('#ch-prev-b').textContent = prev ? `← ${sceneName(prev)}` : '';
    const note = $('#ch-note');
    note.hidden = !(v && v.note) || hideNote;
    note.innerHTML = v && v.note ? v.note : '';
    renderStatic(note);
  }
}

// ====================================================================== playback

// Playback advances at a constant rate in the noise level, not in t: for VP and the linear path in
// the angle φ = atan2(σ_t, α_t) (so the long stretch where p_t is still ≈ Gaussian is not dwelt on and
// the end, where the modes form, is not rushed); for VE in t itself, which is already log σ. On the
// noise-level clock the position itself is already the angle, normalized.
let playing = false, lastTs = 0, phase = 0, autoPlayPending = false;
function signalOf(t) {
  const { sched, T } = world();
  if (sched.type === 'VE') return 1 - t / T;
  const ang = (u) => Math.atan2(Math.sqrt(sched.sigma2(u)), sched.alpha(u));
  return 1 - ang(t) / ang(T);
}
function tOfSignal(sig) {
  let lo = 0, hi = world().T;
  for (let k = 0; k < 40; k++) {
    const mid = (lo + hi) / 2;
    if (signalOf(mid) > sig) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}
const phaseOfT = (t) => (state.dir === 'reverse' ? signalOf(t) : 1 - signalOf(t));
const tOfPhase = (u) => tOfSignal(state.dir === 'reverse' ? u : 1 - u);

/** Rewind to the start and play once the lanes have their results (skipped for reduced motion). */
let autoGen = 0;
function autoPlaySoon() {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const gen = ++autoGen;
  autoPlayPending = true;
  state.progress = 0;
  requestRender(true);
  const t0 = performance.now();
  const live = () => autoPlayPending && gen === autoGen;
  const ready = () => !laneBusy() || performance.now() - t0 > 20000;
  const wait = () => {
    if (!live()) return;
    if (!ready()) { setTimeout(wait, 150); return; }
    setTimeout(() => {
      if (!live()) return;
      if (!ready()) { wait(); return; }
      autoPlayPending = false;
      play();
    }, 400);
  };
  setTimeout(wait, 60);
}

function play() {
  if (state.progress >= 1) state.progress = 0;
  phase = state.progress <= 0 ? 0 : clockMode() === 'noise' ? state.progress : phaseOfT(currentT());
  playing = true;
  $('#btn-play').textContent = '❚❚';
  $('#btn-play').setAttribute('aria-label', 'Pause');
  lastTs = performance.now();
  requestAnimationFrame(tick);
}
function pause() {
  if (!playing) return;
  playing = false;
  $('#btn-play').textContent = '▶';
  $('#btn-play').setAttribute('aria-label', 'Play');
  saveHashSoon();
}
function tick(ts) {
  if (!playing) return;
  const dt = Math.min((ts - lastTs) / 1000, 0.1);
  lastTs = ts;
  phase = Math.min(1, phase + (dt * Number($('#sel-speed').value)) / PLAY_SECONDS);
  state.progress = phase >= 1 ? 1 : clockMode() === 'noise' ? phase : progressOf(tOfPhase(phase));
  requestRender(true);
  if (state.progress >= 1) { pause(); if (quizOpen()) revealQuiz(); }
  else requestAnimationFrame(tick);
}

// ====================================================================== URL & theme

let hashTimer = 0;
function saveHashNow() {
  clearTimeout(hashTimer);
  history.replaceState(null, '', '#' + encodeState(state));
}
function saveHashSoon() {
  clearTimeout(hashTimer);
  hashTimer = setTimeout(saveHashNow, 400);
}

// two themes: "space" (default: deep navy over a starfield) and "light"
let themeMode = 'space';
function applyTheme() {
  if (themeMode === 'light') document.documentElement.setAttribute('data-theme', 'light');
  else document.documentElement.removeAttribute('data-theme');
  $('#btn-theme').title = `Theme: ${themeMode} (click for ${themeMode === 'light' ? 'space' : 'light'})`;
}
function setTheme(mode) {
  themeMode = mode === 'light' ? 'light' : 'space';
  applyTheme();
  try { localStorage.setItem('fpviz-theme', mode); } catch { /* storage unavailable */ }
  eqKey = '';
  requestRender(false);
}

// ====================================================================== init

const editor = createEditor($('#cv-editor'), {
  get: () => ({ dim: state.dim, comps: state.comps[state.dim] }),
  set: (comps, phase) => {
    state.comps[state.dim] = comps;
    state.preset[state.dim] = 'custom';
    state.custom[state.dim] = clone(comps);
    changed({ preview: phase === 'drag' });
  },
  theme: () => readTheme(),
});

const coupling = setupCoupling({
  el: $('#tab-coupling'),
  state: () => state,
  setCoupling: (patch) => {
    Object.assign(state.coupling, patch);
    saveHashSoon();
    clearTimeout(couplingTimer);
    couplingTimer = setTimeout(() => coupling.refresh(), 60);
    requestRender(false);
  },
  world, lanes: () => laneInfo(), runner: aux.coupling, theme: () => readTheme(),
  requestRender: () => requestRender(false), viewRange1, viewRange2,
});

const laneBusy = () => state.lanes.some((ln, i) => ln.on && (L[i].want !== '' || !laneResult(i)));

function init() {
  try { themeMode = localStorage.getItem('fpviz-theme') === 'light' ? 'light' : 'space'; } catch { themeMode = 'space'; }
  applyTheme();
  buildLanes();
  buildChapters();
  bindControls();
  bindLive();
  bindQuiz();
  { const v = chapter().variants.find((x) => x.id === state.variant); autoFollow = !!(v && v.follow); }
  syncControls();
  recompute(false);
  if (state.tab === 'coupling') coupling.refresh();
  requestRender(false);
  katexReady().then(() => { renderStatic(); eqKey = ''; syncControls(); requestRender(false); });
  // A fresh visit (no shared link) starts at t = T and plays the sampling once the lanes are ready.
  if (!location.hash) autoPlaySoon();
}

init();

// Small inspection hook (handy in the browser console and for automated checks).
window.fpviz = {
  get state() { return state; },
  busy: laneBusy,
  plan: startPlan,
  agreement: () => (startPlan().mixed ? agreement() : ''),
  playing: () => playing,
  follow: () => follow,
  followPos: (i) => (follow != null && laneGeom[i] && laneGeom[i].pos ? [laneGeom[i].pos[2 * follow], laneGeom[i].pos[2 * follow + 1]] : null),
  lanes: () => L.slice(0, state.lanes.length).map((l, i) => ({ on: state.lanes[i].on, busy: !!l.want, error: l.error, diverged: l.result && l.result.diverged,
    finalDist: l.result && l.result.dist ? l.result.dist[l.result.nF - 1] : null, floor: l.result && l.result.floor ? l.result.floor[l.result.nF - 1] : null })),
};

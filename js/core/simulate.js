// High-level simulation jobs (run inside Web Workers, also usable from tests).

import { makeMixture, prepare, marginalAt, sampleInto, mean } from './gmm.js';
import { makeSchedule } from './schedules.js';
import { integrate, laneSupports, NO_BREAK, alsTargetTime } from './samplers.js';
import { tv1D, sw2D, distance, BINS_1D } from './metrics.js';
import { STREAM } from './rng.js';

const MAX_FRAMES = 200;
const MAX_TRAJ_POINTS = 800;

/**
 * Time range of a run. Sampling starts at job.tStart when given (lanes on different noise paths all
 * start at the same noise level σ_t/α_t, so they share the same x_T/α_T), otherwise at T.
 */
function span(sched, dir, tStart) {
  if (dir !== 'reverse') return { tA: 0, tB: sched.T };
  return { tA: tStart == null ? sched.T : Math.min(Math.max(tStart, 0), sched.T), tB: 0 };
}

function setup(job) {
  const mix = makeMixture(job.dim, job.comps);
  const sched = makeSchedule(job.schedule);
  const brk = job.brk || NO_BREAK;
  const dir = job.dir || 'reverse';
  return { mix, sched, brk, dir, ...span(sched, dir, job.tStart), d: job.dim };
}

/** Initial cloud: exact p_{tA} (optionally mis-scaled about its mean: "wrong prior"). */
function initialCloud(mix, sched, dir, brk, N, seed, tA) {
  const P = marginalAt(mix, sched, tA);
  const X = new Float64Array(N * mix.dim);
  sampleInto(P, X, N, seed, STREAM.INIT);
  if (dir === 'reverse' && brk.prior && brk.prior.on && brk.prior.scale !== 1) {
    const mu = mean(P), s = brk.prior.scale, d = mix.dim;
    for (let i = 0; i < N; i++)
      for (let j = 0; j < d; j++) X[i * d + j] = mu[j] + s * (X[i * d + j] - mu[j]);
  }
  return X;
}

function countDiverged(X) {
  let c = 0;
  for (let i = 0; i < X.length; i++) if (!(Math.abs(X[i]) < 1e6)) c++;
  return c;
}

/**
 * One lane over the full time range. Returns per-frame histograms / point clouds,
 * per-frame distance to the exact p_t with its noise floor, and a few full trajectories.
 */
export function runLane(job) {
  const { mix, sched, brk, dir, tA, tB, d } = setup(job);
  const { lane, N, seed } = job;
  if (!laneSupports(lane, dir))
    return { skipped: 'DDIM, exact transitions and annealed Langevin are sampling-only (T → 0).' };

  const steps = Math.max(1, Math.round(lane.steps));
  const nTraj = Math.min(job.nTraj ?? 30, N);
  const nShow = Math.min(job.nShow ?? 1500, N); // particles kept at every frame (for the animated cloud)
  const B = BINS_1D;

  // frames: every step, or ~MAX_FRAMES evenly spaced
  const isFrame = new Uint8Array(steps + 1);
  if (steps <= MAX_FRAMES) isFrame.fill(1);
  else for (let f = 0; f <= MAX_FRAMES; f++) isFrame[Math.round((f * steps) / MAX_FRAMES)] = 1;
  let nF = 0;
  for (let j = 0; j <= steps; j++) nF += isFrame[j];

  const stride = Math.max(1, Math.ceil(steps / MAX_TRAJ_POINTS));
  const nTP = Math.floor(steps / stride) + 1 + (steps % stride ? 1 : 0);

  const frameT = new Float64Array(nF);
  const dist = new Float64Array(nF);
  const floor = new Float64Array(nF);
  const hist = new Float32Array(nF * B);
  const histLo = new Float64Array(nF);
  const histHi = new Float64Array(nF);
  const pts = new Float32Array(nF * nShow * d);
  const trajT = new Float64Array(nTP);
  const traj = new Float32Array(nTP * nTraj * d);

  // Gate counter (1D, optional): particles crossing x = gate to the right / to the left, cumulative
  // at every frame. The net count is fixed by the marginals; the gross count is a property of the paths.
  const gate = d === 1 && job.gate != null ? job.gate : null;
  const side = gate != null ? new Uint8Array(N) : null;
  const gateR = gate != null ? new Float64Array(nF) : null, gateL = gate != null ? new Float64Array(nF) : null;
  let cR = 0, cL = 0, right0 = 0;

  // what each frame is compared with: p_t, or for annealed Langevin its current level's target
  const refT = lane.type === 'als' ? (t) => alsTargetTime(lane, steps, tA, tB, t) : (t) => t;

  let fi = 0, ti = 0;
  const onStep = (j, t, X) => {
    if (gate != null) {
      if (j === 0) for (let i = 0; i < N; i++) { side[i] = X[i] > gate ? 1 : 0; right0 += side[i]; }
      else
        for (let i = 0; i < N; i++) {
          const sd = X[i] > gate ? 1 : 0;
          if (sd !== side[i]) { if (sd) cR++; else cL++; side[i] = sd; }
        }
    }
    if (isFrame[j]) {
      if (gate != null) { gateR[fi] = cR; gateL[fi] = cL; }
      const P = marginalAt(mix, sched, refT(t));
      frameT[fi] = t;
      const hr = tv1D(X, N, P, B, hist, fi * B, d, 0); // 1D: the cloud; 2D: x₁-marginal
      histLo[fi] = hr.lo; histHi[fi] = hr.hi;
      const r = d === 1 ? hr : sw2D(X, N, P);
      dist[fi] = r.value; floor[fi] = r.floor;
      if (nShow) for (let i = 0; i < nShow * d; i++) pts[fi * nShow * d + i] = X[i];
      fi++;
    }
    if (j % stride === 0 || j === steps) {
      trajT[ti] = t;
      const base = ti * nTraj * d;
      for (let i = 0; i < nTraj * d; i++) traj[base + i] = X[i];
      ti++;
    }
  };

  const X = initialCloud(mix, sched, dir, brk, N, seed, tA);
  integrate(X, N, { mix, sched, lane, brk, dir, t0: tA, t1: tB, steps, seed, stream: STREAM.STEP, onStep });

  return {
    dim: d, N, steps, nF, B, nTraj, nShow, nTP: ti,
    frameT, dist, floor, hist, histLo, histHi, pts, trajT, traj,
    gate, gateR, gateL, gateRight0: right0,
    diverged: countDiverged(X) / d,
  };
}

/**
 * Coupling: fix x_{t0} = point and resample the remaining path M times (independent noise),
 * and run Mj pairs (x_{t0} ~ p_{t0}) to show the joint law of (x_{t0}, x_0).
 */
export function runCoupling(job) {
  const mix = makeMixture(job.dim, job.comps);
  const sched = makeSchedule(job.schedule);
  const brk = job.brk || NO_BREAK;
  const d = job.dim;
  const { t0, point, M, Mj, seed } = job;
  const out = [];
  for (const { idx, lane } of job.lanes) {
    const steps = Math.max(1, Math.round((lane.steps * t0) / sched.T));
    const X = new Float64Array(M * d);
    for (let i = 0; i < M; i++) for (let j = 0; j < d; j++) X[i * d + j] = d === 1 ? point : point[j];
    integrate(X, M, { mix, sched, lane, brk, dir: 'reverse', t0, t1: 0, steps, seed: seed ^ 0x5bd1e995, stream: STREAM.COUPLE });
    let jStart = null, jEnd = null;
    if (Mj > 0) {
      const S = new Float64Array(Mj * d);
      sampleInto(marginalAt(mix, sched, t0), S, Mj, seed, STREAM.INIT);
      jStart = Float32Array.from(S);
      integrate(S, Mj, { mix, sched, lane, brk, dir: 'reverse', t0, t1: 0, steps, seed: seed ^ 0x27d4eb2f, stream: STREAM.COUPLE });
      jEnd = Float32Array.from(S);
    }
    out.push({ idx, steps, cond: Float32Array.from(X), jStart, jEnd });
  }
  return { lanes: out };
}

/** Final distance to p_end for a single configuration (no recording). */
function finalDistance(mix, sched, lane, brk, dir, N, seed, steps, tStart) {
  const { tA, tB } = span(sched, dir, tStart);
  const X = initialCloud(mix, sched, dir, brk, N, seed, tA);
  integrate(X, N, { mix, sched, lane, brk, dir, t0: tA, t1: tB, steps, seed, stream: STREAM.STEP });
  return distance(X, N, marginalAt(mix, sched, tB));
}

/** Final distance vs number of steps, for each lane configuration (each on its own noise path). */
export function runStepSweep(job, progress) {
  const { mix, sched, brk, dir } = setup(job);
  const { N, seed, stepsList } = job;
  const lanes = job.lanes.filter(({ lane }) => laneSupports(lane, dir));
  const total = lanes.length * stepsList.length;
  let done = 0, floor = 0;
  const rows = lanes.map(({ idx, lane, schedule, tStart }) => {
    const sc = schedule ? makeSchedule(schedule) : sched;
    const values = stepsList.map((steps) => {
      const r = finalDistance(mix, sc, { ...lane, steps }, brk, dir, N, seed, steps, tStart);
      floor = r.floor;
      progress && progress(++done / total);
      return r.value;
    });
    return { idx, values };
  });
  return { stepsList, rows, floor };
}

/** Exact marginal helper used by tests. */
export function exactAt(job, t) {
  const mix = makeMixture(job.dim, job.comps);
  return marginalAt(mix, makeSchedule(job.schedule), t);
}

export { prepare };

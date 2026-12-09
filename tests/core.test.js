// Core checks. Open tests/index.html through a local server (python3 -m http.server).

import { makeMixture, prepare, score1, score2, pdf1, pdf2, posteriorMixture, marginalAt, sampleInto, mean, project, mixCdf } from '../js/core/gmm.js';
import { makeSchedule, snr, tAtSnr } from '../js/core/schedules.js';
import { integrate } from '../js/core/samplers.js';
import { tv1D, sw2D } from '../js/core/metrics.js';
import { runLane, runCoupling } from '../js/core/simulate.js';
import { STREAM } from '../js/core/rng.js';
import { laneFlux } from '../js/core/flux.js';

const results = [];
const log = (ok, name, detail = '') => results.push({ ok, name, detail });
const check = (name, cond, detail) => log(!!cond, name, detail);
const fmt = (v) => (Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(2) : v.toFixed(4));

const THREE = [{ w: 0.3, mu: -2.0, sd: 0.35 }, { w: 0.4, mu: 0.2, sd: 0.5 }, { w: 0.3, mu: 2.2, sd: 0.3 }];
const RING = Array.from({ length: 8 }, (_, k) => {
  const a = (2 * Math.PI * k) / 8;
  return { w: 1, mu: [2.5 * Math.cos(a), 2.5 * Math.sin(a)], cov: [0.0625, 0, 0.0625] };
});
const VP = { type: 'VP', betaMin: 0.1, betaMax: 20 };
const VE = { type: 'VE', sigmaMin: 0.01, sigmaMax: 5 };
const VE80 = { type: 'VE', sigmaMin: 0.01, sigmaMax: 80 };
const FM = { type: 'FM' };

function testScores() {
  const mix = makeMixture(1, THREE);
  const sched = makeSchedule(VP);
  let worst = 0;
  for (const t of [0, 0.05, 0.3, 0.7, 1]) {
    const P = marginalAt(mix, sched, t);
    for (let x = -4; x <= 4; x += 0.37) {
      const e = 1e-5;
      const fd = (Math.log(pdf1(P, x + e)) - Math.log(pdf1(P, x - e))) / (2 * e);
      worst = Math.max(worst, Math.abs(fd - score1(P, x)) / (1 + Math.abs(fd)));
    }
  }
  check('1D score = finite-difference ∇log p_t', worst < 1e-5, `max rel err ${fmt(worst)}`);

  const mix2 = makeMixture(2, [...RING.slice(0, 3), { w: 2, mu: [0.3, -0.4], cov: [0.5, 0.2, 0.3] }]);
  const P2 = marginalAt(mix2, sched, 0.2);
  const out = new Float64Array(2);
  let worst2 = 0;
  for (let x = -3; x <= 3; x += 0.53)
    for (let y = -3; y <= 3; y += 0.61) {
      const e = 1e-5;
      score2(P2, x, y, out);
      const fx = (Math.log(pdf2(P2, x + e, y)) - Math.log(pdf2(P2, x - e, y))) / (2 * e);
      const fy = (Math.log(pdf2(P2, x, y + e)) - Math.log(pdf2(P2, x, y - e))) / (2 * e);
      worst2 = Math.max(worst2, Math.abs(fx - out[0]) / (1 + Math.abs(fx)), Math.abs(fy - out[1]) / (1 + Math.abs(fy)));
    }
  check('2D score = finite-difference ∇log p_t', worst2 < 1e-5, `max rel err ${fmt(worst2)}`);
}

function testFokkerPlanck() {
  // ∂_t p = −∂_x(f p) + ½ g² ∂_xx p  with f = fcoef(t)·x
  for (const cfg of [VP, VE, FM]) {
    const mix = makeMixture(1, THREE);
    const sched = makeSchedule(cfg);
    let worst = 0, scale = 0;
    for (const t of [0.1, 0.4, 0.8]) {
      const dt = 1e-5, dx = 1e-3;
      const Pm = marginalAt(mix, sched, t - dt), Pp = marginalAt(mix, sched, t + dt), P = marginalAt(mix, sched, t);
      const fc = sched.fcoef(t), g2 = sched.g2(t);
      const span = cfg.type === 'VE' ? 12 : 5;
      for (let x = -span; x <= span; x += span / 40) {
        const lhs = (pdf1(Pp, x) - pdf1(Pm, x)) / (2 * dt);
        const p = pdf1(P, x), pl = pdf1(P, x - dx), pr = pdf1(P, x + dx);
        const dp = (pr - pl) / (2 * dx), d2p = (pr - 2 * p + pl) / (dx * dx);
        const rhs = -fc * (p + x * dp) + 0.5 * g2 * d2p;
        worst = Math.max(worst, Math.abs(lhs - rhs));
        scale = Math.max(scale, Math.abs(lhs));
      }
    }
    check(`${cfg.type}: closed-form p_t solves the Fokker–Planck equation`, worst / scale < 1e-3, `max residual / max|∂t p| = ${fmt(worst / scale)}`);
  }
}

function testPosterior() {
  const mix = makeMixture(1, THREE);
  const sched = makeSchedule(VP);
  let worst = 0;
  for (const t of [0.1, 0.4, 0.9])
    for (const y of [-2.5, -0.3, 0.8, 2.0]) {
      const a = sched.alpha(t), s2 = sched.sigma2(t);
      const post = posteriorMixture(mix, a, s2, y);
      const pm = mean(prepare(post, 1, 0))[0];
      const tweedie = (y + s2 * score1(prepare(mix, a, s2), y)) / a;
      worst = Math.max(worst, Math.abs(pm - tweedie));
    }
  check('posterior mean of p(x₀|x_t) = Tweedie (x + σ²∇log p)/α', worst < 1e-9, `max err ${fmt(worst)}`);
}

function testSingleGaussianFlow() {
  // PF-ODE for a single Gaussian is the linear quantile map between N(αμ, v_T) and N(μ, v_0)
  const mix = makeMixture(1, [{ w: 1, mu: 1.3, sd: 0.4 }]);
  const sched = makeSchedule(VP);
  const N = 200;
  const X = new Float64Array(N);
  const PT = marginalAt(mix, sched, 1);
  sampleInto(PT, X, N, 7, STREAM.INIT);
  const X0 = Float64Array.from(X);
  integrate(X, N, { mix, sched, lane: { type: 'sde', lambda: 0, solver: 'heun' }, t0: 1, t1: 0, steps: 400, seed: 1 });
  const vT = PT.v[0], mT = PT.m[0];
  let worst = 0;
  for (let i = 0; i < N; i++) worst = Math.max(worst, Math.abs(X[i] - (1.3 + Math.sqrt(0.16 / vT) * (X0[i] - mT))));
  check('single Gaussian: PF-ODE (Heun) = exact linear flow map', worst < 2e-4, `max err ${fmt(worst)}`);
}

function laneTV(job, ts) {
  const r = runLane(job);
  return ts.map((t) => {
    let best = 0;
    for (let f = 0; f < r.nF; f++) if (Math.abs(r.frameT[f] - t) < Math.abs(r.frameT[best] - t)) best = f;
    return { t: r.frameT[best], v: r.dist[best], floor: r.floor[best] };
  });
}

function testMarginals() {
  const base = { dim: 1, comps: THREE, schedule: VP, dir: 'reverse', N: 40000, seed: 3 };
  for (const lambda of [0, 1, 2]) {
    const res = laneTV({ ...base, lane: { type: 'sde', lambda, solver: 'em', steps: 1000 } }, [0.6, 0.3, 0]);
    const ok = res.every((r) => r.v < 1.6 * r.floor);
    check(`VP λ=${lambda} (EM, 1000 steps, N=40k): histograms match p_t at t=0.6, 0.3, 0`, ok,
      res.map((r) => `t=${r.t.toFixed(2)} TV ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  }
  for (const lambda of [0, 1]) {
    const res = laneTV({ ...base, schedule: VE, N: 20000, lane: { type: 'sde', lambda, solver: 'heun', steps: 500 } }, [0.5, 0]);
    check(`VE λ=${lambda} (Heun, 500 steps): marginals match`, res.every((r) => r.v < 1.6 * r.floor),
      res.map((r) => `t=${r.t.toFixed(2)} TV ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  }
  const ex = laneTV({ ...base, N: 20000, lane: { type: 'exact', eta: 1, steps: 8 } }, [0.5, 0]);
  check('exact transitions, only 8 steps: still exact', ex.every((r) => r.v < 1.6 * r.floor),
    ex.map((r) => `t=${r.t.toFixed(2)} TV ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  for (const eta of [0, 1]) {
    const dd = laneTV({ ...base, N: 20000, lane: { type: 'ddim', eta, steps: 200 } }, [0]);
    check(`DDIM η=${eta}, 200 steps: final histogram matches p_0`, dd[0].v < 1.8 * dd[0].floor, `TV ${fmt(dd[0].v)} (floor ${fmt(dd[0].floor)})`);
  }
  for (const lambda of [0, 1, 2]) {
    const fw = laneTV({ ...base, N: 20000, dir: 'forward', lane: { type: 'sde', lambda, solver: 'heun', steps: 500 } }, [0.5, 1]);
    check(`forward family λ=${lambda}: marginals match`, fw.every((r) => r.v < 1.6 * r.floor),
      fw.map((r) => `t=${r.t.toFixed(2)} TV ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  }
  const br = laneTV({ ...base, N: 20000, brk: { dropCorrection: true, scoreErr: { on: false }, prior: { on: false } }, lane: { type: 'sde', lambda: 2, solver: 'em', steps: 500 } }, [0]);
  check('break-it: dropping the correction drift leaves p_t', br[0].v > 5 * br[0].floor, `TV ${fmt(br[0].v)} (floor ${fmt(br[0].floor)})`);
}

function test2D() {
  const base = { dim: 2, comps: RING, schedule: VP, dir: 'reverse', N: 10000, seed: 5 };
  for (const lambda of [0, 1, 2]) {
    const res = laneTV({ ...base, lane: { type: 'sde', lambda, solver: 'heun', steps: 400 } }, [0.5, 0]);
    check(`2D ring λ=${lambda}: sliced-W1 at noise floor`, res.every((r) => r.v < 1.6 * r.floor),
      res.map((r) => `t=${r.t.toFixed(2)} SW ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  }
}

function testCoupling() {
  const job = { dim: 1, comps: THREE, schedule: VP, t0: 0.4, point: 0.3, M: 3000, Mj: 0, seed: 9,
    lanes: [{ idx: 0, lane: { type: 'sde', lambda: 0, solver: 'heun', steps: 500 } }, { idx: 1, lane: { type: 'sde', lambda: 1, solver: 'em', steps: 1000 } }] };
  const r = runCoupling(job);
  const ode = r.lanes[0].cond;
  const spread = Math.max(...ode) - Math.min(...ode);
  check('coupling: PF-ODE maps a fixed x_t0 to one x₀', spread < 1e-9, `spread ${fmt(spread)}`);
  const mix = makeMixture(1, THREE);
  const sched = makeSchedule(VP);
  const post = prepare(posteriorMixture(mix, sched.alpha(0.4), sched.sigma2(0.4), 0.3), 1, 0);
  const sde = Float64Array.from(r.lanes[1].cond);
  const tv = tv1D(sde, sde.length, post, 60);
  check('coupling: λ=1 reproduces the exact posterior p(x₀ | x_t0)', tv.value < 1.8 * tv.floor, `TV ${fmt(tv.value)} (floor ${fmt(tv.floor)})`);
}

function testPaths() {
  // DDPM (VP), NCSN (VE) and flow-matching (linear) paths: one PF-ODE in (x/α, σ/α)
  const mix = makeMixture(1, THREE);
  const S = [VP, VE80, FM].map(makeSchedule);
  let inv = 0;
  for (const sc of S) for (const v of [0.05, 0.7, 3, 40]) inv = Math.max(inv, Math.abs(snr(sc, tAtSnr(sc, v)) / v - 1));
  check('σ/α ↔ t inversion on VP, VE and the linear path', inv < 1e-9, `max rel err ${fmt(inv)}`);

  const sTop = Math.min(...S.map((sc) => snr(sc, 1)));
  const N = 2000;
  const ends = S.map((sched) => {
    const t0 = tAtSnr(sched, sTop);
    const X = new Float64Array(N);
    sampleInto(marginalAt(mix, sched, t0), X, N, 4, STREAM.INIT);
    integrate(X, N, { mix, sched, lane: { type: 'sde', lambda: 0, solver: 'heun' }, t0, t1: 0, steps: 500, seed: 4 });
    return X;
  });
  let worst = 0;
  for (let i = 0; i < N; i++) worst = Math.max(worst, Math.abs(ends[0][i] - ends[1][i]), Math.abs(ends[0][i] - ends[2][i]));
  check(`PF-ODEs of VP, VE and the linear path started at σ/α = ${sTop.toFixed(0)}: the same map to x₀`, worst < 0.01, `max |Δx₀| over ${N} particles ${fmt(worst)}`);

  // on the linear path one Euler step of the PF-ODE is exactly one DDIM (η = 0) step
  const sched = S[2];
  const A = new Float64Array(N), B = new Float64Array(N);
  sampleInto(marginalAt(mix, sched, 0.7), A, N, 6, STREAM.INIT);
  B.set(A);
  integrate(A, N, { mix, sched, lane: { type: 'sde', lambda: 0, solver: 'em' }, t0: 0.7, t1: 0.55, steps: 1, seed: 6 });
  integrate(B, N, { mix, sched, lane: { type: 'ddim', eta: 0 }, t0: 0.7, t1: 0.55, steps: 1, seed: 6 });
  let d = 0;
  for (let i = 0; i < N; i++) d = Math.max(d, Math.abs(A[i] - B[i]));
  check('linear path: an Euler step of the flow-matching ODE = a DDIM step', d < 1e-9, `max diff ${fmt(d)}`);

  const base = { dim: 1, comps: THREE, dir: 'reverse', N: 20000, seed: 3 };
  const fm = laneTV({ ...base, schedule: FM, lane: { type: 'sde', lambda: 1, solver: 'em', steps: 500 } }, [0.5, 0]);
  check('linear path, λ=1 (EM, 500 steps): marginals match', fm.every((r) => r.v < 1.6 * r.floor),
    fm.map((r) => `t=${r.t.toFixed(2)} TV ${fmt(r.v)} (floor ${fmt(r.floor)})`).join(', '));
  const r = runLane({ ...base, schedule: VE80, lane: { type: 'als', steps: 1000, K: 100, eps: 0.2 } });
  let worstF = 0;
  for (let f = 0; f < r.nF; f++) worstF = Math.max(worstF, r.dist[f] / r.floor[f]);
  const fin = r.dist[r.nF - 1] / r.floor[r.nF - 1];
  check('annealed Langevin (VE, 10 levels × 100 steps): close to p₀ at the end, but not on p_t in between',
    fin < 2 && worstF > 4, `final TV / floor ${fin.toFixed(2)}, worst TV / floor along the way ${worstF.toFixed(1)}`);
}

function testFlux() {
  // drift flux + noise flux = the flux p_t needs, for every λ (sampling and noising); broken lanes differ
  const mix = makeMixture(1, THREE);
  const sched = makeSchedule(VP);
  const xs = Float64Array.from({ length: 81 }, (_, i) => -4 + (8 * i) / 80);
  let worst = 0, spread = 0;
  for (const dir of ['reverse', 'forward'])
    for (const t of [0.02, 0.2, 0.6, 0.95])
      for (const lambda of [0, 1, 2]) {
        const F = laneFlux(mix, sched, t, xs, { type: 'sde', lambda }, dir);
        let m = 0, md = 0;
        for (let i = 0; i < xs.length; i++) { m = Math.max(m, Math.abs(F.exact[i])); md = Math.max(md, Math.abs(F.drift[i] - F.exact[i])); }
        for (let i = 0; i < xs.length; i++) worst = Math.max(worst, Math.abs(F.total[i] - F.exact[i]) / m);
        if (lambda === 2) spread = Math.max(spread, md / m);
      }
  check('flux: drift part + noise part = the same total for λ = 0, 1, 2', worst < 1e-10 && spread > 1, `max |total − exact| / max|exact| ${fmt(worst)}; the λ=2 drift part alone is off by up to ${spread.toFixed(1)}×`);
  const brk = { dropCorrection: true, scoreErr: { on: false }, prior: { on: false } };
  const Fb = laneFlux(mix, sched, 0.3, xs, { type: 'sde', lambda: 1 }, 'reverse', brk);
  let dev = 0, m = 0;
  for (let i = 0; i < xs.length; i++) { dev = Math.max(dev, Math.abs(Fb.total[i] - Fb.exact[i])); m = Math.max(m, Math.abs(Fb.exact[i])); }
  check('flux: dropping the correction changes the total flux', dev > 0.3 * m, `max deviation / max|exact| ${(dev / m).toFixed(2)}`);

  // gate counter: gross crossings depend on λ, the net count is the change of P(x > gate)
  const gate = 1.7, N = 20000;
  const pr = (t) => { const p = project(marginalAt(mix, sched, t), 1, 0); return 1 - mixCdf(p.K, p.w, p.m, p.sd, gate); };
  const ex = N * (pr(0) - pr(1)), sd = Math.sqrt(N * (pr(0) * (1 - pr(0)) + pr(1) * (1 - pr(1))));
  const runs = [0, 2].map((lambda) => {
    const r = runLane({ dim: 1, comps: THREE, schedule: VP, dir: 'reverse', N, seed: 2, nTraj: 2, nShow: 10, gate, lane: { type: 'sde', lambda, solver: 'em', steps: 500 } });
    const f = r.nF - 1;
    return { R: r.gateR[f], L: r.gateL[f] };
  });
  const ok = runs.every((q) => Math.abs(q.R - q.L - ex) < 4 * sd) && runs[1].R + runs[1].L > 10 * (runs[0].R + runs[0].L);
  check('gate counter: the net crossing count matches the exact flux for λ = 0 and 2; λ = 2 crosses far more often', ok,
    runs.map((q, k) => `λ=${[0, 2][k]}: → ${q.R} ← ${q.L} net ${q.R - q.L}`).join('; ') + ` (exact ${ex.toFixed(0)} ± ${sd.toFixed(0)})`);
}

function testDeterminism() {
  const job = { dim: 1, comps: THREE, schedule: VP, dir: 'reverse', N: 500, seed: 11 };
  const a = runLane({ ...job, lane: { type: 'sde', lambda: 0, solver: 'em', steps: 50 } });
  const b = runLane({ ...job, lane: { type: 'sde', lambda: 2, solver: 'heun', steps: 80 } });
  check('common random numbers: every lane starts from the same x_T', a.traj.subarray(0, 30).every((v, i) => v === b.traj[i]));
}

const t0 = performance.now();
for (const fn of [testScores, testFokkerPlanck, testPosterior, testSingleGaussianFlow, testFlux, testDeterminism, testCoupling, testMarginals, test2D, testPaths]) {
  try { fn(); } catch (e) { log(false, fn.name, String(e && e.stack || e)); }
}
const failed = results.filter((r) => !r.ok).length;
const lines = results.map((r) => `${r.ok ? 'PASS' : 'FAIL'}  ${r.name}${r.detail ? '\n      ' + r.detail : ''}`);
lines.push(`\n${results.length - failed}/${results.length} passed in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
document.getElementById('out').textContent = lines.join('\n');
document.title = failed ? `FAIL ${failed}` : 'PASS';

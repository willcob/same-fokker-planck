// Particle integrators.
//
// Lane types
//   'sde'   : continuous-time marginal-preserving family, λ ≥ 0
//               reverse  dx = [f − (1+λ²)/2 · g² ∇log p_t] dt + λ g dw̄    (t: T → 0)
//               forward  dx = [f − (1−λ²)/2 · g² ∇log p_t] dt + λ g dw     (t: 0 → T)
//             λ = 0: probability-flow ODE, λ = 1: Anderson's reverse SDE / forward SDE.
//             Solvers: Euler–Maruyama ('em') or stochastic Heun ('heun', additive noise).
//   'ddim'  : discrete DDIM-η update with the exact score (reverse only).
//   'exact' : DDIM-η update with x̂_0 replaced by an exact draw from p(x_0 | x_t);
//             reproduces p_s exactly for any step size (reverse only).
//   'als'   : annealed Langevin dynamics (NCSN, Song & Ermon 2019; reverse only). The steps are split
//             into L = steps / K noise levels t_1 > … > t_L = 0; at level i it runs about K steps of
//             x ← x + (h_i/2) ∇log p_{t_i}(x) + √h_i z  with  h_i = ε σ̂_i²,  σ̂_i² = σ²(t_i) + α²(t_i)·0.01²
//             (NCSN's rule h_i ∝ σ_i²; for VE, σ̂_i is exactly NCSN's σ_i). It targets p_{t_i} at each
//             level but is not a discretization of any reverse-time equation in between.
//
// Break-it options (brk)
//   dropCorrection : use coefficient 1/2 instead of (1±λ²)/2, i.e. keep the extra noise
//                    but drop the drift term λ²/2 g² ∇log p_t that cancels it.
//   scoreErr       : {on, kind: 'scale' | 'field', delta, window: 'all' | 'early'}
//   prior          : {on, scale}  (handled by the caller when drawing x_T)

import { prepare, score1, score2, resp1, resp2, posteriorKernel } from './gmm.js';
import { key, uniform, gauss1, gauss2, STREAM } from './rng.js';

export const NO_BREAK = Object.freeze({
  dropCorrection: false,
  scoreErr: { on: false, kind: 'field', delta: 0, window: 'all' },
  prior: { on: false, scale: 1 },
});

/** Score-error descriptor at time t: kind 0 none, 1 scale by (1+δ), 2 add smooth field. */
export function errAt(brk, sched, t, s2) {
  const se = brk.scoreErr;
  if (!se || !se.on || !se.delta) return { kind: 0, f: 0 };
  if (se.window === 'early' && t <= 0.5 * sched.T) return { kind: 0, f: 0 };
  if (se.kind === 'scale') return { kind: 1, f: 1 + se.delta };
  return { kind: 2, f: se.delta / Math.sqrt(s2 + 0.05) };
}

export function scoreE1(P, x, E) {
  const s = score1(P, x);
  if (E.kind === 1) return s * E.f;
  if (E.kind === 2) return s + E.f * Math.sin(2 * x + 0.5);
  return s;
}

function scoreE2(P, x, y, E, out) {
  score2(P, x, y, out);
  if (E.kind === 1) { out[0] *= E.f; out[1] *= E.f; }
  else if (E.kind === 2) { out[0] += E.f * Math.sin(2 * y + 0.5); out[1] += E.f * Math.sin(2 * x - 0.3); }
}

const ALS_FLOOR2 = 1e-4; // σ_min² of the last noise level (NCSN: σ_L = 0.01)

/** Number of noise levels of an annealed-Langevin lane. */
export const alsLevels = (lane, steps) => Math.max(1, Math.round(steps / Math.max(1, lane.K ?? 100)));

/**
 * Annealed Langevin has no continuous-time marginal: at level i it samples toward p_{t_i}. This is the
 * time whose p_t the cloud is aiming at when the run (t0 → t1, `steps` steps) has reached time t:
 * t0 before the first step, then the target t_i of the level the last step belonged to.
 */
export function alsTargetTime(lane, steps, t0, t1, t) {
  const L = alsLevels(lane, steps);
  const k = Math.min(steps, Math.round(((t - t0) / (t1 - t0)) * steps)); // steps done by time t
  if (!(k > 0)) return t0;
  const lev = Math.min(L, Math.floor(((k - 1) * L) / steps) + 1);
  return t0 + ((t1 - t0) * lev) / L;
}

/** Is this lane defined for the given direction? */
export function laneSupports(lane, dir) {
  return dir === 'reverse' || lane.type === 'sde';
}

/**
 * Integrate n particles X (Float64Array, n × dim) on a uniform grid from t0 to t1.
 * o: {mix, sched, lane, brk, dir, t0, t1, steps, seed, stream, onStep(j, t, X)}
 */
export function integrate(X, n, o) {
  const { mix, sched, lane, steps, seed } = o;
  const brk = o.brk || NO_BREAK;
  const dir = o.dir || 'reverse';
  const stream = o.stream ?? STREAM.STEP;
  const { t0, t1, onStep } = o;
  const d = mix.dim;
  const h = Math.abs(t1 - t0) / steps;
  const sgn = t1 < t0 ? -1 : 1;
  const type = lane.type;
  const lam = type === 'sde' ? lane.lambda : 0;
  const eta = lane.eta ?? 0;
  const heun = type === 'sde' && lane.solver === 'heun';
  const c = brk.dropCorrection ? 0.5 : dir === 'reverse' ? (1 + lam * lam) / 2 : (1 - lam * lam) / 2;
  const sc = new Float64Array(2), sc2 = new Float64Array(2), z = new Float64Array(2), zp = new Float64Array(2);

  if (onStep) onStep(0, t0, X);
  for (let j = 0; j < steps; j++) {
    const t = t0 + sgn * h * j;
    const tn = j === steps - 1 ? t1 : t0 + sgn * h * (j + 1);
    const at = sched.alpha(t), s2t = sched.sigma2(t);
    const P = prepare(mix, at, s2t);

    if (type === 'sde') {
      const fc = sched.fcoef(t), g2 = sched.g2(t);
      const nsd = lam * Math.sqrt(g2 * h);
      const Et = errAt(brk, sched, t, s2t);
      let Pn = null, fcn = 0, g2n = 0, En = null;
      if (heun) {
        const s2n = sched.sigma2(tn);
        Pn = prepare(mix, sched.alpha(tn), s2n);
        fcn = sched.fcoef(tn); g2n = sched.g2(tn);
        En = errAt(brk, sched, tn, s2n);
      }
      const sh = sgn * h;
      if (d === 1) {
        for (let i = 0; i < n; i++) {
          const x = X[i];
          const b1 = fc * x - c * g2 * scoreE1(P, x, Et);
          const xi = nsd > 0 ? nsd * gauss1(key(seed, stream, i, j)) : 0;
          if (!heun) {
            X[i] = x + sh * b1 + xi;
          } else {
            const xt = x + sh * b1 + xi;
            const b2 = fcn * xt - c * g2n * scoreE1(Pn, xt, En);
            X[i] = x + 0.5 * sh * (b1 + b2) + xi;
          }
        }
      } else {
        for (let i = 0; i < n; i++) {
          const x = X[2 * i], y = X[2 * i + 1];
          scoreE2(P, x, y, Et, sc);
          const bx = fc * x - c * g2 * sc[0], by = fc * y - c * g2 * sc[1];
          let xi0 = 0, xi1 = 0;
          if (nsd > 0) { gauss2(key(seed, stream, i, j), z); xi0 = nsd * z[0]; xi1 = nsd * z[1]; }
          if (!heun) {
            X[2 * i] = x + sh * bx + xi0;
            X[2 * i + 1] = y + sh * by + xi1;
          } else {
            const xt = x + sh * bx + xi0, yt = y + sh * by + xi1;
            scoreE2(Pn, xt, yt, En, sc2);
            X[2 * i] = x + 0.5 * sh * (bx + fcn * xt - c * g2n * sc2[0]) + xi0;
            X[2 * i + 1] = y + 0.5 * sh * (by + fcn * yt - c * g2n * sc2[1]) + xi1;
          }
        }
      }
    } else if (type === 'als') {
      // annealed Langevin: the current level's target time (the end of this level's share of the grid)
      const L = alsLevels(lane, steps);
      const lev = Math.min(L, Math.floor((j * L) / steps) + 1);
      const ti = t0 + (t1 - t0) * (lev / L);
      const ai = sched.alpha(ti), s2i = sched.sigma2(ti);
      const Pi = prepare(mix, ai, s2i);
      const hh = (lane.eps ?? 0.2) * (s2i + ai * ai * ALS_FLOOR2);
      const half = 0.5 * hh, nsd = Math.sqrt(hh);
      const Ei = errAt(brk, sched, ti, s2i);
      if (d === 1) {
        for (let i = 0; i < n; i++) {
          const x = X[i];
          X[i] = x + half * scoreE1(Pi, x, Ei) + nsd * gauss1(key(seed, stream, i, j));
        }
      } else {
        for (let i = 0; i < n; i++) {
          const x = X[2 * i], y = X[2 * i + 1];
          scoreE2(Pi, x, y, Ei, sc);
          gauss2(key(seed, stream, i, j), z);
          X[2 * i] = x + half * sc[0] + nsd * z[0];
          X[2 * i + 1] = y + half * sc[1] + nsd * z[1];
        }
      }
    } else {
      // DDIM-η family:  x_s = α_s x̂_0 + sqrt(σ_s² − c²) ε̂ + c z
      const as = sched.alpha(tn), s2s = sched.sigma2(tn);
      let c2 = eta * eta * s2s * (1 - (at * at * s2s) / (as * as * s2t));
      c2 = Math.min(Math.max(c2, 0), s2s);
      const dc = Math.sqrt(s2s - c2), nz = Math.sqrt(c2), st = Math.sqrt(s2t);
      if (type === 'ddim') {
        const Et = errAt(brk, sched, t, s2t);
        if (d === 1) {
          for (let i = 0; i < n; i++) {
            const x = X[i];
            const s = scoreE1(P, x, Et);
            const x0 = (x + s2t * s) / at;
            X[i] = as * x0 - dc * st * s + (nz > 0 ? nz * gauss1(key(seed, stream, i, j)) : 0);
          }
        } else {
          for (let i = 0; i < n; i++) {
            const x = X[2 * i], y = X[2 * i + 1];
            scoreE2(P, x, y, Et, sc);
            let n0 = 0, n1 = 0;
            if (nz > 0) { gauss2(key(seed, stream, i, j), z); n0 = nz * z[0]; n1 = nz * z[1]; }
            X[2 * i] = (as / at) * (x + s2t * sc[0]) - dc * st * sc[0] + n0;
            X[2 * i + 1] = (as / at) * (y + s2t * sc[1]) - dc * st * sc[1] + n1;
          }
        }
      } else {
        // exact transitions: x_0 ~ p(x_0 | x_t) drawn exactly, then the DDIM-η kernel
        const ker = posteriorKernel(mix, at, s2t);
        const K = mix.K;
        for (let i = 0; i < n; i++) {
          const hp = key(seed, STREAM.POST, i, j);
          const u = uniform(hp, 0x1b873593);
          if (d === 1) {
            const x = X[i];
            resp1(P, x);
            let k = 0, acc = P.L[0];
            while (u > acc && k < K - 1) acc += P.L[++k];
            const x0 = ker.A[k] + ker.B[k] * x + ker.sd[k] * gauss1(hp);
            const eps = (x - at * x0) / st;
            X[i] = as * x0 + dc * eps + (nz > 0 ? nz * gauss1(key(seed, stream, i, j)) : 0);
          } else {
            const x = X[2 * i], y = X[2 * i + 1];
            resp2(P, x, y);
            let k = 0, acc = P.L[0];
            while (u > acc && k < K - 1) acc += P.L[++k];
            gauss2(hp, zp);
            const b0 = ker.B[3 * k], b1 = ker.B[3 * k + 1], b2 = ker.B[3 * k + 2];
            const l11 = ker.chol[3 * k], l21 = ker.chol[3 * k + 1], l22 = ker.chol[3 * k + 2];
            const x0 = ker.A[2 * k] + b0 * x + b1 * y + l11 * zp[0];
            const y0 = ker.A[2 * k + 1] + b1 * x + b2 * y + l21 * zp[0] + l22 * zp[1];
            let n0 = 0, n1 = 0;
            if (nz > 0) { gauss2(key(seed, stream, i, j), z); n0 = nz * z[0]; n1 = nz * z[1]; }
            X[2 * i] = as * x0 + (dc * (x - at * x0)) / st + n0;
            X[2 * i + 1] = as * y0 + (dc * (y - at * y0)) / st + n1;
          }
        }
      }
    }
    if (onStep) onStep(j + 1, tn, X);
  }
}

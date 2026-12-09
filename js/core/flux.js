// Probability flux of a λ-family lane, evaluated on the exact marginal p_t (1D).
//
// Every member moves probability by the continuity equation  ∂p/∂s = −∂_x J,  where s is the
// sampler's own clock (s = T − t when sampling, s = t when noising). J has a part carried by the
// drift and a part carried by the noise:
//   sampling:  J_drift = (−f + c g² ∂_x log p_t) p_t,   c = (1+λ²)/2
//   noising:   J_drift = ( f − c g² ∂_x log p_t) p_t,   c = (1−λ²)/2
//   both:      J_diff  = −λ²/2 · g² ∂_x p_t
// Because ∂_x p_t = p_t ∂_x log p_t the two λ-terms cancel, and the total is
//   J = ∓(f p_t − ½ g² ∂_x p_t)   for every λ: one Fokker–Planck equation.
// Break-it options enter exactly as in the sampler (coefficient ½ when the correction is dropped,
// the perturbed score in the drift), so a broken lane's total no longer equals `exact`.

import { prepare, pdf1, score1 } from './gmm.js';
import { NO_BREAK, errAt, scoreE1 } from './samplers.js';

/**
 * Fluxes at the points xs (all Float64Array of xs.length):
 *   drift, diff: the lane's drift and noise parts;  total = drift + diff;
 *   exact: the flux that p_t itself needs (the same for every λ).
 * Only meaningful for lane.type === 'sde'.
 */
export function laneFlux(mix, sched, t, xs, lane, dir = 'reverse', brk = NO_BREAK) {
  const P = prepare(mix, sched.alpha(t), sched.sigma2(t));
  const fc = sched.fcoef(t), g2 = sched.g2(t);
  const lam = lane.type === 'sde' ? lane.lambda : 0;
  const rev = dir === 'reverse';
  const c = brk.dropCorrection ? 0.5 : rev ? (1 + lam * lam) / 2 : (1 - lam * lam) / 2;
  const sg = rev ? -1 : 1;
  const E = errAt(brk, sched, t, sched.sigma2(t));
  const n = xs.length;
  const drift = new Float64Array(n), diff = new Float64Array(n), total = new Float64Array(n), exact = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    const p = pdf1(P, x);
    const s = score1(P, x);
    const sd = E.kind ? scoreE1(P, x, E) : s; // the score the sampler actually uses
    drift[i] = sg * (fc * x - c * g2 * sd) * p;
    diff[i] = -0.5 * lam * lam * g2 * s * p;
    total[i] = drift[i] + diff[i];
    exact[i] = sg * (fc * x - 0.5 * g2 * s) * p;
  }
  return { drift, diff, total, exact };
}

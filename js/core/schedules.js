// Forward noising paths  x_t = α_t x_0 + σ_t ε.
//
//   VP (DDPM, score-SDE VP):   α_t² + σ_t² = 1, β(t) linear
//   VE (NCSN):                 α_t = 1, σ(t) = σ_min (σ_max/σ_min)^t
//   FM (flow matching / rectified flow, linear path):  α_t = 1 − s, σ_t = s with s = 0.99 t
//
// All are linear SDEs  dx = f(t) x dt + g(t) dw, so we expose the drift
// coefficient fcoef(t) (f(x,t) = fcoef(t)·x) and the squared diffusion g2(t).
// alpha, sigma2, fcoef and g2 are mutually consistent:
//   d/dt log α_t = fcoef(t),   d/dt σ_t² = 2 fcoef(t) σ_t² + g2(t).
//
// The noise-to-signal ratio σ̃_t = σ_t/α_t is what the paths have in common: x_t/α_t = x_0 + σ̃_t ε
// for every path, so they differ only in how fast they move through σ̃ and in the scale α_t.

export const SCHEDULE_DEFAULTS = Object.freeze({
  betaMin: 0.1, betaMax: 20,     // VP (Song et al. 2021)
  sigmaMin: 0.01, sigmaMax: 5,   // VE
});

// The linear path is stopped at s = 0.99 (σ̃ = 99): at s = 1 the SDE coefficients f and g² blow up.
export const FM_SMAX = 0.99;

export const PATH_LABEL = Object.freeze({ VP: 'VP (DDPM)', VE: 'VE (NCSN)', FM: 'Linear (FM)' });

export function makeSchedule(cfg = {}) {
  const c = { ...SCHEDULE_DEFAULTS, ...cfg };
  if (c.type === 'VE') return makeVE(c.sigmaMin, c.sigmaMax);
  if (c.type === 'FM') return makeFM(FM_SMAX);
  return makeVP(c.betaMin, c.betaMax);
}

/** Noise-to-signal ratio σ_t / α_t. */
export const snr = (sched, t) => Math.sqrt(sched.sigma2(t)) / sched.alpha(t);

/** The time at which σ_t/α_t = s (σ̃ increases with t on every path); T if s is beyond the path's end. */
export function tAtSnr(sched, s) {
  if (s >= snr(sched, sched.T)) return sched.T;
  if (s <= 0) return 0;
  let lo = 0, hi = sched.T;
  for (let k = 0; k < 60; k++) {
    const mid = 0.5 * (lo + hi);
    if (snr(sched, mid) < s) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function makeVP(b0, b1) {
  const beta = (t) => b0 + t * (b1 - b0);
  const B = (t) => b0 * t + 0.5 * (b1 - b0) * t * t; // ∫_0^t β
  return {
    type: 'VP',
    T: 1,
    alpha: (t) => Math.exp(-0.5 * B(t)),
    sigma2: (t) => -Math.expm1(-B(t)),
    fcoef: (t) => -0.5 * beta(t),
    g2: (t) => beta(t),
  };
}

function makeVE(smin, smax) {
  const L = Math.log(smax / smin);
  const s2min = smin * smin;
  return {
    type: 'VE',
    T: 1,
    alpha: () => 1,
    // noise added on top of the data: σ(t)² − σ(0)²,  σ(t) = σ_min (σ_max/σ_min)^t
    sigma2: (t) => s2min * Math.expm1(2 * L * t),
    fcoef: () => 0,
    g2: (t) => 2 * L * s2min * Math.exp(2 * L * t),
  };
}

function makeFM(k) {
  return {
    type: 'FM',
    T: 1,
    alpha: (t) => 1 - k * t,
    sigma2: (t) => (k * t) * (k * t),
    fcoef: (t) => -k / (1 - k * t),
    g2: (t) => (2 * k * k * t) / (1 - k * t),
  };
}

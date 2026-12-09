// Distances between a particle cloud and the exact marginal p_t.
//
// 1D: total variation on a histogram,  TV = ½ Σ_b |n_b/N − P_b|,  P_b exact (mixture CDF).
// 2D: sliced Wasserstein-1 over L fixed directions; every projection of p_t is a 1D
//     mixture, so its CDF is exact and W1 = ∫ |F̂_N − F| du needs no reference sample.
// Both come with the Monte-Carlo noise floor: the value expected from N exact samples.

import { project, projRange, mixCdf } from './gmm.js';

export const BINS_1D = 100;
const SW_DIRS = 12;
const SW_BINS = 96;

/**
 * 1D histogram + TV. Writes bin probabilities to hist[off .. off+B) when hist is given.
 * Particles outside [lo, hi] (or non-finite) count as one extra "outside" bin.
 */
export function tv1D(X, n, P, B = BINS_1D, hist = null, off = 0, stride = 1, offset = 0) {
  const pr = project(P, 1, 0);
  const [lo, hi] = projRange(pr);
  const dx = (hi - lo) / B;
  const cnt = new Float64Array(B);
  let out = 0;
  for (let i = 0; i < n; i++) {
    const b = Math.floor((X[i * stride + offset] - lo) / dx);
    if (b >= 0 && b < B) cnt[b]++; else out++;
  }
  let Fprev = mixCdf(pr.K, pr.w, pr.m, pr.sd, lo);
  const Flo = Fprev;
  let tv = 0, floor = 0;
  for (let b = 0; b < B; b++) {
    const F = mixCdf(pr.K, pr.w, pr.m, pr.sd, lo + (b + 1) * dx);
    const pb = Math.max(F - Fprev, 0);
    Fprev = F;
    const q = cnt[b] / n;
    tv += Math.abs(q - pb);
    floor += Math.sqrt((pb * (1 - pb)) / (2 * Math.PI * n));
    if (hist) hist[off + b] = q;
  }
  tv += Math.abs(out / n - (Flo + 1 - Fprev));
  return { value: 0.5 * tv, floor, lo, hi };
}

/** Sliced W1 between particles (n × 2) and P. */
export function sw2D(X, n, P, L = SW_DIRS, G = SW_BINS) {
  const cnt = new Float64Array(G);
  let sw = 0, floor = 0;
  const k2 = 2 / (Math.PI * n);
  for (let l = 0; l < L; l++) {
    const th = (Math.PI * l) / L;
    const c = Math.cos(th), s = Math.sin(th);
    const pr = project(P, c, s);
    const [lo, hi] = projRange(pr);
    const du = (hi - lo) / G;
    cnt.fill(0);
    let below = 0;
    for (let i = 0; i < n; i++) {
      const b = Math.floor((c * X[2 * i] + s * X[2 * i + 1] - lo) / du);
      if (b < 0) below++;
      else if (b < G) cnt[b]++;
    }
    let cum = below;
    let F = mixCdf(pr.K, pr.w, pr.m, pr.sd, lo);
    let prevA = Math.abs(cum / n - F);
    let prevF = Math.sqrt(k2 * F * (1 - F));
    let w1 = 0, fl = 0;
    for (let b = 0; b < G; b++) {
      cum += cnt[b];
      F = mixCdf(pr.K, pr.w, pr.m, pr.sd, lo + (b + 1) * du);
      const a = Math.abs(cum / n - F);
      const f = Math.sqrt(k2 * F * (1 - F));
      w1 += 0.5 * (prevA + a) * du;
      fl += 0.5 * (prevF + f) * du;
      prevA = a; prevF = f;
    }
    sw += w1; floor += fl;
  }
  return { value: sw / L, floor: floor / L };
}

/** The headline distance for a cloud: TV in 1D, sliced W1 in 2D. */
export function distance(X, n, P) {
  return P.dim === 1 ? tv1D(X, n, P) : sw2D(X, n, P);
}

export function metricName(dim) {
  return dim === 1 ? 'TV' : 'SW₁';
}

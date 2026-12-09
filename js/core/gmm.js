// Gaussian mixtures in 1D and 2D, in closed form.
//
// If x_0 ~ Σ_k π_k N(μ_k, Σ_k) and x_t = α x_0 + σ ε, then
//   p_t = Σ_k π_k N(α μ_k, α² Σ_k + σ² I),
// so the density, the score ∇log p_t, the posterior p(x_0 | x_t) and the CDF of any
// 1D projection are all exact. Nothing here is learned.

import { key, uniform, gauss2 } from './rng.js';

const LOG2PI = Math.log(2 * Math.PI);

/**
 * Normalized mixture from UI components.
 * dim 1: {w, mu, sd}     dim 2: {w, mu: [x, y], cov: [a, b, c]}  (Σ = [[a, b], [b, c]])
 */
export function makeMixture(dim, comps) {
  const K = comps.length;
  const w = new Float64Array(K);
  const mu = new Float64Array(K * dim);
  const cov = new Float64Array(K * (dim === 1 ? 1 : 3));
  let W = 0;
  for (const c of comps) W += Math.max(c.w, 1e-9);
  comps.forEach((c, k) => {
    w[k] = Math.max(c.w, 1e-9) / W;
    if (dim === 1) {
      mu[k] = c.mu;
      cov[k] = c.sd * c.sd;
    } else {
      mu[2 * k] = c.mu[0];
      mu[2 * k + 1] = c.mu[1];
      cov[3 * k] = c.cov[0];
      cov[3 * k + 1] = c.cov[1];
      cov[3 * k + 2] = c.cov[2];
    }
  });
  return { dim, K, w, mu, cov };
}

/** Law of a·x_0 + sqrt(s2)·ε for x_0 ~ mix, with precomputed constants for fast evaluation. */
export function prepare(mix, a, s2) {
  const { dim, K, w, mu, cov } = mix;
  const m = new Float64Array(K * dim);
  const lc = new Float64Array(K);
  const L = new Float64Array(K);
  if (dim === 1) {
    const v = new Float64Array(K);
    const prec = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      m[k] = a * mu[k];
      v[k] = a * a * cov[k] + s2;
      prec[k] = 1 / v[k];
      lc[k] = Math.log(w[k]) - 0.5 * (LOG2PI + Math.log(v[k]));
    }
    return { dim, K, w, a, s2, m, v, prec, lc, L };
  }
  const C = new Float64Array(3 * K);
  const P = new Float64Array(3 * K);
  const chol = new Float64Array(3 * K);
  const a2 = a * a;
  for (let k = 0; k < K; k++) {
    m[2 * k] = a * mu[2 * k];
    m[2 * k + 1] = a * mu[2 * k + 1];
    const ca = a2 * cov[3 * k] + s2;
    const cb = a2 * cov[3 * k + 1];
    const cc = a2 * cov[3 * k + 2] + s2;
    const det = ca * cc - cb * cb;
    C[3 * k] = ca; C[3 * k + 1] = cb; C[3 * k + 2] = cc;
    P[3 * k] = cc / det; P[3 * k + 1] = -cb / det; P[3 * k + 2] = ca / det;
    lc[k] = Math.log(w[k]) - LOG2PI - 0.5 * Math.log(det);
    const l11 = Math.sqrt(ca);
    const l21 = cb / l11;
    chol[3 * k] = l11; chol[3 * k + 1] = l21; chol[3 * k + 2] = Math.sqrt(Math.max(cc - l21 * l21, 0));
  }
  return { dim, K, w, a, s2, m, C, P, chol, lc, L };
}

export const marginalAt = (mix, sched, t) => prepare(mix, sched.alpha(t), sched.sigma2(t));

// ---------------------------------------------------------------- score / density

/** ∇ log p(x) in 1D. Leaves component log-weights in P.L. */
export function score1(P, x) {
  const { K, m, prec, lc, L } = P;
  let mx = -Infinity;
  for (let k = 0; k < K; k++) {
    const d = x - m[k];
    const l = lc[k] - 0.5 * prec[k] * d * d;
    L[k] = l;
    if (l > mx) mx = l;
  }
  let num = 0, den = 0;
  for (let k = 0; k < K; k++) {
    const e = Math.exp(L[k] - mx);
    den += e;
    num += e * prec[k] * (m[k] - x);
  }
  return num / den;
}

/** ∇ log p(x, y) in 2D, written to out[0], out[1]. */
export function score2(P, x, y, out) {
  const { K, m, P: Q, lc, L } = P;
  let mx = -Infinity;
  for (let k = 0; k < K; k++) {
    const dx = x - m[2 * k], dy = y - m[2 * k + 1];
    const pa = Q[3 * k], pb = Q[3 * k + 1], pc = Q[3 * k + 2];
    const l = lc[k] - 0.5 * (pa * dx * dx + 2 * pb * dx * dy + pc * dy * dy);
    L[k] = l;
    if (l > mx) mx = l;
  }
  let sx = 0, sy = 0, den = 0;
  for (let k = 0; k < K; k++) {
    const e = Math.exp(L[k] - mx);
    den += e;
    const dx = m[2 * k] - x, dy = m[2 * k + 1] - y;
    const pa = Q[3 * k], pb = Q[3 * k + 1], pc = Q[3 * k + 2];
    sx += e * (pa * dx + pb * dy);
    sy += e * (pb * dx + pc * dy);
  }
  out[0] = sx / den;
  out[1] = sy / den;
}

/** Posterior component probabilities r_k(x) into P.L (1D). */
export function resp1(P, x) {
  score1(P, x);
  normalizeInPlace(P.L, P.K);
}

/** Posterior component probabilities r_k(x, y) into P.L (2D). */
export function resp2(P, x, y) {
  const { K, m, P: Q, lc, L } = P;
  for (let k = 0; k < K; k++) {
    const dx = x - m[2 * k], dy = y - m[2 * k + 1];
    L[k] = lc[k] - 0.5 * (Q[3 * k] * dx * dx + 2 * Q[3 * k + 1] * dx * dy + Q[3 * k + 2] * dy * dy);
  }
  normalizeInPlace(L, K);
}

function normalizeInPlace(L, K) {
  let mx = -Infinity;
  for (let k = 0; k < K; k++) if (L[k] > mx) mx = L[k];
  let s = 0;
  for (let k = 0; k < K; k++) { L[k] = Math.exp(L[k] - mx); s += L[k]; }
  for (let k = 0; k < K; k++) L[k] /= s;
}

export function pdf1(P, x) {
  const { K, m, prec, lc } = P;
  let s = 0;
  for (let k = 0; k < K; k++) {
    const d = x - m[k];
    s += Math.exp(lc[k] - 0.5 * prec[k] * d * d);
  }
  return s;
}

export function pdf2(P, x, y) {
  const { K, m, P: Q, lc } = P;
  let s = 0;
  for (let k = 0; k < K; k++) {
    const dx = x - m[2 * k], dy = y - m[2 * k + 1];
    s += Math.exp(lc[k] - 0.5 * (Q[3 * k] * dx * dx + 2 * Q[3 * k + 1] * dx * dy + Q[3 * k + 2] * dy * dy));
  }
  return s;
}

/** Standard normal CDF Φ(z) (erfc approximation, |rel. err| < 1.2e-7). */
export function normCdf(z) {
  const x = Math.abs(z) * Math.SQRT1_2;
  const t = 1 / (1 + 0.5 * x);
  const r = t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277)))))))));
  return z >= 0 ? 1 - 0.5 * r : 0.5 * r;
}

/** CDF of a 1D mixture given weights, means and standard deviations. */
export function mixCdf(K, w, m, sd, x) {
  let s = 0;
  for (let k = 0; k < K; k++) s += w[k] * normCdf((x - m[k]) / sd[k]);
  return s;
}

/** 1D marginal of P along unit direction (c, s) (for dim 1, the mixture itself). */
export function project(P, c = 1, s = 0) {
  const { K, w, m } = P;
  const pm = new Float64Array(K);
  const sd = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    if (P.dim === 1) {
      pm[k] = m[k];
      sd[k] = Math.sqrt(P.v[k]);
    } else {
      pm[k] = c * m[2 * k] + s * m[2 * k + 1];
      sd[k] = Math.sqrt(c * c * P.C[3 * k] + 2 * c * s * P.C[3 * k + 1] + s * s * P.C[3 * k + 2]);
    }
  }
  return { K, w, m: pm, sd };
}

/** Interval holding essentially all mass of a projected mixture. */
export function projRange(pr, nsd = 4.5) {
  let lo = Infinity, hi = -Infinity;
  for (let k = 0; k < pr.K; k++) {
    lo = Math.min(lo, pr.m[k] - nsd * pr.sd[k]);
    hi = Math.max(hi, pr.m[k] + nsd * pr.sd[k]);
  }
  return [lo, hi];
}

export function mean(P) {
  const out = new Float64Array(P.dim);
  for (let k = 0; k < P.K; k++)
    for (let j = 0; j < P.dim; j++) out[j] += P.w[k] * P.m[k * P.dim + j];
  return out;
}

// ---------------------------------------------------------------- sampling

/** Exact samples of P into X (n × dim), reproducible from (seed, stream). */
export function sampleInto(P, X, n, seed, stream) {
  const { dim, K, w, m } = P;
  const z = new Float64Array(2);
  for (let i = 0; i < n; i++) {
    const h = key(seed, stream, i, 0);
    const u = uniform(h, 0x2545f491);
    let k = 0, acc = w[0];
    while (u > acc && k < K - 1) acc += w[++k];
    gauss2(h, z);
    if (dim === 1) {
      X[i] = m[k] + Math.sqrt(P.v[k]) * z[0];
    } else {
      const l11 = P.chol[3 * k], l21 = P.chol[3 * k + 1], l22 = P.chol[3 * k + 2];
      X[2 * i] = m[2 * k] + l11 * z[0];
      X[2 * i + 1] = m[2 * k + 1] + l21 * z[0] + l22 * z[1];
    }
  }
}

// ---------------------------------------------------------------- posterior p(x_0 | x_t)

/**
 * Per-component Gaussian posterior of x_0 given x_t = y (conjugacy):
 *   mean_k(y) = A_k + B_k y,  covariance S_k (independent of y).
 * Component weights are r_k(y) from prepare(mix, a, s2).
 */
export function posteriorKernel(mix, a, s2) {
  const { dim, K, mu, cov } = mix;
  const r = (a * a) / s2;
  if (dim === 1) {
    const A = new Float64Array(K), B = new Float64Array(K), sd = new Float64Array(K), S = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      const V = cov[k];
      const pv = 1 / (1 / V + r);
      S[k] = pv;
      A[k] = (pv * mu[k]) / V;
      B[k] = (pv * a) / s2;
      sd[k] = Math.sqrt(pv);
    }
    return { dim, K, A, B, sd, S };
  }
  const A = new Float64Array(2 * K), B = new Float64Array(3 * K), S = new Float64Array(3 * K), chol = new Float64Array(3 * K);
  for (let k = 0; k < K; k++) {
    const sa = cov[3 * k], sb = cov[3 * k + 1], sc = cov[3 * k + 2];
    const det = sa * sc - sb * sb;
    const ia = sc / det, ib = -sb / det, ic = sa / det; // Σ⁻¹
    const qa = ia + r, qb = ib, qc = ic + r;              // Σ⁻¹ + (a²/s²) I
    const dq = qa * qc - qb * qb;
    const pa = qc / dq, pb = -qb / dq, pc = qa / dq;      // posterior covariance
    S[3 * k] = pa; S[3 * k + 1] = pb; S[3 * k + 2] = pc;
    const vx = ia * mu[2 * k] + ib * mu[2 * k + 1];
    const vy = ib * mu[2 * k] + ic * mu[2 * k + 1];
    A[2 * k] = pa * vx + pb * vy;
    A[2 * k + 1] = pb * vx + pc * vy;
    const f = a / s2;
    B[3 * k] = f * pa; B[3 * k + 1] = f * pb; B[3 * k + 2] = f * pc;
    const l11 = Math.sqrt(pa), l21 = pb / l11;
    chol[3 * k] = l11; chol[3 * k + 1] = l21; chol[3 * k + 2] = Math.sqrt(Math.max(pc - l21 * l21, 0));
  }
  return { dim, K, A, B, S, chol };
}

/** p(x_0 | x_t = y) as a mixture object (use prepare(post, 1, 0) to evaluate it). */
export function posteriorMixture(mix, a, s2, y) {
  const P = prepare(mix, a, s2);
  const ker = posteriorKernel(mix, a, s2);
  const { dim, K } = mix;
  if (dim === 1) resp1(P, y); else resp2(P, y[0], y[1]);
  const w = Float64Array.from(P.L);
  const mu = new Float64Array(K * dim);
  const cov = new Float64Array(K * (dim === 1 ? 1 : 3));
  for (let k = 0; k < K; k++) {
    if (dim === 1) {
      mu[k] = ker.A[k] + ker.B[k] * y;
      cov[k] = ker.S[k];
    } else {
      const b0 = ker.B[3 * k], b1 = ker.B[3 * k + 1], b2 = ker.B[3 * k + 2];
      mu[2 * k] = ker.A[2 * k] + b0 * y[0] + b1 * y[1];
      mu[2 * k + 1] = ker.A[2 * k + 1] + b1 * y[0] + b2 * y[1];
      cov.set(ker.S.subarray(3 * k, 3 * k + 3), 3 * k);
    }
  }
  return { dim, K, w, mu, cov };
}

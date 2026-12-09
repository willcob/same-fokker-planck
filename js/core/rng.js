// Counter-based random numbers.
//
// Every draw is a pure function of (seed, stream, particle index i, step index k).
// Different samplers can therefore share exactly the same initial points and the
// same Gaussian increments ("common random numbers") without storing them.

export const STREAM = Object.freeze({
  INIT: 1,   // initial particles
  STEP: 2,   // Brownian increments / DDIM noise
  POST: 3,   // posterior draws of the exact-transition sampler
  COUPLE: 4, // independent noise for the coupling view
});

export function hash32(x) {
  x >>>= 0;
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

export function key(seed, stream, i, k) {
  let h = hash32((seed >>> 0) ^ 0x9e3779b9);
  h = hash32(h ^ Math.imul(stream + 1, 0x85ebca6b));
  h = hash32(h ^ (i >>> 0));
  h = hash32(h ^ Math.imul(k + 1, 0xc2b2ae35));
  return h;
}

const INV32 = 1 / 4294967296;

/** Uniform in (0, 1) derived from a key and a salt. */
export function uniform(h, salt) {
  return (hash32(h ^ salt) + 0.5) * INV32;
}

/** One N(0,1) draw (Box–Muller, cosine branch). */
export function gauss1(h) {
  const u1 = (hash32(h ^ 0x68e31da4) + 0.5) * INV32;
  const u2 = (hash32(h ^ 0xb5297a4d) + 0.5) * INV32;
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
}

/** Two independent N(0,1) draws written to out[0], out[1]. */
export function gauss2(h, out) {
  const u1 = (hash32(h ^ 0x68e31da4) + 0.5) * INV32;
  const u2 = (hash32(h ^ 0xb5297a4d) + 0.5) * INV32;
  const r = Math.sqrt(-2 * Math.log(u1));
  const th = 6.283185307179586 * u2;
  out[0] = r * Math.cos(th);
  out[1] = r * Math.sin(th);
}

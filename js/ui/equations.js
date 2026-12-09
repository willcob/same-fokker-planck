// KaTeX rendering (with a plain-text fallback) and sampler labels.

export function tex(el, src, display = false) {
  if (window.katex) {
    try {
      window.katex.render(src, el, { throwOnError: false, displayMode: display, strict: false });
      return;
    } catch { /* fall through */ }
  }
  el.textContent = src;
}

export function renderStatic(root = document) {
  root.querySelectorAll('[data-tex]').forEach((el) => tex(el, el.dataset.tex, el.hasAttribute('data-display')));
}

/** Wait (briefly) for the deferred KaTeX script. */
export function katexReady(timeout = 4000) {
  return new Promise((resolve) => {
    const t0 = performance.now();
    const tick = () => {
      if (window.katex || performance.now() - t0 > timeout) resolve(!!window.katex);
      else setTimeout(tick, 40);
    };
    tick();
  });
}

/** The marginal-preserving family as currently configured (with broken terms highlighted). */
export function familyTex(state, broken) {
  const rev = state.dir === 'reverse';
  const se = state.brk.scoreErr.on && state.brk.scoreErr.delta !== 0;
  const red = (s) => `\\textcolor{${broken}}{${s}}`;
  const score = se ? red('\\tilde s(x,t)') : '\\nabla_x \\log p_t(x)';
  let coef;
  if (state.brk.dropCorrection) coef = `\\big(\\tfrac12 ${rev ? '+' : '-'} ${red('\\cancel{\\tfrac{\\lambda^2}{2}}')}\\big)`;
  else coef = rev ? '\\tfrac{1+\\lambda^2}{2}' : '\\tfrac{1-\\lambda^2}{2}';
  const dw = rev ? '\\mathrm{d}\\bar w' : '\\mathrm{d}w';
  return `\\mathrm{d}x = \\Big[\\, f(x,t) - ${coef}\\, g(t)^2\\, ${score} \\Big]\\mathrm{d}t + \\lambda\\, g(t)\\, ${dw}`;
}

/** Fokker–Planck equation of the family, evaluated at the exact p_t: the drift and noise parts of the
 *  flux depend on λ, their sum does not. With a broken assumption the sum no longer gives ∂p_t. */
export function fpTex(state, broken) {
  const rev = state.dir === 'reverse';
  const drop = state.brk.dropCorrection;
  const se = state.brk.scoreErr.on && state.brk.scoreErr.delta !== 0;
  const red = (s) => `\\textcolor{${broken}}{${s}}`;
  const score = se ? red('\\tilde s') : '\\nabla\\log p_t';
  const coef = drop
    ? `\\big(\\tfrac12 ${rev ? '+' : '-'} ${red('\\cancel{\\tfrac{\\lambda^2}{2}}')}\\big)`
    : rev ? '\\tfrac{1+\\lambda^2}{2}' : '\\tfrac{1-\\lambda^2}{2}';
  const d = rev ? '\\partial_\\tau' : '\\partial_t';
  const drift = rev ? `\\big[-f + ${coef}\\,g^2 ${score}\\big]\\,p_t` : `\\big[f - ${coef}\\,g^2 ${score}\\big]\\,p_t`;
  const noise = '-\\,\\tfrac{\\lambda^2}{2}\\,g^2\\,\\nabla p_t';
  const total = rev ? '-f\\,p_t + \\tfrac12\\,g^2\\,\\nabla p_t' : 'f\\,p_t - \\tfrac12\\,g^2\\,\\nabla p_t';
  const parts = `-\\nabla\\cdot\\Big(\\underbrace{${drift}}_{\\text{drift part}}\\;\\underbrace{${noise}}_{\\text{noise part}}\\Big)`;
  if (!drop && !se) return `${d}\\, p_t = ${parts} = -\\nabla\\cdot\\big(\\underbrace{${total}}_{\\text{same for every }\\lambda}\\big)`;
  return `${d}\\, q\\,\\big|_{q = p_t} = ${parts} \\;${red('\\neq')}\\; ${d}\\, p_t = -\\nabla\\cdot\\big(${total}\\big)`;
}

const num = (v) => (Math.round(v * 100) / 100).toString();

/** Short names of the noise paths and the model family each comes from. */
export const PATHS = Object.freeze({
  VP: { short: 'VP', family: 'DDPM’s path' },
  VE: { short: 'VE', family: 'NCSN’s path' },
  FM: { short: 'Linear', family: 'flow matching’s path' },
});

function baseTitle(lane, dir) {
  if (lane.type === 'ddim') return lane.eta === 0 ? 'DDIM, η = 0' : lane.eta === 1 ? 'DDIM, η = 1 (DDPM ancestral)' : `DDIM, η = ${num(lane.eta)}`;
  if (lane.type === 'exact') return `Exact transitions, η = ${num(lane.eta)}`;
  if (lane.type === 'als') return 'Annealed Langevin';
  const l = lane.lambda;
  if (dir === 'forward') {
    if (l === 0) return 'Forward PF-ODE (λ = 0)';
    if (l === 1) return 'Forward SDE (λ = 1)';
    return `Forward family, λ = ${num(l)}`;
  }
  if (l === 0) return 'PF-ODE (λ = 0)';
  if (l === 1) return 'Reverse SDE (λ = 1)';
  return `λ = ${num(l)}${l > 1 ? ' (extra churn)' : ''}`;
}

/** Lane title; lanes with their own noise path are prefixed with it ("VE · PF-ODE (λ = 0)"). */
export function laneTitle(lane, dir) {
  const base = baseTitle(lane, dir);
  return lane.path && PATHS[lane.path] ? `${PATHS[lane.path].short} · ${base}` : base;
}

export function laneSub(lane) {
  const steps = `${lane.steps} step${lane.steps === 1 ? '' : 's'}`;
  let s;
  if (lane.type === 'sde') s = `${lane.solver === 'heun' ? 'Heun' : lane.lambda === 0 ? 'Euler' : 'Euler–Maruyama'} · ${steps}`;
  else if (lane.type === 'ddim') s = `discrete update, posterior mean x̂₀ · ${steps}`;
  else if (lane.type === 'als') {
    const L = Math.max(1, Math.round(lane.steps / Math.max(1, lane.K ?? 100)));
    s = `${L} noise level${L === 1 ? '' : 's'} × ${Math.round(lane.steps / L)} Langevin steps, ε = ${num(lane.eps ?? 0.2)}`;
  } else s = `discrete update, exact draw of x₀ · ${steps}`;
  return lane.path && PATHS[lane.path] ? `${PATHS[lane.path].family} · ${s}` : s;
}

// App state: defaults, data presets, the story chapters and their variants, URL (hash) serialization.

export const LANE_NAMES = ['A', 'B', 'C', 'D', 'E', 'F'];
export const MAX_LANES = LANE_NAMES.length; // samplers side by side (1 to 6)
export const PREVIEW_N = 4000;

const ring = (n, r, s) =>
  Array.from({ length: n }, (_, k) => {
    const a = (2 * Math.PI * k) / n;
    return { w: 1, mu: [r * Math.cos(a), r * Math.sin(a)], cov: [s * s, 0, s * s] };
  });

const rot = (s1, s2, deg) => {
  const a = (deg * Math.PI) / 180, c = Math.cos(a), s = Math.sin(a);
  return [c * c * s1 * s1 + s * s * s2 * s2, c * s * (s1 * s1 - s2 * s2), s * s * s1 * s1 + c * c * s2 * s2];
};

export const PRESETS = {
  1: {
    'three-modes': { label: 'Three modes', short: 'Three modes', comps: [{ w: 0.3, mu: -2.0, sd: 0.35 }, { w: 0.4, mu: 0.2, sd: 0.5 }, { w: 0.3, mu: 2.2, sd: 0.3 }] },
    'two-unequal': { label: 'Two unequal modes', short: 'Two unequal', comps: [{ w: 0.78, mu: -1.4, sd: 0.45 }, { w: 0.22, mu: 2.1, sd: 0.25 }] },
    'narrow-wide': { label: 'Narrow spike + wide bump', short: 'Spike + bump', comps: [{ w: 0.45, mu: -0.6, sd: 0.12 }, { w: 0.55, mu: 1.0, sd: 1.0 }] },
    'five-modes': { label: 'Five modes', short: 'Five modes', comps: [-3, -1.5, 0, 1.5, 3].map((mu, k) => ({ w: [1, 2, 1.5, 2, 1][k], mu, sd: 0.22 })) },
    'single': { label: 'Single Gaussian', short: 'One Gaussian', comps: [{ w: 1, mu: 1.0, sd: 0.5 }] },
  },
  2: {
    'ring8': { label: 'Ring of 8', comps: ring(8, 2.5, 0.25) },
    'three-blobs': {
      label: 'Three anisotropic blobs', short: 'Three blobs',
      comps: [
        { w: 0.4, mu: [-1.8, -1.0], cov: rot(0.9, 0.25, 30) },
        { w: 0.35, mu: [1.6, -1.2], cov: rot(0.7, 0.2, -50) },
        { w: 0.25, mu: [0.2, 1.9], cov: rot(0.6, 0.3, 0) },
      ],
    },
    'two-moons': {
      label: 'Two moons',
      comps: [
        ...Array.from({ length: 6 }, (_, k) => {
          const a = Math.PI * (k / 5);
          return { w: 1, mu: [-0.8 + 1.8 * Math.cos(a), -0.5 + 1.8 * Math.sin(a)], cov: [0.05, 0, 0.05] };
        }),
        ...Array.from({ length: 6 }, (_, k) => {
          const a = Math.PI * (1 + k / 5);
          return { w: 1, mu: [0.8 + 1.8 * Math.cos(a), 0.5 + 1.8 * Math.sin(a)], cov: [0.05, 0, 0.05] };
        }),
      ],
    },
    'grid': {
      label: '3 × 3 grid',
      comps: [-2.2, 0, 2.2].flatMap((x) => [-2.2, 0, 2.2].map((y) => ({ w: 1, mu: [x, y], cov: [0.09, 0, 0.09] }))),
    },
  },
};

const clone = (o) => JSON.parse(JSON.stringify(o));

/** Each lane keeps a color slot (its name and color) for life, so removing one never repaints the others. */
const withSlots = (lanes) => lanes.map((l, i) => ({ ...l, slot: i }));

export function makeLane(o = {}) { return lane(o); }
function lane(o = {}) {
  return { on: true, type: 'sde', lambda: 0, eta: 0, solver: 'em', steps: 500, path: '', K: 100, eps: 0.2, ...o };
}

export function defaultState() {
  return {
    dim: 1,
    preset: { 1: 'three-modes', 2: 'ring8' },
    comps: { 1: clone(PRESETS[1]['three-modes'].comps), 2: clone(PRESETS[2].ring8.comps) },
    custom: { 1: null, 2: null }, // the user's own distribution per dimension, kept while presets are tried
    schedule: { type: 'VP', betaMin: 0.1, betaMax: 20, sigmaMin: 0.01, sigmaMax: 5 },
    dir: 'reverse',
    N: 20000,
    seed: 1,
    // path: '' = the schedule panel's path, or 'VP' | 'VE' | 'FM' for a lane on its own noise path.
    // K, eps: noise-level length and step size of annealed Langevin ('als').
    lanes: withSlots([
      lane({ lambda: 0, eta: 0 }),
      lane({ lambda: 1, eta: 1 }),
      lane({ lambda: 2, eta: 0.5 }),
    ]),
    brk: {
      dropCorrection: false,
      scoreErr: { on: false, kind: 'field', delta: 0.25, window: 'early' },
      prior: { on: false, scale: 1.5 },
    },
    progress: 1,
    laneView: 'particles',
    clock: 't', // 't': every lane at the same t; 'noise': at the same σ_t/α_t, drawn as x_t/α_t
    gate: null, // x of the crossing counter (1D); null = where the most probability crosses over the run
    chapter: 'equation',
    variant: 'eq',
    tab: 'coupling',
    coupling: { t0: 0.4, x1: 0.3, x2: [1.2, 1.2], nonce: 0 },
  };
}

const sde = (lambda, steps = 500, solver = 'em') => lane({ lambda, solver, steps });
// PF-ODE on a given noise path; all chapter-3 lanes start from the same noise level σ/α = 80 (EDM's σ_max)
const ode = (path, steps = 500) => lane({ path, solver: 'heun', steps });
const pathsSetup = (s) => { s.schedule.sigmaMax = 80; };
const ring2d = (s) => { s.dim = 2; s.N = 10000; s.lanes = [sde(0, 400, 'heun'), sde(1, 400), sde(2, 400)]; };
const T = (src) => `<span data-tex="${src}"></span>`;

/**
 * The page is a short story in four steps plus a playground. Each chapter says which controls
 * and views it needs (everything else is hidden) and offers a few variants. A variant starts
 * from the defaults and applies a patch.
 *   panels: settings panels shown in free exploration (every scene uses the free-exploration layout)
 *   laneDetail: 'lambda' = only λ per lane; 'steps' = λ, solver and steps; 'full' = type and η too
 *   lanePaths: show each lane's noise-path selector
 *   parts: main-column views shown besides the lanes (views = Particles/Paths toggle,
 *          clock = same-t / same-noise-level toggle, flux = flux strip under each 1D cloud,
 *          gate = crossing counter, hist, err)
 *   eq: TeX shown in place of the λ-family (a string, or a function of the state)
 *   live: show the live flux table (type λ, hover a column to highlight that part of the flux)
 *   variants[].quiz: ask which lanes end off p_0 before playing; the note is shown after the reveal
 *   variants[].follow: follow one particle from the start (picked once the lanes are computed, 1D)
 *   tabs: bottom tabs shown, the first one selected
 *   shade: shade particles by their destination at t = 0
 */
export const CHAPTERS = [
  {
    id: 'equation', num: 1, label: 'Same marginals',
    title: 'One equation, the same distribution at every time',
    body: `At every time ${T('t')}, not just at the end, the three clouds share one distribution ${T('p_t')}. Why (the <b>Density</b> line): the Fokker–Planck equation only tracks the <b>probability flux</b> ${T('J')} (probability crossing each point per unit time) = drift part + noise part. Both parts change with ${T('\\lambda')}, their sum does not.`,
    look: [
      `<b>Stop the time anywhere:</b> every lane’s histogram sits on the same exact ${T('p_t')}. <b>Distance</b> below: every t at once, inside the gray noise floor.`,
      `<b>Type a λ</b> in the table: that lane’s drift and noise parts change, the total and the histogram do not.`,
      `<b>The followed particle</b> (in Sampling one is picked for you; click any dot to switch): the same start in every lane, a different path, yet the same histogram. <b>Hover a column</b> to light that part up under every cloud.`,
      `<b>Steps</b> (in each lane card): the equality holds in continuous time. With few steps a larger ${T('\\lambda')} leaves ${T('p_t')} first.`,
    ],
    hint: '',
    panels: ['data', 'lanes'], laneDetail: 'steps', parts: ['flux', 'hist', 'err'], tabs: ['coupling'], shade: false, live: true,
    variants: [
      { id: 'eq', label: 'Sampling  T → 0', note: '', follow: true, apply: (s) => { s.lanes[0].solver = 'heun'; s.progress = 0.5; } },
      {
        id: 'eq-forward', label: 'Noising  0 → T',
        note: `From data to noise: the forward family ${T('\\mathrm{d}x = [f - \\tfrac{1-\\lambda^2}{2}g^2\\nabla\\log p_t]\\,\\mathrm{d}t + \\lambda g\\,\\mathrm{d}w')} shares every ${T('p_t')} too. Here ${T('\\lambda=1')} is the usual forward SDE: its drift carries only ${T('f\\,p')}.`,
        apply: (s) => { s.dir = 'forward'; s.lanes[0].solver = 'heun'; s.progress = 0.5; },
      },
      {
        id: 'few', label: '15 steps',
        quiz: `Only 15 steps. Which lanes end up off ${T('p_0')}?`,
        note: `The PF-ODE with Heun is still exact. With Euler–Maruyama, ${T('\\lambda=1')} ends off and ${T('\\lambda=2.5')} blows up: a larger ${T('\\lambda')} means a stiffer drift and more noise per step. The table does not change: a numerical error, not a different equation. Raise the steps in the lane cards to fix it.`,
        apply: (s) => { s.lanes = [sde(0, 15, 'heun'), sde(1, 15), sde(2.5, 15)]; s.progress = 1; },
      },
      {
        id: 'ring', label: '2D ring',
        note: `8 Gaussians in 2D. The distance is a sliced Wasserstein-1. The table and the flux strips are 1D only.`,
        apply: (s) => { ring2d(s); s.progress = 0.7; },
      },
    ],
  },
  {
    id: 'paths', num: 2, label: 'Different paths',
    title: 'Same distribution, different paths',
    body: `The equation fixes the distribution at each time, not how a particle moves or where it ends up.`,
    look: [
      `<b>Click a dot:</b> under the PF-ODE it glides to one place; under the SDEs it wanders and ends somewhere else.`,
      `<b>Shade = destination:</b> sorted from the start for the PF-ODE, mixed for the SDEs.`,
      `<b>Coupling</b> (below): finish the path from one ${T('x_{t_0}')} many times. ${T('\\lambda=0')}: one point; ${T('\\lambda=1')}: the exact posterior.`,
    ],
    hint: '',
    panels: ['data', 'lanes'], laneDetail: 'lambda', parts: ['views'], tabs: ['coupling'], shade: true,
    variants: [
      { id: 'paths', label: '1D', note: '', apply: (s) => { s.progress = 0.5; } },
      {
        id: 'paths-2d', label: '2D ring',
        note: `In 2D the shade follows the destination along the data’s main axis.`,
        apply: (s) => { ring2d(s); s.progress = 0.5; },
      },
    ],
  },
  {
    id: 'noise', num: 3, label: 'DDPM · NCSN · FM',
    title: 'Different noise paths, one ODE',
    eq: String.raw`\begin{aligned} &x_t = \alpha_t x_0 + \sigma_t\varepsilon \;\;\Longrightarrow\;\; \tilde x := \frac{x_t}{\alpha_t} = x_0 + \tilde\sigma\,\varepsilon, \qquad \tilde\sigma := \frac{\sigma_t}{\alpha_t} \\[4pt] &\frac{\mathrm{d}\tilde x}{\mathrm{d}\tilde\sigma} = \frac{\tilde x - \mathbb{E}[x_0 \mid \tilde x]}{\tilde\sigma} \qquad \text{(the PF-ODE of every path)} \end{aligned}`,
    body: `DDPM (VP), NCSN (VE) and flow matching (linear) add noise along different paths ${T('x_t=\\alpha_t x_0+\\sigma_t\\varepsilon')}, so their ${T('p_t')} differ at the same ${T('t')}. In ${T('x_t/\\alpha_t')} and the noise level ${T('\\sigma_t/\\alpha_t')} they are one process with one PF-ODE.`,
    look: [
      `<b>Same t:</b> three different ${T('p_t')}. <b>Same noise level</b> (switch above the lanes): one cloud.`,
      `<b>Click a dot:</b> from the same start, the three PF-ODEs end at the same ${T('x_0')}.`,
    ],
    hint: '',
    panels: ['data', 'lanes'], laneDetail: 'full', lanePaths: true, parts: ['clock', 'hist', 'err'], tabs: ['coupling'], shade: true,
    variants: [
      { id: 'noise', label: 'PF-ODE on each path', note: '', apply: (s) => { pathsSetup(s); s.lanes = [ode('VP'), ode('VE'), ode('FM')]; } },
      {
        id: 'noise-2d', label: '2D ring',
        note: `The same three PF-ODEs on the 2D ring. On the noise-level clock the three clouds coincide dot for dot.`,
        apply: (s) => { ring2d(s); pathsSetup(s); s.lanes = [ode('VP', 400), ode('VE', 400), ode('FM', 400)]; },
      },
      {
        id: 'own', label: 'Their own samplers',
        note: `DDPM ancestral (1000 steps), NCSN annealed Langevin (10 levels × 100 steps) and flow-matching Euler (100 steps) all end near ${T('p_0')}. Annealed Langevin has no ${T('p_t')} in between: at each of its 10 noise levels it samples toward that level’s target, so its dashed outline and its distance follow the target. After each jump to the next level the cloud needs a few Langevin steps to catch up: the short spikes in the distance plot.`,
        apply: (s) => {
          pathsSetup(s);
          s.lanes = [
            lane({ type: 'ddim', eta: 1, steps: 1000, path: 'VP' }),
            lane({ type: 'als', steps: 1000, K: 100, eps: 0.2, path: 'VE' }),
            lane({ solver: 'em', steps: 100, path: 'FM' }),
          ];
        },
      },
      {
        id: 'ddim', label: 'DDIM, 25 steps',
        quiz: `25 discrete steps. Which lanes end up off ${T('p_0')}?`,
        note: `DDIM (A, B) plugs in the posterior mean ${T('\\hat x_0')}, which is right only on average, so 25 steps are too few. Lane C draws ${T('x_0')} from the exact posterior, which makes every step exact.`,
        apply: (s) => {
          s.lanes = [
            lane({ type: 'ddim', eta: 0, steps: 25 }),
            lane({ type: 'ddim', lambda: 1, eta: 1, steps: 25 }),
            lane({ type: 'exact', lambda: 1, eta: 1, steps: 25 }),
          ];
          s.progress = 1;
        },
      },
    ],
  },
  {
    id: 'break', num: 4, label: 'Breaking it',
    title: 'What breaks the equality for good',
    body: `Some changes alter the Fokker–Planck equation, others only feed it a wrong input. Predict which lanes break, then check the table and the flux strips.`,
    look: [
      `<b>Table and flux strips:</b> where a total leaves what ${T('p_t')} needs (red), the equation has changed.`,
      `<b>Distance</b> below: a lane that leaves the gray noise floor and stays above it at ${T('t=0')} is off ${T('p_0')}.`,
    ],
    hint: '',
    panels: ['break', 'lanes'], laneDetail: 'lambda', parts: ['flux', 'hist', 'err'], tabs: ['coupling'], shade: false, live: true,
    variants: [
      {
        id: 'break', label: 'Drop the correction',
        quiz: `The correction drift is dropped. Which lanes end up off ${T('p_0')}?`,
        note: `Nothing cancels the extra noise any more, so the equation itself changes. ${T('\\lambda=0')} has nothing to drop.`,
        apply: (s) => { s.brk.dropCorrection = true; s.progress = 1; },
      },
      {
        id: 'forget', label: 'Wrong early score',
        quiz: `The score is wrong for ${T('t>T/2')}. Which lanes are still off at ${T('t=0')}?`,
        note: `After ${T('T/2')} the equation is right again, but the cloud is off ${T('p_t')}. Off ${T('p_t')} the ${T('\\lambda')}-family adds a Langevin pull back toward it; the PF-ODE has none and keeps the error.`,
        apply: (s) => { s.brk.scoreErr = { on: true, kind: 'field', delta: 0.25, window: 'early' }; s.progress = 1; },
      },
      {
        id: 'prior', label: 'Wrong starting spread',
        quiz: `${T('x_T')} is drawn 1.5× too wide. Which lanes are still off at ${T('t=0')}?`,
        note: `The equation is right, the start is wrong. The SDEs pull the cloud back to ${T('p_t')}; the PF-ODE carries the error to ${T('t=0')}.`,
        apply: (s) => { s.brk.prior = { on: true, scale: 1.5 }; s.progress = 1; },
      },
    ],
  },
  {
    id: 'play', num: 0, label: 'Free exploration',
    title: 'Free exploration',
    body: 'No scene: every value is yours to change, starting from the scene you came from. The gate counter (a dotted line in each 1D cloud, with crossing counts below it) is shown only here.',
    look: [], hint: '',
    panels: ['data', 'sched', 'dir', 'lanes', 'n', 'break'], laneDetail: 'full', lanePaths: true, parts: ['views', 'clock', 'flux', 'gate', 'hist', 'err'],
    tabs: ['coupling'], shade: true, variants: [],
  },
];

export const STORY = CHAPTERS.filter((c) => c.num > 0);

export function chapterOf(id) {
  return CHAPTERS.find((c) => c.id === id) || CHAPTERS[0];
}

/** Fresh state for a chapter variant (the first variant if none is given). */
export function applyVariant(chapterId, variantId) {
  const ch = chapterOf(chapterId);
  const v = ch.variants.find((x) => x.id === variantId) || ch.variants[0];
  const s = defaultState();
  s.chapter = ch.id;
  s.variant = v ? v.id : '';
  s.tab = ch.tabs[0];
  if (v) v.apply(s);
  s.lanes = withSlots(s.lanes);
  return s;
}

// ---------------------------------------------------------------- URL hash

function merge(base, extra) {
  if (Array.isArray(base)) return Array.isArray(extra) ? base.map((b, i) => (i < extra.length ? merge(b, extra[i]) : b)) : base;
  if (base && typeof base === 'object') {
    const out = { ...base };
    if (extra && typeof extra === 'object') for (const k of Object.keys(extra)) out[k] = k in base ? merge(base[k], extra[k]) : extra[k];
    return out;
  }
  return extra === undefined || extra === null || typeof extra !== typeof base ? base : extra;
}

export function encodeState(s) {
  const json = JSON.stringify(s, (k, v) => (typeof v === 'number' ? Math.round(v * 1e5) / 1e5 : v));
  return btoa(unescape(encodeURIComponent(json))).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeState(hash) {
  try {
    const b64 = hash.replace(/^#/, '').replace(/^s=/, '').replace(/-/g, '+').replace(/_/g, '/');
    if (!b64) return null;
    const json = decodeURIComponent(escape(atob(b64)));
    const raw = JSON.parse(json);
    const s = merge(defaultState(), raw);
    // components are free-form arrays: take them verbatim when valid
    for (const d of [1, 2]) if (raw.comps && Array.isArray(raw.comps[d]) && raw.comps[d].length) s.comps[d] = raw.comps[d];
    for (const d of [1, 2]) s.custom[d] = raw.custom && Array.isArray(raw.custom[d]) && raw.custom[d].length ? raw.custom[d] : null;
    // the old step 2 (same marginals) is now part of step 1
    if (raw.chapter === 'same') { raw.chapter = 'equation'; s.variant = { forward: 'eq-forward', ring: 'ring' }[raw.variant] || 'eq'; }
    // links from before the chapters existed open in the playground, where every setting is visible
    s.chapter = CHAPTERS.some((c) => c.id === raw.chapter) ? raw.chapter : 'play';
    if (!chapterOf(s.chapter).tabs.includes(s.tab)) s.tab = chapterOf(s.chapter).tabs[0];
    if (s.clock !== 'noise') s.clock = 't';
    s.gate = typeof raw.gate === 'number' && Number.isFinite(raw.gate) ? raw.gate : null;
    // any number of lanes (1 to 6), each with its own color slot
    if (Array.isArray(raw.lanes) && raw.lanes.length) s.lanes = raw.lanes.slice(0, MAX_LANES).map((l) => merge(lane(), l));
    const used = new Set();
    for (const ln of s.lanes) {
      if (!(Number.isInteger(ln.slot) && ln.slot >= 0 && ln.slot < MAX_LANES) || used.has(ln.slot))
        ln.slot = [...Array(MAX_LANES).keys()].find((k) => !used.has(k));
      used.add(ln.slot);
    }
    for (const ln of s.lanes) if (!['', 'VP', 'VE', 'FM'].includes(ln.path)) ln.path = '';
    return s;
  } catch {
    return null;
  }
}

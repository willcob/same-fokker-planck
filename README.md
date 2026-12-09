# Same Fokker–Planck, Different Paths

**Live demo:** https://willcob.github.io/diffusion-fp-viz/

An interactive web page showing that diffusion samplers which look completely different (the probability-flow ODE, DDIM, DDPM ancestral sampling, the reverse-time SDE, EDM-style "churn") produce the **same marginal distribution p_t at every time t**. Their particles follow very different paths, but their histograms all sit on the same exact density. It also puts DDPM, NCSN and flow matching side by side: different noise paths with different Fokker–Planck equations, but one and the same probability-flow ODE after rescaling.

Course project for *Topics in System Software (Mathematical Principles of Diffusion Models)*, Fall 2026.

## The idea in one line

For any λ ≥ 0, the reverse-time dynamics

```
dx = [ f(x,t) − (1+λ²)/2 · g(t)² ∇log p_t(x) ] dt + λ g(t) dw̄
```

solve the same Fokker–Planck equation, because ∇·(p ∇log p) = Δp: the extra drift λ²/2 · g² ∇log p_t exactly cancels the extra diffusion λ²/2 · g² Δp_t. In this family, λ = 0 is the PF-ODE (DDIM with η = 0), λ = 1 is Anderson's reverse SDE (DDPM), and λ > 1 adds churn. The page first shows this cancellation directly, as a probability flux: in 1D, ∂p/∂s = −∂_x J, and the part of J carried by the drift and the part carried by the noise both change with λ while their sum does not. The paths, the couplings p(x₀ | x_T), and the sensitivity to step size and score error are *not* fixed by the Fokker–Planck equation, and the page shows those differences too.

The data is a Gaussian mixture (1D or 2D), so p_t, the score, the posterior p(x₀ | x_t) and the CDF of every projection are available in closed form. No network is trained, and every sampler is compared against ground truth.

## How the page is organized

The page is one playground: every control and every view is on screen, all the time. Shared settings (data; noise path, direction and particles; break it) sit in one row under the step card, and each lane's sampler settings sit in its own card above its cloud. A panel on the right (above the content on narrow screens) lists scenes as buttons, grouped into four steps. A scene only loads its settings into those controls (the ones it changes flash briefly), picks the bottom tab that goes with it, shows a short "what to look at" guide, and replays the sampling. The data you picked or edited is kept. PgDn / PgUp go to the next / previous scene, so a presentation clicker can drive the page. "Free exploration" (the top button) keeps whatever is set and also shows the gate counter. The theory is on its own page, "Why it works" (top right).

| Step | Message | What to look at | Scenes |
|---|---|---|---|
| **1 · Same marginals** | At every t, not just at the end, the λ-family shares one p_t. The reason: the drift part and the noise part of the probability flux change with λ, their sum does not, so there is one Fokker–Planck equation, and one p_T gives one p_t. This holds in continuous time: with few solver steps a larger λ leaves p_t first. | The top card shows the sampler (particles) and, under it, its Fokker–Planck equation at p_t (density): drift part + noise part = a sum with no λ. Live flux table (type λ, hover a column), a flux strip under each cloud, histograms at the current t vs. exact p_t, distance to p_t over time, solver and steps in each lane card, Step size sweep | Sampling T → 0, Noising 0 → T, 15 steps (predict-then-reveal), 2D ring |
| **2 · Different paths** | The Fokker–Planck equation does not fix the paths or the coupling. | Lanes shaded by destination, Paths over time, Coupling | 1D, 2D ring |
| **3 · DDPM · NCSN · FM** | VP, VE and the linear path have different Fokker–Planck equations, so their p_t differ at the same t. Divided by α_t and lined up by the noise level σ_t/α_t they are one process, and their PF-ODEs are one map from noise to data. | Lanes on their own paths, shaded by destination, the same-t / same-noise-level switch, the particle-by-particle agreement of the final x₀, histograms, distance | PF-ODE on each path, 2D ring, Their own samplers (DDPM ancestral, NCSN annealed Langevin, flow-matching Euler), DDIM 25 steps (DDIM with η = 0 and 1 vs. exact posterior draws; predict-then-reveal) |
| **4 · Breaking it** | Dropping the correction changes the equation for good, a wrong score changes it while it is wrong, a wrong x_T keeps it; off p_t, λ > 0 adds a Langevin flux toward p_t, so it forgets input errors. | Predict-then-reveal, Break it panel, broken term in red, live flux table and flux strips (what p_t needs in red where a lane differs), histograms, distance | Drop the correction, Wrong early score, Wrong starting spread |
| **Free exploration** | No preset: change anything, starting from the current configuration. | The gate counter appears only here | — |

The data you pick or edit (a preset or "Custom") stays when you move between steps; each step still decides whether it is 1D or 2D. Shared links that were made before the steps existed open in free exploration.

## Views and controls

All of these are always on screen (the gate counter only in free exploration).

| View | What it shows |
|---|---|
| **Sampler lanes A–F** | One to six samplers from the *same* initial noise and the *same* Brownian increments. "+ Add sampler" (above the lanes) adds a copy of the last lane with a larger λ; × in a card removes that lane. Each lane keeps its name and color when others are added or removed. Click the number next to any slider (λ, steps, η, …) to type an exact value: Enter applies it, Esc cancels, and values outside the range snap to its end. Choose the continuous λ-family (Euler–Maruyama or Heun), DDIM-η (discrete), exact transitions (DDIM-η with x₀ drawn exactly from p(x₀ \| x_t)), or NCSN's annealed Langevin dynamics. Each lane can run on its own noise path (VP, VE or linear); lanes on different paths all start from the same x/α at the same noise level σ/α (the lowest end level among them). |
| **Same t / Same noise level** | Line the lanes up by t (each on its own p_t), or by σ_t/α_t and draw x_t/α_t, whose law is the same on every path. |
| **Flux strip** (1D) | Under each cloud, the probability flux at the current t on the exact p_t: the part carried by the drift (lane color), the part carried by the noise (gray) and their sum (black), on one scale for all lanes. If a broken lane's sum differs from the flux p_t needs, the latter is drawn red and dashed. |
| **Live flux table** (1D, λ-family lanes) | One row per lane with its λ filled in: for λ = 2 when sampling, drift −f p + 2.5 g²∂ₓp, noise −2 g²∂ₓp, total −f p + 0.5 g²∂ₓp (using p ∂ₓlog p = ∂ₓp), and bars that add up the coefficient of g²∂ₓp. Type a lane’s λ (0 to 3; Enter or the spinner arrows apply it) to change it; hover a column to light up that part in every flux strip. A total that differs from what p_t needs is red. |
| **1D dots** | Only a dot's x means anything. Its height is fixed per particle and the same in every lane, so dots move only sideways and every lane shows the same picture at the start. The solid line is the histogram of all N particles, the dashed line the exact p_t. |
| **Follow a particle** | Click a dot in any lane to follow that particle in every lane. It is the same particle everywhere: the same x_T and the same noise draws, so a hollow "start" marker sits at the same point in every lane (in 1D labelled with its x, with a dotted guide down from it). Its trail so far and a ring where it ends are drawn too. In 1D the trail runs down with time (start at the top, end at the bottom), so the PF-ODE draws a smooth curve and the SDEs a jagged one. Click empty space to stop. |
| **Predict, then reveal** (the 15-step variant of step 1, the DDIM variant of step 3, step 4) | Choosing such a scene first asks which lanes will end up off p₀. Until the playback has run, the distance curves are drawn only up to the current time and the explanation is hidden; afterwards each lane shows on/off p₀ (final distance above 1.6× the noise floor, or diverged particles) and the answer is compared with the prediction. |
| **Gate counter** (1D) | Counts the particles that cross a vertical line, each way, from the start to the current t, next to the exact net count N·ΔP(x > gate). The net count is the same for every λ; the gross count of an SDE is many times larger and grows with the number of steps. Drag in a flux strip to move the gate, double-click to put it back where the most probability crosses. Only in free exploration. |
| **Particles view** (default) | An animated cloud of particles moving from the Gaussian prior to the data (1D: dots at fixed heights with the cloud's own histogram as a solid line over the dashed exact p_t; 2D: dots over the exact density). In the scenes of steps 2 and 3 and in free exploration each dot is shaded by where it ends up at t = 0, so the PF-ODE's deterministic transport (sorted shades already at t = T) is visibly different from the SDEs' (mixed shades that sort out only near t = 0). |
| **Paths over time** (1D) | x–t heatmap of the exact p_t with sample trajectories. |
| **Time scrubber / playback** | Scrub or play t from T → 0 (sampling) or 0 → T (noising). Playback runs at an even pace in the noise level (VP: the angle atan2(σ_t, α_t)), and starts automatically on a fresh visit and whenever a step or variant is chosen (not with reduced motion). |
| **Histograms vs. exact p_t** | Each sampler's histogram at the current t over the closed-form density. |
| **Distance to exact marginal** | Total variation (1D) or sliced Wasserstein-1 (2D) against each lane's own p_t over time (or over the noise level), with the Monte-Carlo noise floor shaded. |
| **Data & schedule editor** | Pick a preset from the picture buttons (each shows the shape of its distribution). "Custom" holds your own distribution: it is remembered while you try presets, and one click brings it back (or starts one from the current data), drag mixture modes (position, weight, width; ellipses in 2D), switch VP/VE/linear and change their parameters. |
| **Coupling tab** | Fix x_{t₀} and resample the rest of the path: the PF-ODE gives one x₀, while λ = 1 reproduces the exact posterior p(x₀ \| x_{t₀}) and other λ give different couplings. Includes the joint law of (x_{t₀}, x₀). Lanes on another noise path than the Noise path panel's are left out. |
| **Step size tab** | Final distance vs. number of steps (log–log) for each lane. It runs when the tab is clicked, or with "Run step sweep". |
| **Break it** | Drop the correction drift, perturb the score (everywhere or only for t > T/2), or mis-scale x_T, and watch the histograms leave p_t. |
| **Forward direction** | Forward SDE vs. forward PF-ODE started from data: dx = [f − (1−λ²)/2 · g² ∇log p_t] dt + λ g dw. |
| **Shareable links** | The full configuration is stored in the URL; "Copy link" copies it. |

## Run locally

Nothing needs to be installed or built. Serve the folder with any static file server. ES modules and Web Workers do not load from `file://`.

```bash
cd diffusion-fp-viz
python3 -m http.server 8000
# open http://localhost:8000
```

## Deploy to GitHub Pages

1. Create a public repository (for example `diffusion-fp-viz`) and push this folder as its root:
   ```bash
   git init -b main
   git add .
   git commit -m "Initial site"
   git remote add origin https://github.com/willcob/diffusion-fp-viz.git
   git push -u origin main
   ```
2. In the repository, open **Settings → Pages**, set **Source: Deploy from a branch**, **Branch: main**, **Folder: / (root)**, and click **Save**.
3. After a minute or two the site is live at `https://willcob.github.io/diffusion-fp-viz/`.

All paths are relative and `.nojekyll` is included, so the site also works from a project sub-path.

## Tests

Open `http://localhost:8000/tests/` while the local server is running. The page title becomes `PASS` when all checks pass. The checks include:

- score = finite-difference ∇log p_t (1D and 2D);
- the closed-form p_t satisfies the Fokker–Planck equation (VP, VE and the linear path);
- the posterior mean of p(x₀ \| x_t) equals Tweedie's formula;
- the PF-ODE for a single Gaussian equals the exact linear flow map;
- for λ ∈ {0, 1, 2} (EM, 1000 steps, N = 40k), the histograms match p_t at t = 0.6, 0.3 and 0 within the Monte-Carlo noise floor (TV ≈ 0.015), along with VE, DDIM, exact transitions, the forward family and 2D;
- dropping the correction drift does leave p_t;
- in the coupling view, the PF-ODE maps a fixed x_{t₀} to one point and λ = 1 reproduces the exact posterior;
- the PF-ODEs of VP, VE and the linear path, started at the same σ/α from the same draw, end at the same x₀ (particle by particle, within 0.01);
- on the linear path one Euler step of the flow-matching ODE equals one DDIM step;
- annealed Langevin (10 levels × 100 steps) ends close to p₀ but is not on the continuous-time p_t between its levels;
- the drift part plus the noise part of the flux equals the same total for λ = 0, 1, 2 (sampling and noising), and dropping the correction changes it;
- the gate counter's net count matches the exact N·ΔP(x > gate) for λ = 0 and 2, while λ = 2 crosses the gate far more often.

## Project structure

```
index.html            page layout and explanatory text (KaTeX from CDN)
theory.html           "Why it works": the theory, on its own page (linked at the top right)
css/style.css         styles (space and light theme tokens, starfield background)
js/core/              math, no DOM: used by the workers and the tests
  rng.js              counter-based RNG (common random numbers across samplers)
  schedules.js        VP / VE / linear paths: α_t, σ_t, f, g, and σ_t/α_t ↔ t
  gmm.js              closed-form p_t, score, posterior, CDFs, sampling
  samplers.js         λ-family (Euler–Maruyama / Heun), DDIM-η, exact transitions, annealed Langevin, break-it hooks
  flux.js             drift and noise parts of the probability flux on the exact p_t
  metrics.js          TV (1D), sliced W1 (2D), Monte-Carlo noise floors
  simulate.js         jobs: lane (with the gate counter), coupling, step sweep
js/worker.js          Web Worker entry point
js/runner.js          one worker per job slot, with cancellation
js/ui/                canvas views, data editor, coupling and experiment tabs, equations
js/state.js           defaults, presets, the four steps and their variants, URL serialization
js/main.js            wiring: controls ↔ state ↔ workers ↔ rendering
tests/                browser-run checks of the core math
```

## Numerical details

- **Common random numbers.** Every Gaussian draw is a hash of (seed, stream, particle, step), so all lanes share the same x_T and the same increments without storing them.
- **Schedules.** VP: β(t) linear from β_min to β_max, f = −½β(t)x, g = √β(t). VE: σ(t) = σ_min(σ_max/σ_min)^t, f = 0, g² = dσ²/dt. Linear: α_t = 1 − s, σ_t = s with s = 0.99 t, f = (d log α_t/dt) x, g² = dσ_t²/dt − 2 (d log α_t/dt) σ_t². It stops at s = 0.99 (σ/α = 99) because f and g² blow up at s = 1.
- **Lanes on different paths.** Each starts at the time where its σ_t/α_t equals the lowest end level among the lanes (80 in step 3, where VE has σ_max = 80), with an exact draw that uses the same random numbers, so every lane starts from the same x/α.
- **Flux.** On the exact p_t, J_drift = ∓(f − c g² ∂_x log p̃_t) p_t with the lane's coefficient c ((1 ± λ²)/2, or ½ when the correction is dropped) and the score it actually uses, J_noise = −λ²/2 · g² ∂_x p_t, and the flux p_t needs is ∓(f p_t − ½ g² ∂_x p_t) (upper sign: sampling). The strips share one symmetric y scale per frame.
- **Gate counter.** At every step (not only at the stored frames) each particle's side of the gate is compared with the previous step. The exact net count is N·(P(x_t > g) − P(x_start > g)); the ± shown is the sampling noise if x_t and x_start were independent.
- **Annealed Langevin.** The steps are split into L = steps / K noise levels t_i = T(1 − i/L). At level i it runs about K steps of x ← x + (h_i/2) ∇log p_{t_i} + √h_i z with h_i = ε (σ²(t_i) + α²(t_i)·0.01²), which is NCSN's rule h_i = ε σ_i² (σ_L = 0.01) on the VE path. For display, the steps are spread evenly over t. Since it has no continuous-time marginal between levels, its dashed outline, its histogram reference (a dotted line in the lane color) and its distance all use the target of its current level, p_{t_i}; the lane subtitle shows the level and its σ/α.
- **Heun for SDEs.** For additive noise, the predictor and the corrector share the same increment ξ = λ g(t) √h z.
- **DDIM-η.** x_s = α_s x̂₀ + √(σ_s² − c²) ε̂ + c z with c² = η² σ_s² (1 − α_t² σ_s² / (α_s² σ_t²)). As the step size goes to 0 this is the continuous family with λ = η.
- **Distances.** TV uses 100 bins with exact bin probabilities from the mixture CDF. Sliced W1 uses 12 directions with the exact CDF of each projected mixture. The noise floor is the expected value for N exact samples.

## References

1. B. D. O. Anderson. Reverse-time diffusion equation models. *Stoch. Proc. Appl.*, 1982.
2. Y. Song et al. Score-based generative modeling through stochastic differential equations. ICLR 2021.
3. J. Song, C. Meng, S. Ermon. Denoising diffusion implicit models. ICLR 2021.
4. T. Karras et al. Elucidating the design space of diffusion-based generative models. NeurIPS 2022.
5. Y. Lipman et al. Flow matching for generative modeling. ICLR 2023.
6. Y. Song, S. Ermon. Generative modeling by estimating gradients of the data distribution. NeurIPS 2019.
7. J. Ho, A. Jain, P. Abbeel. Denoising diffusion probabilistic models. NeurIPS 2020.
8. D. P. Kingma, T. Salimans, B. Poole, J. Ho. Variational diffusion models. NeurIPS 2021.
9. X. Liu, C. Gong, Q. Liu. Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.

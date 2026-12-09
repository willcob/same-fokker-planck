# Same Fokker–Planck, Different Paths

**Topics in System Software (Mathematical Principles of Diffusion Models), Fall 2026 · 기말 프로젝트 설명 문서**

- 이름: Dongwook Kim

## 제출물

| 항목 | 링크 |
|---|---|
| 웹사이트 | https://willcob.github.io/same-fokker-planck/ |
| 이론 페이지 ("Why it works") | https://willcob.github.io/same-fokker-planck/theory.html |
| 소스 코드 | https://github.com/willcob/same-fokker-planck (같은 내용을 `same-fokker-planck.zip`으로도 첨부) |

설치나 빌드 없이 브라우저에서 바로 동작합니다. 로컬에서 실행하려면 폴더에서 `python3 -m http.server 8000`을 실행하고 `http://localhost:8000`을 엽니다. ES module과 Web Worker를 쓰기 때문에 `file://`로 직접 열면 동작하지 않습니다.

---

## 1. 한 줄 요약

PF-ODE, DDIM, DDPM ancestral sampling, reverse-time SDE는 입자를 전혀 다르게 움직이지만, **모든 시점 t에서 같은 분포 p_t**를 가집니다. 이 웹페이지는 그 이유(Fokker–Planck 방정식과 확률 흐름)와 그 한계(궤적, coupling, 이산화, score 오차)를 닫힌 형태의 정답과 비교하며 직접 조작해 볼 수 있게 만든 인터랙티브 시각화입니다.

## 2. 보여주려는 내용

### 2.1 같은 시점, 같은 marginal

모든 λ ≥ 0에 대해 다음 역방향 동역학(λ-family)을 생각합니다.

```
dx = [ f(x,t) − (1+λ²)/2 · g(t)² ∇log p_t(x) ] dt + λ g(t) dw̄
```

λ = 0은 PF-ODE(= DDIM, η = 0), λ = 1은 Anderson의 reverse SDE(= DDPM), λ > 1은 EDM의 "churn"입니다.

샘플러가 만드는 분포를 q라고 하면, λ마다 Fokker–Planck 방정식 자체는 다릅니다. 하지만 그 차이는 **q = p_t에서 0이 되는 Langevin 항** (λ²/2) g² ∇·(q ∇log(q/p_t))뿐입니다. 따라서 p_t가 모든 λ에 공통인 해가 되고, 같은 p_T에서 출발하면 모든 시점에서 marginal이 같습니다.

끝점(p_T → p₀)만 같은 것은 증거가 되지 않습니다. 예를 들어 VP 경로와 linear 경로의 PF-ODE는 끝점이 같아도 중간 분포가 다릅니다. 그래서 이 페이지는 끝점만이 아니라 **모든 시점에서** 정답 p_t와 비교합니다.

### 2.2 확률 흐름(flux)으로 본 이유

1D에서 분포는 확률 흐름 J를 따라서만 바뀝니다(샘플링 방향 시간 τ = T − t).

```
∂p/∂τ = −∂J/∂x,    J = drift 부분 + noise 부분
```

| | 식 (p = p_t, 샘플링 방향) | g²∂ₓp의 계수 |
|---|---|---|
| drift 부분 | (−f + (1+λ²)/2 · g² ∂ₓlog p) · p | (1+λ²)/2 |
| noise 부분 | −(λ²/2) · g² ∂ₓp | −λ²/2 |
| 합 | −f·p + ½ · g² ∂ₓp | **½ (λ 없음)** |

- **drift 부분**은 drift 속도가 그 위치의 입자를 실어 나르는 흐름입니다.
- **noise 부분**은 입자를 무작위로 흔든 결과 밀도가 높은 쪽에서 낮은 쪽으로 생기는 순 흐름(확산)입니다.
- λ가 커지면 score 항이 입자를 봉우리로 **더 세게 모으고**, 노이즈가 **더 세게 흩는데**, p_t 위에서는 둘이 정확히 상쇄됩니다.
- 그래서 개별 입자의 움직임은 λ마다 전혀 다르지만, 순 흐름 J와 분포의 변화는 같습니다.

### 2.3 같지 않은 것

Fokker–Planck 방정식은 한 시점의 분포만 정합니다. 다음은 λ마다 다릅니다.

- 개별 입자의 궤적
- 두 시점의 결합분포(coupling). 예를 들어 같은 x_{t₀}에서 출발했을 때 도착점의 분포 p(x₀ | x_{t₀})
- 이산화 오차와 score 오차에 대한 반응

### 2.4 성립 조건

"모든 시점에서 같은 marginal"은 세 가지 가정 위에서만 성립합니다.

| 가정 | 깨지면 | 페이지에서 확인하는 곳 |
|---|---|---|
| 정확한 score | p_t 위에서도 λ마다 방정식이 달라짐 | 4 · Wrong early score, Drop the correction |
| 시작 분포 = p_T | 방정식은 같지만 시작이 틀림. λ > 0은 Langevin 항 덕분에 p_t로 회복하고, λ = 0은 오차를 그대로 가져감 | 4 · Wrong starting spread |
| 연속 시간 (step이 충분히 작음) | 이산화 오차가 λ와 solver마다 다름 | 1 · 15 steps, 3 · DDIM 25 steps |

### 2.5 DDPM · NCSN · Flow matching

세 모델은 서로 다른 noise 경로 x_t = α_t x₀ + σ_t ε(VP, VE, linear)를 쓰므로 같은 t에서 p_t가 다릅니다. 하지만 x̃ = x_t/α_t, σ̃ = σ_t/α_t로 바꾸면 하나의 과정이 되고, 세 PF-ODE는 노이즈에서 데이터로 가는 같은 사상입니다.

## 3. 페이지 구성과 사용법

화면은 항상 같은 배치(playground)이고, 장면 버튼은 설정값만 바꿉니다.

- **위쪽 카드**: 현재 장면의 제목, 두 줄의 식, λ 표, 짧은 설명과 "what to look at".
  - 첫 줄 **Particles**: 입자가 따르는 λ-family SDE.
  - 둘째 줄 **Density**: 그 밀도의 Fokker–Planck 식을 p_t에서 계산한 것. drift 부분 + noise 부분 = λ가 없는 같은 식("same for every λ")이 표시됩니다. 가정을 깨면(보정 drift 제거, score 오차) 깨진 항이 빨갛게 바뀌고 빨간 ≠가 붙습니다.
  - **λ 표**: lane마다 drift, noise, 합의 식과, g²∂ₓp 계수를 더하는 막대(drift → noise만큼 되돌아옴 → 합 ½)를 보여줍니다. λ를 직접 입력할 수 있습니다.
- **공통 설정 줄**: 데이터 p₀(프리셋 버튼, 드래그 편집기), noise 경로(VP / VE / Linear)와 방향(샘플링 T→0 / 노이징 0→T), 입자 수 N, Break it(일부러 가정 깨기).
- **lane 카드 (A~F, 1~6개)**: 샘플러를 나란히 보여줍니다.
  - 기본은 세 개이고, "+ Add sampler"로 최대 6개까지 추가하고 카드의 ×로 뺄 수 있습니다. 각 lane은 추가·삭제와 상관없이 자기 이름과 색을 유지합니다.
  - 각 카드 안에 그 lane의 설정(on/off, 종류, 경로, λ 또는 η, solver, step 수)이 있습니다.
  - 슬라이더 옆 숫자를 누르면 값을 직접 입력할 수 있습니다(Enter로 적용, Esc로 취소, 범위를 넘으면 끝값으로 맞춤).
  - 각 구름 아래에는 flux strip(현재 t의 drift 부분, noise 부분, 합)이 있습니다.
- **오른쪽 Scenes 패널**: 장면 버튼. 누르면 해당 설정값이 컨트롤에 자동으로 들어가고(바뀐 컨트롤이 잠깐 빛남) 샘플링을 다시 재생합니다. lane 구성도 그 장면의 기본값(세 개)으로 돌아갑니다.
- **아래**: 현재 t의 히스토그램 vs. 정답 p_t, 시간에 따른 정답과의 거리, 그리고 Coupling 탭.
- **Why it works**(오른쪽 위): 이론 설명을 담은 별도 페이지.

### 장면 목록

| 묶음 | 장면 | 보여주는 것 |
|---|---|---|
| — | Free exploration | 현재 설정을 그대로 두고 자유롭게 조작 (gate counter 포함) |
| 1 · Same marginals | Sampling T→0, Noising 0→T, 15 steps (?), 2D ring | 모든 시점에서 세 lane이 같은 p_t. Density 식과 λ 표에서 drift와 noise 부분은 바뀌지만 합은 같음. step이 적으면 λ가 큰 쪽부터 무너짐 |
| 2 · Different paths | 1D, 2D ring | 궤적과 도착점은 다름. PF-ODE는 결정론적 사상, SDE는 섞임. Coupling 탭에서 λ = 1이 정확한 사후분포를 재현 |
| 3 · DDPM · NCSN · FM | PF-ODE on each path, 2D ring, Their own samplers, DDIM 25 steps (?) | 같은 t에서는 다르지만 같은 noise 수준에서는 하나. 세 PF-ODE가 같은 x₀에 도착. 각 모델의 원래 샘플러(DDPM ancestral, NCSN annealed Langevin, FM Euler) |
| 4 · Breaking it | Drop the correction (?), Wrong early score (?), Wrong starting spread (?) | 식 자체가 바뀌는 경우(보정 drift 제거, score 오차)와 식은 같지만 입력이 틀린 경우(시작 분포)의 구분. 시작이 틀리면 SDE는 회복하고 PF-ODE는 오차를 끝까지 가져감 |

(?) 표시가 있는 장면은 먼저 "어느 lane이 p₀에서 벗어날까?"를 예측하게 하고, 재생이 끝난 뒤 정답을 보여줍니다.

### 조작

- 재생 · 정지: 재생 버튼 또는 Space. ← / →: 시간을 조금씩 이동.
- PgDn / PgUp: 다음 · 이전 장면 (발표용 리모컨으로 넘길 수 있음).
- λ 표에 λ를 직접 입력. 열(drift / noise / total)에 마우스를 올리면 그 부분이 모든 lane의 flux strip에서 강조됨.
- 구름의 점을 클릭하면 그 입자를 모든 lane에서 동시에 추적. 빈 곳을 클릭하면 해제.
- "New noise draw": seed를 바꿔 새 초기 노이즈와 Brownian 증분으로 다시 계산.
- "Copy link": 현재 설정 전체가 URL에 저장되어 그대로 공유됨.
- 오른쪽 위 ◐: 우주(기본) / 밝은 테마 전환.

## 4. 주요 시각화 요소

| 요소 | 설명 |
|---|---|
| Sampler lane | 같은 초기 노이즈와 같은 Brownian 증분(공통 난수)을 쓰는 1~6개의 샘플러. |
| 1D 입자 구름 | 점의 **좌우 위치만** 의미가 있습니다. 높이는 입자마다 고정된 값이고 모든 lane에서 같아서, 점은 옆으로만 움직이고 시작 시점에는 모든 lane이 똑같은 그림입니다. 실선은 입자 N개(기본 20,000개, 5,000~40,000 선택)의 히스토그램, 점선은 정답 p_t입니다. |
| 입자 추적 | 점을 클릭하면 같은 입자(같은 x_T, 같은 노이즈)를 모든 lane에서 보여줍니다. 시작점에 "start x = …"가 모든 lane에서 같은 값으로 붙고, 1D에서는 궤적이 위(시작)에서 아래(끝)로 시간에 따라 내려가며 끝점에 "end …"가 표시됩니다. PF-ODE는 매끄러운 곡선, SDE는 들쭉날쭉한 궤적입니다. |
| Density 식 / λ 표 / flux strip | 2.2절의 분해를 식, 표, 그래프로 보여줍니다. flux strip은 정답 p_t 위에서 계산한 drift 부분(lane 색), noise 부분(회색), 합(흰 선)이고, 모든 lane이 같은 눈금입니다. 가정이 깨진 lane은 p_t에 필요한 flux가 빨간 점선으로 함께 그려집니다. |
| 히스토그램 vs. 정답 | 현재 t에서 각 lane의 히스토그램과 닫힌 형태의 p_t. |
| 거리 곡선 | 시간에 따른 정답과의 거리(1D: total variation, 2D: sliced W₁). 회색 띠는 정답에서 N개를 직접 뽑았을 때의 Monte-Carlo noise floor로, 이 근처면 정답과 구별할 수 없다는 뜻입니다. |
| Same t / Same noise level | lane을 같은 t로 맞추거나, 같은 σ_t/α_t로 맞추고 x_t/α_t로 그림. |
| Particles / Paths over time | 현재 시점의 입자 구름, 또는 x–t 평면의 정답 밀도 위의 궤적. |
| Coupling 탭 | 중간 시점 t₀의 한 점 x_{t₀}에 입자 2,000개를 놓고 각 샘플러로 끝까지 돌려 도착점 분포를 그립니다. PF-ODE는 2,000개 모두 한 점, λ = 1은 정확한 사후분포 p(x₀ \| x_{t₀}), λ = 2는 그보다 넓음. 1D에서는 lane별 결합분포 (x_{t₀}, x₀)도 보여줍니다. 이 조건부 분포를 모든 x_{t₀} ~ p_{t₀}에 대해 평균하면 모든 lane이 다시 p₀가 됩니다. |
| Annealed Langevin | 레벨 사이에는 연속 시간의 p_t가 없으므로, 현재 레벨의 목표 분포와 비교합니다(lane 부제목에 레벨과 목표 σ/α 표시). |

## 5. 구현

- **정적 웹사이트**: HTML · CSS · JavaScript(ES module), 빌드 단계 없음. 수식은 KaTeX(CDN). GitHub Pages로 배포.
- **정답이 있는 장난감 모델**: 데이터는 1D · 2D Gaussian mixture입니다. 그래서 모든 t에서 p_t, score ∇log p_t, 사후분포 p(x₀ | x_t), 사영 CDF가 닫힌 형태로 계산됩니다. 신경망을 학습하지 않고, 모든 샘플러를 정확한 정답과 비교합니다.
- **샘플러**: λ-family(Euler–Maruyama, Heun), DDIM-η, exact transitions(DDIM-η에서 x̂₀ 대신 정확한 사후분포에서 x₀를 뽑음), NCSN annealed Langevin.
- **Noise 경로**: VP(β 선형), VE(σ 기하급수), linear(flow matching, s = 0.99 t에서 멈춤).
- **공통 난수**: 모든 Gaussian 난수를 (seed, stream, 입자, step)의 해시로 만들어, 저장하지 않고도 모든 lane이 같은 x_T와 같은 증분을 씁니다.
- **병렬 계산**: lane마다 Web Worker 하나. 슬라이더를 움직이는 동안은 적은 N으로 미리보기를 보여주고, 놓으면 전체 N으로 다시 계산합니다. 설정이 바뀌면 이전 계산을 취소하여, 늦게 끝난 계산이 현재 결과를 덮어쓰지 않습니다.
- **거리와 noise floor**: TV는 혼합분포 CDF로 계산한 정확한 bin 확률로 100개 bin에서, sliced W₁은 12개 방향의 정확한 사영 CDF로 계산합니다. noise floor는 정답에서 N개를 뽑았을 때의 기댓값입니다.

### 코드 구조

```
index.html        메인 페이지
theory.html       "Why it works" 이론 페이지
css/style.css     스타일 (우주 / 밝은 테마)
js/core/          수학 (DOM 없음, worker와 테스트에서 사용)
  rng.js          공통 난수용 counter-based RNG
  schedules.js    VP / VE / linear 경로
  gmm.js          닫힌 형태의 p_t, score, 사후분포, CDF, 샘플링
  samplers.js     λ-family, DDIM-η, exact transitions, annealed Langevin, break-it
  flux.js         probability flux의 drift / noise 부분
  metrics.js      TV, sliced W₁, noise floor
  simulate.js     lane 시뮬레이션, coupling
js/worker.js, js/runner.js   Web Worker와 작업 관리 (취소 포함)
js/ui/            캔버스 그림, 데이터 편집기, Coupling 탭, 수식
js/state.js       기본값, 프리셋, 장면, URL 저장
js/main.js        컨트롤 ↔ 상태 ↔ worker ↔ 그림 연결
tests/            브라우저에서 실행하는 수학 검증
```

## 6. 검증

`tests/index.html`을 열면 핵심 수학을 브라우저에서 검증합니다. 현재 **33개 검사 모두 통과**합니다. 주요 항목은 다음과 같습니다.

- 닫힌 형태의 score가 유한차분 ∇log p_t와 일치 (1D, 2D).
- 닫힌 형태의 p_t가 Fokker–Planck 방정식을 만족 (VP, VE, linear).
- 사후평균이 Tweedie 공식과 일치. 단일 Gaussian에서 PF-ODE가 정확한 선형 흐름과 일치.
- λ ∈ {0, 1, 2}(EM, 1000 step, N = 40k)의 히스토그램이 t = 0.6, 0.3, 0에서 noise floor 안에서 p_t와 일치 (TV ≈ 0.015). VE, DDIM, exact transitions, 노이징 방향, 2D도 같은 방식으로 확인.
- 보정 drift를 빼면 실제로 p_t에서 벗어남.
- Coupling: PF-ODE는 고정된 x_{t₀}를 한 점으로 보내고, λ = 1은 정확한 사후분포를 재현.
- VP, VE, linear의 PF-ODE를 같은 σ/α = 80, 같은 난수에서 출발시키면 입자별로 같은 x₀에 도착 (2000개 입자에서 최대 차이 0.0013).
- linear 경로에서 flow-matching ODE의 Euler 한 step = DDIM 한 step.
- drift 부분 + noise 부분의 flux가 λ = 0, 1, 2에서 같은 합 (샘플링, 노이징 모두). 보정을 빼면 합이 달라짐.
- Annealed Langevin(10 레벨 × 100 step)은 끝에서 p₀에 가깝지만, 레벨 사이에는 연속 시간의 p_t 위에 있지 않음.

장면에서 관찰되는 결과 (1D, N = 20,000, 500 step, 최종 TV, noise floor ≈ 0.024):

| 설정 | λ = 0 (PF-ODE) | λ = 1 | λ = 2 |
|---|---|---|---|
| 가정이 모두 맞음 | 0.025 | 0.025 | 0.025 |
| Wrong early score (t > T/2에서만 score 오차) | **0.556** | 0.023 | 0.025 |
| Wrong starting spread (x_T 분포 1.5배) | **0.20** | 0.026 | 0.025 |
| Drop the correction (보정 drift 제거) | 0.025 | **0.487** | **0.661** |

- 가정이 모두 맞으면 세 lane 모두 noise floor 위에 있습니다.
- score 오차가 초반에만 있거나 시작 분포가 틀리면, SDE는 Langevin 항 덕분에 p_t로 회복하고 PF-ODE는 오차를 끝까지 가져갑니다.
- 보정 drift를 빼면 λ > 0인 lane의 식 자체가 바뀌어 p₀에서 벗어납니다. λ = 0은 뺄 보정이 없어 그대로입니다.
- 15 step에서는 PF-ODE(Heun)가 여전히 정확하고, λ = 1(Euler–Maruyama)은 p₀에서 벗어나며, λ = 2.5는 발산합니다.
- 25 step DDIM(η = 0, 1)은 p₀에서 벗어나지만, 정확한 사후분포에서 뽑는 exact transitions는 정확합니다.

## 7. 한계

- 데이터가 1D · 2D Gaussian mixture인 장난감 모델입니다. 정답을 계산하기 위한 선택이지만, 고차원 실제 데이터의 동작을 그대로 보여주지는 않습니다.
- 학습된 score의 오차는 직접 다루지 않고, 정확한 score에 인위적인 섭동(배율, 매끄러운 오차장)을 주어 흉내 냅니다.
- flux strip과 λ 표는 1D에서만 보여줍니다.
- Annealed Langevin은 연속 시간 과정이 아니므로, 화면에서는 step을 시간 축에 고르게 펼쳐 놓았습니다.
- Linear 경로는 s = 1에서 계수가 발산하므로 s = 0.99(σ/α = 99)에서 멈춥니다.
- 모든 계산이 브라우저에서 돌기 때문에 입자 수는 최대 40,000개입니다.

## 8. 참고문헌

1. B. D. O. Anderson. Reverse-time diffusion equation models. *Stochastic Processes and their Applications*, 1982.
2. Y. Song et al. Score-based generative modeling through stochastic differential equations. ICLR 2021.
3. J. Song, C. Meng, S. Ermon. Denoising diffusion implicit models. ICLR 2021.
4. T. Karras et al. Elucidating the design space of diffusion-based generative models. NeurIPS 2022.
5. Y. Lipman et al. Flow matching for generative modeling. ICLR 2023.
6. Y. Song, S. Ermon. Generative modeling by estimating gradients of the data distribution. NeurIPS 2019.
7. J. Ho, A. Jain, P. Abbeel. Denoising diffusion probabilistic models. NeurIPS 2020.
8. D. P. Kingma, T. Salimans, B. Poole, J. Ho. Variational diffusion models. NeurIPS 2021.
9. X. Liu, C. Gong, Q. Liu. Flow straight and fast: learning to generate and transfer data with rectified flow. ICLR 2023.

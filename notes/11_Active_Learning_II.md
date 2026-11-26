# 11. Active Learning II — Bayes by Backprop · Loss Prediction · VAAL · MAL

> **한 줄 요약**: L10은 손으로 만든 점수(entropy, QBC)와 MC Dropout·BALD로 "모델이 모르는 sample"을 골랐어. 이 강의는 그 다음이야. **uncertainty를 더 제대로 재고**, **고르는 점수 자체를 학습하고**, **uncertainty 말고 "labeled set이 덜 덮는 곳"도 보는** 방법들이야.
> - **Bayes by Backprop** (p.4–9): weight 하나하나를 분포(μ, σ)로 배워. 진짜 posterior와의 KL을 줄이고, reparameterization $w=\mu+\log(1+e^\rho)\circ\epsilon$으로 학습해. 추론 땐 weight를 여러 번 뽑아 예측 퍼짐 = epistemic uncertainty. MC Dropout보다 "more principled but computationally expensive" (p.9).
> - **Loss Prediction** (p.10–15): unlabeled sample의 **training loss를 예측**하는 작은 module을 붙여. 예측 loss가 큰 top-K를 사람에게 보내. loss 크기가 학습 중에 계속 변해서 MSE 대신 **pair ranking loss**로 배워 (p.12–13).
> - **VAAL** (p.16–22): "가장 uncertain한 것" 대신 "**labeled set이 가장 덜 대표하는 것**"을 골라. β-VAE latent space에서 discriminator가 labeled/unlabeled를 구별하고, "unlabeled"로 분류되는 sample을 query해 (p.19).
> - **MAL** (p.23–31): VAAL에 uncertainty를 더해. F는 entropy를 **줄이고** C는 **키우는** minimax 게임, D 점수 0 근처 + entropy 높은 sample을 골라 (p.28–30).
> - **Design Principles** (p.32): Uncertainty · Representativeness · Learning Impact. "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."

> 출처: Donghyeon Cho 교수, 고급표현학습 강의자료 `lectures/11_Active_Learning_II.pdf` (33p).
> - PDF 메타데이터 제목은 `[2026][W11] Active Learning II.pptx`인데, 일정표(`exam/PLAYBOOK.md` 0.2)엔 **W13 11/26**이야. L08–L10처럼 두 칸 밀려 있어. 시험과는 무관해.
> - p.4와 p.5는 같은 슬라이드야 (같은 내용이 두 번 나와).
> - p.2 목차는 "Deep Active Learning → Uncertainty in Parameter Space, Loss Prediction" 두 항목뿐인데, 본문엔 Adversarial Setup(VAAL), MAL, Design Principles도 있어 ← 목차엔 두 항목만. 노트 섹션은 본문 헤더를 따랐어.

> 보충: 원 논문 (웹 확인)
> - Bayes by Backprop — Blundell, Cornebise, Kavukcuoglu & Wierstra, "Weight Uncertainty in Neural Networks", **ICML 2015** (slide 일치)
> - Learning Loss — Yoo & Kweon, "Learning Loss for Active Learning", **CVPR 2019** (slide엔 "Yoo et al.")
> - VAAL — Sinha, Ebrahimi & Darrell, "Variational Adversarial Active Learning", **ICCV 2019** (slide 일치)
> - MAL — Ebrahimi, Gan, Chen, Biamby, Salahi, Laielli, Zhu & Darrell, "Minimax Active Learning", **arXiv 2012.10467** (v1 2020-12, v2 2021-03; slide엔 "2021", 학회 표기 없음). VAAL과 저자가 겹쳐서 "Extend VAAL"이 자연스러워.

**기말 흐름에서 이 강의의 자리**: L10과 한 쌍이야.
1. L10의 질문은 "label budget이 한정돼 있을 때 어느 unlabeled sample에 label을 다나?"였고, 답은 대부분 **uncertainty**였어 (LC·Margin·Entropy → QBC → MC Dropout + BALD).
2. L10 p.23은 한계 세 개로 끝났어: hand-crafted · computationally expensive · separate objectives → **"Can we learn the acquisition function directly using deep neural networks?"**
3. L11은 이 질문에 세 방향으로 답해.
   - uncertainty를 **parameter space에서 직접** 모델링 (BBB, MC Dropout의 원리적 버전)
   - 고르는 점수를 **network가 학습** (Loss Prediction, VAAL의 discriminator)
   - 기준을 **섞기**: uncertainty + representativeness (MAL) → p.32 Design Principles
4. 그래도 label은 여전히 **사람(oracle)**이 달아. 모델이 정하는 건 "어느 걸 물어볼지"야. L06–L07 pseudo label과 헷갈리지 마.

---

## 이 강의의 큰 그림

```
L10 끝 질문 (p.23): "Can we learn the acquisition function directly using deep neural networks?"
                     + MC Dropout은 Bayesian의 "근사"였어 (L10 p.27)

Part 1. Uncertainty in Parameter Space: Bayes by Backprop (p.3–9)  [Blundell, ICML 2015]
 │  key idea: weight = 분포  w ~ q(w|θ), θ = (μ, σ)   "mean and variance of the weights" (p.5)
 │  training: L(θ) = KL[q(w|θ) ‖ p(w|D)]                       ← true posterior
 │                 = KL[q(w|θ) ‖ p(w)] − E_q[log p(D|w)]       ← prior에 가깝게 + data 설명 (p.6)
 │  process: ε ~ N(0,I) → w = μ + log(1+exp ρ)∘ε (non-negativity) → θ = (μ, ρ)
 │           → f(w,θ) = log q − log p(w)p(D|w) → μ, ρ로 gradient (p.7)
 │  inference: weight 여러 번 sampling → 여러 번 forward → 예측 퍼짐 = epistemic (p.8)
 │  vs MC Dropout (p.9): dropout masks · approximate · simple & efficient
 │                     ↔ network weights · explicit BNN · more principled but expensive
 │
Part 2. Loss Prediction: Learning Loss for Active Learning (p.10–15)  [Yoo & Kweon, CVPR 2019]
 │  key idea: unlabeled sample의 training loss를 예측 → 예측 loss 큰 것(어려운 것) query (p.10)
 │  module: lightweight, input = backbone 중간 feature, output = predicted loss (p.11)
 │  학습: 절대 loss는 학습 중 계속 변함 → MSE (l − l̂)² unstable (p.12)
 │        → pair ranking: max(0, −1(l_i,l_j)·(l̂_i − l̂_j) + ε), "which is harder" (p.13)
 │  pipeline: unlabeled pool → predicted losses → human oracles annotate top-K (p.14)
 │  결과: random · entropy · core-set보다 나음, "better than hand-crafted" (p.15)
 │
Part 3. Adversarial Setup: VAAL (p.16–22)  [Sinha, Ebrahimi & Darrell, ICCV 2019]
 │  질문 바꾸기: "most uncertain?" → "least represented by the current labeled set?" (p.16)
 │  ① β-VAE로 labeled + unlabeled를 shared latent space에 (L_VAE = λ1 L_rec + λ2 L_adv) (p.17)
 │  ② discriminator D: z가 labeled(1)인가 unlabeled(0)인가 (L_D) (p.18)
 │  ③ "classified as unlabeled" = poorly represented → query (p.19)
 │  ④ labeled set에 추가 → task learner 재학습 (p.20)
 │  "distribution coverage, not prediction uncertainty" (p.20)
 │  결과·이유: MC Dropout·DBAL보다 나음, 작은 budget에서 특히, calibrated 확률 필요 없음 (p.21–22)
 │
Part 4. Minimax Active Learning, MAL (p.23–31)  [Ebrahimi et al., 2021]
 │  "Extend VAAL by combining representativeness and uncertainty" (p.23)
 │  F (encoder): shared latent, distribution gap 줄이기        → entropy MIN (descent)
 │  C (classifier): unlabeled 예측 entropy 키우기             → entropy MAX (ascent)
 │  D (discriminator): labeled vs unlabeled, representativeness (p.24–26, 29)
 │  Step 1: labeled에 CE (F, C)   Step 2: min_F max_C L_Ent (p.28)
 │  고르기: D score → 0 (unfamiliar) + entropy 높음 (uncertain) (p.30)
 │  결과: 모든 budget에서 best, 5–10%에서 제일 큰 차이, 둘 섞기 > 하나만 (p.31)
 │
Part 5. Design Principles (p.32)
 │  Uncertainty (least confident) · Representativeness (cover the unlabeled distribution)
 │  · Learning Impact (improve the model the most)
 │  → "combines multiple acquisition criteria rather than relying on a single heuristic"
 │
Next. Masked AutoEncoder (MAE) (p.33)
```

**핵심 질문**
1. Bayes by Backprop은 무엇을 배워?
   - weight 하나의 값이 아니라 **분포** $q(w|\theta)$. "the mean and variance of the weights" (p.4–5).
2. BBB는 무엇을 최소화하고, 풀면 어떤 두 항이 돼?
   - $\mathrm{KL}[q(w|\theta)\|p(w|\mathcal D)]$ = $\mathrm{KL}[q\|p(w)]$(prior) − $\mathbb E_q[\log p(\mathcal D|w)]$(likelihood) (p.6).
3. sampling을 하는데 어떻게 backprop을 해? σ는 왜 $\log(1+e^\rho)$야?
   - reparameterization: 무작위는 $\epsilon\sim\mathcal N(0,I)$이 맡고 $w=\mu+\sigma\circ\epsilon$. σ는 "To ensure non-negativity" (p.7).
4. BBB와 MC Dropout은 뭐가 같고 뭐가 달라?
   - 같은 점: 여러 번 stochastic forward → 예측 퍼짐 = epistemic (p.8).
   - 다른 점: dropout masks ↔ network weights, approximate ↔ explicit, efficient ↔ principled but expensive (p.9).
5. Loss Prediction은 무엇을 예측하고, 왜 MSE가 아니라 ranking으로 배워?
   - unlabeled sample의 **training loss**. 절대 loss가 학습 중 변해서 MSE는 unstable → 두 sample 중 "누가 더 어렵나"만 (p.10–13).
6. VAAL은 어떤 질문으로 바꿨고, 누구를 query해?
   - "least represented by the current labeled set?" (p.16). discriminator가 **unlabeled로 분류**한 sample (p.19).
7. MAL은 VAAL에 뭘 더했고, F와 C는 각각 entropy를 어떻게 해?
   - uncertainty(entropy)를 더함 (p.23). **F minimize, C maximize** (p.28–29). 고르기: D → 0 + entropy 높음 (p.30).
8. 요즘 AL을 설계할 때 보는 세 기준은?
   - Uncertainty · Representativeness · Learning Impact, 여러 기준을 섞어 (p.32).

---

## 1. Uncertainty in Parameter Space: Bayes by Backprop (p.3–9)

> 원 논문: Blundell, Cornebise, Kavukcuoglu & Wierstra, "Weight Uncertainty in Neural Networks", ICML 2015. 슬라이드 cite "Blundell et al., ICML 2015"와 일치.
> L10 3장의 연장이야. L10은 epistemic uncertainty를 **여러 모델의 흉내**(ensemble, MC Dropout의 dropout mask)로 쟀어. 여기선 처음부터 **weight 하나하나에 분포**를 둬. 섹션 제목 "Uncertainty in Parameter Space"가 그 뜻이야: uncertainty를 출력 확률이 아니라 **parameter(weight) 공간**에서 잰다.

```
1.1 Key idea: weight = 값 하나 → 분포 q(w|θ), θ=(μ,σ)       ── "learning the mean and variance of the weights"
1.2 Training: KL[q ‖ true posterior] → KL[q ‖ prior] − E_q[log likelihood]   ── variational inference
1.3 Process: ε~N(0,I) → w = μ + log(1+exp ρ)∘ε → f(w,θ) → ∇μ,∇ρ   ── reparameterization trick, softplus
1.4 Inference: weight 여러 벌 샘플 → 여러 번 forward → 흔들림 = epistemic
    vs MC Dropout: dropout mask 샘플(근사, 쌈) ↔ weight 샘플(명시적, 원리적, 비쌈)
```

### 1.0 먼저 깔 용어

- **Bayesian Neural Network (BNN)**: weight $w$를 고정된 숫자가 아니라 **확률변수**로 보는 network. 학습 결과도 숫자 한 벌이 아니라 weight에 대한 **분포**야.
- **prior** $p(w)$: data를 보기 **전에** weight에 대해 가진 믿음 (예: "weight는 대충 0 근처"를 표현하는 Gaussian). 슬라이드: "Prior belief about the network weights / Before observing any training data."
- **likelihood** $p(\mathcal D\mid w)$: 이 weight라면 지금 data가 나올 확률. "Measures how well the weights explain the training data." 평소 학습의 NLL(cross-entropy)이 $-\log$ likelihood야.
- **posterior** $p(w\mid\mathcal D)$: data를 본 **뒤**의 weight 분포. "The target distribution we want to estimate."
- **evidence** $p(\mathcal D)$: 정규화 상수. "Ensures the posterior is a valid probability distribution." $w$를 다 적분한 값이라 $\theta$와 상관없어.
- **Bayes rule**: $p(w\mid\mathcal D) = \dfrac{p(\mathcal D\mid w)\,p(w)}{p(\mathcal D)}$. 문제는 deep network에선 $p(\mathcal D)=\int p(\mathcal D\mid w)p(w)dw$를 계산할 수 없다는 거야.
- **variational inference (변분 추론)**: 계산 못 하는 posterior 대신, 다루기 쉬운 분포 $q(w\mid\theta)$(예: weight마다 독립 Gaussian)를 정하고 posterior와의 **KL이 최소**가 되게 $\theta$를 최적화해. 적분 문제를 **최적화 문제**로 바꾸는 거야.
- **KL divergence**: $\mathrm{KL}[q\|p] = \int q\log\frac{q}{p}$. 두 분포가 같으면 0, 다를수록 커. 대칭이 아니야 (L10 QBC에서 본 그 KL).
- **reparameterization trick**: 샘플링을 "parameter 없는 noise + 결정론적 변환"으로 바꿔서 샘플링을 통과해 gradient를 보내는 기술 (1.3).
- **softplus**: $\log(1+\exp\rho)$. 어떤 실수 $\rho$든 **양수**로 바꿔 줘.

---

### 1.1 Bayes by Backprop: Key Idea (p.4–5)

**한 줄**: network의 weight 하나하나를 숫자 대신 **평균·퍼짐을 가진 분포**로 학습해서, weight 자체의 uncertainty를 직접 재는 방법.

**슬라이드 원문** (p.4와 p.5는 같은 슬라이드)
- "Measures **weight uncertainty** in neural networks **directly**."
- "Learn a **distribution over network weights**, instead of a single deterministic weight."
- "Approximate the Bayesian posterior using **variational inference**."
- $w \sim q(w\mid\theta), \qquad \theta = (\mu, \sigma)$
- "Bayesian NNs **can be viewed as** learning the mean and variance of the weights."

<img src="../assets/lecture11/p005_bbb_weights.png" width="480">

> 그림 읽기: 왼쪽은 보통 backprop network라 화살표마다 숫자 하나(0.5, 0.1 …). 오른쪽은 Bayes by Backprop이라 화살표마다 작은 **종 모양 분포**가 붙어. "Left: each weight has a fixed value … Right: each weight is assigned a distribution" (L11 p.4–5, 원 논문 Figure 1).

**문제 (왜 필요해?)**
- L10 Entropy Sampling 같은 점수는 출력 확률 하나만 봐 (L10 p.13). L10 p.25는 AL이 epistemic을 겨냥한다고 했는데, 출력 확률 하나로는 aleatoric과 epistemic이 섞여 있어 구분하기 어렵다는 건 notes의 해석이야 (슬라이드 밖).
- ensemble(L10 p.26)은 epistemic을 잘 재지만 network를 여러 개 학습해야 해서 비싸.
- MC Dropout(L10 p.27)은 dropout mask로 ensemble을 흉내 내지만 어디까지나 **근사**야.
- → "모델이 얼마나 모르나"를 weight 수준에서 **직접**, **명시적으로** 표현할 수 없을까?

**핵심**
- weight $w$를 분포 $q(w\mid\theta)$에서 뽑아 써. 학습하는 건 $w$가 아니라 분포의 parameter $\theta=(\mu,\sigma)$야.
  - $\mu$: weight의 "대표값". 보통 network의 weight 역할이야.
  - $\sigma$: weight의 "자신 없음". 크면 이 weight가 어떤 값이어야 하는지 아직 모른다는 뜻이야.

> 보충 (슬라이드 밖, 직관): 보통 data가 많이 받쳐 주는 weight는 $\sigma$가 작아지고, data가 별 말 안 하는 weight는 $\sigma$가 prior 쪽으로 남아. 어디까지나 대략적인 직관이야 (mean-field Gaussian $q$는 uncertainty를 과소평가하는 경향도 알려져 있어).

- $q$를 진짜 posterior에 맞추는 방법이 **variational inference**(1.2)야.

**왜 돼?** (보충, 슬라이드 밖 직관)
- forward마다 weight를 새로 뽑으면 network가 매번 조금씩 다른 함수가 돼. weight 분포 하나로 무한히 많은 network를 표현하는 ensemble처럼 볼 수 있어 (비유).
- $\sigma$가 큰 weight가 많이 쓰이는 입력일수록 예측이 크게 흔들리는 경향이 있어 → 그 흔들림을 epistemic uncertainty로 써 (1.4, p.8).

**표기 주의**
- "mean and **variance**"라고 했지만 $\theta$에 든 건 $\sigma$(표준편차)야. 같은 정보라 의미 차이는 없어 ← 표기 혼동만 조심.
- p.7에선 $\theta=(\mu,\rho)$로 바뀌어 (1.3). $\sigma$는 $\rho$에서 계산돼.
- hedge: "**can be viewed as**" 원문 유지.

**차이**: 보통 network = weight 한 벌(point estimate), BBB = weight **분포** (parameter가 weight마다 $\mu$, $\sigma$ 두 개라 2배, notes 보충).

> RL 짝 (슬라이드 밖, 시험 범위 아님): Bootstrapped DQN·Q ensemble이 Q 값에 대한 epistemic uncertainty를 head 여러 개로 표현하는 것과 동기가 같아. BBB는 그걸 weight 분포 하나에 담아. posterior에서 weight 한 벌을 뽑아 그 network로 행동하면 Thompson sampling식 exploration이 돼 (실제 BBB 논문도 contextual bandit 실험을 해. 시험 범위 아님).

---

### 1.2 Training: Variational Objective (p.6)

**한 줄**: 우리 분포 $q(w\mid\theta)$와 true posterior의 KL을 줄이는데, 전개하면 "prior에서 너무 멀어지지 마(KL)" + "data를 잘 설명해(likelihood)" 두 항이 돼.

**슬라이드 원문**: "Learn the weight distribution by minimizing" (식으로 이어짐) / "Sample weights during optimization (**reparameterization trick**)."

$$
\begin{aligned}
\mathcal{L}(\theta) &= \mathrm{KL}\big[q(\mathbf{w}\mid\theta)\,\|\,p(\mathbf{w}\mid\mathcal{D})\big] \qquad \leftarrow \text{"true posterior"}\\
&= \int q(\mathbf{w}\mid\theta)\log\frac{q(\mathbf{w}\mid\theta)}{p(\mathbf{w})\,p(\mathcal{D}\mid\mathbf{w})}\,d\mathbf{w}\\
&= \mathrm{KL}\big[q(\mathbf{w}\mid\theta)\,\|\,p(\mathbf{w})\big] - \mathbb{E}_{q(\mathbf{w}\mid\theta)}\big[\log p(\mathcal{D}\mid\mathbf{w})\big]\\
&\approx \log q(\mathbf{w}\mid\theta) - \log p(\mathbf{w})\,p(\mathcal{D}\mid\mathbf{w})
\end{aligned}
$$

식 아래 원문: "monte carlo sampling; $q(\mathbf w\mid\theta)$ & $p(\mathbf w)$ are close."

<img src="../assets/lecture11/p006_bbb_objective.png" width="420">
<img src="../assets/lecture11/p006_bbb_terms.png" width="380">

> 그림 읽기: 왼쪽 식은 위에서 아래로 읽어. 빨간 상자가 **true posterior** $p(w\mid\mathcal D)$야. 오른쪽 상자가 네 기호(prior · likelihood · posterior · evidence)의 뜻이야. 첫 줄의 KL 상대는 posterior, 셋째 줄의 KL 상대는 **prior**라는 게 핵심 (L11 p.6).

**유도 (한 줄씩, notes 보충 — 슬라이드엔 결과 줄만)**
1. KL 정의를 써: $\mathrm{KL}[q\|p(w\mid\mathcal D)] = \int q(w\mid\theta)\log\dfrac{q(w\mid\theta)}{p(w\mid\mathcal D)}dw$.
2. Bayes rule $p(w\mid\mathcal D) = p(\mathcal D\mid w)p(w)/p(\mathcal D)$를 분모에 대입해.
3. $= \int q\log\dfrac{q}{p(w)p(\mathcal D\mid w)}dw + \log p(\mathcal D)\underbrace{\int q\,dw}_{=1}$.
4. $\log p(\mathcal D)$(evidence)는 $\theta$와 **무관한 상수**라서 최적화할 땐 버려. 슬라이드 둘째 줄이 이 상수를 뺀 식이야 ← 그래서 첫 줄과 둘째 줄은 엄밀히 "="가 아니라 **상수 $\log p(\mathcal D)$만큼 차이**나. 최소화하는 $\theta$는 같아.
5. log를 둘로 쪼개: $\int q\log\dfrac{q}{p(w)}dw - \int q\log p(\mathcal D\mid w)dw$.
6. 앞은 KL 정의, 뒤는 기댓값 정의 → $\mathrm{KL}[q\|p(w)] - \mathbb{E}_q[\log p(\mathcal D\mid w)]$ (셋째 줄).
7. 기댓값·KL 적분을 $w\sim q(w\mid\theta)$ **샘플로 근사**(Monte Carlo)하면 넷째 줄 $\log q(w\mid\theta) - \log p(w) - \log p(\mathcal D\mid w)$.

**두 항 풀이 (셋째 줄)**
| 항 | 뜻 | 줄이면 |
|---|---|---|
| $\mathrm{KL}[q(w\mid\theta)\|p(w)]$ | 학습한 분포가 **prior**에서 얼마나 멀어졌나 | $q$가 prior 쪽으로 (prior가 넓으면 넓고 단순하게; regularizer) |
| $-\mathbb{E}_q[\log p(\mathcal D\mid w)]$ | 뽑은 weight로 data를 얼마나 못 설명하나 (평균 NLL) | $q$가 data를 잘 맞히는 weight 쪽으로 → 좁고 정확하게 |

> 보충 (슬라이드 밖, 직관): 두 항의 줄다리기가 uncertainty를 만든다고 보면 돼. 보통 data가 많이 받쳐 주는 weight는 likelihood 항 쪽으로 $\sigma$가 작아지고, data가 별 말을 안 하는 weight는 KL 항 쪽으로 prior와 비슷하게 남아. 대략적인 직관이야.
- 마지막 문장 "monte carlo sampling; q(w|θ) & p(w) are close." ← 의미가 애매해. 앞부분은 "≈는 Monte Carlo 근사"라는 뜻이 분명해. 뒷부분은 KL 항이 $q$를 prior 쪽으로 당긴다는 뜻으로 읽는 게 자연스러워 (원문 유지).

**예시로 보면** (설명용 숫자): 어떤 weight를 $q = \mathcal N(\mu{=}0.8, \sigma{=}0.05)$로 학습했다면 "이 weight는 0.8 근처가 확실"이야. 다른 weight가 $\mathcal N(0.1, 1.0)$로 남았다면(prior가 $\mathcal N(0,1)$일 때) "data가 이 weight에 대해 거의 말해 주지 않았다"는 뜻이야.

**시험 함정**
- "BBB minimizes the KL divergence between q and the **prior**" → 출발 식은 **true posterior**와의 KL이야. prior와의 KL은 전개 후 나오는 **한 항**일 뿐이야.
- "The evidence p(D) must be computed during training" → False. $\theta$와 무관한 상수라 빠져.
- likelihood ↔ posterior 정의 바꾸기: likelihood = $p(\mathcal D\mid w)$ "how well the weights explain the training data", posterior = $p(w\mid\mathcal D)$ "the target distribution we want to estimate".

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 셋째 줄 식을 **variational free energy**(= −ELBO)라고 불러. VAE loss(−reconstruction + KL to prior, L11 p.17 $\mathcal L_{VAE}$)와 같은 모양이야. VAE는 latent $z$에, BBB는 weight $w$에 분포를 둔다는 차이만 있어. diffusion(DDPM)의 loss도 ELBO에서 나온 같은 계열의 식이야. (flow matching은 ELBO가 아니라 velocity regression loss라 계열이 달라.)

---

### 1.3 Reparameterization Trick & the BBB Process (p.7)

**한 줄**: 무작위성을 표준 정규 noise $\epsilon$에 몰아서 $w = \mu + \sigma\circ\epsilon$로 만들면, 샘플링을 거쳐도 $\mu$와 $\rho$로 gradient를 보낼 수 있어.

**슬라이드 원문** ("The process of Bayes-by-backprop can be summarized as:")
1. Sample $\epsilon \sim \mathcal{N}(0, I)$
2. Let $\mathbf{w} = \mu + \log(1+\exp(\rho)) \circ \epsilon$ ← 빨간 상자: "**To ensure non-negativity**"
3. Let $\theta = (\mu, \rho)$
4. Let $f(\mathbf{w},\theta) = \log q(\mathbf{w}\mid\theta) - \log p(\mathbf{w})p(\mathcal{D}\mid\mathbf{w})$
5. Calculate the gradient of $f(\mathbf{w},\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$.
6. Uncertainty is measured by sampling different model weights during inference.

<img src="../assets/lecture11/p007_bbb_process.png" width="480">

> 그림 읽기: 1→6 순서로 위에서 아래로 읽어. 빨간 상자 $\log(1+\exp\rho)$가 표준편차 $\sigma$고, 화살표 설명 "To ensure non-negativity"가 이 변환을 쓰는 이유야. 1–5는 학습 한 step, 6은 inference (L11 p.7).

**문제**: "$w\sim\mathcal N(\mu,\sigma^2)$에서 뽑아"는 무작위 연산이라 $\partial w/\partial\mu$를 정의할 수 없어 → backprop이 끊겨.

**어떻게** (단계별 풀이)
1. **noise 뽑기**: $\epsilon\sim\mathcal N(0,I)$. $\epsilon$엔 학습할 parameter가 없어. 무작위성은 전부 여기에.
2. **weight 만들기**: $w = \mu + \sigma\circ\epsilon$, $\sigma = \log(1+\exp\rho)$.
   - $\circ$ = 원소별 곱. weight마다 자기 $\mu,\rho,\epsilon$이 있어.
   - 이제 $w$는 $\mu,\rho$의 **결정론적 함수**야: $\partial w/\partial\mu = 1$, $\partial w/\partial\rho = \epsilon\cdot\text{sigmoid}(\rho)$ (softplus의 미분이 sigmoid, notes 보충).
3. **학습 변수 정의**: $\theta=(\mu,\rho)$. $\sigma$ 대신 $\rho$를 직접 학습해.
4. **loss**: $f(w,\theta)$ = 1.2 넷째 줄(샘플 하나로 근사한 loss). 세 항: $\log q$(뽑은 weight의 q 아래 log 확률) − $\log p(w)$(prior) − $\log p(\mathcal D\mid w)$(data fit).
5. **update**: $f$의 gradient를 $\mu$와 $\rho$에 대해 구해 $\theta$를 갱신 (평소 optimizer 그대로). 그래서 이름이 **by Backprop**이야.
6. **inference**: 학습 후엔 weight를 여러 번 뽑아 uncertainty를 재 (1.4).

**왜 softplus야?**
- 표준편차 $\sigma$는 **음수면 안 돼**. $\rho$를 그냥 $\sigma$로 쓰면 gradient step 한 번에 음수가 될 수 있어.
- softplus $\log(1+e^{\rho})$는 모든 실수 $\rho$를 양수로 보내고 매끄러워 (미분 가능).
  - $\rho = -5$ → $\sigma \approx e^{-5}\approx 0.0067$ (거의 고정 weight)
  - $\rho = 0$ → $\sigma = \log 2 \approx 0.69$
  - $\rho = 5$ → $\sigma\approx 5.0067$ (커지면 거의 $\rho$ 그대로)
- 슬라이드 원문 이유는 딱 하나: "To ensure **non-negativity**". (엄밀히는 항상 **양수**지만 원문 표현 유지)

**표기 주의**: p.4–5는 $\theta=(\mu,\sigma)$, p.7은 $\theta=(\mu,\rho)$. 학습 변수는 $\rho$, $\sigma$는 $\rho$에서 계산되는 값이야.

**비용 (notes 보충)**: weight마다 $\mu,\rho$ 두 개라 parameter가 **2배**고, step마다 샘플링 + $\log q$, $\log p(w)$ 계산이 더 붙어. p.9의 "computationally expensive"로 이어져.

**시험 함정**
- "σ = log(1 + exp(ρ)) is used to make the weights non-negative" → False. 양수로 만드는 건 **표준편차** $\sigma$야. weight $w$는 음수여도 돼.
- "The reparameterization trick samples weights directly from N(μ, σ²), so gradients cannot flow" → False. noise $\epsilon$만 뽑고 $w$는 결정론적으로 만들어서 gradient가 흘러.
- 5단계 gradient 대상은 $\mu$와 $\rho$ (weight $w$ 자체가 아님).

> RL 짝 (슬라이드 밖, 시험 범위 아님): SAC Gaussian policy의 `dist.rsample()`이 정확히 이 trick이야: $a = \mu_\phi(s) + \sigma_\phi(s)\epsilon$로 action 샘플링을 통과해 policy gradient를 보내. std를 양수로 만들려고 `softplus`나 `exp(log_std)`를 쓰는 것도 같아. 다른 점: SAC는 **action**(출력)에, BBB는 **weight**(parameter)에 noise를 넣어. (참고: flow matching의 $x_t=(1-t)x_0+t x_1$도 noise를 결정론적 식에 넣는 형태지만, gradient를 샘플링 너머로 보내려는 trick은 아니야. 비유는 느슨해.)

---

### 1.4 Inference & MC Dropout vs Bayes by Backprop (p.8–9)

**한 줄**: 학습한 분포에서 weight를 여러 벌 뽑아 여러 번 forward하고, 예측이 흔들리는 정도로 epistemic uncertainty를 재. MC Dropout과 모양은 같고 **무엇을 샘플링하나**가 달라.

**Inference** (p.8, 순서 그대로)
1. "Sample **multiple weight sets** from the learned distribution."
2. "Perform multiple **stochastic forward passes**."
3. "Measure **epistemic uncertainty** from prediction variability."

**왜 epistemic이야?** (보충, 슬라이드 밖 직관) 보통 data가 많던 구역에선 어떤 weight를 뽑아도 예측이 비슷하고, data가 없던 구역에선 뽑을 때마다 예측이 달라지는 경향이 있어. 이 흔들림은 label을 더 주면 줄어드는 "모델의 무지"로 보는 거야 = epistemic (L10 p.25). 슬라이드 근거는 p.8 "Measure epistemic uncertainty from prediction variability"야.

**active learning에 쓰면** (notes 보충, 슬라이드엔 "prediction variability"까지만): $T$번 뽑은 예측 $p_1,\dots,p_T$로 L10의 variance나 **BALD** $\mathcal H[\bar p] - \frac1T\sum_t\mathcal H[p_t]$(L10 p.29)를 계산하고 큰 sample을 골라. L10 DBAL pipeline에서 "MC Dropout" 자리에 BBB를 넣은 꼴이야.

**MC Dropout vs Bayes by Backprop** (p.9)

원문: "Bayes by Backprop **explicitly** models uncertainty in network parameters, leading to **more principled** uncertainty estimation than MC Dropout."

| | MC Dropout (L10 p.27) | Bayes by Backprop |
|---|---|---|
| 무엇을 샘플링 | Sample **dropout masks** | Sample **network weights** |
| Bayesian인가 | **Approximate** Bayesian inference | **Explicit** Bayesian neural network |
| 비용 | **Simple and efficient** | **More principled but computationally expensive** |
| 학습 (notes 보충) | 평소 dropout 학습 그대로 | KL 항 + 샘플링, parameter 2배 |

<img src="../assets/lecture11/p009_mcdropout_vs_bbb.png" width="420">

> 그림 읽기: 왼쪽 열이 MC Dropout, 오른쪽 열이 Bayes by Backprop. 행은 위에서부터 "무엇을 샘플링하나 → Bayesian의 정도 → 비용"이야. 마지막 행이 trade-off야: 원리 ↔ 비용 (L11 p.9).

**차이 (시험 포인트)**
- 공통점: 둘 다 inference 때 **여러 번 stochastic forward**하고 흔들림으로 epistemic을 재.
- 차이: MC Dropout은 0/1 mask로 neuron을 꺼서 sub-network를 만들고, BBB는 연속 분포에서 weight 값을 뽑아 (0/1·연속은 notes 보충, 슬라이드는 "dropout masks" vs "network weights"까지).
- 원문은 "more **principled**"야. "more accurate", "always outperforms"가 아니야 ← 단정 지문 조심.
- L10 p.35와 같이 기억: MC Dropout은 "one of the best **trade-offs**", BBB는 "more principled but **computationally expensive**".

**시험 함정**
- "MC Dropout samples network weights from a learned Gaussian distribution" → False (dropout **mask**를 샘플링, 그건 BBB).
- "Bayes by Backprop is simpler and more efficient than MC Dropout" → False (반대).
- "BBB measures aleatoric uncertainty from prediction variability" → False (**epistemic**).

---

## 2. Loss Prediction (p.10–15) — Yoo & Kweon, CVPR 2019

> 원 논문: Donggeun Yoo & In So Kweon, "Learning Loss for Active Learning", CVPR 2019. 슬라이드 cite는 "Yoo et al., CVPR 2019" (저자 두 명). 흔히 **LL4AL**이라고 불러 (슬라이드엔 이 약어 없음).
> L10 p.23 Limitations의 마지막 질문 **"Can we learn the acquisition function directly using deep neural networks?"**에 대한 가장 직접적인 답이야. 점수를 사람이 식으로 정하지 않고 **network가 학습**해.

```
2.1 Key idea: unlabeled sample의 training loss를 예측 → 예측 loss 큰 top-K를 사람에게
2.2 Module: backbone 중간 feature → 작은 network → scalar 예측 loss
2.3 학습: MSE regression은 loss scale이 계속 줄어서 unstable
          → pair 비교 ranking loss: "어느 쪽이 더 어렵나"만 맞혀
```

### 2.0 먼저 깔 용어

- **training loss of a sample**: 그 sample에 label이 있었다면 target task에서 나왔을 loss (classification이면 cross-entropy). 크면 모델이 그 sample을 많이 틀린다는 뜻이야.
- **target model / backbone**: 원래 풀려는 task(분류·검출·pose)를 하는 본 network.
- **intermediate features**: backbone 중간 층들이 내는 feature map.
- **regression vs ranking**: regression은 **값**을 맞히고, ranking은 **순서**(어느 쪽이 더 큰가)만 맞혀.
- **hinge loss / margin**: $\max(0, \text{margin} - \text{점수 차})$ 꼴. 충분한 차이(margin)로 맞히면 0, 아니면 벌점. SVM에서 본 그 모양.
- **top-K**: 점수가 높은 순으로 $K$개. L10 notation의 batch size $b$와 같은 역할이야.
- **human oracle**: 정답 label을 달아 주는 사람 (annotator).

---

### 2.1 Learning Loss for Active Learning: Key Idea, Pipeline, Observation (p.10, 14–15)

**한 줄**: "label을 달면 loss가 클 것 같은" sample을 예측해서, 그런 어려운 sample부터 사람에게 label을 받는 방법.

**슬라이드 원문** (p.10 Key Idea)
- "Predict the **training loss** of an unlabeled sample."
  - "High predicted loss → the sample is **likely** difficult for the current model."
  - "Query labels for samples with the **highest predicted loss**."
  - "Hard samples are **expected to** provide larger model improvements."

**문제**
- L10의 acquisition function(LC · Margin · Entropy · QBC · BALD)은 다 사람이 정한 식이야 = **hand-crafted**. task마다 잘 맞는 게 달라 (L10 p.23 "No single strategy works best for all tasks").
- 진짜 알고 싶은 건 "이 sample을 배우면 모델이 얼마나 나아지나"인데, 그건 label이 있어야 계산할 수 있어. unlabeled sample엔 loss가 없어.

**핵심**
- loss를 **예측하는 작은 module**(2.2)을 target model에 붙여서 같이 학습해. labeled data에서 진짜 loss를 보고 배우고, unlabeled data에선 loss를 **추정**해.
- 예측 loss가 큰 sample = 모델이 틀릴 가능성이 큰 sample = 배울 게 많을 sample.

**어떻게** (p.14 pipeline)
1. unlabeled pool 전체를 model(+ loss prediction module)에 넣어 **predicted loss** $\hat l(x)$를 얻어.
2. $\hat l$이 큰 순으로 **top-K**를 골라.
3. "**Human oracles annotate top-K data points**".
4. (슬라이드엔 없음, L10 p.5 workflow·원 논문 기준 보충) labeled set에 넣고 target model과 module을 같이 다시 학습한 뒤 1로 돌아가.

- Score / Labels / Retrained (L10 workflow에 맞춘 notes 정리):
  - **Score** = predicted loss $\hat l(x)$ (클수록 우선)
  - **Labels** = human oracle이 달아 (pseudo label 아님)
  - **Retrained** = target model + loss prediction module

<img src="../assets/lecture11/p014_ll4al_pipeline.png" width="480">

> 그림 읽기: 왼쪽에서 오른쪽으로 읽어. Unlabeled pool이 model(겹친 두 상자: 슬라이드엔 라벨 없음, 원 논문 그림 기준으로 model + loss prediction module로 읽어)을 지나 **Predicted losses**(세로 칸 = sample마다 점수 하나)가 돼. 그중 **top-K**만 사람이 label을 달아 Labeled training set으로 보내. 사람은 점수가 높은 것만 보면 된다는 게 핵심 (L11 p.14).

**Observation** (p.15)
- "Consistently outperforms **random sampling**."
- "Achieves better performance than **entropy-based uncertainty sampling**."
- "Also surpasses **core-set** selection across multiple vision tasks."
- task 세 개: Image classification (CIFAR-10) · Object detection (PASCAL VOC 2007+2012) · Human pose estimation (MPII). 그래프 수치는 외울 필요 없어.
- 결론 문장 (시험 후보): "**Learning to predict loss** leads to better sample selection than **hand-crafted** acquisition functions."
- **core-set**: feature 공간에서 labeled set이 전체 분포를 **골고루 덮도록** 고르는 diversity 계열 방법 (Sener & Savarese, ICLR 2018. 슬라이드엔 이름만, L10 노트 2.3 보충 참고).

**왜 돼?**
> 보충 (슬라이드 밖, 시험 범위 아님): 직관상 loss는 "모델이 이 sample에서 얼마나 틀리나"를 task 기준으로 직접 재는 값이야. entropy는 출력 분포가 애매한지만 보고, loss 예측은 task의 실제 오차를 배우려는 시도야. 슬라이드가 보이는 근거는 p.15 실험 결과(대체로 더 좋음)뿐이야.

- entropy 같은 점수는 task의 출력 형태(class 확률 등)에 맞춰 정의해야 하는 반면, loss는 task마다 이미 정의돼 있어서 붙이기 쉬워 (notes 보충, 슬라이드 근거는 p.15의 세 task뿐. "task-agnostic"은 notes 표현).

**차이**
- vs L10 Entropy/LC/Margin: 점수가 **식**(hand-crafted) ↔ **학습된** 예측.
- vs L10 Expected Model Change(p.21, "Large loss reduction · High training impact"): 동기는 닮았어(배울 게 많은 sample). EMC는 가능한 label마다 변화량을 계산해서 비싸고, LL4AL은 forward 한 번으로 loss를 바로 예측해.
- vs BBB·MC Dropout(1장): 그쪽은 uncertainty를 **추정**, 이쪽은 "얼마나 틀릴까"를 **학습**. forward도 한 번이면 돼 (여러 번 샘플링 불필요, notes 보충).
- hedge 원문 유지: "**likely** difficult", "**expected to** provide larger model improvements".

**시험 함정**
- "Samples with the **lowest** predicted loss are queried" → False (highest).
- "Loss prediction uses hand-crafted acquisition functions such as entropy" → False (그걸 이긴다는 게 결론).
- "The predicted losses are used as pseudo labels" → False. label은 사람이 달아.

> RL 짝 (슬라이드 밖, 시험 범위 아님): Prioritized Experience Replay가 TD error 큰 transition을 더 자주 뽑는 것과 닮았어 ("많이 틀리는 data가 배울 게 많다"). 다른 점: PER은 TD error를 **이미 계산할 수 있지만**, LL4AL은 label이 없어서 loss를 **예측**해야 해. 그래서 예측기를 따로 학습해.

---

### 2.2 Loss Prediction Module (p.11)

**한 줄**: backbone 중간 feature를 받아 "이 sample의 loss는 이쯤"을 scalar 하나로 내는 작은 network.

**슬라이드 원문**
- "Add a **lightweight** Loss Prediction Network."
- "Input: **intermediate features from the backbone**."
- "Output: **predicted training loss**"

<img src="../assets/lecture11/p011_loss_module.png" width="460">

> 그림 읽기: 위 줄은 평소 모델(Input → Model → Target prediction), 아래 작은 상자가 Model에 붙은 **Loss prediction module**이야. module은 Model **중간**에서 feature를 받아 Loss prediction을 내. 한 번의 forward로 두 출력이 같이 나와 (L11 p.11, 원 논문 Figure (a)).

**핵심 세 줄 외우기**
- **lightweight**: 작아서 추가 비용이 적어.
- **input = intermediate features** ← 입력 이미지도, 최종 출력(logit)도 아니야. 함정 지문 후보.
- **output = predicted training loss** (scalar) ← class 확률이 아니야.

**왜 중간 feature야?** 중간 층엔 여러 수준(저수준 texture ~ 고수준 의미)의 정보가 들어 있어서, 최종 출력만 쓰는 것보다 loss 예측에 유리할 것으로 기대돼 (원 논문의 동기. 슬라이드엔 이유 설명 없음).

**차이**: QBC·ensemble은 network를 여러 개 두고, LL4AL은 원래 network에 **작은 head 하나**만 붙여. L10 Multi-head(p.34)와 달리 head가 task 예측이 아니라 **loss**를 예측해.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문 module은 target model 중간 block들의 multi-layer feature map을 받아 scalar 하나를 내. 각 feature를 GAP → FC → ReLU로 줄인 뒤 concat → FC로 합친다는 세부 구조는 원 논문 디테일, 확인 필요.

---

### 2.3 Training the Module: Ranking Loss instead of MSE (p.12–13)

**한 줄**: loss 값 자체를 MSE로 맞히면 학습 중 loss scale이 계속 바뀌어 불안정하니까, 두 sample 중 **어느 쪽 loss가 큰지**만 맞히게 학습해.

**문제** (p.12 원문, 제목 "Loss Training the Loss Prediction Module" ← "Training the Loss Prediction Module"로 읽어)
- "The **absolute** training loss changes during optimization."
- "Direct regression with **MSE is unstable**."
- "A good learning objective should be **independent of the scale changes** of the target loss."
- $\text{MSE loss} = (l - \hat l)^2$

- 풀이: 슬라이드는 "absolute training loss changes during optimization"이라고만 해. 보통은 학습이 진행되며 loss 값이 전체적으로 줄어드니까, module 입장에선 정답 $l$이 계속 움직이는 target이야. 어제 "2.0"이던 sample이 오늘은 "0.3"이야.
- 그런데 active learning에 필요한 건 **순서**(top-K)뿐이야. 절대값은 필요 없어.

**핵심** (p.13 원문)
- "Learn the **relative difficulty** between sample **pairs**."
- "Compare two samples" / "Predict which sample has the larger loss."
- "Ranking is **more stable** than predicting the exact loss value." ← 비교급 hedge 유지
- 굵은 글씨: "They instead rely on the comparison of sample pairs → **Predict which sample is harder, not the exact loss value.**"

$$
\mathcal{L}_{\text{loss}}(\mathbf{x}_i,\mathbf{x}_j) = \max\Big(0,\; -\mathbb{1}\big(l(\mathbf{x}_i), l(\mathbf{x}_j)\big)\cdot\big(\hat{l}(\mathbf{x}_i) - \hat{l}(\mathbf{x}_j)\big) + \epsilon\Big),
\qquad
\mathbb{1}(l_i, l_j) = \begin{cases} +1 & \text{if } l_i > l_j \\ -1 & \text{otherwise} \end{cases}
$$

<img src="../assets/lecture11/p013_ranking_loss.png" width="500">

> 그림 읽기: 위 식은 pair $(x_i, x_j)$ 하나의 loss, 아래 식은 진짜 loss 순서의 부호야. 진짜 순서($\mathbb 1$)와 예측 차이($\hat l_i - \hat l_j$)의 **부호가 같고** 차이가 $\epsilon$ 이상이면 0이 돼 (L11 p.13).

<!-- viz: viz_l11_ranking.html (loss scale이 줄어도 순위는 그대로) — 학습 페이지 slot l11-in07v -->

**기호 풀이**
- $l(\mathbf x_i)$: 진짜 loss. pair는 **labeled** sample에서 만들어서 계산 가능해.
- $\hat l(\mathbf x_i)$: module의 예측 loss.
- $\mathbb 1(l_i,l_j)$: 진짜 순서의 부호. $x_i$가 더 어려우면 $+1$, 아니면 $-1$. **값이 아니라 부호**만 쓰니까 loss의 scale 변화에는 영향을 안 받아.
- $\epsilon$: **margin**. 순서만 맞히는 걸로는 부족하고 예측 차이가 $\epsilon$ 이상 벌어져야 loss가 0.
- $\max(0,\cdot)$: hinge. 충분히 잘 맞힌 pair는 gradient가 없어.

**예시로 보면** (설명용 숫자, $\epsilon=1$)
| 진짜 | 예측 $(\hat l_i, \hat l_j)$ | 계산 | loss |
|---|---|---|---|
| $l_i=2.0 > l_j=0.5$ → $+1$ | (3.0, 1.0) | $\max(0, -2+1)$ | 0 (순서 맞고 margin 충분) |
| 같음 | (1.2, 1.0) | $\max(0, -0.2+1)$ | 0.8 (순서는 맞지만 차이 부족) |
| 같음 | (0.5, 1.0) | $\max(0, 0.5+1)$ | 1.5 (순서 틀림) |
| 학습 후 같은 비율로 줄어 $l_i=0.2 > l_j=0.05$ → 여전히 $+1$ | — | scale 변화엔 target 부호 그대로 (순서 자체가 뒤집히는 pair는 있을 수 있어) | MSE였다면 정답 값이 10배 줄었을 것 |

**왜 돼?**
- active learning은 top-K만 고르면 되니까 값보다 **순위**가 중요해 (notes 해석).
- 순위는 loss 크기가 전체적으로 줄어도 값보다 덜 변해서 target이 더 안정적이야 (슬라이드: "more stable").

**차이**
- MSE regression: 값 $l$을 맞힘 → scale 변화에 민감, unstable.
- Ranking loss: 부호 $\mathbb 1(l_i,l_j)$만 맞힘 → "independent of the scale changes".
- 그래서 $\hat l$의 **절대값엔 의미가 없어**. 비교(순위)에만 써.

**시험 함정**
- "The loss prediction module is trained to regress the exact loss with MSE because ranking is unstable" → False (반대: MSE가 unstable).
- "1(l_i, l_j) = +1 if l_i < l_j" → False (**$l_i > l_j$**일 때 $+1$).
- "The loss is zero whenever the predicted order is correct" → False. margin $\epsilon$ 이상 차이가 나야 0.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 pair를 mini-batch 안에서 만들고(반으로 나눠 $B/2$개), target loss와 loss-prediction loss를 가중합($\lambda$)으로 같이 학습해. margin 기호($\xi$)와 학습 후반에 backbone 쪽 gradient를 끊는 시점은 원 논문 디테일, 확인 필요.

> RL 짝 (슬라이드 밖, 시험 범위 아님): RLHF reward model이 "답 A가 B보다 낫다"는 **pairwise preference**로 학습하는 것과 비슷한 발상이야 (pairwise 비교로 학습, Bradley–Terry). 절대 점수는 scale이 흔들려도 순서는 상대적으로 덜 흔들려. 차이: RLHF는 사람 label을, LL4AL은 실제 loss 값을 비교하고, RLHF는 logistic(sigmoid) loss, LL4AL은 margin hinge loss야. reward scale이 학습 중 바뀌면 value regression이 흔들리는 문제(그래서 PopArt·advantage normalization을 씀)와 같은 이유로 **순서만 배워서** 피해 가는 거야.

---

### 1–2장 한눈에 비교 (L10 방법 포함)

| | MC Dropout (L10) | Bayes by Backprop | Loss Prediction |
|---|---|---|---|
| 점수의 출처 | dropout mask $T$개의 예측 흔들림 | weight 샘플 $T$개의 예측 흔들림 | module이 예측한 loss $\hat l(x)$ |
| hand-crafted? | 점수 식(variance·BALD)은 hand-crafted | 점수 식은 hand-crafted (uncertainty 추정이 원리적) | **학습된** 점수 |
| forward 수 (selection 때) | $T$번 | $T$번 | 1번 (notes 보충) |
| 추가 학습 | 없음 (평소 dropout) | KL 항, parameter 2배 | 작은 module + ranking loss |
| 슬라이드 한 줄 | "Simple and efficient" | "More principled but computationally expensive" | "better sample selection than hand-crafted acquisition functions" |
| 고르는 것 | 흔들림 큰 것 | 흔들림 큰 것 | 예측 loss **top-K** |

---

## 3. Adversarial Setup: VAAL (p.16–22) — Sinha, Ebrahimi & Darrell, ICCV 2019

> 원 논문: Sinha, Ebrahimi & Darrell, "Variational Adversarial Active Learning", ICCV 2019 (oral). 슬라이드 cite "Sinha et al., ICCV 2019"와 일치.

> 질문이 바뀌어: §1–2(BBB, Loss Prediction)까지는 "**task model**이 이 sample을 얼마나 모르나 / 얼마나 틀릴까"를 더 잘 재려고 했어. §3 VAAL은 task model을 아예 안 보고 "**지금 labeled set이 이 sample 근처를 덮고 있나**"를 봐. L10 p.20 Diversity Sampling 쪽 축이야.

```
① β-VAE: labeled + unlabeled → 같은 latent space   (label 안 씀)
② discriminator: z가 labeled(1)인가 unlabeled(0)인가   ↔ VAE는 D를 속이려 함 (adversarial)
③ D가 "unlabeled"라고 하는 sample (D score 낮음) = poorly represented → query
④ Oracle이 label → labeled set에 추가 → task learner 재학습 → ①로
```

### 3.0 먼저 깔 용어

- **latent space / latent $z$**: encoder가 입력을 압축해서 만든 작은 벡터들이 사는 공간. 가까우면 비슷한 입력이야. ("Similar samples are mapped to nearby latent features", p.17)
- **VAE (Variational AutoEncoder)**: encoder $q_\phi(z\mid x)$로 $x$를 $z$의 **분포**로 보내고, decoder $p_\theta(x\mid z)$로 다시 복원하는 생성 모델. loss = 복원 잘하기 + $z$ 분포를 prior $p(z)$(보통 $\mathcal N(0,I)$) 쪽으로 당기는 KL 항.
- **β-VAE**: KL 항에 가중치 $\beta$를 곱한 VAE (슬라이드에는 식의 β뿐). 일반적으로 $\beta$가 크면 latent가 prior 쪽으로 더 강하게 정규화되고 복원은 덜 정확해져 (β-VAE 일반 배경, 슬라이드 밖). $\beta=1$이면 보통 VAE.
- **discriminator**: 입력이 어느 집합에서 왔는지 맞히는 이진 분류기. GAN에서 "진짜냐 가짜냐"를 맞히던 그 부품이야.
- **adversarial (training)**: 두 network가 서로 맞서는 목표로 학습하는 것. 한쪽(discriminator)은 구분하려 하고, 다른 쪽(VAE/generator)은 구분 못 하게 속이려 해. (VAAL에선 $\mathcal L_D$와 $\mathcal L^{\text{adv}}_{\text{VAE}}$로 loss가 따로 있어.)
- **representativeness**: labeled set이 data 분포를 얼마나 잘 덮나. "**underrepresented** sample" = labeled set에 비슷한 게 거의 없는 sample.
- **calibrated probability**: 예측 확률이 실제 정답률과 맞는 상태. deep network softmax는 과신(overconfident)하기 쉬워서 확률 자체를 믿기 어려워.

---

### 3.1 Key Idea: 무엇이 불확실한가 → 무엇이 덜 덮였나 (p.16)

**한 줄**: "모델이 헷갈리는 sample" 대신 "**labeled set이 아직 못 덮은 sample**"을 고르는데, 그 덮임 정도를 **labeled vs unlabeled를 구분하는 discriminator**로 재는 방법.

**문제**
- L10의 uncertainty 점수(LC·Margin·Entropy, BALD)와 §1–2는 전부 **task model의 예측**에 기대. label이 적은 초반엔 task model이 약해서 점수도 부정확할 수 있어 (직관, 슬라이드엔 이유 없음).
- softmax 확률은 calibrated가 아닐 수 있어 (deep network는 과신하기 쉬움 ← 일반 배경, 슬라이드 밖). p.22 "Does not rely on prediction confidence or calibrated probabilities"는 그 확률을 아예 안 쓴다는 뜻이야.
- L10 p.20 Diversity Sampling은 "골고루 덮자"는 방향은 맞지만, 덮임 정도를 재려면 pairwise 거리 계산이 비싸 (L10 p.23 "Pairwise similarity computation").

**핵심** (슬라이드 원문)
- "**Learn the data distribution instead of the task uncertainty.**"
  - "Learn a latent representation using a **β-VAE**."
  - "Train a **discriminator** to distinguish labeled samples / unlabeled samples."
  - "Select unlabeled samples that are **most different from the labeled set**."
- Acquisition Strategy: "Instead of asking '**Which sample is most uncertain?**' VAAL asks '**Which sample is least represented by the current labeled set?**'"

**차이**
- vs uncertainty 계열 (L10, BBB): 점수가 task model에서 나오나 → VAAL은 **아니야**. task learner는 고르는 데 안 끼어.
- vs Diversity Sampling (L10 p.20): 같은 "덮기" 목표, 재는 도구가 **학습된 discriminator**야 (거리 계산이 아니라).

---

### 3.2 VAAL 4 steps + loss (p.17–20)

<img src="../assets/lecture11/p017_vaal_overview.png" width="480">
<img src="../assets/lecture11/p017_vaal_losses.png" width="500">

> 그림 읽는 법: 아래 왼쪽 두 타원(labeled set, unlabeled set)에서 시작해. 둘 다 $x_L$, $x_U$로 **같은 Enc**에 들어가 latent space로 가고(①), latent에서 위로 $L_{ADV}$를 따라 Discriminator가 "labeled? / unlabeled?"를 판정해(②). "unlabeled?" 쪽의 $x_U$가 Budget → Oracle로 가서 label을 받고(③), $(x_U, y)$가 labeled set으로 들어가. 왼쪽 위 Task learner는 $(x_L, y_L)$로만 학습해(④). **Task learner에서 Budget으로 가는 화살표가 없다**는 게 핵심이야. 고르는 데 task 예측을 안 써. (p.17–20)

**어떻게**
1. **Learn a shared latent space** (p.17): "Encode both labeled and unlabeled data using a β-VAE." "Similar samples are mapped to nearby latent features."
2. **Train a discriminator** (p.18): "Input: latent feature z" · "Predict whether the feature comes from labeled set / unlabeled pool"
3. **Select informative samples** (p.19): "Samples classified as unlabeled are poorly represented." "Query these samples for annotation."
4. **Update the labeled set** (p.20): "Add newly labeled samples." "Retrain the task learner." → 1로 돌아가 반복 (L10 p.5 workflow loop).

**수식 ① — VAE loss (p.17)**
$$\mathcal{L}_{\text{VAE}} = \lambda_1 \mathcal{L}^{\text{rec}}_{\text{VAE}} + \lambda_2 \mathcal{L}^{\text{adv}}_{\text{VAE}}$$
$$\mathcal{L}^{\text{rec}}_{\text{VAE}} = \mathbb{E}[\log p_\theta(\mathbf{x}^l \mid \mathbf{z}^l)] - \beta\,\mathrm{KL}(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l)\,\|\,p(\tilde{\mathbf{z}})) + \mathbb{E}[\log p_\theta(\mathbf{u} \mid \mathbf{z}^u)] - \beta\,\mathrm{KL}(q_\phi(\mathbf{z}^u \mid \mathbf{u})\,\|\,p(\tilde{\mathbf{z}}))$$
$$\mathcal{L}^{\text{adv}}_{\text{VAE}} = -\mathbb{E}[\log D(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l))] - \mathbb{E}[\log D(q_\phi(\mathbf{z}^u \mid \mathbf{u}))]$$

- $\mathbf{x}^l$ = labeled sample, $\mathbf{u}$ = unlabeled sample (그림의 $x_L$, $x_U$).
- $q_\phi$ = encoder ($\phi$), $p_\theta$ = decoder ($\theta$). ← 여기 $\theta$는 decoder parameter야. §1 BBB의 $\theta=(\mu,\rho)$와 다른 뜻.
- $\log p_\theta(\mathbf{x}\mid\mathbf{z})$: 복원 확률 → 클수록 복원을 잘함 (**rec**onstruction).
- $\beta\,\mathrm{KL}(q_\phi\|p(\tilde{\mathbf z}))$: encoder 분포를 prior $p(\tilde{\mathbf z})$ 쪽으로 당김. **β = β-VAE의 β**.
- $\mathcal L^{\text{rec}}$엔 labeled 항과 unlabeled 항이 **똑같은 모양**으로 들어가. label $y$가 어디에도 없어 → VAE는 **label 없이** 두 집합을 다 써서 학습해.
- $\mathcal L^{\text{adv}}$: labeled 항, unlabeled 항 **둘 다** $-\log D$ → VAE는 **어느 쪽 latent든 $D$가 1(= labeled)이라고 말하게** 만들고 싶어. 즉 **discriminator를 속이는** loss야 (GAN generator loss 모양).
- $\lambda_1, \lambda_2$: 두 항의 가중치.
- ← **부호 주의 (슬라이드 식 그대로 둠)**: $\mathcal L^{\text{rec}}$은 "$\mathbb E[\log p] - \beta\mathrm{KL}$" = ELBO 모양이라 **키울** 양이고, $\mathcal L^{\text{adv}}$는 **줄일** loss야. 한 식에 그대로 더하면 방향이 안 맞아. 최소화 관점에선 rec 항을 "$-$ELBO = 복원 오차 + βKL"로 읽어.

**수식 ② — discriminator loss (p.18)**
$$\mathcal{L}_D = -\mathbb{E}[\log D(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l))] - \mathbb{E}[\log(1 - D(q_\phi(\mathbf{z}^u \mid \mathbf{u})))]$$
- 이진 cross-entropy야. **labeled → target 1** ($\log D$), **unlabeled → target 0** ($\log(1-D)$).
- 그래서 $D(z)$ = "**labeled set에서 왔을 확률**". 1 = 익숙함, 0 = 낯섦.
- 입력은 **latent $z$** (= $q_\phi(\mathbf z\mid\mathbf x)$). 원본 이미지도, task learner feature도 아니야.

**두 loss가 싸우는 자리**

| | labeled $z^l$ | unlabeled $z^u$ |
|---|---|---|
| $\mathcal L_D$ (discriminator)가 원하는 $D$ | → 1 | → **0** |
| $\mathcal L^{\text{adv}}_{\text{VAE}}$ (VAE)가 원하는 $D$ | → 1 | → **1** |

- 싸움은 **unlabeled 쪽**에서만 일어나. D는 "넌 unlabeled야"라고 구분하려 하고, VAE는 "labeled처럼 보이게" latent를 옮겨.

**왜 돼?**
- VAE가 최선을 다해 unlabeled를 labeled처럼 보이게 섞어 놓아도, D가 **여전히 "unlabeled"라고 구분해 내는** sample이 있어. 그게 latent space에서 labeled set 근처에 비슷한 게 정말로 없는 sample, 즉 "**poorly represented**"야. (직관 해석, 슬라이드엔 adversarial 이름과 식만)
- 고르는 규칙: p.19는 "unlabeled로 분류된 sample"까지만 말해. 점수로 쓰면 **$D(z^u)$가 낮은 순**(0에 가까운 순)이야 (← ranking 방식은 원 논문·p.30 MAL 기준). 예산 $b$개만큼 골라 Oracle에게 보내.
- 슬라이드 굵은 문장: "**Representative samples are selected by distribution coverage, not prediction uncertainty.**" (p.20)

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 이 성질 때문에 VAAL을 "task agnostic"이라고 불러. task learner가 분류기든 segmentation model이든 고르는 부분은 그대로 써. 원 논문은 semantic segmentation(Cityscapes, BDD100K)에서도 실험해.

**예시로 보면** (설명용 숫자, 슬라이드 수치 아님)
- labeled set에 고양이·개 사진만 있고, unlabeled pool엔 고양이·개 + 비행기 사진이 섞여 있다고 해.
- VAE는 전부를 같은 latent space에 넣고, D는 "labeled냐"를 맞혀. 고양이·개 latent는 labeled와 섞여서 D ≈ 0.5–0.9, 비행기 latent는 labeled 근처에 아무것도 없어서 D ≈ 0.1.
- → 비행기 사진이 먼저 뽑히기 쉬워. task 분류기가 비행기를 "고양이 0.99"로 과신하고 있어도 상관없어. 확률을 안 보니까.

---

### 3.3 Observation · Why? · Takeaway (p.21–22)

**Observation** (p.21, 슬라이드 원문)
- "VAAL **consistently outperforms uncertainty-based methods** (MC Dropout, DBAL)."
- "**Particularly** effective when the labeling budget is small."
- "Works consistently across CIFAR-10, CIFAR-100, Caltech-256, and ImageNet."
- 그래프: x = % of Labeled Data, y = Mean Accuracy. 범례 VAAL · Core-set · Ensembles w. VarR · Random · DBAL · MC-Dropout. 수치는 비중 낮음.

**Why?** (p.22, 슬라이드 원문)
- "Selects **underrepresented** samples rather than merely uncertain ones."
- "Does **not** rely on prediction confidence or calibrated probabilities."
- "Learns the overall data distribution in the latent space."

**Takeaway** (p.22): "Distribution-aware acquisition **can be** more effective than uncertainty-based sampling, **especially in the early stages** of active learning."

**왜 초반(budget small)에 특히 좋아?** (직관, 슬라이드엔 이유 없음)
- 초반엔 label이 적어서 task model이 약해 → uncertainty 점수가 부정확.
- VAE·discriminator는 **unlabeled 전부**를 학습에 써 → label이 적어도 분포 모양은 (label 없이) 학습할 수 있어서, 초반에 상대적으로 유리하다는 해석이야 (슬라이드는 이유를 안 줌).

**시험 함정**
- hedge 그대로: "**can be** more effective", "**especially** in the early stages", "**Particularly** effective when the budget is small". "always", "only", "less effective when the budget is small"로 바꾸면 False.
- "VAAL selects samples that the discriminator classifies as **labeled**" → False (**unlabeled**로 분류되는 것).
- "VAAL's discriminator takes the **task learner's prediction** / raw image as input" → False (**latent feature $z$** from the β-VAE).
- "VAAL relies on calibrated class probabilities" → False (p.22 정반대).
- "VAAL uses a **β-VAE** … " ↔ "uses the task network's encoder" → 후자 False.
- "The VAE in VAAL is trained only on labeled data" → False (labeled + unlabeled 둘 다, label 없이).

> RL 비유 (슬라이드 밖, 시험 범위 아님)
> - **GAIL의 discriminator**: expert transition vs policy transition을 구분하고, policy는 discriminator를 속이려 해. VAAL은 labeled vs unlabeled를 구분하고 VAE가 속이려 해. 구조(구분 ↔ 속이기)가 같아. 단 **쓰는 곳이 달라**: GAIL은 D 출력을 reward로 써서 policy를 학습시키고, VAAL은 D 출력을 **고르는 점수**로 써. 매핑: expert ~ labeled, policy ~ unlabeled. GAIL은 "expert처럼 보일수록" 보상, VAAL은 "labeled처럼 안 보일수록" 선택 → 방향도 반대야.
> - **novelty / coverage exploration** (count-based bonus, RND): "덜 가 본 state"에 bonus를 줘. VAAL의 "labeled set이 덜 덮은 sample"과 같은 동기야. 차이: exploration은 agent가 그 state에 **직접 가서** data를 모으고, AL은 pool에 이미 있는 sample에 **사람이 label을** 달아.
> - 주의: VAAL 점수는 "새롭다"만 보고 "어렵다/헷갈린다"는 안 봐. 새롭지만 이미 쉬운 sample도 뽑힐 수 있어 → 이게 §4 MAL이 uncertainty를 더하는 동기와 같은 결이야 (← 해석, 슬라이드 p.23은 이유를 명시 안 함).

---

## 4. Minimax Active Learning, MAL (p.23–31) — Ebrahimi et al., 2021

> 원 논문: Ebrahimi et al., "Minimax Active Learning", arXiv:2012.10467 (2020-12 제출, 2021-03 개정, UC Berkeley). **학회 발표판은 확인 안 됨** — 슬라이드 cite도 "Ebrahimi et al., 2021"로 학회 없이 적혀 있어. Ebrahimi는 VAAL 공저자이기도 해.

> 질문: VAAL은 representativeness**만** 봐서 "새롭지만 쉬운" sample도 뽑을 수 있어. L10 방법들은 uncertainty**만** 봐서 "어렵지만 이미 비슷한 게 많은" sample이 몰려 뽑힐 수 있어 (← 노트의 동기 해석, 슬라이드엔 "Extend VAAL by combining…"만). **둘 다 보면?** → L10 p.22 Hybrid Strategy("Uncertain and representative")를 deep network 하나로 구현한 사례로 볼 수 있어 (노트 해석).

```
F (Feature Encoder) ── Normalized ──┬── C (Classifier) ── softmax → p ── L_CE (labeled), L_Ent (unlabeled)
                                    └── D (Discriminator) ─────────────── L_BCE (labeled vs unlabeled)
Step 1  labeled:   F, C를 CE로 같이 학습
Step 2  unlabeled: min_F max_C L_Ent  (F는 entropy↓, C는 entropy↑)
Select  D score ≈ 0 (unfamiliar) AND entropy 높음 → Oracle → labeled
```

### 4.0 먼저 깔 용어

- **minimax**: $\min_A \max_B \mathcal L$. B는 $\mathcal L$을 키우고, A는 그 상태에서 $\mathcal L$을 줄여. 같은 양을 두고 반대 방향으로 두는 게임 (GAN의 $\min_G\max_D$와 같은 틀).
- **gradient ascent**: $\theta \leftarrow \theta + \alpha\nabla\mathcal L$. 보통의 descent($-$)와 부호만 반대라서 $\mathcal L$을 **키워**.
- **normalized feature**: feature 벡터를 길이로 나눠 $\|f\|=1$로 만든 것. 내적이 곧 cosine similarity(방향만 비교)가 돼.
- **temperature $T$**: softmax 안의 점수를 $T$로 나눠서 분포의 뾰족함을 조절. 작을수록 뾰족 (L03–L05 InfoNCE의 τ와 같은 역할).
- **BCE (Binary Cross-Entropy)**: 2-class용 cross-entropy. D의 loss.

---

### 4.1 Key Idea: underrepresented **and** uncertain (p.23, 27)

**한 줄**: VAAL의 discriminator(representativeness)에 classifier의 entropy(uncertainty)를 더해서, **labeled set이 못 덮고 + 모델도 헷갈리는** sample을 고르는 방법.

**문제**
- VAAL(§3): uncertainty를 안 봐서, 분포상 새롭기만 하면 쉬운 sample도 고를 수 있어.
- uncertainty 계열(L10, §1): 분포를 안 봐서, decision boundary 근처의 비슷한 sample이 몰려 뽑힐 수 있어 (← 노트 해석; L10 p.20은 diversity가 "Avoid selecting redundant samples"라고만 함).

**핵심** (슬라이드 원문)
- "**Extend VAAL** by combining representativeness and uncertainty." (p.23)
- "Select samples that are **both** underrepresented **and** highly uncertain." (p.23)
  - "uncertain for the classifier, and"
  - "underrepresented in the labeled set."
- Sample Selection (p.27): "Query samples that are **High entropy** (uncertain) / **Likely unlabeled / underrepresented**" → "**Representative + Informative Samples**"

- ← 용어 주의: p.27은 이걸 "**Representative** + Informative"라고 불러. "고른 sample이 labeled set의 **대표성(representativeness)을 높인다**"로 읽어. "이미 잘 대표된 sample을 고른다"로 읽으면 반대가 돼.

**차이**
- vs VAAL: (1) uncertainty 축을 추가, (2) VAE(encoder + decoder) 대신 **classifier와 공유하는 Feature Encoder F** 하나 (그림에 decoder 없음), (3) unlabeled에서 F·C의 **minimax entropy** 학습이 들어감.
- vs L10 Hybrid Strategy (p.22): 개념은 같고, MAL은 그걸 학습 목표(minimax)와 점수(D + entropy)로 구체화한 사례.

---

### 4.2 Components: F · C · D (p.24–26)

<img src="../assets/lecture11/p024_mal_architecture.png" width="560">

> 그림 읽는 법: 왼쪽 Labeled data·Unlabeled data 두 원통이 **같은** Feature Encoder F로 들어가(빨간 상자 = 이 쪽 주인공 F). F 출력은 **Normalized**를 거쳐 위 C(Classifier)와 아래 D(Discriminator)로 갈라져. C는 softmax로 $p$를 내서 $L_{CE}$(labeled)와 $L_{Ent}$(unlabeled)를 만들고, D는 $L_{BCE}$를 만들어. 두 신호가 오른쪽 "**High Entropy & Unlabeled**" 상자에서 만나 고를 sample을 정하고, 점선으로 Oracle → Labeled data로 돌아가. 아래 중괄호 $p(y\mid x)$는 F + C가 곧 분류 모델이라는 뜻이야. (p.24; p.25–26은 같은 그림에서 빨간 상자만 C, D로 옮김)

| 부품 | 슬라이드 원문 | What is it for? |
|---|---|---|
| **Feature Encoder F** (p.24) | "Learn a **shared latent space** for labeled and unlabeled data." / "**Reduce the distribution gap** between the two domains." | labeled·unlabeled를 같은 feature 공간에 놓고 둘의 분포를 가깝게 → C와 D가 쓸 공통 표현 |
| **Classifier C** (p.25) | "**Maximize prediction entropy** on unlabeled samples." / "Identify informative (uncertain) samples." | labeled는 맞히고, unlabeled에선 entropy를 키워 애매한 구역을 드러냄 → **uncertainty 점수** |
| **Discriminator D** (p.26) | "Distinguish labeled from unlabeled features." / "Measure sample representativeness." | feature가 labeled 출신인지 판정 → **representativeness(diversity) 점수** |

- "two domains" = labeled data와 unlabeled data를 두 domain으로 봐 (domain adaptation 말투).
- D의 입력: VAAL은 **VAE latent $z$**, MAL은 **F의 normalized feature**. (함정)
- D의 loss는 그림에 $L_{BCE}$로만 나오고 식은 슬라이드에 없어. VAAL $\mathcal L_D$처럼 labeled = 1, unlabeled = 0으로 읽으면 p.30 "score closer to 0 = unfamiliar"와 방향이 맞아.

---

### 4.3 Minimax Optimization (p.28–29)

<img src="../assets/lecture11/p028_mal_ce.png" width="460">
<img src="../assets/lecture11/p028_mal_minimax.png" width="400">

> 그림 읽는 법: 위가 Step 1(labeled, 협력), 아래가 Step 2(unlabeled, 싸움)야. 아래 네 줄 중 마지막 두 줄의 **부호**가 핵심: F는 $-\alpha_1\nabla$(descent, entropy↓), C는 $+\alpha_2\nabla$(ascent, entropy↑). Step 1 식의 $T$는 temperature야. L10 BALD의 sample 수 $T$가 아니야. (p.28)

**Step 1. Supervised Training** (슬라이드 원문): "First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results,"
$$\mathcal{L}_{\text{CE}} = -\mathbb{E}_{(\mathbf{x}^l, y)\sim\mathcal{X}} \sum_{k=1}^{K} \mathbb{1}[k = y]\,\log\Big(\sigma\Big(\frac{1}{T}\frac{\mathbf{W}^\top F(\mathbf{x}^l)}{\|F(\mathbf{x}^l)\|}\Big)\Big)$$
- $(\mathbf x^l, y)\sim\mathcal X$: labeled set의 sample과 정답. $K$: class 수.
- $\mathbb 1[k=y]$: 정답 class만 1 → 정답 class의 $\log$ 확률만 남는 **보통 CE**.
- $F(\mathbf x^l)/\|F(\mathbf x^l)\|$: 길이 1로 정규화된 feature (그림의 "Normalized").
- $\mathbf W^\top(\cdot)$: C의 weight. class $k$의 점수 = $\mathbf w_k$와 정규화 feature의 내적 = $\|\mathbf w_k\|\cos\theta_k$ → feature 방향과 class weight 방향의 cosine에 (class별 $\|\mathbf w_k\|$ 배로) 비례. (이름 "cosine classifier"는 슬라이드엔 없음; 슬라이드 식은 $\mathbf W$는 정규화 안 함.)
- $1/T$: **temperature**. (보충, 슬라이드엔 식만) 정규화하면 점수 범위가 좁아서 softmax가 평평해져 → $T$를 작게 해서 뾰족하게. $T$가 크면 모든 class 확률이 비슷해져.
- $\sigma$: softmax.

**Step 2. Minimax Training on Unlabeled Data** (슬라이드 원문): "When training on the unlabeled examples, MAL relies on a **minimax game** setup"
$$\mathcal{L}_{\text{Ent}} = -\sum_{k=1}^{K} p(y = k \mid \mathbf{u}) \log p(y = k \mid \mathbf{u})$$
$$\theta_F^*, \theta_C^* = \min_F \max_C \mathcal{L}_{\text{Ent}}$$
$$\theta_F \leftarrow \theta_F - \alpha_1 \nabla \mathcal{L}_{\text{Ent}}, \qquad \theta_C \leftarrow \theta_C + \alpha_2 \nabla \mathcal{L}_{\text{Ent}}$$
- $\mathbf u$: unlabeled sample. $p(y=k\mid\mathbf u)$: C의 예측 확률.
- $\mathcal L_{\text{Ent}}$: 예측 분포의 **entropy** (L10 p.13 Entropy Sampling 식과 같은 모양). 고르게 퍼지면(uniform에 가까우면) 크고 한 class에 몰리면 작아.
- $\min_F\max_C$: **C가 바깥 max가 아니라 안쪽 max**야. C가 entropy를 키우고, F가 그걸 줄여.
- update 부호:
  - $\theta_F - \alpha_1\nabla$ → **descent → entropy ↓**
  - $\theta_C + \alpha_2\nabla$ → **ascent → entropy ↑**
  - $\nabla$는 각자 자기 parameter에 대한 gradient ($\nabla_{\theta_F}$, $\nabla_{\theta_C}$). $\alpha_1, \alpha_2$는 각자의 learning rate.
- **Step 1은 협력**(labeled, F·C 둘 다 CE를 줄임), **Step 2는 싸움**(unlabeled, F·C가 같은 entropy를 반대로).

**Roles** (p.29, 슬라이드 원문)
- Feature Encoder F: "**Minimize entropy**" / "Learn compact and discriminative feature representations." / "Pull similar samples together."
- Classifier C: "**Maximize entropy**" / "Produce uncertain predictions on unlabeled samples." / "Reveal informative regions."

**왜 돼?** (직관 해석, 슬라이드엔 역할 문장만)
- C가 entropy를 키우려면 class weight $\mathbf w_k$들을 unlabeled feature 쪽으로 옮겨서 예측을 애매하게 만들어야 해.
- F는 그 상태에서도 entropy를 줄이려고 unlabeled feature를 어느 한 class 쪽으로 **모아** ("compact", "Pull similar samples together"). 결과적으로 unlabeled data의 구조가 feature에 반영돼 → label 없이 unlabeled를 학습에 쓰는 **semi-supervised** 효과 (p.31 ablation의 "SSL-…" 행).
- 게임이 끝나도 entropy가 높게 **남는** unlabeled sample = F가 아무리 모아도 어느 class인지 정리 안 되는 곳 = 진짜 informative region.

- 한 줄 외우기: **F min, C max** (F는 정리, C는 흔들기).

> 보충 (슬라이드 밖, 시험 범위 아님): "classifier는 entropy max, feature는 entropy min" 틀은 semi-supervised domain adaptation의 MME(Minimax Entropy, Saito et al., ICCV 2019)와 같아. 구현에선 보통 F와 C 사이에 **gradient reversal layer**(역전파 때 gradient 부호를 뒤집는 층)를 넣어서, 한 번의 backward로 F는 descent, C는 ascent가 되게 해.

---

### 4.4 Sampling Strategy + Results (p.30–31)

**Sampling strategy** (p.30, 슬라이드 원문): "Sampling strategy in MAL considers both **diversity** and **uncertainty**:"
- "**Diversity**: the score of D indicates how similar a sample is to previously seen examples. **A score closer to 0 is better** to select unfamiliar data points."
- "**Uncertainty**: use the entropy obtained by C. **A higher entropy score** indicates that the model cannot make a confident prediction yet."

| 점수 | 누가 내나 | 고르는 방향 | 뜻 |
|---|---|---|---|
| D score | Discriminator D | **0에 가까운** 것 (작은 쪽) | 이미 본(labeled) 것과 안 비슷함 = unfamiliar |
| entropy | Classifier C | **높은** 것 (큰 쪽) | 아직 확신 못 함 |

- 방향이 **반대인** 두 점수를 같이 써. "D score가 높은 sample을 고른다"는 False.
- p.30은 representativeness를 "**Diversity**"라고 불러 (p.23–27은 "representativeness"). 같은 축이야.
- 두 점수를 어떻게 결합하는지(곱? 순서? 가중치?)는 슬라이드에 **없어**. 시험 답안엔 "samples with a D score close to 0 and high entropy"로만 써.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문 abstract는 "discriminator가 unlabeled로 판단한 sample 중 entropy가 가장 높은 것"을 고른다고 설명해.

**Results** (p.31, 슬라이드 원문)
- "**MAL consistently achieves the best accuracy** across all labeling budgets."
- "Largest improvements are observed in the **low-label regime** (5–10%)."
- "Combining **uncertainty** and **representativeness** is more effective than using **either criterion alone**."
- (굵게) "**Jointly optimizing uncertainty and representativeness leads to more informative sample selection and better label efficiency.**"
- 표 (A) Comparison: Random · Entropy · Coreset · BALD · VAAL · **MAL (Ours)** × 5/10/15/20% labeled. MAL이 모든 열에서 최고 (20%에서 52.9 vs VAAL 48.3; 표 맨 아래 "Top-1" 행 61.5는 슬라이드에 설명 없음, 보통 전체 label 학습 기준선으로 읽힘 ← 해석). 비중 낮음.
- 표 (B) Ablation: SL-Unc / SL-Div / SL-Random / Random / SSL-Unc / SSL-Random / SSL-Div / **SSL-Div-Unc (MAL-ours)**. Unc = uncertainty만, Div = D만, Div-Unc = 둘 다, SL / SSL = supervised / semi-supervised 학습으로 읽혀 (← 슬라이드엔 약어 설명 없음, 해석). 둘 다 쓴 MAL이 최고 → "either criterion alone"보다 낫다는 근거.

**시험 함정**
- **F ↔ C 뒤바꾸기**: "The feature encoder maximizes entropy and the classifier minimizes it" → False.
- **update 부호**: "$\theta_C \leftarrow \theta_C - \alpha_2\nabla\mathcal L_{\text{Ent}}$" → False (C는 **+**, ascent).
- **Step 순서/데이터**: Step 1 = labeled + CE (F, C 같이), Step 2 = unlabeled + minimax entropy. "minimax on labeled data"는 False.
- **선택 방향**: D score **close to 0**, entropy **high**.
- "MAL relies only on uncertainty" / "only on representativeness" → False (both).
- "MAL replaces VAAL's discriminator with an entropy score" → False (**Extend**: D를 유지하고 entropy를 더함).
- "Largest improvements … in the **high**-label regime" → False (low-label, 5–10%).
- $T$의 두 뜻: MAL $\mathcal L_{\text{CE}}$의 temperature ↔ L10 BALD의 stochastic forward pass 수.

> RL 비유 (슬라이드 밖, 시험 범위 아님)
> - **GAN / adversarial training**: $\min_G\max_D$처럼 같은 loss를 두 player가 반대로 최적화해. MAL은 그 게임을 **F와 C 사이의 entropy**로 해. (D는 이 minimax 게임의 player가 아니라 따로 BCE로 학습되는 판정기야. GAN의 D와 헷갈리지 마.)
> - **robust RL의 min–max** (adversary가 disturbance를 키우고 policy가 그 상태에서 return을 지킴): "한쪽이 일부러 어렵게 만들고, 다른 쪽이 그래도 버티게" 구조가 같아.
> - **uncertainty × novelty 결합**: exploration에서 "예측이 불확실한 곳"(model-based bonus)과 "덜 가 본 곳"(count/RND novelty)을 같이 보는 것과 비슷한 동기. 단 MAL의 entropy는 epistemic이 아니라 예측 분포의 entropy(aleatoric 포함)라서 1:1 대응은 아니야. 한쪽만 쓰면 novelty만 볼 때 "새롭지만 쉬운 곳", entropy만 볼 때 "비슷한 게 몰린 곳"이 뽑혀 (노트 해석).

---

## 5. Design Principles (p.32)

**한 줄**: L10–L11 active learning을 **Uncertainty · Representativeness · Learning Impact** 세 질문으로 정리하고, "요즘 방법은 여러 기준을 섞는다"로 끝내.

**슬라이드 원문**
- ✔ **Uncertainty** — "Which samples is the model **least confident** about?" ← 문법상 "are"가 맞음 (원문 유지)
- ✔ **Representativeness** — "Which samples **best cover the unlabeled distribution**?"
- ✔ **Learning Impact** — "Which samples will **improve the model the most**?"
- Takeaway: "**Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic.**"

**세 원칙 ↔ 방법** (← **notes 정리**, 슬라이드엔 매핑 표 없음)

| 원칙 | 질문 | L10 | L11 |
|---|---|---|---|
| Uncertainty | least confident | LC · Margin · Entropy (p.11–13), QBC (p.14–19), MC Dropout + BALD (p.27–31) | Bayes by Backprop (p.4–9), MAL의 C entropy (p.30) |
| Representativeness | best cover the unlabeled distribution | Diversity Sampling (p.20) | VAAL (p.16–22), MAL의 D score (p.30) |
| Learning Impact | improve the model the most | Expected Model Change (p.21) | Loss Prediction ("Hard samples are expected to provide larger model improvements", p.10) |
| 여러 기준 결합 | — | Hybrid Strategy (p.22) | **MAL** (uncertainty + representativeness) |

- Loss Prediction을 Learning Impact에 넣은 건 p.10 문장 근거야. predicted loss 자체는 "모델이 이 sample에 얼마나 틀릴까"라서 uncertainty 쪽으로도 읽혀 → 시험에서 하나로 단정하는 문제가 나오면 슬라이드 문장(p.10)을 근거로 써.
- Takeaway는 L10 p.22 Hybrid Strategy의 "Most modern active learning methods"와 같은 결론이야. L10 p.23 Limitations의 "Separate objectives"(기준이 따로 논다)에 대한 답이기도 해.

**시험 함정**
- 원칙 이름 ↔ 질문 매칭 섞기: "Representativeness: which samples will improve the model the most?" → False (그건 Learning Impact).
- "Modern active learning relies on a **single** well-designed heuristic" → False.

---

## 6. Next (p.33)

- Next Week: **Masked AutoEncoder (MAE)** (p.33). ← 일정 W14 12/3, 기말 W15 12/10은 L01 p.4 일정 기준 (슬라이드 p.33엔 없음).

---

## 한눈에 비교: L10–L11 deep active learning 방법

| | Entropy (L10 p.13) | MC Dropout + BALD (L10 p.27–31) | Bayes by Backprop (L11 p.4–9) | Loss Prediction (L11 p.10–15) | VAAL (L11 p.16–22) | MAL (L11 p.23–31) |
|---|---|---|---|---|---|---|
| **무엇을 재나** | 예측 분포 하나의 퍼짐 | $T$번 예측의 엇갈림 (평균의 entropy − entropy의 평균) = epistemic | weight를 $T$번 sampling한 예측의 variability = epistemic | 그 sample의 **training loss (예측값)** | labeled set이 얼마나 덮나 (D score) | entropy + D score 둘 다 |
| **점수를 내는 부품** | task model softmax | dropout 켠 task model | weight 분포 $q(w\mid\theta)$를 가진 BNN | **loss prediction module** (lightweight, intermediate features 입력) | β-VAE + **discriminator** | F + C (entropy), D (score) |
| **그 부품의 학습** | 없음 (task 학습 그대로) | 없음 (dropout 학습 그대로) | KL[q‖posterior] 최소화 (reparameterization) | labeled의 실제 loss로 **pair ranking loss** | VAE(rec + adv), D(BCE) — **class label $y$ 안 씀** (labeled/unlabeled 소속만 씀) | Step 1 CE(labeled) + Step 2 minimax entropy(unlabeled) + D BCE |
| **label 쓰는 곳** | task 학습 | task 학습 | likelihood $p(\mathcal D\mid w)$ | task 학습 + module의 target loss | task learner만 (고르기엔 안 씀) | Step 1 CE |
| **unlabeled를 학습에 쓰나** | 아니 | 아니 | 아니 | 아니 | **씀** (VAE, D) | **씀** (minimax, D) |
| **고르는 기준 (노트가 p.32 원칙에 매핑, 슬라이드엔 없음)** | Uncertainty | Uncertainty | Uncertainty | Learning Impact (p.10) | Representativeness | Uncertainty + Representativeness |
| **고르는 방향** | entropy **큰** 것 | BALD **큰** 것 | variability **큰** 것 | predicted loss **큰** top-K | D score **작은** (unlabeled 같은) 것 | D score **≈ 0** + entropy **큰** 것 |
| **task 예측 확률에 기대나** | 기댐 | 기댐 | 기댐 | 아니 (loss를 예측) | **안 기댐** ("Does not rely on … calibrated probabilities") | C의 entropy는 기댐 |
| **비용** | forward 1번 | forward $T$번 | weight당 parameter 2개 ($\mu,\rho$) + forward $T$번, "computationally expensive" (p.9) | forward 1번 + 작은 module | VAE + D 추가 학습 | F·C minimax + D 학습 |
| **한 줄** | 한 모델이 헷갈리나 | 여러 모델 흉내가 엇갈리나 | weight 자체가 불확실한가 | 틀릴 것 같은 정도를 학습해서 예측 | labeled가 못 덮은 곳 | 못 덮었고 + 헷갈리는 곳 |

- "점수를 **학습**하나?" 축으로 보면 L10 p.23 질문("Can we learn the acquisition function directly using deep neural networks?")의 답이 보여: Entropy·BALD·BBB는 정해진 식으로 계산, **Loss Prediction · VAAL · MAL은 점수를 내는 network를 학습**해.
- 고르는 방향 (**점수 U 기준**): **작은 쪽**을 고르는 건 L10 Margin(U = top-1 − top-2, p.12)과 VAAL/MAL의 D score뿐이야. 나머지는 큰 쪽. ← L10 Least Confidence는 **원래 값**(confidence $P(\hat y\mid x)$)으로는 낮은 걸 고르지만, 점수 $U = 1 - P(\hat y\mid x)$로는 **큰** 걸 골라 (p.11). 원래 값과 점수를 섞어 쓰면 방향이 헷갈려.

---

## 시험 대비 핵심 정리

### 꼭 외울 수식

"어디 있나" 열이 **보충**이면 슬라이드엔 식이 없어서 비중을 낮게 둬.

| 이름 | 식 | 기억할 것 | 어디 있나 |
|---|---|---|---|
| BBB weight 분포 (p.4–5) | $w\sim q(w\mid\theta),\ \theta=(\mu,\sigma)$ | "mean and variance of the weights" | 슬라이드 |
| BBB 목적 (p.6) | $\mathcal L(\theta)=\mathrm{KL}[q(w\mid\theta)\Vert p(w\mid\mathcal D)]$ | 상대는 **true posterior** | 슬라이드 |
| BBB 전개 (p.6) | $=\int q(w\mid\theta)\log\frac{q(w\mid\theta)}{p(w)p(\mathcal D\mid w)}dw=\mathrm{KL}[q(w\mid\theta)\Vert p(w)]-\mathbb E_{q(w\mid\theta)}[\log p(\mathcal D\mid w)]$ | 앞 = **prior**에 가깝게, 뒤 = data(**likelihood**) 설명 | 슬라이드 |
| BBB MC 근사 (p.6) | $\approx\log q(w\mid\theta)-\log p(w)p(\mathcal D\mid w)$ | sample한 $w$ 하나로 계산 ("monte carlo sampling") | 슬라이드 |
| $p(\mathcal D)$가 빠지는 이유 | posterior $=\frac{p(w)p(\mathcal D\mid w)}{p(\mathcal D)}$, $\log p(\mathcal D)$는 $\theta$와 무관한 상수 | 그래서 전개식에 evidence가 없어 | 보충 (유도) |
| Reparameterization (p.7) | $\epsilon\sim\mathcal N(0,I)$, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, $\theta=(\mu,\rho)$ | $\log(1+\exp\rho)$ = σ, "**To ensure non-negativity**" (= softplus, 이름은 보충) | 슬라이드 |
| BBB step 4 (p.7) | $f(w,\theta)=\log q(w\mid\theta)-\log p(w)p(\mathcal D\mid w)$ | gradient는 **μ와 ρ**에 대해 (step 5) | 슬라이드 |
| Loss prediction MSE (p.12) | $(l-\hat l)^2$ | 절대 loss가 변해서 **unstable** | 슬라이드 |
| Ranking loss (p.13) | $\mathcal L_{loss}(\mathbf x_i,\mathbf x_j)=\max\big(0,-\mathbb 1(l_i,l_j)\cdot(\hat l_i-\hat l_j)+\epsilon\big)$, $\mathbb 1=+1$ if $l_i>l_j$, else $-1$ | 순서가 맞고 차이가 **margin ε 이상**이면 0 | 슬라이드 |
| VAAL VAE (p.17) | $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}_{VAE}+\lambda_2\mathcal L^{adv}_{VAE}$ | reconstruction + adversarial | 슬라이드 |
| VAAL rec (p.17) | $\mathbb E[\log p_\theta(\mathbf x^l\mid\mathbf z^l)]-\beta\mathrm{KL}(q_\phi(\mathbf z^l\mid\mathbf x^l)\Vert p(\tilde{\mathbf z}))+\mathbb E[\log p_\theta(\mathbf u\mid\mathbf z^u)]-\beta\mathrm{KL}(q_\phi(\mathbf z^u\mid\mathbf u)\Vert p(\tilde{\mathbf z}))$ | labeled·unlabeled **둘 다** β-VAE로 | 슬라이드 |
| VAAL adv (p.17) | $\mathcal L^{adv}_{VAE}=-\mathbb E[\log D(q_\phi(\mathbf z^l\mid\mathbf x^l))]-\mathbb E[\log D(q_\phi(\mathbf z^u\mid\mathbf u))]$ | VAE는 둘 다 "labeled"로 보이게 (D 속이기) | 슬라이드 (해석은 보충) |
| VAAL D (p.18) | $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l\mid\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u\mid\mathbf u)))]$ | D: labeled → 1, unlabeled → 0 | 슬라이드 |
| MAL CE (p.28) | $\mathcal L_{CE}=-\mathbb E_{(\mathbf x^l,y)\sim\mathcal X}\sum_{k=1}^{K}\mathbb 1[k=y]\log\Big(\sigma\big(\tfrac1T\tfrac{\mathbf W^\top F(\mathbf x^l)}{\Vert F(\mathbf x^l)\Vert}\big)\Big)$ | labeled에만, normalized feature, temperature $T$ | 슬라이드 |
| MAL entropy (p.28) | $\mathcal L_{Ent}=-\sum_{k=1}^{K}p(y=k\mid\mathbf u)\log p(y=k\mid\mathbf u)$ | unlabeled에서, label 필요 없음 | 슬라이드 |
| MAL minimax (p.28) | $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$ | **F −(descent), C +(ascent)** | 슬라이드 |

**기호 주의**
- $\theta$가 두 뜻이야: BBB의 $\theta=(\mu,\sigma)$ (p.5) → $\theta=(\mu,\rho)$ (p.7) / VAAL의 $p_\theta$ = VAE decoder parameter (p.17).
- $\epsilon$이 두 뜻이야: BBB의 noise $\epsilon\sim\mathcal N(0,I)$ (p.7) / ranking loss의 margin $\epsilon$ (p.13).
- $T$가 두 뜻이야: MAL $\mathcal L_{CE}$의 temperature (p.28) / L10 BALD의 MC pass 수 $T$ (L10 p.29).
- $D$가 두 뜻이야: 데이터셋 $\mathcal D$ (p.6) / discriminator $D$ (p.18, 26).
- $\sigma$가 두 뜻이야: BBB의 표준편차 (p.5) / MAL $\mathcal L_{CE}$의 $\sigma(\cdot)$ = softmax (p.28, 보충 해석).
- $\mathbb 1$이 두 모양이야: ranking loss의 $\mathbb 1(l_i,l_j)\in\{+1,-1\}$ (p.13) / MAL CE의 indicator $\mathbb 1[k=y]\in\{0,1\}$ (p.28).
- $\mathcal L^{rec}_{VAE}$는 maximize하는 꼴(log likelihood − KL)인데 $\mathcal L^{adv}_{VAE}$는 minimize하는 꼴(−log D)로 적혀 있어 ← 슬라이드 표기 그대로. 부호 방향이 섞여 있다는 것만 알아 둬.

### 꼭 외울 정의 (슬라이드 원문)

**Part 1 (p.3–9) Bayes by Backprop**
- **Key Idea** (p.4–5): "Measures weight uncertainty in neural networks directly." / "Learn a distribution over network weights, instead of a single deterministic weight." / "Approximate the Bayesian posterior using variational inference." / "Bayesian NNs can be viewed as learning the mean and variance of the weights."
- **Figure 1** (p.5): "Left: each weight has a fixed value, as provided by classical backpropagation. Right: each weight is assigned a distribution, as provided by Bayes by Backprop."
- **Training** (p.6): "Learn the weight distribution by minimizing" / "Sample weights during optimization (reparameterization trick)."
- **용어** (p.6): $p(w)$ Prior "Prior belief about the network weights", "Before observing any training data." / $p(D|w)$ Likelihood "Probability of the observed data given the weights", "Measures how well the weights explain the training data." / $p(w|D)$ Posterior "Updated distribution over the weights after observing the data", "The target distribution we want to estimate." / $p(D)$ Evidence "Normalization term", "Ensures the posterior is a valid probability distribution."
- **Process** (p.7): "1. Sample $\epsilon\sim\mathcal N(0,I)$ / 2. Let $w=\mu+\log(1+\exp(\rho))\circ\epsilon$ / 3. Let $\theta=(\mu,\rho)$ / 4. Let $f(w,\theta)=\log q(w|\theta)-\log p(w)p(\mathcal D|w)$ / 5. Calculate the gradient of $f(w,\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$. / 6. Uncertainty is measured by sampling different model weights during inference." / "To ensure non-negativity"
- **Inference** (p.8): "Sample multiple weight sets from the learned distribution." / "Perform multiple stochastic forward passes." / "Measure epistemic uncertainty from prediction variability."
- **vs MC Dropout** (p.9): "Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout." / MC Dropout "Sample dropout masks", "Approximate Bayesian inference", "Simple and efficient" / BBB "Sample network weights", "Explicit Bayesian neural network", "More principled but computationally expensive"

**Part 2 (p.10–15) Loss Prediction**
- **Key Idea** (p.10): "Predict the training loss of an unlabeled sample." / "High predicted loss → the sample is likely difficult for the current model." / "Query labels for samples with the highest predicted loss." / "Hard samples are expected to provide larger model improvements."
- **Module** (p.11): "Add a lightweight Loss Prediction Network." / "Input: intermediate features from the backbone." / "Output: predicted training loss"
- **Problem** (p.12): "The absolute training loss changes during optimization." / "Direct regression with MSE is unstable." / "A good learning objective should be independent of the scale changes of the target loss."
- **Key Idea (ranking)** (p.13): "Learn the relative difficulty between sample pairs." / "Compare two samples" / "Predict which sample has the larger loss." / "Ranking is more stable than predicting the exact loss value." / "They instead rely on the comparison of sample pairs → Predict which sample is harder, not the exact loss value."
- **Pipeline** (p.14): "Unlabeled pool" → "Predicted losses" → "Human oracles annotate top-K data points" → "Labeled training set"
- **Observation** (p.15): "Consistently outperforms random sampling." / "Achieves better performance than entropy-based uncertainty sampling." / "Also surpasses core-set selection across multiple vision tasks." / "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."

**Part 3 (p.16–22) VAAL**
- **Key Idea** (p.16): "Learn the data distribution instead of the task uncertainty." / "Learn a latent representation using a β-VAE." / "Train a discriminator to distinguish labeled samples / unlabeled samples." / "Select unlabeled samples that are most different from the labeled set."
- **Acquisition Strategy** (p.16): "Instead of asking "Which sample is most uncertain?" VAAL asks "Which sample is least represented by the current labeled set?""
- **① ~ ④** (p.17–20): "Learn a shared latent space — Encode both labeled and unlabeled data using a β-VAE. Similar samples are mapped to nearby latent features." / "Train a discriminator — Input: latent feature z. Predict whether the feature comes from labeled set / unlabeled pool." / "Select informative samples — Samples classified as unlabeled are poorly represented. Query these samples for annotation." / "Update the labeled set — Add newly labeled samples. Retrain the task learner." / "Representative samples are selected by distribution coverage, not prediction uncertainty."
- **Observation** (p.21): "VAAL consistently outperforms uncertainty-based methods (MC Dropout, DBAL)." / "Particularly effective when the labeling budget is small." / "Works consistently across CIFAR-10, CIFAR-100, Caltech-256, and ImageNet."
- **Why / Takeaway** (p.22): "Selects underrepresented samples rather than merely uncertain ones." / "Does not rely on prediction confidence or calibrated probabilities." / "Learns the overall data distribution in the latent space." / "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning."

**Part 4 (p.23–31) MAL**
- **Key Idea** (p.23): "Extend VAAL by combining representativeness and uncertainty." / "Select samples that are both underrepresented and highly uncertain." / "uncertain for the classifier, and underrepresented in the labeled set."
- **Components** (p.24–26): F "Learn a shared latent space for labeled and unlabeled data." "Reduce the distribution gap between the two domains." / C "Maximize prediction entropy on unlabeled samples." "Identify informative (uncertain) samples." / D "Distinguish labeled from unlabeled features." "Measure sample representativeness."
- **Sample Selection** (p.27): "Query samples that are High entropy (uncertain) / Likely unlabeled / underrepresented" → "Representative + Informative Samples"
- **Minimax Optimization** (p.28): "(1) First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results," / "(2) When training on the unlabeled examples, MAL relies on a minimax game setup"
- **Roles** (p.29): F "Minimize entropy", "Learn compact and discriminative feature representations.", "Pull similar samples together." / C "Maximize entropy", "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions."
- **Sampling strategy** (p.30): "Diversity: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points." / "Uncertainty: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet."
- **Results** (p.31): "MAL consistently achieves the best accuracy across all labeling budgets." / "Largest improvements are observed in the low-label regime (5–10%)." / "Combining uncertainty and representativeness is more effective than using either criterion alone." / "Jointly optimizing uncertainty and representativeness leads to more informative sample selection and better label efficiency."

**Part 5 (p.32) Design Principles**
- "✔ Uncertainty — Which samples is the model least confident about?" / "✔ Representativeness — Which samples best cover the unlabeled distribution?" / "✔ Learning Impact — Which samples will improve the model the most?" / "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."

### 비교 포인트 (뒤집기 쉬운 짝)

| 짝 | 맞는 쪽 |
|---|---|
| point weight ↔ weight distribution | BBB = **distribution over network weights**, not a single deterministic weight (p.4–5) |
| KL의 상대 | 정의는 **true posterior** $p(w|\mathcal D)$, 전개 후 첫 항은 **prior** $p(w)$ (p.6) |
| 전개 두 항의 부호 | **KL[q‖prior] − E[log likelihood]** (p.6). likelihood 항을 빼면 data를 안 봐 |
| 학습되는 것 | **μ, ρ** (p.7). $\epsilon$은 매번 $\mathcal N(0,I)$에서 sample, 학습 안 해 |
| σ 쓰는 법 | $\log(1+\exp\rho)$, "**To ensure non-negativity**" (p.7) |
| p.5 ↔ p.7 표기 | $\theta=(\mu,\sigma)$ ↔ $\theta=(\mu,\rho)$ (σ를 ρ로 다시 씀) |
| BBB inference | weight **여러 번** sampling → **여러 번** forward → 퍼짐 = **epistemic** (p.8) |
| MC Dropout ↔ BBB: 뽑는 것 | **dropout masks** ↔ **network weights** (p.9) |
| MC Dropout ↔ BBB: 성격 | **Approximate** Bayesian inference ↔ **Explicit** Bayesian NN (p.9) |
| MC Dropout ↔ BBB: 비용 | **Simple and efficient** ↔ **More principled but computationally expensive** (p.9) |
| 두 방법이 재는 uncertainty | **둘 다 epistemic** (p.8, L10 p.27). aleatoric ↔ epistemic으로 가르는 지문은 틀려 |
| 예측하는 것 | Loss Prediction = **training loss** of an unlabeled sample (label 아님) (p.10) |
| 고르는 방향 | **highest** predicted loss (어려운 것), top-K (p.10, 14) |
| module 입력 | **intermediate features from the backbone** (원본 이미지 아님), **lightweight** (p.11) |
| MSE ↔ ranking | 절대 loss가 **변해서** MSE는 **unstable** → **pair ranking**, "not the exact loss value" (p.12–13) |
| ranking loss가 0이 되는 조건 | 순서 맞고 **차이 ≥ ε** (p.13 식, 해석). 값이 진짜 loss와 같을 필요 없음 |
| LL4AL이 이긴 것 | **random**, **entropy-based**, **core-set** (p.15) |
| uncertainty ↔ representativeness | VAAL = "**least represented** by the current labeled set" (p.16), "distribution coverage, **not** prediction uncertainty" (p.20) |
| VAAL latent | **β-VAE**, labeled·unlabeled **둘 다** encode (p.16–17) |
| VAAL query 대상 | D가 **unlabeled로 분류**한 것 = poorly represented (p.19). "labeled로 분류된 것"은 틀려 |
| D의 target | labeled → **1**, unlabeled → **0** ($\mathcal L_D$, p.18) |
| VAAL ④ | labeled set에 추가하고 **task learner**를 재학습 (p.20) |
| VAAL이 이긴 것 | **MC Dropout, DBAL** (uncertainty-based) (p.21) |
| VAAL 강점 시기 | **small** budget, **early** stages (p.21–22). hedge "**can be** more effective" 유지 |
| calibration | VAAL은 prediction confidence나 **calibrated probabilities에 의존 안 함** (p.22) |
| VAAL ↔ MAL | VAAL = representativeness만 / MAL = **representativeness + uncertainty** ("Extend VAAL") (p.23) |
| MAL C | **Maximize** entropy on unlabeled (p.25, 29) |
| MAL F | **Minimize** entropy, compact·discriminative, pull similar together (p.29) |
| MAL update 부호 | $\theta_F$ **−** $\alpha_1\nabla$, $\theta_C$ **+** $\alpha_2\nabla$ (p.28) |
| MAL Step 순서 | Step 1 = labeled에 **CE** (F, C) → Step 2 = unlabeled에 **minimax** (p.28) |
| MAL D score | **closer to 0** → unfamiliar → 고름 (p.30) |
| MAL entropy | **higher** → not confident → 고름 (p.30) |
| D 기준의 이름 | p.30은 "**Diversity**", p.23·26은 "**representativeness**" — 같은 D 점수 |
| MAL 결과 | **all** budgets best, 제일 큰 차이는 **low-label (5–10%)**, 둘 섞기 > 하나만 (p.31) |
| Design principles 세 개 | Uncertainty = least **confident** / Representativeness = best **cover** the unlabeled distribution / Learning Impact = **improve** the model the most (p.32) |
| 결론 | **multiple** criteria, **not** a single heuristic (p.32) |
| label은 누가? | L11의 모든 방법도 **human oracle**이 label을 달아 (p.14, 17–20, 24 그림의 Oracle) |

**슬라이드 표기 주의** (원문 유지, 시험 지문은 슬라이드 표기를 따를 수 있어)
- p.2 "Contents of Table" ← L10처럼 "Table of Contents"의 순서가 바뀐 표기. 목차엔 두 항목(Uncertainty in Parameter Space, Loss Prediction)만 있어.
- p.4와 p.5는 같은 슬라이드야.
- p.6 마지막 줄 "monte carlo sampling; $q(w|\theta)$ & $p(w)$ are close." ← 뜻이 애매해. (보충) "sample한 $w$ 하나로 기댓값을 근사한다"는 뜻으로 읽으면 돼. 원 논문의 표현은 아니야.
- p.7 "w.r.t. to" ← "w.r.t."에 "to"가 겹친 표기.
- p.12·13 제목 "Loss Training the Loss Prediction Module" ← "Training the Loss Prediction Module"에 "Loss"가 하나 더 붙은 표기.
- p.13 ranking loss의 margin은 $\epsilon$이야. p.7 BBB의 noise $\epsilon$과 다른 거야.
- p.17 $\mathcal L^{rec}_{VAE}$는 maximize 꼴, $\mathcal L^{adv}_{VAE}$는 minimize 꼴로 적혀 있어 (부호 방향이 섞여 있음).
- p.30은 D 점수를 "Diversity"라고 불러. 같은 강의 p.23·26은 "representativeness"야.
- p.10 출처 "Yoo et al." ← 실제 저자는 Yoo & Kweon 둘이야. p.23–31 "Ebrahimi et al., 2021" ← arXiv 논문 (v1 2020-12, v2 2021-03), 학회 표기 없음.

### 예상 질문 + 모범답안 방향

**Q1. What does Bayes by Backprop learn, and how does it differ from a standard network?**
Bayes by Backprop learns a distribution over network weights, $w\sim q(w|\theta)$ with $\theta=(\mu,\sigma)$, instead of a single deterministic weight. It approximates the Bayesian posterior with variational inference, so it can be viewed as learning the mean and variance of each weight and measures weight uncertainty directly. (p.4–5)

**Q2. What is the training objective of Bayes by Backprop?**
It minimizes the KL divergence between $q(w|\theta)$ and the true posterior $p(w|\mathcal D)$. This equals the KL divergence to the prior, $\mathrm{KL}[q(w|\theta)\|p(w)]$, minus the expected log-likelihood $\mathbb E_q[\log p(\mathcal D|w)]$, and it is estimated by Monte Carlo sampling of the weights. (p.6)

**Q3. [T/F] "In Bayes by Backprop, $\epsilon$ is learned together with $\mu$ and $\rho$."**
**False.**
- Why: $\epsilon$ is sampled from $\mathcal N(0,I)$ and has no parameters; it only carries the randomness so that the gradient can flow to $\mu$ and $\rho$.
- Corrected: $\epsilon\sim\mathcal N(0,I)$ is sampled, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, and only $\theta=(\mu,\rho)$ is updated. (p.7)

**Q4. What is the term $\log(1+\exp(\rho))$ for?**
It is the standard deviation of the weight, written so that it is always non-negative for any real $\rho$ ("To ensure non-negativity"). This lets the optimizer update $\rho$ freely while keeping a valid distribution. (p.7)

**Q5. Compare MC Dropout and Bayes by Backprop.**
Both estimate epistemic uncertainty from multiple stochastic forward passes. MC Dropout samples dropout masks, approximates Bayesian inference, and is simple and efficient. Bayes by Backprop samples network weights, is an explicit Bayesian neural network, and is more principled but computationally expensive. (p.8–9; MC Dropout: L10 p.27)

**Q6. What is the key idea of Learning Loss for Active Learning?**
It attaches a lightweight loss prediction module, which takes intermediate features from the backbone and predicts the training loss of an unlabeled sample. A high predicted loss means the sample is likely difficult for the current model, so the top-K samples with the highest predicted loss are annotated by human oracles. (p.10–11, 14)

**Q7. [T/F] "The loss prediction module is trained with MSE on the exact loss value."**
**False.**
- Why: The absolute training loss changes during optimization, so direct MSE regression is unstable.
- Corrected: The module learns the relative difficulty between sample pairs with a ranking loss, predicting which sample is harder rather than the exact loss value. (p.12–13)

**Q8. What question does VAAL ask instead of uncertainty, and how does it answer it?**
Instead of "Which sample is most uncertain?", VAAL asks "Which sample is least represented by the current labeled set?". It encodes labeled and unlabeled data into a shared latent space with a β-VAE, trains a discriminator to tell labeled from unlabeled latent features, and queries the samples that the discriminator classifies as unlabeled, because they are poorly represented. (p.16–19)

**Q9. Why can VAAL beat uncertainty-based methods?**
It selects underrepresented samples rather than merely uncertain ones, it does not rely on prediction confidence or calibrated probabilities, and it learns the overall data distribution in the latent space. Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning. (p.21–22)

**Q10. [T/F] "In VAAL, samples that the discriminator classifies as labeled are queried."**
**False.**
- Why: Samples classified as unlabeled are poorly represented (p.19); labeled-looking ones are already well represented (interpretation).
- Corrected: Samples classified as unlabeled are poorly represented and are queried for annotation. (p.19)

**Q11. How does MAL extend VAAL, and what are the roles of F, C, and D?**
MAL combines representativeness and uncertainty and selects samples that are both underrepresented and highly uncertain. The feature encoder F learns a shared latent space and minimizes the entropy, the classifier C maximizes the prediction entropy on unlabeled samples to reveal informative regions, and the discriminator D distinguishes labeled from unlabeled features to measure representativeness. (p.23–29)

**Q12. [T/F] "In MAL, F maximizes the entropy and C minimizes it."**
**False.**
- Why: The roles are swapped; $\min_F\max_C\mathcal L_{Ent}$.
- Corrected: F minimizes the entropy ($\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$) and C maximizes it ($\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$). (p.28–29)

**Q13. Which samples does MAL query?**
Samples with a discriminator score closer to 0, i.e. unfamiliar data points that are likely unlabeled, and with a high entropy from C, i.e. the model cannot make a confident prediction yet. These are representative and informative samples. (p.27, 30)

**Q14. What are the three design principles of modern active learning?**
Uncertainty asks which samples the model is least confident about, representativeness asks which samples best cover the unlabeled distribution, and learning impact asks which samples will improve the model the most. Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic. (p.32)

**Q15. (code) Explain a ranking-loss snippet.**
"This code trains the loss prediction module. It pairs samples in a labeled batch (pairing within a batch is a typical implementation, not on the slide), sets the sign to +1 when the first sample has the larger true loss and −1 otherwise, and applies the hinge $\max(0,-\text{sign}\cdot(\hat l_i-\hat l_j)+\epsilon)$. The blank is 0 in `clamp(min=0)`, which makes the loss vanish once the predicted order is correct with a gap of at least the margin." (p.13)

### 함정 Top 10 (한 줄씩)
1. BBB는 **weight를 분포로** 배워 (point weight 아님). "mean and variance" (p.5)
2. KL 상대 = **true posterior**, 전개하면 **KL[q‖prior] − E[log likelihood]** (p.6)
3. $\epsilon$은 **sample**, 학습은 **μ·ρ**, σ = $\log(1+e^\rho)$ "**non-negativity**" (p.7)
4. MC Dropout = **masks · approximate · efficient**, BBB = **weights · explicit · principled but expensive** (p.9)
5. 둘 다 **epistemic**을 재 (p.8, L10 p.27)
6. Loss module 입력 = **intermediate features**, 출력 = **predicted training loss**, 고르기 = **highest** (p.10–11)
7. MSE는 절대 loss가 **변해서** unstable → **ranking**, "not the exact loss value" (p.12–13)
8. VAAL은 "**least represented**", D가 **unlabeled로 분류**한 것 query, calibrated 확률 **불필요** (p.16, 19, 22)
9. MAL: **F min / C max** entropy, D score **→ 0** + entropy **높음** (p.28–30)
10. hedge 유지: "**can be** more effective … **especially in the early stages**" (p.22), "**likely** difficult", "**expected to** provide" (p.10)

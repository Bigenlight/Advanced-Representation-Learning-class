<!-- DRAFT | lecture: 11_Active_Learning_II | chunk: 01 | pages 1–15 -->

## Title (p.1)

슬라이드 텍스트:
- Advanced Representation Learning (고급표현학습)
- Instructor: Donghyeon Cho
- The Department of Computer Science
- Hanyang University

**설명**
- 강의 11 표지야. 주제는 **Active Learning II**이고, L10(Active Learning I)의 바로 다음이야.
- L10이 끝난 질문(L10 p.23): **"Can we learn the acquisition function directly using deep neural networks?"**
  - L10은 손으로 정한 점수(LC · Margin · Entropy · QBC · BALD)로 골랐어.
  - L11은 (1) uncertainty를 parameter 수준에서 **더 제대로** 재고(Bayes by Backprop), (2) 고르는 점수 자체를 **학습**하고(Loss Prediction), (3) uncertainty 말고 **"labeled set이 덜 덮는 곳"**까지 봐(VAAL, MAL).
- 이 chunk(p.1–15)는 (1)과 (2)까지야.

---

## Contents of Table (p.2)

슬라이드 텍스트:
- Deep Active Learning
  - Uncertainty in Parameter Space
  - Loss Prediction

**설명**
- 제목 "Contents of Table"은 L08–L10과 같은 표기야 ← "Table of Contents"의 순서가 바뀐 표기, 원문 유지.
- 목차엔 두 항목뿐이지만 본문엔 **Adversarial Setup (VAAL, p.16–22)**, **Minimax Active Learning (MAL, p.23–31)**, **Design Principles (p.32)** 헤더가 더 있어 ← 목차엔 두 항목만. 노트·학습 페이지는 본문 헤더를 파트로 써.
- 이 chunk의 두 덩어리:
  1. **Uncertainty in Parameter Space** (p.4–9): weight를 값 하나가 아니라 분포로 학습하는 Bayesian NN, Bayes by Backprop
  2. **Loss Prediction** (p.10–15): sample의 loss를 예측하는 작은 module을 붙여, 예측 loss가 큰 sample을 고르는 방법

---

## Section: Deep Active Learning (p.3)

슬라이드 텍스트:
- Deep Active Learning

**설명**
- 섹션 구분 슬라이드야. L10 3장(Deep Active Learning, Ensemble-based Estimation: ensemble · MC Dropout · DBAL)의 이어지는 부분이야.
- L10에선 deep network의 epistemic uncertainty를 **여러 모델의 흉내**(ensemble, dropout mask)로 쟀어. 여기선 처음부터 **weight 자체에 분포**를 둬.

---

## Uncertainty in Parameter Space: Bayes by Backprop — Key Idea (p.4)

슬라이드 텍스트:
- Uncertainty in Parameter Space
- Bayesian Neural Networks (Bayes by Backprop)
- Key Idea
  - Measures weight uncertainty in neural networks directly.
  - Learn a **distribution over network weights**, instead of a single deterministic weight.
  - Approximate the Bayesian posterior using **variational inference**.
- 수식(이미지): $w \sim q(w\mid\theta), \qquad \theta = (\mu, \sigma)$
- 굵은 글씨: "Bayesian NNs can be viewed as learning the mean and variance of the weights."
- 그림(논문 Figure 1): "Left: each weight has a fixed value, as provided by classical backpropagation. Right: each weight is assigned a distribution, as provided by Bayes by Backprop."
- cite: Blundell et al., ICML 2015, Weight Uncertainty in Neural Networks

**설명**
- **"Uncertainty in Parameter Space"** = uncertainty를 출력(예측 확률)이 아니라 **parameter(weight) 공간에서** 잰다는 뜻이야.
  - L10의 LC·Margin·Entropy는 출력 확률 $P(y\mid x)$ 하나만 봤어.
  - MC Dropout은 dropout mask로 "여러 모델"을 흉내 냈어.
  - 여기선 weight 하나하나가 **분포**야. 그래서 "Measures weight uncertainty ... **directly**".
- **Bayesian Neural Network (BNN)**: weight $w$를 고정값이 아니라 확률변수로 보는 network.
- **Bayes by Backprop (BBB)**: BNN을 **backpropagation으로** 학습하는 방법 이름이야. "Bayes"(분포 추정) + "by Backprop"(평소 쓰는 gradient 학습으로).
- 수식 읽기
  - $q(w\mid\theta)$: weight의 분포. 우리가 **학습하는 근사 분포**야 (variational distribution).
  - $\theta = (\mu, \sigma)$: 그 분포의 parameter. weight마다 평균 $\mu$와 표준편차 $\sigma$를 가진 Gaussian으로 보면 돼.
  - $w \sim q(w\mid\theta)$: forward할 때마다 weight를 이 분포에서 **뽑아서** 써.
- "can be viewed as learning the **mean and variance** of the weights" ← 슬라이드는 "variance"라고 했지만 $\theta$에 들어간 건 $\sigma$(표준편차)야. 같은 정보라 큰 문제는 없지만 기호 혼동 주의.
- 그림: 왼쪽은 보통 network (화살표마다 0.5, 0.1 같은 숫자 하나), 오른쪽은 화살표마다 **작은 종 모양 분포**.
- **variational inference**(변분 추론): 진짜 posterior $p(w\mid\mathcal D)$는 계산이 안 되니까, 다루기 쉬운 분포족(예: Gaussian) $q(w\mid\theta)$를 정해 놓고 posterior에 **가장 가깝도록** $\theta$를 최적화하는 방법. "가깝다"는 KL로 재 (p.6).
- p.4와 p.5는 같은 슬라이드야 (중복).

> RL 짝 (슬라이드 밖, 시험 범위 아님): Q-network ensemble이나 Bootstrapped DQN처럼 "Q 값에 대한 epistemic uncertainty"를 두는 것과 동기가 같아. BBB는 ensemble 대신 weight마다 분포를 둬서 그 uncertainty를 한 network 안에 담아. posterior에서 weight를 뽑아 행동하면 Thompson sampling식 exploration이 돼.

---

## Uncertainty in Parameter Space: Bayes by Backprop — Key Idea (p.5)

슬라이드 텍스트: p.4와 동일.

**설명**
- p.4 중복 슬라이드야. 내용은 위 설명 그대로.

---

## Bayes by Backprop — Training (p.6)

슬라이드 텍스트:
- Bayesian Neural Networks (Bayes by Backprop)
- Training
  - Learn the weight distribution by minimizing
  - Sample weights during optimization (reparameterization trick).
- 수식(이미지):
$$
\begin{aligned}
\mathcal{L}(\theta) &= \mathrm{KL}\big[q(\mathbf{w}\mid\theta)\,\|\,p(\mathbf{w}\mid\mathcal{D})\big] \quad (\leftarrow \text{"true posterior"})\\
&= \int q(\mathbf{w}\mid\theta)\log\frac{q(\mathbf{w}\mid\theta)}{p(\mathbf{w})\,p(\mathcal{D}\mid\mathbf{w})}\,d\mathbf{w}\\
&= \mathrm{KL}\big[q(\mathbf{w}\mid\theta)\,\|\,p(\mathbf{w})\big] - \mathbb{E}_{q(\mathbf{w}\mid\theta)}\big[\log p(\mathcal{D}\mid\mathbf{w})\big]\\
&\approx \log q(\mathbf{w}\mid\theta) - \log p(\mathbf{w})\,p(\mathcal{D}\mid\mathbf{w})
\end{aligned}
$$
- 식 아래: "monte carlo sampling; $q(\mathbf{w}\mid\theta)$ & $p(\mathbf{w})$ are close."
- 오른쪽 상자:
  - $p(w)$: **Prior** — Prior belief about the network weights / Before observing any training data.
  - $p(D\mid w)$: **Likelihood** — Probability of the observed data given the weights / Measures how well the weights explain the training data.
  - $p(w\mid D)$: **Posterior** — Updated distribution over the weights after observing the data / The target distribution we want to estimate.
  - $p(D)$: **Evidence (Normalization Constant)** — Normalization term / Ensures the posterior is a valid probability distribution.

**설명**
- "Learn the weight distribution by minimizing" 뒤에 식이 와 ← 문장이 식으로 이어져.
- **목표**: 우리 분포 $q(w\mid\theta)$를 **true posterior** $p(w\mid\mathcal D)$에 가깝게. 그래서 둘의 KL을 줄여.
- **한 줄씩 유도** (notes 보충, 슬라이드엔 결과 줄만):
  1. KL 정의: $\mathrm{KL}[q\|p] = \int q \log \frac{q}{p}\,dw$.
  2. Bayes rule: $p(w\mid\mathcal D) = \dfrac{p(\mathcal D\mid w)\,p(w)}{p(\mathcal D)}$.
  3. 대입하면 $\int q\log\frac{q\,p(\mathcal D)}{p(w)p(\mathcal D\mid w)}dw = \int q\log\frac{q}{p(w)p(\mathcal D\mid w)}dw + \log p(\mathcal D)$.
  4. $\log p(\mathcal D)$(evidence)는 $\theta$와 **무관한 상수**라 최적화에서 빠져. 슬라이드 둘째 줄은 이 상수를 뺀 식이야 ← 그래서 엄밀히는 "="가 아니라 "상수만큼 차이" (notes 보충).
  5. log를 쪼개: $\int q\log\frac{q}{p(w)}dw - \int q\log p(\mathcal D\mid w)dw = \mathrm{KL}[q\|p(w)] - \mathbb{E}_q[\log p(\mathcal D\mid w)]$.
- **셋째 줄의 두 항**
  - $\mathrm{KL}[q(w\mid\theta)\|p(w)]$: 학습한 분포가 **prior**에서 너무 멀어지지 않게 (regularizer, complexity cost).
  - $-\mathbb{E}_q[\log p(\mathcal D\mid w)]$: 뽑은 weight로 data를 잘 설명하라 (data fit, 보통 학습의 NLL / cross-entropy).
  - 두 항의 줄다리기: data는 분포를 좁고 정확하게, prior는 넓고 단순하게 당겨.
- **넷째 줄 (≈)**: 기댓값을 **Monte Carlo** 샘플 하나(여러 개)로 근사한 거야. $w \sim q(w\mid\theta)$를 뽑아서 $\log q(w\mid\theta) - \log p(w) - \log p(\mathcal D\mid w)$를 계산해. 셋째 줄의 KL도 적분 대신 같은 샘플로 근사해.
- "monte carlo sampling; $q(w\mid\theta)$ & $p(w)$ are close." ← 의미가 애매한 문장이야. 앞부분은 "≈는 Monte Carlo sampling 근사"라는 뜻이 분명해. 뒷부분 "q와 p(w)가 가깝다"는 KL 항이 q를 prior 쪽으로 당긴다는 뜻으로 읽는 게 자연스러워 (원문 유지).
- **함정**: 첫 줄의 KL 상대는 **posterior** $p(w\mid\mathcal D)$, 셋째 줄의 KL 상대는 **prior** $p(w)$. 둘을 바꾼 지문 조심.
- "Sample weights during optimization (**reparameterization trick**)": $w$를 뽑는 과정이 있는데도 $\theta$로 gradient를 보내는 기술. p.7에서 자세히.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 셋째 줄 식을 **variational free energy**(= ELBO에 부호를 붙인 것)라고 불러. VAE loss(reconstruction − KL to prior)와 같은 모양이야. VAE는 latent $z$에, BBB는 weight $w$에 분포를 둔다는 차이만 있어.

---

## Bayes by Backprop — Process (p.7)

슬라이드 텍스트:
- Bayesian Neural Networks (Bayes by Backprop)
- The process of Bayes-by-backprop can be summarized as:
  1. Sample $\epsilon \sim \mathcal{N}(0, I)$
  2. Let $\mathbf{w} = \mu + \log(1+\exp(\rho)) \circ \epsilon$ (빨간 상자 → "To ensure non-negativity")
  3. Let $\theta = (\mu, \rho)$
  4. Let $f(\mathbf{w},\theta) = \log q(\mathbf{w}\mid\theta) - \log p(\mathbf{w})p(\mathcal{D}\mid\mathbf{w})$
  5. Calculate the gradient of $f(\mathbf{w},\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$.
  6. Uncertainty is measured by sampling different model weights during inference.

**설명**
- 6단계 순서는 pipeline 문제로 나올 수 있어 (예상, 확정 아님). 순서: **noise 뽑기 → weight 만들기 → loss → μ, ρ로 gradient → 반복 → inference 때 여러 weight 샘플링**.
- **1–2단계 = reparameterization trick**
  - 그냥 "$w \sim \mathcal N(\mu,\sigma^2)$에서 뽑아"라고 하면 샘플링 연산을 통과해 $\mu,\sigma$로 gradient를 못 보내.
  - 그래서 무작위성은 $\epsilon$(parameter 없는 표준 정규 noise)에 몰고, $w = \mu + \sigma\circ\epsilon$로 **결정론적 함수**로 만들어. 그러면 $\partial w/\partial\mu = 1$, $\partial w/\partial\sigma = \epsilon$이라 backprop이 돼.
  - $\circ$ = 원소별 곱 (weight마다 따로).
- **$\sigma = \log(1+\exp(\rho))$ = softplus**
  - 표준편차는 **음수면 안 돼**. $\rho$는 아무 실수나 되게 두고 softplus로 항상 양수로 바꿔. 슬라이드 원문: "**To ensure non-negativity**".
  - $\rho$가 매우 음수면 $\sigma\approx e^{\rho}\to 0$ (거의 고정 weight), $\rho$가 크면 $\sigma\approx\rho$.
- **3단계: $\theta = (\mu, \rho)$** ← p.4–5에선 $\theta = (\mu, \sigma)$였어. 실제로 학습하는 변수는 $\rho$고 $\sigma$는 $\rho$에서 계산돼. 표기 차이 주의.
- **4단계 $f(w,\theta)$** = p.6 넷째 줄(샘플 하나로 근사한 loss)과 같은 식이야.
- **5단계**: gradient를 $\mu$와 $\rho$에 대해 계산해. weight 수가 $N$이면 학습할 parameter가 $2N$개 (평균 + 퍼짐) ← 그래서 메모리·연산이 더 들어 (p.9 "computationally expensive"와 연결, notes 보충).
- **6단계**: inference 때도 weight를 여러 번 뽑아서 uncertainty를 재 (p.8).

> RL 짝 (슬라이드 밖, 시험 범위 아님): SAC의 Gaussian policy가 `rsample()`로 $a = \mu + \sigma\epsilon$을 만들어 action 샘플링을 통과해 gradient를 보내는 것과 **같은 trick**이야. 다른 점: SAC는 **action**에, BBB는 **weight**에 noise를 넣어. std를 양수로 만들 때 `softplus`나 `exp(log_std)`를 쓰는 것도 같아.

---

## Bayes by Backprop — Inference (p.8)

슬라이드 텍스트:
- Bayesian Neural Networks (Bayes by Backprop)
- Inference
  - Sample multiple weight sets from the learned distribution.
  - Perform multiple stochastic forward passes.
  - Measure **epistemic uncertainty** from prediction variability.

**설명**
- 3단계 순서 그대로 외워: **weight set 여러 벌 샘플 → stochastic forward 여러 번 → 예측이 흔들리는 정도 = epistemic uncertainty**.
- 학습이 잘 됐으면 data가 많은 구역에선 어떤 weight를 뽑아도 예측이 비슷하고, data가 없던 구역에선 뽑을 때마다 예측이 달라. 그 흔들림이 "모델이 몰라서" 생긴 uncertainty = **epistemic** (L10 p.25).
- active learning에선 이 흔들림이 큰 unlabeled sample을 골라. 흔들림을 재는 식은 L10의 variance나 BALD(평균의 entropy − entropy의 평균)를 그대로 쓸 수 있어 (슬라이드엔 "prediction variability"까지만, 식 연결은 notes 보충).
- L10 MC Dropout과 모양이 똑같아: "multiple stochastic forward passes". 다른 건 **무엇을 샘플링하나**뿐이야 → p.9.

---

## MC Dropout vs Bayes by Backprop (p.9)

슬라이드 텍스트:
- Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout.
- 표:

| MC Dropout | Bayes by Backprop |
|---|---|
| Sample **dropout masks** | Sample **network weights** |
| Approximate Bayesian inference | Explicit Bayesian neural network |
| Simple and efficient | More principled but computationally expensive |

**설명**
- 시험 비교 표 1순위야. 행마다 짝으로 외워.
  - **무엇을 샘플링**: MC Dropout = dropout mask (0/1 패턴), BBB = weight 값 자체.
  - **Bayesian인가**: MC Dropout = 보통 dropout network를 Bayesian **근사**로 해석, BBB = 처음부터 weight 분포를 학습하는 **명시적** BNN.
  - **비용**: MC Dropout = 학습은 평소대로라 **simple and efficient**, BBB = "**more principled but computationally expensive**" (parameter 2배, 학습 중 샘플링, KL 항).
- 문장 원문 "leading to **more principled** uncertainty estimation than MC Dropout" ← "more accurate"나 "always better"가 아니라 **principled**(이론적으로 더 근거 있는)야. 단정 지문 조심.
- L10 p.35("MC Dropout remains **one of the best trade-offs** between uncertainty quality and computational cost")와 같이 보면: MC Dropout은 싸서 많이 쓰고, BBB는 더 원리적이지만 비싸.

---

## Loss Prediction — Key Idea (p.10)

슬라이드 텍스트:
- Loss Prediction
- Key Idea
  - Predict the **training loss** of an unlabeled sample.
    - High predicted loss → the sample is likely difficult for the current model.
    - Query labels for samples with the highest predicted loss.
    - Hard samples are expected to provide larger model improvements.
- cite: Yoo et al., CVPR 2019, Learning Loss for Active Learning

**설명**
- 발상: label이 있으면 loss를 계산해서 "모델이 이걸 얼마나 틀리나"를 알 수 있어. unlabeled sample은 label이 없으니 loss를 계산 못 해 → **loss를 예측하는 작은 network**를 같이 학습해.
- "training loss" = 그 sample에 label이 있었다면 target task에서 나왔을 loss (classification이면 CE).
- 흐름: 예측 loss가 크다 → 지금 모델에게 **어려운** sample일 **가능성이 높다**(likely) → 그런 sample에 label을 달면 모델이 **더 많이 나아질 것으로 기대**(expected)해.
- hedge 원문 유지: "**likely** difficult", "**expected to** provide". 단정 지문("is guaranteed to …") 조심.
- L10과의 연결: L10 p.23 "Can we **learn** the acquisition function directly using deep neural networks?"의 직접적인 답이야. 점수를 사람이 식으로 정하는(hand-crafted) 대신 **학습**해.
- L10 Expected Model Change(L10 p.21: "Large loss reduction · High training impact")와 동기가 닮았어. 다만 그건 label별 기대 변화를 계산하는 거라 비싸고, 이건 loss를 바로 예측해.

> RL 짝 (슬라이드 밖, 시험 범위 아님): Prioritized Experience Replay가 TD error 큰 transition을 더 자주 뽑는 것과 닮았어 ("모델이 많이 틀리는 data가 배울 게 많다"). 다른 점: PER은 TD error를 **이미 계산할 수 있고**, LL4AL은 label이 없어서 loss를 **예측**해야 해.

---

## Loss Prediction Module (p.11)

슬라이드 텍스트:
- Loss Prediction Module
  - Add a lightweight Loss Prediction Network.
  - Input: intermediate features from the backbone.
  - Output: predicted training loss
- 그림: Input → [Model] → Target prediction / Model 밑에 붙은 [Loss prediction module] → Loss prediction. "(a) A model with a loss prediction module"

**설명**
- 구성: 원래 모델(target model, backbone) 밑에 **lightweight**(작고 가벼운) module을 붙여.
- **Input**: backbone의 **intermediate features**(중간 층 feature) ← 입력 이미지나 최종 출력이 아니야. 함정 지문 후보.
- **Output**: scalar 하나 = 예측한 training loss $\hat l(x)$.
- 그림 읽기: 같은 입력이 Model을 지나 target prediction(원래 task 예측)을 내고, 동시에 module이 Model 중간 feature를 받아 loss prediction을 내. 두 출력이 **한 번의 forward**에서 같이 나와.
- 세 task(p.15: classification · detection · pose estimation)에 붙여서 실험했으니 여러 task에 쓸 수 있다는 근거야 (task-agnostic은 notes 표현, 슬라이드엔 없음).

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문 module은 target model 중간 block들의 multi-layer feature map을 받아 scalar loss 하나를 내. GAP → FC → ReLU → concat → FC 세부 구조는 원 논문 디테일, 확인 필요.

---

## Training the Loss Prediction Module — Problem (p.12)

슬라이드 텍스트:
- Loss Training the Loss Prediction Module ← 제목 표기 이상 ("Training the Loss Prediction Module"로 읽어)
  - Problem
  - The absolute training loss changes during optimization.
  - Direct regression with MSE is unstable.
  - A good learning objective should be independent of the scale changes of the target loss.
- 수식: $\text{MSE loss} = (l - \hat{l})^2$

**설명**
- 가장 쉬운 방법: labeled sample에선 진짜 loss $l$을 아니까 $\hat l$을 $l$에 **MSE로 regression**.
- 문제: 슬라이드는 "absolute training loss changes during optimization"이라고만 해. 보통은 학습이 진행되며 loss 값이 전체적으로 줄어드니까 정답 $l$의 **scale(크기)이 움직이는 target**이야. 어제의 "loss 2.0"이 오늘은 "0.3"이 돼.
  - 그래서 MSE regression은 **unstable**해. module은 계속 줄어드는 숫자를 쫓아가야 해.
- 원하는 목표: "independent of the scale changes of the target loss" = loss의 **절대 크기**가 바뀌어도 상관없는 objective.
- 그런데 active learning에 필요한 건 결국 **"어느 sample이 더 어렵나"의 순서**야. top-K만 고르면 되니까 → p.13 ranking.

> RL 짝 (슬라이드 밖, 시험 범위 아님): reward scale이 학습 중 바뀌면 value regression이 흔들리는 것과 같은 문제야. 그래서 PopArt 같은 target 정규화나 advantage normalization을 써. LL4AL은 아예 **순서만** 배워서 피해 가.

---

## Training the Loss Prediction Module — Key Idea: Ranking Loss (p.13)

슬라이드 텍스트:
- Loss Training the Loss Prediction Module
- Key Idea
  - Learn the relative difficulty between sample pairs.
  - Compare two samples
  - Predict which sample has the larger loss.
  - Ranking is more stable than predicting the exact loss value.
- 수식:
$$
\mathcal{L}_{\text{loss}}(\mathbf{x}_i,\mathbf{x}_j) = \max\Big(0,\; -\mathbb{1}\big(l(\mathbf{x}_i), l(\mathbf{x}_j)\big)\cdot\big(\hat{l}(\mathbf{x}_i) - \hat{l}(\mathbf{x}_j)\big) + \epsilon\Big)
$$
$$
\text{where } \mathbb{1}(l_i, l_j) = \begin{cases} +1 & \text{if } l_i > l_j \\ -1 & \text{otherwise} \end{cases}
$$
- 굵은 글씨: "They instead rely on the comparison of sample pairs → Predict which sample is harder, not the exact loss value."

**설명**
- 핵심: 값을 맞히지 말고 **두 sample 중 어느 쪽 loss가 큰지**를 맞혀. 절대 크기가 줄어도 순서는 잘 안 바뀌니까 "Ranking is **more stable**" ← "always stable"이 아니라 비교급이야.
- 기호 풀이
  - $l(\mathbf x_i)$: 진짜 loss (labeled라서 계산 가능). $\hat l(\mathbf x_i)$: module이 예측한 loss.
  - $\mathbb 1(l_i, l_j)$: 진짜 순서의 **부호**. $i$가 더 어려우면 $+1$, 아니면 $-1$.
  - $\epsilon$: **margin**(여유폭). 순서만 맞히면 끝이 아니라 예측 차이가 $\epsilon$ 이상 벌어져야 loss가 0이 돼.
  - $\max(0,\cdot)$: hinge. 충분히 맞힌 pair는 loss 0, 틀리거나 아슬아슬한 pair만 gradient를 받아.
- **toy 예시** (설명용 숫자, $\epsilon = 1$):
  - 진짜 $l_i = 2.0 > l_j = 0.5$ → $\mathbb 1 = +1$ → $\mathcal L = \max(0, -(\hat l_i - \hat l_j) + 1)$.
  - 예측 $\hat l_i = 3.0, \hat l_j = 1.0$ → $\max(0, -2+1) = 0$ (순서 맞고 차이도 margin 이상).
  - 예측 $\hat l_i = 1.2, \hat l_j = 1.0$ → $\max(0, -0.2+1) = 0.8$ (순서는 맞지만 차이가 작아서 벌점).
  - 예측 $\hat l_i = 0.5, \hat l_j = 1.0$ → $\max(0, 0.5+1) = 1.5$ (순서가 틀려서 큰 벌점).
  - 학습이 진행돼 진짜 loss가 $l_i = 0.2, l_j = 0.05$로 **같은 비율로** 줄어든다면 $\mathbb 1$은 그대로 $+1$이야 → scale 변화엔 target이 안 움직여 (순서 자체가 뒤집히는 pair는 있을 수 있어). MSE였다면 정답 값이 10배 줄었을 거야.
- 함정
  - "The loss prediction module is trained to regress the exact loss value with MSE" → **False**.
  - $\hat l$의 **절대값**은 의미가 없어. 비교(순위)에만 써. 그래서 selection도 "top-K"(p.14)야.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 pair를 mini-batch 안에서 만들고(반으로 나눠 $B/2$개), target loss와 loss-prediction loss를 가중합($\lambda$)으로 같이 학습해. margin 기호($\xi$)는 원 논문 디테일, 확인 필요.

> RL 짝 (슬라이드 밖, 시험 범위 아님): RLHF reward model이 "답 A가 B보다 낫다"는 **pairwise preference**로 학습하는 것과 비슷한 발상이야 (pairwise 비교로 학습, Bradley–Terry). 절대 점수는 사람마다 scale이 달라도 순서는 상대적으로 덜 흔들려. 차이: RLHF는 logistic loss, LL4AL은 margin hinge loss.

---

## Loss Prediction — Pipeline (p.14)

슬라이드 텍스트:
- Loss Prediction
- 그림: Unlabeled pool → [겹친 두 상자, 라벨 없음 — 원 논문 그림 기준 model + loss prediction module] → Predicted losses (세로 막대) → "Human oracles annotate top-K data points" → Labeled training set

**설명**
- active learning loop 한 바퀴(L10 p.5 workflow)에 이 방법을 넣은 모양이야.
  1. unlabeled pool의 모든 sample을 model에 넣어 **predicted loss** $\hat l(x)$를 얻어.
  2. 예측 loss가 큰 **top-K**를 골라.
  3. **Human oracle**(정답을 아는 사람)이 label을 달아.
  4. (슬라이드엔 없음, L10 p.5 workflow·원 논문 기준 보충) labeled training set에 넣고, target model과 loss prediction module을 같이 다시 학습한 뒤 1로.
- "Score / Labels / Retrained" 세 줄로 요약 (L10 workflow에 맞춘 notes 정리):
  - Score = predicted loss $\hat l(x)$ (높을수록 우선)
  - Labels = human oracle
  - Retrained = target model + loss prediction module
- label은 **사람**이 달아. 예측 loss는 "어디에 label을 달지" 고르는 데만 써 (pseudo label 아님).

---

## Loss Prediction — Observation (p.15)

슬라이드 텍스트:
- Observation
  - Consistently outperforms **random sampling**.
  - Achieves better performance than **entropy-based uncertainty sampling**.
  - Also surpasses core-set selection across multiple vision tasks.
- 그래프 3개: Image classification CIFAR-10 / Object detection PASCAL VOC 2007+2012 / Human pose estimation MPII (x축 = Number of labeled images·poses, 범례: random, entropy, core-set, learn loss — mean과 mean±std)
- 굵은 글씨: "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."

**설명**
- 비교 대상 세 개를 외워: **random**, **entropy**-based uncertainty sampling(L10 p.13), **core-set** selection.
  - **core-set**: feature 공간에서 labeled set이 unlabeled 전체를 **골고루 덮도록**(가장 먼 점부터) 고르는 diversity 계열 방법이야 (Sener & Savarese, ICLR 2018). 슬라이드엔 이름만 나오고, 설명은 L10 노트 2.3 보충과 같은 notes 보충이야. L10 p.20 Diversity Sampling과 같은 계열이야.
- task가 세 종류(classification · detection · pose)라는 점: 여러 task에 쓸 수 있다는 근거야 (task-agnostic은 notes 표현, 슬라이드엔 없음).
- 결론 문장이 시험 문장 후보: "Learning to predict loss leads to better sample selection than **hand-crafted** acquisition functions." ← entropy·margin 같은 식을 사람이 정한 것 = hand-crafted.
- 그래프 수치는 외울 필요 없어. "learn loss(빨간 선)가 대부분 구간에서 위"만 봐.

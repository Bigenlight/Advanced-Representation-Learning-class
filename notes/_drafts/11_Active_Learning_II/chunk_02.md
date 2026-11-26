<!-- DRAFT | lecture: 11_Active_Learning_II | chunk: 02 | pages 16–33 -->

> 범위: p.16–22 VAAL (Adversarial Setup) · p.23–31 MAL (Minimax Active Learning) · p.32 Design Principles · p.33 Next.
> 원 논문: VAAL = Sinha, Ebrahimi & Darrell, "Variational Adversarial Active Learning", ICCV 2019 (oral) — 슬라이드 cite "Sinha et al., ICCV 2019"와 일치. MAL = Ebrahimi et al., "Minimax Active Learning", arXiv:2012.10467 (2020-12 제출, 2021-03 개정). **학회 발표판은 확인 안 됨** → 슬라이드 cite "Ebrahimi et al., 2021"도 학회 없이 연도만 적었어.

---

## Adversarial Setup — VAAL: Key Idea · Acquisition Strategy (p.16)

슬라이드 텍스트:
- Variational Adversarial Active Learning (VAAL)
- Key Idea
  - Learn the data distribution instead of the task uncertainty.
    - Learn a latent representation using a β-VAE.
    - Train a discriminator to distinguish
      - labeled samples
      - unlabeled samples.
    - Select unlabeled samples that are most different from the labeled set.
- Acquisition Strategy
  - Instead of asking
    - "Which sample is most uncertain?"
  - VAAL asks
    - "Which sample is least represented by the current labeled set?"

**설명**
- 지금까지(L10 전체, L11 p.4–15)는 전부 "**task model**(분류기)이 이 sample에 얼마나 헷갈리나 / loss가 얼마나 클까"를 점수로 썼어. VAAL은 질문 자체를 바꿔: **지금 labeled set이 이 sample 근처를 얼마나 덮고 있나?**
- "**task uncertainty**" = 분류기 같은 task 모델의 예측 불확실성. VAAL은 이걸 안 봐. 대신 "**data distribution**"(입력 data가 어떻게 퍼져 있나)을 배워.
- 부품 두 개:
  - **β-VAE**: 입력을 작은 벡터(latent, $z$)로 압축했다가(encoder) 다시 복원하는(decoder) 생성 모델. β는 KL 항의 가중치(아래 p.17, 슬라이드엔 식의 β뿐). 여기선 **labeled·unlabeled를 같은 latent space에 넣는 용도**야.
  - **discriminator**: latent $z$를 보고 "labeled set에서 온 거야, unlabeled pool에서 온 거야?"를 맞히는 이진 분류기.
- 고르는 규칙: "**most different from the labeled set**" = discriminator가 "unlabeled 같다"고 강하게 말하는 sample.
- 이건 L10 p.20 **Diversity Sampling**(representative sample, feature space의 다른 구역 덮기) 계열이야. 차이는 "덮는 정도"를 거리 계산 대신 **학습한 discriminator**로 잰다는 것.

---

## VAAL ① Learn a shared latent space (p.17)

슬라이드 텍스트 (그림 오른쪽):
- ① Learn a shared latent space
  - Encode both labeled and unlabeled data using a β-VAE.
  - Similar samples are mapped to nearby latent features.

그림 (VAAL 전체 구조, 빨간 상자 = labeled set·unlabeled set·Enc·latent space 부분):
- 왼쪽 위 **Task learner** ← $(x_L, y_L)$ (labeled set에서)
- 가운데 위 **Budget** → **Oracle** → $(x_U, y)$가 labeled set으로
- **labeled set** → $x_L$ → **Enc**, **unlabeled set** → $x_U$ → **Enc**
- Enc → **latent space** ($L_{VAE}$ 표시) → **Dec**
- latent space → $L_{ADV}$ ↑ → **Discriminator** → "labeled?" / "unlabeled?" → (unlabeled? 쪽) $x_U$ → Budget

슬라이드 식:
$$\mathcal{L}_{\text{VAE}} = \lambda_1 \mathcal{L}^{\text{rec}}_{\text{VAE}} + \lambda_2 \mathcal{L}^{\text{adv}}_{\text{VAE}}$$
$$\mathcal{L}^{\text{rec}}_{\text{VAE}} = \mathbb{E}[\log p_\theta(\mathbf{x}^l \mid \mathbf{z}^l)] - \beta\,\mathrm{KL}(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l)\,\|\,p(\tilde{\mathbf{z}})) + \mathbb{E}[\log p_\theta(\mathbf{u} \mid \mathbf{z}^u)] - \beta\,\mathrm{KL}(q_\phi(\mathbf{z}^u \mid \mathbf{u})\,\|\,p(\tilde{\mathbf{z}}))$$
$$\mathcal{L}^{\text{adv}}_{\text{VAE}} = -\mathbb{E}[\log D(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l))] - \mathbb{E}[\log D(q_\phi(\mathbf{z}^u \mid \mathbf{u}))]$$

**기호 풀이**
- $\mathbf{x}^l$: labeled sample, $\mathbf{u}$: unlabeled sample (그림에선 $x_L$, $x_U$로 표기 ← 같은 것, 표기만 달라).
- $q_\phi(\mathbf{z}\mid\mathbf{x})$: **encoder**. 입력 $\mathbf{x}$를 latent $\mathbf{z}$의 분포로 바꿔. $\phi$ = encoder parameter.
- $p_\theta(\mathbf{x}\mid\mathbf{z})$: **decoder**. $\mathbf{z}$에서 $\mathbf{x}$를 복원할 확률. $\log p_\theta$가 클수록 복원을 잘한다는 뜻 (reconstruction).
- $p(\tilde{\mathbf{z}})$: latent의 **prior** (보통 표준 정규분포 $\mathcal N(0,I)$). KL 항이 encoder 출력을 이 prior 쪽으로 당겨서 latent space를 매끈하게 정리해.
- $\beta$: **β-VAE의 β** = KL 항 가중치. 일반적으로 β가 크면 latent가 prior 쪽으로 더 강하게 정규화되고 복원은 덜 정확해져 (β-VAE 일반 배경, 슬라이드 밖). β = 1이면 보통 VAE.
- $\lambda_1, \lambda_2$: 두 loss의 가중치.
- $D(\cdot)$: discriminator 출력 = "**labeled일 확률**" (p.18 $\mathcal L_D$에서 labeled 쪽이 $\log D$라서 그렇게 읽혀).

**$\mathcal{L}^{\text{rec}}$ — labeled·unlabeled 둘 다 VAE로 학습**
- labeled 항 + unlabeled 항이 똑같은 모양으로 더해져. 즉 VAE는 **label 없이** 두 집합을 다 써서 학습해 (label $y$는 어디에도 안 나와).
- 그래서 "**shared** latent space": 같은 encoder가 두 집합을 같은 공간에 놓아. "Similar samples are mapped to nearby latent features."
- ← **부호 주의**: $\mathbb{E}[\log p] - \beta\mathrm{KL}$은 VAE의 ELBO 모양이라 **키워야 할** 양이야. 반면 $\mathcal{L}^{\text{adv}}$는 앞에 $-$가 붙은 **줄여야 할** loss야. 둘을 그대로 더해 최소화하면 방향이 안 맞아. 슬라이드 식 그대로 두고, 읽을 땐 "rec 항 = 복원 잘하기 + latent 정리"(최소화 관점에선 $-\text{ELBO}$)로 이해해.

**$\mathcal{L}^{\text{adv}}$ — VAE가 discriminator를 속이려 함**
- 두 항 다 $-\mathbb{E}[\log D(\cdot)]$야. labeled의 $z^l$에도, unlabeled의 $z^u$에도 "**$D$ = 1(labeled)이라고 말하게**" 만드는 loss야.
- 즉 VAE(encoder)는 unlabeled sample도 labeled처럼 보이는 latent로 보내려 해. **discriminator를 속이는 쪽**이야. GAN의 generator loss와 같은 모양.
- 왜 속이게 해? encoder가 두 집합을 최대한 섞어 놓아도 **여전히 구분되는** unlabeled sample = labeled set이 정말로 못 덮는 sample이야. 쉬운 구분(겉보기 차이)은 encoder가 지워 버리고, 진짜 "덜 대표된" 것만 남게 하는 장치야. (직관 해석, 슬라이드엔 "adversarial"이라는 이름과 식만)

---

## VAAL ② Train a discriminator (p.18)

슬라이드 텍스트:
- ② Train a discriminator
  - Input: latent feature z
  - Predict whether the feature comes from
    - labeled set
    - unlabeled pool

슬라이드 식:
$$\mathcal{L}_D = -\mathbb{E}[\log D(q_\phi(\mathbf{z}^l \mid \mathbf{x}^l))] - \mathbb{E}[\log(1 - D(q_\phi(\mathbf{z}^u \mid \mathbf{u})))]$$

**기호 풀이**
- 이진 cross-entropy (BCE) 그 자체야. **labeled → target 1**($\log D$ 항), **unlabeled → target 0**($\log(1-D)$ 항).
- 그래서 $D(z)$ = "이 latent가 **labeled set에서 왔을 확률**". 1에 가까우면 "labeled 같다(익숙하다)", 0에 가까우면 "unlabeled 같다(낯설다)".

**$\mathcal L_D$ vs $\mathcal L^{\text{adv}}_{\text{VAE}}$ (minimax 게임)**
| | labeled $z^l$ | unlabeled $z^u$ |
|---|---|---|
| discriminator $\mathcal L_D$가 원하는 출력 | $D \to 1$ | $D \to 0$ |
| VAE $\mathcal L^{\text{adv}}_{\text{VAE}}$가 원하는 출력 | $D \to 1$ | $D \to 1$ ← **여기서 싸움** |
- discriminator는 unlabeled를 0으로 구분하려 하고, VAE는 unlabeled도 1로 보이게 하려 해 → **adversarial**.
- 입력은 **latent $z$**야. 원본 이미지도, task learner의 feature도 아니야. (함정 소재)

---

## VAAL ③ Select informative samples (p.19)

슬라이드 텍스트:
- ③ Select informative samples
  - Samples classified as unlabeled are poorly represented.
  - Query these samples for annotation.

그림: 빨간 상자 = Discriminator → "unlabeled?" → $x_U$ → Budget.

**설명**
- discriminator가 "**unlabeled**"로 분류하는 sample = labeled set 근처에 비슷한 게 없는 sample = "**poorly represented**".
- 점수로 쓰면: $D(z^u)$가 **낮을수록** 먼저 골라 (← p.19는 "unlabeled로 분류된 sample"까지만; ranking은 원 논문·p.30 MAL의 "A score closer to 0" 문장 기준). 예산 $b$만큼 낮은 순으로 뽑아서 Oracle(사람)에게 label을 받아.
- 주의: **task learner의 예측은 전혀 안 써.** 점수는 discriminator 하나에서 나와.

---

## VAAL ④ Update the labeled set (p.20)

슬라이드 텍스트:
- ④ Update the labeled set
  - Add newly labeled samples.
  - Retrain the task learner.
- (굵게) Representative samples are selected by distribution coverage, not prediction uncertainty.

그림: 빨간 상자 = Task learner · Budget · Oracle · labeled set. $(x_U, y)$가 labeled set으로 들어가고, Task learner는 $(x_L, y_L)$로 학습.

**설명**
- Oracle = label을 달아 주는 사람(annotator). 새로 label을 받은 $(x_U, y)$를 labeled set에 넣고, task learner를 다시 학습해 → 다음 round에 ①부터 반복 (L10 p.5 workflow와 같은 loop).
- **Task learner는 이 loop에서 따로 놀아.** label 달린 data로 supervised 학습만 하고, 고르는 데엔 안 끼어. 이게 VAAL이 "task-agnostic"(task 모델과 무관)이라는 뜻이야 (원 논문 abstract의 표현, 슬라이드엔 단어 없음 → 슬라이드 밖).
- 굵은 문장 "**distribution coverage, not prediction uncertainty**"가 VAAL의 한 줄 요약이야. T/F에서 뒤집기 좋은 문장.

---

## VAAL Observation (p.21)

슬라이드 텍스트:
- Observation
  - VAAL consistently outperforms uncertainty-based methods (MC Dropout, DBAL).
  - Particularly effective when the labeling budget is small.
  - Works consistently across CIFAR-10, CIFAR-100, Caltech-256, and ImageNet.

그림: CIFAR10 / CIFAR100 / Caltech-256 / ImageNet 네 그래프. x축 = % of Labeled Data (10→40, ImageNet은 10→30), y축 = Mean Accuracy (%). 범례: VAAL, Core-set, Ensembles w. VarR, Random, DBAL, MC-Dropout. 파란 VAAL 선이 위쪽.

**설명**
- 비교 대상 "uncertainty-based methods" = L10의 **MC Dropout**, **DBAL** (MC Dropout + BALD). 그래프엔 Core-set(diversity 계열), Ensembles, Random도 있어.
- "**Particularly** effective when the labeling budget is small" — hedge 단어 그대로 기억해. "only effective"나 "less effective when small"로 뒤집힐 수 있어.
- 데이터셋 이름 4개는 비중 낮음.

---

## VAAL Why? · Takeaway (p.22)

슬라이드 텍스트:
- Why?
  - Selects underrepresented samples rather than merely uncertain ones.
  - Does not rely on prediction confidence or calibrated probabilities.
  - Learns the overall data distribution in the latent space.
- Takeaway
  - Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning.

**설명**
- **underrepresented** = labeled set에 비슷한 게 거의 없는. "merely uncertain"과 대비돼.
- **calibrated probabilities** = 예측 확률이 실제 정답률과 맞는 상태 (0.8이라고 말한 것들 중 실제로 80%가 맞음). deep network의 softmax는 **과신(overconfident)** 하기 쉬워서 uncertainty 점수(LC·Margin·Entropy)가 덜 믿음직할 수 있어 (← 일반 배경, 슬라이드 밖). VAAL은 그 확률을 아예 안 쓰니까 이 문제를 피해.
- **왜 초반(early stages)에 특히 좋아?** (직관, 슬라이드엔 이유 없음) label이 적은 초반엔 task model 자체가 약해서 uncertainty 점수가 부정확할 수 있어. 반면 VAE·discriminator는 unlabeled data를 전부 (label 없이) 학습에 쓸 수 있어서 초반에 상대적으로 유리하다는 해석이야. p.21 "budget is small"과 같은 얘기야.
- Takeaway 원문 hedge: "**can be** more effective", "**especially** in the early stages". "always more effective"로 바꾸면 False.

---

## Minimax Active Learning (MAL): Key Idea (p.23)

슬라이드 텍스트:
- Key Idea
  - Extend VAAL by combining representativeness and uncertainty.
  - Select samples that are both underrepresented and highly uncertain.
  - Select samples that are
    - uncertain for the classifier, and
    - underrepresented in the labeled set.

cite: Ebrahimi et al., 2021, Minimax Active Learning

**설명**
- VAAL은 representativeness**만**, L10 방법들은 uncertainty**만** 봤어. MAL은 **둘 다** ("both … and …").
- "Extend VAAL": discriminator로 representativeness를 재는 건 VAAL에서 가져와. 거기에 **classifier의 entropy**(uncertainty)를 더해.
- 이건 L10 p.22 **Hybrid Strategy** ("Uncertain and representative")를 deep network로 구현한 예로 볼 수 있어 (← 노트 해석).
- 저자 연결: Ebrahimi는 VAAL의 공저자이기도 해 (같은 Berkeley 그룹). ← 슬라이드엔 이 얘기 없음, 확인용 보충.

---

## MAL Components ① Feature Encoder F (p.24)

슬라이드 텍스트:
- Components
  - Feature Encoder F
    - Learn a shared latent space for labeled and unlabeled data.
    - Reduce the distribution gap between the two domains.

그림 (MAL 전체 구조, 빨간 상자 = Feature Encoder F):
- **Labeled data**, **Unlabeled data** → **Feature Encoder F** → **Normalized** → 두 갈래
  - **C** (Classifier) → Softmax → $p$ → $L_{CE}$, $L_{Ent}$
  - **D** (Discriminator) → $L_{BCE}$
- $L_{Ent}$, $L_{BCE}$ → **High Entropy & Unlabeled** → **Oracle** → (점선) Labeled data
- 아래 중괄호: F·Normalized·C/D 묶음 = $p(y \mid x)$

**설명**
- F = VAAL의 VAE encoder 자리. 차이: VAAL은 VAE(복원용 decoder 있음)를 따로 뒀지만, MAL은 **classifier와 공유하는 feature encoder** 하나야 (그림에 decoder가 없어).
- "two domains" = labeled data와 unlabeled data를 두 domain으로 봐. "distribution gap을 줄인다" = 두 집합의 feature가 비슷하게 퍼지게. (VAAL에서 VAE가 discriminator를 속이려던 것과 같은 방향의 목표)
- **Normalized**: F의 출력을 길이 1로 정규화해서 C와 D에 넣어 (p.28 식의 $F(x)/\|F(x)\|$).

---

## MAL Components ② Classifier C (p.25)

슬라이드 텍스트:
- Classifier C
  - Maximize prediction entropy on unlabeled samples.
  - Identify informative (uncertain) samples.

그림: 같은 구조, 빨간 상자 = Classifier C.

**설명**
- 보통 classifier는 확신 있게(entropy 낮게) 예측하려 해. MAL의 C는 **unlabeled에서** 일부러 entropy를 **키워**. (labeled에선 평소처럼 CE로 맞히는 학습, p.28 Step 1)
- 왜? entropy를 키워도 여전히 확신하는 곳은 정말 쉬운 곳이고, entropy가 높게 남는 sample이 "informative (uncertain)"한 곳이야. 그걸 찾아내는 역할.
- 함정: **C = maximize**, F = minimize (p.29). 둘을 바꾼 지문 조심.

---

## MAL Components ③ Discriminator D (p.26)

슬라이드 텍스트:
- Discriminator D
  - Distinguish labeled from unlabeled features.
  - Measure sample representativeness.

그림: 같은 구조, 빨간 상자 = Discriminator D → $L_{BCE}$.

**설명**
- VAAL의 discriminator와 같은 역할: feature가 labeled에서 왔나 unlabeled에서 왔나 이진 분류 (그래서 loss가 **BCE**, Binary Cross-Entropy).
- 차이: VAAL의 D는 **VAE latent $z$**를 받고, MAL의 D는 **F의 normalized feature**를 받아.
- D의 점수 = representativeness 측정. (방향은 p.30)

---

## MAL Sample Selection (p.27)

슬라이드 텍스트:
- Sample Selection
- Query samples that are
  - High entropy (uncertain)
  - Likely unlabeled / underrepresented
- → Representative + Informative Samples

**설명**
- 두 조건을 **동시에**: C의 entropy가 높고(**informative**), D가 "unlabeled 같다"고 하는(**representative**의 반대쪽 = 아직 labeled set이 못 덮는 곳) sample.
- 그림 p.24의 "**High Entropy & Unlabeled**" 상자가 바로 이 selection이야.
- ← 용어 주의: 슬라이드는 이걸 "**Representative** + Informative Samples"라고 불러. 엄밀히는 "labeled set에 under-represented된 sample을 골라서 labeled set의 **representativeness를 높인다**"는 뜻이야. "고른 sample이 이미 잘 대표된다"로 읽으면 반대가 돼.

---

## MAL Minimax Optimization: Step 1 · Step 2 (p.28)

슬라이드 텍스트:
- Minimax Optimization
  - Step 1. Supervised Training
    - (1) First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results,
  - Step 2. Minimax Training on Unlabeled Data
    - (2) When training on the unlabeled examples, MAL relies on a minimax game setup

슬라이드 식 (Step 1):
$$\mathcal{L}_{\text{CE}} = -\mathbb{E}_{(\mathbf{x}^l, y)\sim\mathcal{X}} \sum_{k=1}^{K} \mathbb{1}[k = y]\,\log\Big(\sigma\Big(\frac{1}{T}\frac{\mathbf{W}^\top F(\mathbf{x}^l)}{\|F(\mathbf{x}^l)\|}\Big)\Big)$$

슬라이드 식 (Step 2):
$$\mathcal{L}_{\text{Ent}} = -\sum_{k=1}^{K} p(y = k \mid \mathbf{u}) \log p(y = k \mid \mathbf{u})$$
$$\theta_F^*, \theta_C^* = \min_F \max_C \mathcal{L}_{\text{Ent}}$$
$$\theta_F \leftarrow \theta_F - \alpha_1 \nabla \mathcal{L}_{\text{Ent}}$$
$$\theta_C \leftarrow \theta_C + \alpha_2 \nabla \mathcal{L}_{\text{Ent}}$$

**기호 풀이 — Step 1**
- $(\mathbf{x}^l, y)\sim\mathcal{X}$: labeled set에서 뽑은 sample과 정답.
- $\mathbb{1}[k=y]$: 정답 class일 때만 1 → 정답 class의 log 확률만 남는 **보통 cross-entropy**.
- $F(\mathbf{x}^l)/\|F(\mathbf{x}^l)\|$: feature를 **길이 1로 정규화** (그림의 "Normalized").
- $\mathbf{W}^\top(\cdot)$: C의 weight. 각 class의 weight 벡터 $\mathbf{w}_k$와 정규화된 feature의 내적 = $\|\mathbf w_k\|\cos\theta_k$ → cosine에 (class별 $\|\mathbf w_k\|$ 배로) 비례하는 점수 (cosine classifier, 슬라이드엔 이 이름 없음; 슬라이드 식은 $\mathbf W$는 정규화 안 함).
- $1/T$: **temperature**. (보충, 슬라이드엔 식만) 정규화된 내적은 $[-\|\mathbf{w}_k\|, \|\mathbf{w}_k\|]$로 범위가 좁아서 softmax가 너무 평평해져. $T$를 작게 잡아($1/T$를 키워) softmax를 뾰족하게 해. (L03–L05 InfoNCE의 τ와 같은 역할) ← 이 강의에서 $T$는 MC Dropout의 sample 수 $T$(L10 p.29)와 **다른 뜻**이야.
- $\sigma$: softmax.

**기호 풀이 — Step 2**
- $\mathbf{u}$: unlabeled sample. $p(y=k\mid\mathbf{u})$: C가 내놓은 class 확률.
- $\mathcal{L}_{\text{Ent}}$: 예측 분포의 **entropy** (L10 p.13 Entropy Sampling 식과 같은 모양). 고르게 퍼질수록 커.
- $\min_F \max_C$: **C는 entropy를 최대화, F는 최소화** → 같은 양을 두고 반대 방향으로 싸우는 minimax 게임.
- update 식에서 부호가 그대로 보여:
  - $\theta_F \leftarrow \theta_F - \alpha_1\nabla$: **gradient descent** → $\mathcal L_{\text{Ent}}$를 **줄임**.
  - $\theta_C \leftarrow \theta_C + \alpha_2\nabla$: **gradient ascent** (+ 부호) → $\mathcal L_{\text{Ent}}$를 **키움**.
  - $\alpha_1, \alpha_2$: 각자의 learning rate. $\nabla$는 각자 자기 parameter에 대한 gradient ($\nabla_{\theta_F}$, $\nabla_{\theta_C}$로 읽어).
- Step 1은 **labeled**에서 F·C를 **같이** 학습 (협력), Step 2는 **unlabeled**에서 F·C가 **싸움**.
- D의 학습식(BCE)은 이 슬라이드에 없어 (p.24 그림에 $L_{BCE}$로만 나옴).

> 보충 (슬라이드 밖, 시험 범위 아님): 이 "classifier는 entropy max, feature는 entropy min" 구조는 domain adaptation의 MME(Minimax Entropy, Saito et al., ICCV 2019)와 같은 틀이야. 구현에선 보통 gradient reversal layer(역전파 때 gradient 부호를 뒤집는 층)로 한 번의 backward에서 두 방향 update를 같이 해.

---

## MAL Roles (p.29)

슬라이드 텍스트:
- Minimax Optimization
  - Roles
    - Feature Encoder F
      - Minimize entropy
      - Learn compact and discriminative feature representations.
      - Pull similar samples together.
    - Classifier C
      - Maximize entropy
      - Produce uncertain predictions on unlabeled samples.
      - Reveal informative regions.

**설명**
- **F가 entropy를 줄인다** = unlabeled feature를 class 중심 근처로 **모아서**(compact, "Pull similar samples together") C가 확신 있게 예측하게 만들어. labeled 없이 unlabeled의 구조를 쓰는 **semi-supervised** 효과야.
- **C가 entropy를 키운다** = class weight $\mathbf{w}_k$들을 unlabeled feature 쪽으로 움직여 예측을 애매하게 → 아직 애매한 구역("informative regions")이 드러나.
- 이 게임 끝에도 entropy가 높게 남는 unlabeled sample = F가 아무리 모아도 어느 class 쪽인지 정리 안 되는 sample = query할 가치가 큰 sample.
- 한 줄 외우기: **F min, C max**. (F = Feature가 "**정리**", C = Classifier가 "**흔들기**")

---

## MAL Sampling strategy: diversity + uncertainty (p.30)

슬라이드 텍스트:
- Sampling strategy in MAL considers both diversity and uncertainty:
  - **Diversity**: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points.
  - **Uncertainty**: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet.

**설명**
- **D score**: 1에 가까울수록 "이미 본(labeled) 것과 비슷함", **0에 가까울수록 낯섦(unfamiliar)** → **0에 가까운 것**을 골라. VAAL p.18 $\mathcal L_D$에서 labeled = 1로 학습한 것과 같은 방향.
- **entropy (C)**: **높을수록** 골라 ("cannot make a confident prediction yet").
- 방향 정리: D score ↓ (작은 쪽) + entropy ↑ (큰 쪽). 방향이 반대인 두 점수를 섞는다는 게 함정 포인트야 (L10 Margin은 작은 쪽, Entropy는 큰 쪽이었던 것과 비슷한 함정).
- 여기선 representativeness를 "**Diversity**"라고 불러 (p.23–27은 "representativeness"). 같은 축이야.
- 두 점수를 어떻게 합치는지(곱·순서·가중치)는 슬라이드에 없어.

> 보충 (슬라이드 밖, 시험 범위 아님): 원 논문은 discriminator가 unlabeled로 판단한 sample들 중에서 entropy가 높은 것을 고른다고 설명해 (arXiv abstract: "the highest-entropy samples it flags as unlabeled"). 정확한 결합 방식은 슬라이드엔 없으니 시험엔 "both D score near 0 and high entropy"로만 써.

---

## MAL Results (p.31)

슬라이드 텍스트:
- **MAL consistently achieves the best accuracy** across all labeling budgets.
- Largest improvements are observed in the **low-label regime** (5–10%).
- Combining **uncertainty** and **representativeness** is more effective than using either criterion alone.
- (굵게) Jointly optimizing uncertainty and representativeness leads to more informative sample selection and better label efficiency.

그림: 두 표.
- (A) Comparison with other baselines — 열: 5% / 10% / 15% / 20% (labeled 비율). 행: Random, Entropy, Coreset, BALD, VAAL, **MAL (Ours)**, Top-1. MAL 행이 굵게 (32.7 / 42.9 / 50.1 / 52.9). 5%에선 MAL 말고 전부 26.6. Top-1 = 61.5(0.8).
- (B) Ablation studies — 행: SL-Unc, SL-Div, SL-Random / Random / SSL-Unc, SSL-Random, SSL-Div, **SSL-Div-Unc (MAL-ours)**. MAL-ours가 가장 높음 (52.9 at 20%).

**설명**
- "low-label regime (5–10%)"에서 차이가 제일 커 — VAAL p.21 "budget is small"과 같은 결.
- ablation 행 이름: Unc = uncertainty만, Div = diversity(D)만, Div-Unc = 둘 다. **SL / SSL** = supervised / semi-supervised로 읽혀 (← 슬라이드엔 약어 설명 없음, 해석). SSL 쪽이 대체로 높은 건 Step 2의 unlabeled minimax 학습 효과로 볼 수 있어.
- "more effective than using **either criterion alone**" = Unc만, Div만보다 Div-Unc가 나음. 이게 MAL의 핵심 주장이야.
- 표 숫자는 비중 낮음. (A)의 5% 열에서 MAL 말고 다 26.6으로 같은 건 첫 labeled set(첫 round)이 같아서로 보여 (← 해석, 슬라이드 설명 없음). 같은 5%에서 MAL만 32.7인 이유는 슬라이드에 없어 (SSL-Unc·SSL-Div도 27.6이라 "unlabeled를 쓰니까"만으론 설명이 안 돼) → 외우지 마.
- 데이터셋 이름은 슬라이드 표에 없어 ← 표 캡션에 데이터셋 표기 없음.

---

## Design Principles (p.32)

슬라이드 텍스트:
- ✔ Uncertainty
  - Which samples is the model least confident about?
- ✔ Representativeness
  - Which samples best cover the unlabeled distribution?
- ✔ Learning Impact
  - Which samples will improve the model the most?
- Takeaway
  - Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic.

**설명**
- L10–L11 전체를 세 질문으로 정리한 슬라이드. 원문 그대로 외워.
  - "Which samples **is** the model least confident about?" ← 문법상 "are"가 맞음 (원문 유지).
- 방법 매핑 (← **notes 정리**, 슬라이드엔 매핑 없음):

| 원칙 | 질문 | 해당 방법 |
|---|---|---|
| Uncertainty | least confident | L10 LC·Margin·Entropy, QBC, MC Dropout/BALD · L11 BBB · MAL의 C entropy |
| Representativeness | best cover the unlabeled distribution | L10 Diversity Sampling (Core-set) · L11 VAAL · MAL의 D score |
| Learning Impact | improve the model the most | L10 Expected Model Change · L11 Loss Prediction ("Hard samples are expected to provide larger model improvements", p.10) |

- Takeaway = L10 p.22 Hybrid Strategy의 결론과 같아. MAL(uncertainty + representativeness)이 대표 예.

---

## Next Week (p.33)

슬라이드 텍스트:
- Masked AutoEncoder (MAE)

**설명**
- ← 일정 W14 12/3, 기말 W15 12/10은 L01 p.4 일정 기준 (슬라이드 p.33엔 없음).

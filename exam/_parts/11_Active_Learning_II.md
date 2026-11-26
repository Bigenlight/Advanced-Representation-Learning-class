# 11. Active Learning II (Bayes by Backprop · Loss Prediction · VAAL · MAL) — Core Ideas & Question Pool

> 기말 형식 기준이야 (`exam/PLAYBOOK.md` 7장, 형식은 공지 전까지 중간과 같다고 가정).
> T/F엔 전부 `Why (EN)`을 붙였고, False엔 `Corrected (EN)`도 붙였어. T/F 16개 중 True가 7개야.
> 코드 빈칸은 D의 F3·F4·F6–F10(짧은 조각 + 과정 설명)과 `exam/pseudocode_final.md`의 L11 카드(AL-7–)에 있어.
> - D의 코드 조각은 torch 문법으로 썼어. 이 컴퓨터에선 torch DLL이 정책으로 막혀서, **같은 동작을 numpy로 돌려 확인**했어 (ranking loss 값, top-K 방향, gradient 부호). torch 실행 확인은 code card 담당 몫이야.
> 슬라이드 cite (웹 확인):
> - Bayes by Backprop = Blundell, Cornebise, Kavukcuoglu & Wierstra, ICML 2015, "Weight Uncertainty in Neural Networks" (p.4–9, 일치)
> - Loss Prediction = Yoo & Kweon, CVPR 2019, "Learning Loss for Active Learning" (p.10–15, slide엔 "Yoo et al.")
> - VAAL = Sinha, Ebrahimi & Darrell, ICCV 2019, "Variational Adversarial Active Learning" (p.16–22, 일치)
> - MAL = Ebrahimi et al., "Minimax Active Learning", arXiv 2012.10467 (v1 2020-12, v2 2021-03) (p.23–31, slide엔 "2021", 학회 표기 없음). VAAL과 저자(Ebrahimi, Darrell)가 겹쳐.
> "(보충)" 표시는 슬라이드에 없는 해석·유도야. 슬라이드 문장으로 답해야 하는 시험에선 비중을 낮게 둬.
> 검수: Sonnet이 정답을 가리고 먼저 풀어 C 24/24 · D 10/10 일치, A·B·E·F는 별도 검수 반영 (2026-11-26)

## A. Core ideas (one block per method/paper/concept, in lecture order)

### Bayesian Neural Network: Bayes by Backprop — key idea (Blundell et al., ICML 2015, p.4–5)
- **Problem**: (보충, L10 이어서) A normal network has one fixed value per weight, so it cannot say how unsure it is about its own parameters. MC Dropout (L10 p.27) only approximates this with dropout masks.
- **Core idea**: "Measures weight uncertainty in neural networks directly." / "Learn a distribution over network weights, instead of a single deterministic weight." / "Approximate the Bayesian posterior using variational inference." $w\sim q(w|\theta),\ \theta=(\mu,\sigma)$; "Bayesian NNs can be viewed as learning the mean and variance of the weights." Figure 1: "Left: each weight has a fixed value, as provided by classical backpropagation. Right: each weight is assigned a distribution, as provided by Bayes by Backprop." (p.4–5, p.4와 p.5는 같은 슬라이드)
- **vs. previous / key difference**: The uncertainty lives in the **parameter space** (each weight has a mean and a variance), not in dropout masks or in a committee of separately trained networks (L10 p.14, 26–27).
- **Keywords**: weight uncertainty, distribution over network weights, single deterministic weight, Bayesian posterior, variational inference, $q(w|\theta)$, $\theta=(\mu,\sigma)$, mean and variance of the weights
- **Definition ↔ trap**: "Bayes by Backprop learns a distribution over network weights instead of a single deterministic weight." ↔ "Bayes by Backprop learns a single deterministic weight and adds noise only to the input."
- 한 줄: weight 하나하나를 숫자 하나가 아니라 **분포(평균 μ, 표준편차 σ)**로 배워. 이 분포의 퍼짐이 곧 "모델이 자기 parameter를 얼마나 모르나"야.

### Bayes by Backprop — training objective (p.6)
- **Problem**: The true posterior $p(w|\mathcal D)$ ("Updated distribution over the weights after observing the data", "The target distribution we want to estimate") cannot be computed directly, because the evidence $p(\mathcal D)$ is a normalization term over all weights. (보충: 왜 직접 못 구하나는 해석)
- **Core idea**: "Learn the weight distribution by minimizing" $\mathcal L(\theta)=\mathrm{KL}[q(w|\theta)\,\|\,p(w|\mathcal D)]$ (the boxed term = "true posterior") $=\int q(w|\theta)\log\frac{q(w|\theta)}{p(w)p(\mathcal D|w)}dw=\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]\approx\log q(w|\theta)-\log p(w)p(\mathcal D|w)$, "monte carlo sampling; $q(w|\theta)$ & $p(w)$ are close." Terms (p.6 box): $p(w)$ Prior "Prior belief about the network weights", "Before observing any training data"; $p(D|w)$ Likelihood "Probability of the observed data given the weights", "Measures how well the weights explain the training data"; $p(w|D)$ Posterior; $p(D)$ Evidence "Normalization term", "Ensures the posterior is a valid probability distribution".
- **vs. previous / key difference**: (보충) The two terms pull in opposite directions: the KL-to-prior term keeps $q$ close to the prior (a regularizer), and the likelihood term makes the sampled weights explain the data (a fitting term, like the usual cross-entropy).
- **Keywords**: KL divergence, true posterior, prior, likelihood, evidence, normalization constant, KL[q‖prior] − E[log likelihood], Monte Carlo sampling, reparameterization trick
- **Definition ↔ trap**: "The objective is the KL divergence between $q(w|\theta)$ and the true posterior $p(w|\mathcal D)$, which equals KL to the prior minus the expected log-likelihood." ↔ "The objective is the KL divergence between $q(w|\theta)$ and the prior only, so the data likelihood is not used."
- 한 줄: 진짜 posterior와 내 분포 $q$의 KL을 줄여. 풀면 "prior에서 너무 멀어지지 마(KL)" + "data는 잘 설명해(log likelihood)" 두 항이 돼.

### Bayes by Backprop — reparameterization and the 6-step process (p.6–7)
- **Problem**: Weights are sampled during optimization, and we need gradients with respect to the distribution parameters through that sampling ("Sample weights during optimization (reparameterization trick)", p.6).
- **Core idea**: "1. Sample $\epsilon\sim\mathcal N(0,I)$ / 2. Let $w=\mu+\log(1+\exp(\rho))\circ\epsilon$ / 3. Let $\theta=(\mu,\rho)$ / 4. Let $f(w,\theta)=\log q(w|\theta)-\log p(w)p(\mathcal D|w)$ / 5. Calculate the gradient of $f(w,\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$. / 6. Uncertainty is measured by sampling different model weights during inference." The boxed $\log(1+\exp(\rho))$ is annotated "To ensure non-negativity" (p.7).
- **vs. previous / key difference**: The randomness is moved into $\epsilon$, which has no parameters, so $w$ is a deterministic function of $(\mu,\rho)$ and ordinary backprop works. Note the notation change: $\theta=(\mu,\sigma)$ on p.5, $\theta=(\mu,\rho)$ on p.7 with $\sigma=\log(1+\exp\rho)$ (= softplus, 보충 이름).
- **Keywords**: $\epsilon\sim\mathcal N(0,I)$, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, non-negativity, $\theta=(\mu,\rho)$, $f(w,\theta)$, gradient w.r.t. $\mu$ and $\rho$, element-wise product $\circ$
- **Definition ↔ trap**: "$\epsilon$ is sampled from $\mathcal N(0,I)$, and $\log(1+\exp\rho)$ keeps the standard deviation non-negative; the gradient is taken w.r.t. $\mu$ and $\rho$." ↔ "$\epsilon$ is a learnable parameter updated together with $\mu$ and $\rho$."
- 한 줄: 무작위는 $\epsilon$이 다 맡고, $w=\mu+\sigma\epsilon$으로 써서 μ·ρ로 gradient가 흘러. σ는 $\log(1+e^\rho)$라 음수가 안 돼.

### Bayes by Backprop — inference and MC Dropout vs BBB (p.8–9)
- **Problem**: After training we have a distribution, not one network. How do we turn it into an uncertainty score for active learning?
- **Core idea**: "Sample multiple weight sets from the learned distribution." / "Perform multiple stochastic forward passes." / "Measure epistemic uncertainty from prediction variability." (p.8) "Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout." Table (p.9): MC Dropout "Sample dropout masks" / "Approximate Bayesian inference" / "Simple and efficient" ↔ Bayes by Backprop "Sample network weights" / "Explicit Bayesian neural network" / "More principled but computationally expensive".
- **vs. previous / key difference**: Same inference pattern as MC Dropout (many stochastic passes, spread = epistemic uncertainty, L10 p.27), but what is sampled differs: dropout masks vs network weights. BBB is more principled but more expensive. (보충) BBB needs two parameters (μ, ρ) per weight, and the KL term must be computed during training.
- **Keywords**: multiple weight sets, multiple stochastic forward passes, epistemic uncertainty, prediction variability, explicit vs approximate, principled vs efficient, sample dropout masks vs sample network weights
- **Definition ↔ trap**: "MC Dropout samples dropout masks and is simple and efficient; Bayes by Backprop samples network weights and is more principled but computationally expensive." ↔ "MC Dropout samples network weights and is an explicit Bayesian neural network; Bayes by Backprop samples dropout masks."
- 한 줄: 추론 때 weight를 여러 번 뽑아 여러 번 forward하고, 예측이 흔들리는 정도를 epistemic uncertainty로 써. MC Dropout보다 원리적이지만 비싸.

### Learning Loss for Active Learning — key idea, pipeline, results (Yoo & Kweon, CVPR 2019, p.10, 14–15)
- **Problem**: (L10 p.23 이어서) Classic acquisition functions are hand-crafted. "Can we learn the acquisition function directly using deep neural networks?"
- **Core idea**: "Predict the training loss of an unlabeled sample." / "High predicted loss → the sample is likely difficult for the current model." / "Query labels for samples with the highest predicted loss." / "Hard samples are expected to provide larger model improvements." (p.10) Pipeline (p.14): Unlabeled pool → model + loss prediction module → Predicted losses → "Human oracles annotate top-K data points" → Labeled training set. Observation (p.15): "Consistently outperforms random sampling." / "Achieves better performance than entropy-based uncertainty sampling." / "Also surpasses core-set selection across multiple vision tasks." (보충, p.15 그림: 가장 작은 budget(1k)에선 baseline과 차이가 거의 없거나 낮은 곳도 있어. "every budget"으로 바꾼 지문은 F.) (image classification CIFAR-10, object detection PASCAL VOC 2007+2012, human pose estimation MPII). "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."
- **vs. previous / key difference**: The score is **learned** by a network (predicted loss), not computed by a fixed formula from softmax probabilities (LC, margin, entropy) or from several models (QBC, BALD). (보충) It needs no softmax output, which is why it can be used for detection and pose estimation too.
- **Keywords**: predict the training loss, high predicted loss, difficult sample, top-K, human oracles, random, entropy-based, core-set, hand-crafted acquisition functions
- **Definition ↔ trap**: "Loss prediction queries labels for the unlabeled samples with the highest predicted loss." ↔ "Loss prediction queries labels for the unlabeled samples with the lowest predicted loss, because they are easy to learn."
- 한 줄: label 없는 sample에 대해 "이걸 학습하면 loss가 얼마나 클까"를 예측해. 예측 loss가 큰 top-K(어려운 것)를 사람에게 보내.

### Loss Prediction Module (p.11)
- **Problem**: The true loss of an unlabeled sample cannot be computed, because it has no label.
- **Core idea**: "Add a lightweight Loss Prediction Network." / "Input: intermediate features from the backbone." / "Output: predicted training loss". Figure: Input → Model → Target prediction, and the Loss prediction module attached under the model → Loss prediction ("(a) A model with a loss prediction module").
- **vs. previous / key difference**: One extra small head on the same model, trained together with the target task. No committee and no repeated stochastic passes (contrast L10 QBC, MC Dropout). (보충) On labeled data the real loss is known, so it is the training target for the module.
- **Keywords**: lightweight, loss prediction network, intermediate features, backbone, predicted training loss, target prediction
- **Definition ↔ trap**: "The loss prediction module takes intermediate features from the backbone and outputs the predicted training loss." ↔ "The loss prediction module takes the raw input image and outputs the class label."
- 한 줄: backbone 중간 feature를 받아 loss 숫자 하나를 내는 작은 head를 붙여.

### Training the loss prediction module — ranking loss instead of MSE (p.12–13)
- **Problem**: "The absolute training loss changes during optimization." / "Direct regression with MSE is unstable." ($\text{MSE loss}=(l-\hat l)^2$) / "A good learning objective should be independent of the scale changes of the target loss." (p.12)
- **Core idea**: "Learn the relative difficulty between sample pairs." / "Compare two samples" / "Predict which sample has the larger loss." / "Ranking is more stable than predicting the exact loss value." $\mathcal L_{loss}(\mathbf x_i,\mathbf x_j)=\max\big(0,\,-\mathbb 1(l(\mathbf x_i),l(\mathbf x_j))\cdot(\hat l(\mathbf x_i)-\hat l(\mathbf x_j))+\epsilon\big)$, where $\mathbb 1(l_i,l_j)=+1$ if $l_i>l_j$, $-1$ otherwise. "They instead rely on the comparison of sample pairs → Predict which sample is harder, not the exact loss value." (p.13)
- **vs. previous / key difference**: Regression target = exact loss value (scale drifts as training goes on) ↔ ranking target = only the **order** of two losses (unchanged when all losses shrink together). The loss is zero once the predicted gap has the right sign and is at least the margin $\epsilon$.
- **Keywords**: absolute loss changes, MSE unstable, scale changes, relative difficulty, sample pairs, larger loss, ranking, margin $\epsilon$, hinge $\max(0,\cdot)$
- **Definition ↔ trap**: "The module is trained to predict which of two samples has the larger loss, because ranking is more stable than predicting the exact loss value." ↔ "The module is trained with MSE to predict the exact loss value, because the absolute loss stays constant during training."
- 한 줄: loss의 절대 크기는 학습하면서 계속 줄어들어. 그래서 정확한 값 대신 "둘 중 누가 더 어렵나"(순위)만 맞히게 해.

### VAAL: Variational Adversarial Active Learning — key idea (Sinha, Ebrahimi & Darrell, ICCV 2019, p.16)
- **Problem**: (보충) The methods so far score a sample by the task model's uncertainty or predicted loss. They ask how hard a sample is, not whether the labeled set already covers it.
- **Core idea**: "Learn the data distribution instead of the task uncertainty." / "Learn a latent representation using a β-VAE." / "Train a discriminator to distinguish labeled samples / unlabeled samples." / "Select unlabeled samples that are most different from the labeled set." Acquisition strategy: "Instead of asking 'Which sample is most uncertain?' VAAL asks 'Which sample is least represented by the current labeled set?'" (p.16)
- **vs. previous / key difference**: Uncertainty-based (BBB, MC Dropout, BALD) and loss-based (Learning Loss) selection use the task model's view of a sample. VAAL uses **representativeness**: a discriminator in a learned latent space finds regions the labeled set does not cover (L10 p.20 diversity sampling의 learned version, 보충).
- **Keywords**: data distribution, task uncertainty, latent representation, β-VAE, discriminator, labeled vs unlabeled, most different from the labeled set, least represented
- **Definition ↔ trap**: "VAAL asks which sample is least represented by the current labeled set." ↔ "VAAL asks which sample is most uncertain for the task model."
- 한 줄: "제일 헷갈리는 것" 대신 "지금 labeled set이 제일 덜 덮는 것"을 골라. β-VAE latent space에서 labeled/unlabeled를 구별하는 discriminator로 찾아.

### VAAL — four steps and losses (p.17–20)
- **Problem**: How to turn "least represented" into a score that can be computed for every unlabeled sample.
- **Core idea**: "① Learn a shared latent space: Encode both labeled and unlabeled data using a β-VAE. Similar samples are mapped to nearby latent features." $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}_{VAE}+\lambda_2\mathcal L^{adv}_{VAE}$, $\mathcal L^{rec}_{VAE}=\mathbb E[\log p_\theta(\mathbf x^l|\mathbf z^l)]-\beta\mathrm{KL}(q_\phi(\mathbf z^l|\mathbf x^l)\|p(\tilde{\mathbf z}))+\mathbb E[\log p_\theta(\mathbf u|\mathbf z^u)]-\beta\mathrm{KL}(q_\phi(\mathbf z^u|\mathbf u)\|p(\tilde{\mathbf z}))$, $\mathcal L^{adv}_{VAE}=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log D(q_\phi(\mathbf z^u|\mathbf u))]$ (p.17). "② Train a discriminator: Input: latent feature z. Predict whether the feature comes from labeled set / unlabeled pool." $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u|\mathbf u)))]$ (p.18). "③ Select informative samples: Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) "④ Update the labeled set: Add newly labeled samples. Retrain the task learner." (p.20) "Representative samples are selected by distribution coverage, not prediction uncertainty." (p.20)
- **vs. previous / key difference**: (보충, 식 해석) $\mathcal L_D$ trains $D$ to output 1 for labeled and 0 for unlabeled latents. $\mathcal L^{adv}_{VAE}$ trains the encoder so that **both** look "labeled" to $D$ (fool the discriminator), so only the unlabeled samples that still cannot be made to look labeled keep a low $D$ score, and those are queried. The task learner is a separate network, trained only on the labeled set (figure: Task learner ← $(x_L, y_L)$).
- **Keywords**: shared latent space, β-VAE, reconstruction, KL to prior $p(\tilde{\mathbf z})$, $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}+\lambda_2\mathcal L^{adv}$, discriminator $D$, $\mathcal L_D$, classified as unlabeled, poorly represented, oracle, budget, retrain the task learner, distribution coverage
- **Definition ↔ trap**: "Samples that the discriminator classifies as unlabeled are poorly represented and are queried for annotation." ↔ "Samples that the discriminator classifies as labeled are queried, because they are most similar to the labeled set."
- 한 줄: ① β-VAE로 labeled+unlabeled를 같은 latent space에 → ② D가 labeled/unlabeled 구별 → ③ D가 "unlabeled"라고 보는 것 query → ④ labeled set에 넣고 task learner 다시 학습.

### VAAL — observation, why, takeaway (p.21–22)
- **Problem**: Does selecting by distribution coverage actually beat uncertainty-based selection?
- **Core idea**: Observation (p.21): "VAAL consistently outperforms uncertainty-based methods (MC Dropout, DBAL)." / "Particularly effective when the labeling budget is small." / "Works consistently across CIFAR-10, CIFAR-100, Caltech-256, and ImageNet." Why (p.22): "Selects underrepresented samples rather than merely uncertain ones." / "Does not rely on prediction confidence or calibrated probabilities." / "Learns the overall data distribution in the latent space." Takeaway: "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning."
- **vs. previous / key difference**: Uncertainty scores need a model whose probabilities can be trusted (calibrated). VAAL's score comes from $D$ on the latent space, so it does not depend on the task model's confidence. The takeaway is hedged ("can be", "especially in the early stages").
- **Keywords**: outperforms MC Dropout and DBAL, small labeling budget, underrepresented, calibrated probabilities, overall data distribution, distribution-aware acquisition, early stages
- **Definition ↔ trap**: "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning." ↔ "Distribution-aware acquisition is always more effective than uncertainty-based sampling, especially in the late stages when the labeled set is large."
- 한 줄: VAAL은 MC Dropout·DBAL을 이겼고, 특히 label이 적은 초기에 좋아. 모델 확률(calibration)에 기대지 않아서야.

### MAL: Minimax Active Learning — key idea (Ebrahimi et al., 2021, p.23, 27)
- **Problem**: (보충) VAAL uses representativeness only; uncertainty methods use uncertainty only. Each alone misses what the other sees.
- **Core idea**: "Extend VAAL by combining representativeness and uncertainty." / "Select samples that are both underrepresented and highly uncertain." / "Select samples that are uncertain for the classifier, and underrepresented in the labeled set." (p.23) Sample selection: "Query samples that are High entropy (uncertain) / Likely unlabeled / underrepresented" → "Representative + Informative Samples" (p.27).
- **vs. previous / key difference**: VAAL = representativeness only (discriminator). MAL adds the classifier's entropy, so a sample must pass **both** tests. It is a hybrid strategy (L10 p.22 "Uncertain and representative") with learned scores.
- **Keywords**: extend VAAL, representativeness + uncertainty, underrepresented, highly uncertain, high entropy, likely unlabeled, representative + informative
- **Definition ↔ trap**: "MAL selects samples that are both uncertain for the classifier and underrepresented in the labeled set." ↔ "MAL selects samples that are either uncertain or underrepresented, using only the discriminator score."
- 한 줄: VAAL(덜 대표된 것)에 uncertainty(entropy 높은 것)를 더해, 둘 다 해당하는 sample을 골라.

### MAL — components F, C, D (p.24–26)
- **Problem**: Which networks are needed to compute both scores on one shared representation?
- **Core idea**: "Feature Encoder F: Learn a shared latent space for labeled and unlabeled data. Reduce the distribution gap between the two domains." (p.24) "Classifier C: Maximize prediction entropy on unlabeled samples. Identify informative (uncertain) samples." (p.25) "Discriminator D: Distinguish labeled from unlabeled features. Measure sample representativeness." (p.26) Figure: Labeled/Unlabeled data → Feature Encoder F → Normalized → C (Softmax → p → $L_{CE}$, $L_{Ent}$) and D ($L_{BCE}$) → "High Entropy & Unlabeled" → Oracle → labeled data.
- **vs. previous / key difference**: In VAAL the latent space comes from a separate β-VAE and the task learner is a separate network. In MAL, one encoder F feeds both the classifier C and the discriminator D. (보충, 그림 해석)
- **Keywords**: feature encoder F, shared latent space, distribution gap, classifier C, maximize entropy, discriminator D, representativeness, normalized features, $L_{CE}$, $L_{Ent}$, $L_{BCE}$
- **Definition ↔ trap**: "The classifier C maximizes prediction entropy on unlabeled samples, and the discriminator D distinguishes labeled from unlabeled features." ↔ "The discriminator D maximizes prediction entropy, and the classifier C distinguishes labeled from unlabeled features."
- 한 줄: F = 공유 feature, C = entropy(uncertainty) 담당, D = labeled/unlabeled 구별(representativeness) 담당.

### MAL — minimax optimization (p.28–29)
- **Problem**: How should F and C be trained on unlabeled data, which has no labels?
- **Core idea**: "Step 1. Supervised Training: (1) First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results," $\mathcal L_{CE}=-\mathbb E_{(\mathbf x^l,y)\sim\mathcal X}\sum_{k=1}^{K}\mathbb 1[k=y]\log\Big(\sigma\big(\tfrac1T\tfrac{\mathbf W^\top F(\mathbf x^l)}{\|F(\mathbf x^l)\|}\big)\Big)$. "Step 2. Minimax Training on Unlabeled Data: (2) When training on the unlabeled examples, MAL relies on a minimax game setup" $\mathcal L_{Ent}=-\sum_{k=1}^{K}p(y=k|\mathbf u)\log p(y=k|\mathbf u)$, $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$ (p.28). Roles (p.29): F "Minimize entropy", "Learn compact and discriminative feature representations.", "Pull similar samples together."; C "Maximize entropy", "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions."
- **vs. previous / key difference**: Same entropy, opposite goals: F does gradient **descent** on $\mathcal L_{Ent}$, C does gradient **ascent**. (보충) $\mathbf W$ = classifier weights, $T$ = temperature; the feature is L2-normalized, so the logit is a scaled cosine similarity (figure의 "Normalized" 블록). VAAL's minimax is between the VAE and D; MAL's entropy minimax is between F and C.
- **Keywords**: supervised CE on labeled, temperature $T$, normalized feature, $\mathbf W^\top F(\mathbf x)/\|F(\mathbf x)\|$, entropy $\mathcal L_{Ent}$, $\min_F\max_C$, gradient descent for F, gradient ascent for C, compact and discriminative, reveal informative regions
- **Definition ↔ trap**: "In MAL's minimax game, the feature encoder F minimizes the entropy and the classifier C maximizes it." ↔ "In MAL's minimax game, F maximizes the entropy and C minimizes it."
- 한 줄: labeled엔 그냥 CE. unlabeled엔 같은 entropy를 F는 줄이고(뭉치게) C는 키워(헷갈리는 곳 드러내기). update 부호가 −/+로 달라.

### MAL — sampling strategy and results (p.30–31)
- **Problem**: How to combine the two learned signals into one selection rule.
- **Core idea**: "Sampling strategy in MAL considers both diversity and uncertainty: Diversity: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points. Uncertainty: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet." (p.30) Results (p.31): "MAL consistently achieves the best accuracy across all labeling budgets." / "Largest improvements are observed in the low-label regime (5–10%)." / "Combining uncertainty and representativeness is more effective than using either criterion alone." (ablation: SSL-Div-Unc (MAL-ours) best). "Jointly optimizing uncertainty and representativeness leads to more informative sample selection and better label efficiency."
- **vs. previous / key difference**: VAAL: low D score only. MAL: low D score (unfamiliar) **and** high entropy (uncertain). Note the slide calls the D-based criterion "Diversity" on p.30 and "representativeness" on p.23–26.
- **Keywords**: diversity = D score, closer to 0, unfamiliar data points, uncertainty = entropy of C, higher entropy, best accuracy across all budgets, low-label regime 5–10%, either criterion alone, label efficiency
- **Definition ↔ trap**: "A D score closer to 0 and a higher entropy from C indicate a sample worth querying." ↔ "A D score closer to 1 and a lower entropy from C indicate a sample worth querying."
- 한 줄: D 점수가 0에 가깝고(낯선 것) C의 entropy가 높은(헷갈리는 것) sample을 골라. 둘을 같이 쓰는 게 하나만 쓰는 것보다 나아.

### Design principles of modern active learning (p.32)
- **Problem**: L10–L11 showed many acquisition criteria. What should a selection rule look at?
- **Core idea**: "✔ Uncertainty: Which samples is the model least confident about?" / "✔ Representativeness: Which samples best cover the unlabeled distribution?" / "✔ Learning Impact: Which samples will improve the model the most?" Takeaway: "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."
- **vs. previous / key difference**: (보충, 매핑은 정리) Uncertainty ↔ LC/margin/entropy, QBC, MC Dropout/BALD, BBB, MAL's C entropy. Representativeness ↔ diversity sampling (L10 p.20), VAAL, MAL's D. Learning impact ↔ expected model change (L10 p.21), loss prediction ("Hard samples are expected to provide larger model improvements", p.10). MAL combines the first two.
- **Keywords**: uncertainty, representativeness, learning impact, least confident, cover the unlabeled distribution, improve the model the most, multiple acquisition criteria, single heuristic
- **Definition ↔ trap**: "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic." ↔ "Modern active learning relies on a single best heuristic, usually uncertainty."
- 한 줄: 요즘 AL은 uncertainty · representativeness · learning impact를 섞어 써. 기준 하나에 기대지 않아.

## B. Must-know definitions & distinctions
- **Bayes by Backprop (BBB)**: "Learn a distribution over network weights, instead of a single deterministic weight"; "Approximate the Bayesian posterior using variational inference"; $w\sim q(w|\theta)$, $\theta=(\mu,\sigma)$ (p.4–5).
- **Prior / likelihood / posterior / evidence**: $p(w)$ "Prior belief about the network weights", before data / $p(D|w)$ "Probability of the observed data given the weights" / $p(w|D)$ "Updated distribution over the weights after observing the data", "The target distribution we want to estimate" / $p(D)$ "Normalization term" (p.6).
- **BBB objective**: $\mathrm{KL}[q(w|\theta)\|p(w|\mathcal D)]=\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]$ (p.6).
- **Reparameterization**: $\epsilon\sim\mathcal N(0,I)$, $w=\mu+\log(1+\exp\rho)\circ\epsilon$, $\theta=(\mu,\rho)$, gradient w.r.t. $\mu$ and $\rho$; $\log(1+\exp\rho)$ "To ensure non-negativity" (p.7).
- **BBB inference**: multiple weight sets → multiple stochastic forward passes → epistemic uncertainty from prediction variability (p.8).
- **MC Dropout vs BBB**: dropout masks / approximate / simple and efficient ↔ network weights / explicit BNN / more principled but computationally expensive (p.9).
- **Learning loss (loss prediction)**: predict the training loss of an unlabeled sample; query the highest predicted loss; hard samples are *expected to* provide larger model improvements (hedged, p.10); top-K annotated by human oracles (p.14).
- **Loss prediction module**: lightweight; input = intermediate features from the backbone; output = predicted training loss (p.11).
- **Why not MSE**: absolute loss changes during optimization → MSE unstable → objective must be independent of the scale (p.12).
- **Ranking loss**: $\max(0,-\mathbb 1(l_i,l_j)(\hat l_i-\hat l_j)+\epsilon)$, $\mathbb 1=+1$ if $l_i>l_j$ else $-1$; predict which sample is harder (p.13).
- **Learning loss results**: beats random, entropy-based, core-set; "better sample selection than hand-crafted acquisition functions" (p.15).
- **VAAL**: learn the data distribution, not task uncertainty; β-VAE latent; discriminator labeled vs unlabeled; "least represented by the current labeled set" (p.16).
- **VAAL selection**: samples classified as **unlabeled** are poorly represented → query (p.19); "distribution coverage, not prediction uncertainty" (p.20).
- **VAAL why**: underrepresented, not merely uncertain; no reliance on confidence or calibrated probabilities (p.22); particularly effective when the labeling budget is small (p.21); takeaway hedged: "can be more effective … especially in the early stages" (p.22).
- **MAL**: extend VAAL; uncertain for the classifier **and** underrepresented in the labeled set (p.23).
- **MAL F / C / D**: shared latent space, reduce distribution gap / maximize entropy on unlabeled, identify uncertain samples / distinguish labeled vs unlabeled, measure representativeness (p.24–26).
- **MAL minimax**: Step 1 CE on labeled (F, C); Step 2 $\min_F\max_C\mathcal L_{Ent}$, F descent, C ascent (p.28); F minimizes (compact, pull together), C maximizes (reveal informative regions) (p.29).
- **MAL sampling**: D score closer to 0 → unfamiliar; higher entropy → not confident (p.30); best across all budgets, biggest gain at 5–10% (p.31).
- **Design principles**: Uncertainty / Representativeness / Learning Impact; combine multiple criteria (p.32).

## C. Question pool (24 questions)

### Q1 [T/F]
Bayes by Backprop learns a distribution over network weights instead of a single deterministic weight, and approximates the Bayesian posterior using variational inference.
**Answer**: True
- **Why (EN)**: Each weight gets a mean and a variance, $w\sim q(w|\theta)$ with $\theta=(\mu,\sigma)$, and $q$ is fitted to the posterior by variational inference. The spread of the weights measures weight uncertainty directly.
- **해설**: "Measures weight uncertainty in neural networks directly." / "Learn a distribution over network weights, instead of a single deterministic weight." / "Approximate the Bayesian posterior using variational inference." / "Bayesian NNs can be viewed as learning the mean and variance of the weights." (p.4–5)

### Q2 [T/F]
Bayes by Backprop learns the weight distribution by minimizing the KL divergence between $q(w|\theta)$ and the prior $p(w)$ only, so the likelihood of the training data is not needed.
**Answer**: False
- **Why (EN)**: The objective is the KL divergence to the true posterior $p(w|\mathcal D)$. Expanded, it is the KL to the prior minus the expected log-likelihood, so the data term is essential; without it the weights would never fit the data.
- **Corrected (EN)**: Bayes by Backprop minimizes $\mathrm{KL}[q(w|\theta)\|p(w|\mathcal D)]$, which equals $\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]$.
- **해설**: $\mathcal L(\theta)=\mathrm{KL}[q(w|\theta)\|p(w|\mathcal D)]$ (빨간 상자 = "true posterior") $=\mathrm{KL}[q(w|\theta)\|p(w)]-\mathbb E_{q(w|\theta)}[\log p(\mathcal D|w)]$ (p.6). prior ↔ posterior 바꾸기 함정이야.

### Q3 [T/F]
In the Bayes by Backprop process, $w=\mu+\log(1+\exp(\rho))\circ\epsilon$, and the noise $\epsilon$ is learned together with $\mu$ and $\rho$ by backpropagation.
**Answer**: False
- **Why (EN)**: $\epsilon$ is sampled fresh from $\mathcal N(0,I)$ and has no parameters. The learnable parameters are only $\theta=(\mu,\rho)$, and the gradient is taken with respect to $\mu$ and $\rho$.
- **Corrected (EN)**: $\epsilon\sim\mathcal N(0,I)$ is sampled, and only $\theta=(\mu,\rho)$ is updated with the gradient of $f(w,\theta)$ w.r.t. $\mu$ and $\rho$.
- **해설**: "1. Sample $\epsilon\sim\mathcal N(0,I)$ / 2. Let $w=\mu+\log(1+\exp(\rho))\circ\epsilon$ / 3. Let $\theta=(\mu,\rho)$ / … / 5. Calculate the gradient of $f(w,\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$." (p.7) 무작위를 parameter 없는 $\epsilon$으로 빼는 게 reparameterization trick이야 (p.6).

### Q4 [T/F]
In Bayes by Backprop, the standard deviation of a weight is written as $\log(1+\exp(\rho))$ to ensure that it is non-negative.
**Answer**: True
- **Why (EN)**: $\rho$ can be any real number during optimization, but a standard deviation must not be negative. $\log(1+\exp\rho)$ is always positive, so any $\rho$ gives a valid $\sigma$.
- **해설**: p.7에서 $\log(1+\exp(\rho))$에 빨간 상자 + "To ensure non-negativity". (보충) 이 함수 이름이 softplus야. p.5의 $\theta=(\mu,\sigma)$가 p.7에선 $\theta=(\mu,\rho)$로 바뀐 이유가 이거야.

### Q5 [T/F]
At inference, Bayes by Backprop samples multiple weight sets from the learned distribution, performs multiple stochastic forward passes, and measures epistemic uncertainty from the variability of the predictions.
**Answer**: True
- **Why (EN)**: Different weight samples act like different models. If their predictions vary a lot on a sample, the model is unsure about its parameters there, which is epistemic uncertainty.
- **해설**: "Inference: Sample multiple weight sets from the learned distribution. / Perform multiple stochastic forward passes. / Measure epistemic uncertainty from prediction variability." (p.8) p.7 step 6: "Uncertainty is measured by sampling different model weights during inference."

### Q6 [T/F]
MC Dropout samples network weights and is an explicit Bayesian neural network, whereas Bayes by Backprop samples dropout masks and is an approximate Bayesian method.
**Answer**: False
- **Why (EN)**: The two methods are swapped. MC Dropout samples dropout masks and approximates Bayesian inference; Bayes by Backprop samples the network weights from a learned distribution and is an explicit Bayesian neural network.
- **Corrected (EN)**: MC Dropout samples dropout masks (approximate Bayesian inference), while Bayes by Backprop samples network weights (explicit Bayesian neural network).
- **해설**: p.9 표: MC Dropout "Sample dropout masks" / "Approximate Bayesian inference" / "Simple and efficient", Bayes by Backprop "Sample network weights" / "Explicit Bayesian neural network" / "More principled but computationally expensive".

### Q7 [T/F]
Compared with MC Dropout, Bayes by Backprop is simpler and computationally cheaper, although its uncertainty estimate is less principled.
**Answer**: False
- **Why (EN)**: It is the other way around. Bayes by Backprop explicitly models uncertainty in the network parameters, so it is more principled, but it is computationally more expensive; MC Dropout is the simple and efficient one.
- **Corrected (EN)**: Bayes by Backprop gives more principled uncertainty estimation than MC Dropout but is computationally expensive, while MC Dropout is simple and efficient.
- **해설**: "Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout." / 표 마지막 줄 "Simple and efficient" ↔ "More principled but computationally expensive" (p.9).

### Q8 [T/F]
The loss prediction module is a lightweight network that takes intermediate features from the backbone as input and outputs the predicted training loss.
**Answer**: True
- **Why (EN)**: An unlabeled sample has no label, so its real loss cannot be computed; a small head attached to the model predicts it from the backbone's intermediate features instead.
- **해설**: "Add a lightweight Loss Prediction Network. / Input: intermediate features from the backbone. / Output: predicted training loss" (p.11). 그림: Model → Target prediction, 그 밑 Loss prediction module → Loss prediction.

### Q9 [T/F]
The loss prediction module is trained by regressing the exact loss value with MSE, which is stable because the absolute training loss stays roughly constant during optimization.
**Answer**: False
- **Why (EN)**: The absolute training loss keeps changing as the model learns, so the regression target drifts and MSE is unstable. Instead, the module learns the ranking between sample pairs, which does not depend on the scale of the loss.
- **Corrected (EN)**: Because the absolute training loss changes during optimization, direct regression with MSE is unstable, so the module is trained to predict which of two samples has the larger loss.
- **해설**: "Problem: The absolute training loss changes during optimization. / Direct regression with MSE is unstable. / A good learning objective should be independent of the scale changes of the target loss." $\text{MSE loss}=(l-\hat l)^2$ (p.12). "Ranking is more stable than predicting the exact loss value." (p.13)

### Q10 [T/F]
The loss prediction module learns the relative difficulty between sample pairs: it compares two samples and predicts which one has the larger loss, not the exact loss value.
**Answer**: True
- **Why (EN)**: Only the order of two losses is used as the target, and the order stays the same even when all losses shrink during training. The hinge loss is zero once the predicted gap has the right sign and is larger than the margin.
- **해설**: "Learn the relative difficulty between sample pairs. / Compare two samples / Predict which sample has the larger loss. / Ranking is more stable than predicting the exact loss value." / "They instead rely on the comparison of sample pairs → Predict which sample is harder, not the exact loss value." $\mathcal L_{loss}=\max(0,-\mathbb 1(l_i,l_j)(\hat l_i-\hat l_j)+\epsilon)$ (p.13).

### Q11 [T/F]
In VAAL, the samples that the discriminator classifies as labeled are queried for annotation, because they are the most similar to the current labeled set.
**Answer**: False
- **Why (EN)**: VAAL wants the samples that the labeled set does not yet cover. Samples that the discriminator classifies as unlabeled are poorly represented, so those are queried.
- **Corrected (EN)**: In VAAL, samples classified as unlabeled by the discriminator are poorly represented and are queried for annotation.
- **해설**: "③ Select informative samples: Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) "Select unlabeled samples that are most different from the labeled set." (p.16)

### Q12 [T/F]
VAAL selects representative samples by distribution coverage, not by prediction uncertainty, so it does not rely on prediction confidence or calibrated probabilities.
**Answer**: True
- **Why (EN)**: The score comes from a discriminator on a β-VAE latent space that separates labeled from unlabeled data, not from the task model's softmax. So VAAL works even if the task model's probabilities are poorly calibrated.
- **해설**: "Representative samples are selected by distribution coverage, not prediction uncertainty." (p.20) Why: "Selects underrepresented samples rather than merely uncertain ones. / Does not rely on prediction confidence or calibrated probabilities. / Learns the overall data distribution in the latent space." (p.22)

### Q13 [T/F]
VAAL learns a latent representation with a β-VAE and asks "Which sample is most uncertain?" instead of "Which sample is least represented by the current labeled set?"
**Answer**: False
- **Why (EN)**: The two questions are swapped. Uncertainty-based methods ask which sample is most uncertain; VAAL asks which sample is least represented by the current labeled set. The β-VAE part is correct.
- **Corrected (EN)**: VAAL learns a latent representation with a β-VAE and, instead of asking "Which sample is most uncertain?", asks "Which sample is least represented by the current labeled set?"
- **해설**: "Learn the data distribution instead of the task uncertainty. / Learn a latent representation using a β-VAE." / "Instead of asking "Which sample is most uncertain?" VAAL asks "Which sample is least represented by the current labeled set?"" (p.16)

### Q14 [T/F]
Distribution-aware acquisition is always more effective than uncertainty-based sampling, especially in the late stages of active learning when the labeled set is large.
**Answer**: False
- **Why (EN)**: The slide hedges the claim and points to the early stages: VAAL is particularly effective when the labeling budget is small. "Always" and "late stages" are both wrong.
- **Corrected (EN)**: Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning.
- **해설**: Takeaway "Distribution-aware acquisition can be more effective than uncertainty-based sampling, especially in the early stages of active learning." (p.22) "Particularly effective when the labeling budget is small." (p.21) hedge("can be")를 단정으로 바꾼 함정이야.

### Q15 [T/F]
In MAL's minimax game on unlabeled data, the feature encoder F maximizes the prediction entropy while the classifier C minimizes it.
**Answer**: False
- **Why (EN)**: The roles are swapped. C maximizes the entropy to produce uncertain predictions and reveal informative regions, while F minimizes it to learn compact, discriminative features that pull similar samples together.
- **Corrected (EN)**: In MAL, $\min_F\max_C\mathcal L_{Ent}$: F minimizes the entropy ($\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$) and C maximizes it ($\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$).
- **해설**: $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$ (p.28). Roles: F "Minimize entropy", "Learn compact and discriminative feature representations.", "Pull similar samples together." / C "Maximize entropy", "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions." (p.29). p.25 "Classifier C: Maximize prediction entropy on unlabeled samples."

### Q16 [T/F]
MAL extends VAAL by combining representativeness and uncertainty: in its sampling strategy, a discriminator score closer to 0 indicates an unfamiliar sample, and a higher entropy from the classifier indicates that the model cannot make a confident prediction yet.
**Answer**: True
- **Why (EN)**: MAL queries samples that are both underrepresented (low D score, i.e. likely unlabeled) and uncertain (high entropy), so it combines the VAAL criterion with an uncertainty criterion.
- **해설**: "Extend VAAL by combining representativeness and uncertainty." (p.23) "Diversity: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points. / Uncertainty: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet." (p.30)

### Q17 [MCQ]
What is the reparameterization trick for in Bayes by Backprop?
(A) To make the weights deterministic at inference so that only one forward pass is needed
(B) To write a sampled weight as $w=\mu+\sigma\circ\epsilon$ with parameter-free noise $\epsilon\sim\mathcal N(0,I)$, so that gradients can flow to $\mu$ and $\rho$ through the sampling
(C) To replace the prior $p(w)$ with the true posterior $p(w|\mathcal D)$
(D) To drop units randomly so that one network behaves like an ensemble
**Answer**: (B)
- **Why (EN)**: Weights are sampled during optimization, and sampling itself has no gradient. Moving the randomness into $\epsilon$ makes $w$ a differentiable function of $(\mu,\rho)$, so the gradient of $f(w,\theta)$ w.r.t. $\mu$ and $\rho$ can be computed.
- **해설**: "Sample weights during optimization (reparameterization trick)." (p.6) / p.7 step 1–5. (A) 반대야, 추론 때도 weight를 여러 번 뽑아 (p.8). (D)는 MC Dropout (L10 p.27).

### Q18 [MCQ]
Which is NOT a difference between MC Dropout and Bayes by Backprop listed on the slides?
(A) MC Dropout samples dropout masks, while Bayes by Backprop samples network weights.
(B) MC Dropout is approximate Bayesian inference, while Bayes by Backprop is an explicit Bayesian neural network.
(C) MC Dropout is simple and efficient, while Bayes by Backprop is more principled but computationally expensive.
(D) MC Dropout measures aleatoric uncertainty, while Bayes by Backprop measures epistemic uncertainty.
**Answer**: (D)
- **Why (EN)**: Both methods estimate epistemic uncertainty from the spread of multiple stochastic forward passes; they differ in what is sampled, not in the kind of uncertainty.
- **해설**: p.9 표의 세 줄이 (A)·(B)·(C)야. BBB: "Measure epistemic uncertainty from prediction variability." (p.8) MC Dropout: "The variance of their predictions is used as an estimate of epistemic uncertainty." (L10 p.27)

### Q19 [MCQ]
Why is the loss prediction module trained with a pairwise ranking loss rather than MSE regression?
(A) Because the true loss of labeled samples cannot be computed
(B) Because the absolute training loss changes during optimization, so a good objective should be independent of the scale changes of the target loss
(C) Because MSE requires a discriminator to distinguish labeled from unlabeled samples
(D) Because ranking gives the exact loss value, which is needed to compute the gradient
**Answer**: (B)
- **Why (EN)**: As training goes on, all losses shrink, so the exact value is a moving target and MSE is unstable. The order of two losses is much more stable, so the module only learns which sample is harder.
- **해설**: p.12 "The absolute training loss changes during optimization. / Direct regression with MSE is unstable. / A good learning objective should be independent of the scale changes of the target loss." p.13 "Ranking is more stable than predicting the exact loss value." (A) labeled sample은 label이 있어서 진짜 loss를 계산할 수 있어 (보충: 그게 module의 학습 target). (D) 반대야: "not the exact loss value".

### Q20 [MCQ]
For a pair with true losses $l_i=2.0$ and $l_j=0.5$ and margin $\epsilon=1$, which predicted losses $(\hat l_i,\hat l_j)$ give a ranking loss of zero under $\mathcal L_{loss}=\max(0,-\mathbb 1(l_i,l_j)(\hat l_i-\hat l_j)+\epsilon)$?
(A) $(0.3, 0.6)$
(B) $(1.0, 0.8)$
(C) $(1.8, 0.2)$
(D) $(2.0, 1.5)$, because the predicted loss of the harder sample equals its true loss
**Answer**: (C)
- **Why (EN)**: Since $l_i>l_j$, $\mathbb 1=+1$, so the loss is $\max(0,1-(\hat l_i-\hat l_j))$. It is zero only when $\hat l_i$ exceeds $\hat l_j$ by at least the margin 1. (C) gives a gap of 1.6, so the loss is 0; (A) gives 1.3 and (B) gives 0.8. (D) gives a gap of only 0.5, so the loss is 0.5 even though $\hat l_i$ matches the true $l_i$.
- **해설**: 설명용 숫자야 (슬라이드 수치 아님). 식과 $\mathbb 1(l_i,l_j)=+1$ if $l_i>l_j$, $-1$ otherwise는 p.13. 진짜 값과 같을 필요가 없어: 순서가 맞고 차이가 margin 이상이면 끝이야 ("not the exact loss value").

### Q21 [MCQ]
What is the discriminator in VAAL for?
(A) To classify each image into one of the task classes
(B) To predict the training loss of each unlabeled sample
(C) To predict, from the latent feature $z$, whether a sample comes from the labeled set or the unlabeled pool, so that samples classified as unlabeled (poorly represented) can be queried
(D) To reconstruct the input image from the latent feature
**Answer**: (C)
- **Why (EN)**: VAAL measures how well the labeled set represents each sample. If the discriminator can still tell that a sample is from the unlabeled pool, the labeled set does not cover that region, so the sample is worth labeling.
- **해설**: "② Train a discriminator: Input: latent feature z. Predict whether the feature comes from labeled set / unlabeled pool." $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u|\mathbf u)))]$ (p.18). "③ … Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) (A) task learner, (B) Learning Loss (p.10), (D) β-VAE decoder (p.17).

### Q22 [MCQ]
Which correctly describes the roles in MAL?
(A) F: maximize entropy, produce uncertain predictions / C: minimize entropy, pull similar samples together / D: predict the training loss
(B) F: minimize entropy, learn compact and discriminative features / C: maximize entropy on unlabeled samples, reveal informative regions / D: distinguish labeled from unlabeled features, measure representativeness
(C) F: distinguish labeled from unlabeled features / C: reconstruct the input / D: maximize entropy
(D) F and C both minimize entropy, and D is not used for selection
**Answer**: (B)
- **Why (EN)**: F and C play a minimax game on the entropy of unlabeled predictions: F minimizes it and C maximizes it. D separately measures representativeness, and its score is used together with C's entropy for selection.
- **해설**: F "Learn a shared latent space for labeled and unlabeled data. Reduce the distribution gap between the two domains." (p.24), C "Maximize prediction entropy on unlabeled samples. Identify informative (uncertain) samples." (p.25), D "Distinguish labeled from unlabeled features. Measure sample representativeness." (p.26), Roles (p.29).

### Q23 [MCQ]
On the "Design Principles" slide, which question corresponds to Representativeness?
(A) Which samples is the model least confident about?
(B) Which samples best cover the unlabeled distribution?
(C) Which samples will improve the model the most?
(D) Which samples have the lowest predicted loss?
**Answer**: (B)
- **Why (EN)**: Representativeness is about coverage of the data distribution, not about the model's confidence or its improvement. (A) is uncertainty and (C) is learning impact.
- **해설**: "✔ Uncertainty: Which samples is the model least confident about? / ✔ Representativeness: Which samples best cover the unlabeled distribution? / ✔ Learning Impact: Which samples will improve the model the most?" / Takeaway "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic." (p.32) (보충, 정리) VAAL·MAL의 D = representativeness, BBB·MC Dropout·MAL의 C entropy = uncertainty, loss prediction = learning impact 쪽이야.

### Q24 [MCQ]
Which statement about the reported results is correct?
(A) Learning Loss is better than random sampling but worse than entropy-based uncertainty sampling.
(B) VAAL is particularly effective when the labeling budget is large.
(C) MAL consistently achieves the best accuracy across all labeling budgets, with the largest improvements in the low-label regime (5–10%).
(D) Using uncertainty alone in MAL is more effective than combining it with representativeness.
**Answer**: (C)
- **Why (EN)**: MAL's gains are largest when labels are scarce, and its ablation shows that combining uncertainty and representativeness beats either criterion alone.
- **해설**: p.31 "MAL consistently achieves the best accuracy across all labeling budgets. / Largest improvements are observed in the low-label regime (5–10%). / Combining uncertainty and representativeness is more effective than using either criterion alone." (A) p.15 "Achieves better performance than entropy-based uncertainty sampling." (B) p.21 "Particularly effective when the labeling budget is small." 결과 문장이라 비중은 낮게.

## D. Fill-in-the-blank pool (10 questions)

### F1 [Blank]
Bayes by Backprop: Measures weight uncertainty in neural networks directly. Learn a (1) ______ over network weights, instead of a single deterministic weight. Approximate the Bayesian posterior using (2) ______ inference.
**Answer**: (1) distribution (2) variational — p.4–5. $w\sim q(w|\theta)$, $\theta=(\mu,\sigma)$.

### F2 [Blank]
$\mathcal L(\theta)=\mathrm{KL}[q(w|\theta)\,\|\,\text{(1)}]=\mathrm{KL}[q(w|\theta)\,\|\,\text{(2)}]-\mathbb E_{q(w|\theta)}[\log\,\text{(3)}]$
**Answer**: (1) $p(w|\mathcal D)$ (accept: the true posterior) (2) $p(w)$ (accept: the prior) (3) $p(\mathcal D|w)$ (accept: the likelihood) — p.6. 순서가 posterior → prior → likelihood야.

### F3 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
eps = torch.randn_like(mu)                    # eps ~ N(0, I)
sigma = torch.log1p(torch.______(rho))        # log(1 + exp(rho))
w = mu + sigma * eps                          # sampled weight
loss = log_q(w, mu, sigma) - log_prior(w) - log_lik(w, x, y)   # f(w, theta)
loss.backward()                               # grads w.r.t. mu and rho
```
**Answer**: exp (accept: `F.softplus(rho)`로 전체를 쓴 답)
- **Process (EN)**: Noise is sampled from a standard normal, and a weight is built as $w=\mu+\log(1+\exp\rho)\circ\epsilon$, so the standard deviation is always non-negative. The loss $f(w,\theta)=\log q(w|\theta)-\log p(w)p(\mathcal D|w)$ is computed with this sampled weight, and because $\epsilon$ carries all the randomness, backprop gives gradients w.r.t. $\mu$ and $\rho$, which are then updated.
- **해설**: p.7 step 1–5, "To ensure non-negativity". `log_q`·`log_prior`·`log_lik`는 자리표시 함수야. `torch.log1p(x)` = $\log(1+x)$.

### F4 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
with torch.no_grad():
    P = torch.stack([bnn(x, sample=True).softmax(-1) for _ in range(T)])   # [T, N, K], new weights each pass
uncertainty = P.______(dim=0).sum(-1)     # prediction variability per sample
idx = uncertainty.topk(b).indices         # most uncertain b samples
```
**Answer**: var (accept: std)
- **Process (EN)**: At inference, a new weight set is sampled from the learned distribution in each of the T stochastic forward passes. The variance of the T predictions measures how much the sampled models disagree, which is the epistemic uncertainty, and the b samples with the largest variance are queried for labels.
- **해설**: "Sample multiple weight sets from the learned distribution. / Perform multiple stochastic forward passes. / Measure epistemic uncertainty from prediction variability." (p.8) (보충) 퍼짐을 재는 법은 variance 말고 BALD(L10 p.29)도 돼. `bnn(x, sample=True)`는 자리표시야.

### F5 [Blank]
$\mathcal L_{loss}(\mathbf x_i,\mathbf x_j)=\max\big(0,\,-\mathbb 1(l(\mathbf x_i),l(\mathbf x_j))\cdot(\hat l(\mathbf x_i)-\hat l(\mathbf x_j))+\text{(1)}\big)$, where $\mathbb 1(l_i,l_j)=$ (2) ______ if $l_i>l_j$, and $-1$ otherwise. → Predict which sample is (3) ______, not the exact loss value.
**Answer**: (1) $\epsilon$ (accept: the margin) (2) $+1$ (3) harder (accept: has the larger loss) — p.13.

### F6 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
l_hat = loss_module(feats)                     # predicted losses, [B]
l = ce(logits, y).detach()                     # true losses on labeled data, [B]
li, lj, hi, hj = l[0::2], l[1::2], l_hat[0::2], l_hat[1::2]   # make pairs
sign = torch.where(li > lj, 1.0, -1.0)         # 1(l_i, l_j)
rank_loss = torch.clamp(-sign * (hi - hj) + eps, min=______).mean()
```
**Answer**: 0 (accept: 0.0)
- **Process (EN)**: On a labeled mini-batch, the true losses are known and samples are paired. For each pair, the sign says which sample really has the larger loss, and the hinge loss $\max(0,-\text{sign}\cdot(\hat l_i-\hat l_j)+\epsilon)$ is zero once the predicted losses are in the right order with a gap of at least the margin. So the module learns only the ranking, which stays stable even though the absolute loss changes during training.
- **해설**: p.12–13. `clamp(min=0)` = $\max(0,\cdot)$. (보충, 슬라이드 밖) batch를 반으로 나눠 pair를 만드는 것, true loss에 `detach`를 쓰는 것은 구현 디테일이야. 진짜 loss는 target이라 gradient가 흘러갈 필요가 없어.

### F7 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
with torch.no_grad():
    logits, feats = model(u)               # feats: intermediate features from the backbone
    l_hat = loss_module(______)            # predicted training loss for each unlabeled sample
idx = l_hat.topk(K).indices                # human oracles annotate top-K
```
**Answer**: feats (accept: the intermediate features)
- **Process (EN)**: The unlabeled pool is passed through the model, and the loss prediction module reads the backbone's intermediate features to predict each sample's training loss. A high predicted loss means the sample is likely difficult for the current model, so the top-K samples are sent to human oracles, added to the labeled set, and the model is retrained.
- **해설**: "Input: intermediate features from the backbone. / Output: predicted training loss" (p.11), "Query labels for samples with the highest predicted loss." (p.10), "Human oracles annotate top-K data points" (p.14). 입력이 이미지 `u`나 `logits`가 아니라는 게 포인트야.

### F8 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
z_l, _ = vae.encode(x_l)                   # latent of labeled samples
z_u, _ = vae.encode(u)                     # latent of unlabeled samples
p_l, p_u = D(z_l.detach()), D(z_u.detach())
d_loss = bce(p_l, torch.ones_like(p_l)) + bce(p_u, torch.______(p_u))
```
**Answer**: zeros_like
- **Process (EN)**: Both labeled and unlabeled samples are encoded into the shared β-VAE latent space. The discriminator is trained to output 1 for labeled latents and 0 for unlabeled latents, which is $\mathcal L_D=-\mathbb E[\log D(z^l)]-\mathbb E[\log(1-D(z^u))]$. In the other step of the game the VAE is trained to make both look labeled, so only poorly represented unlabeled samples keep a low score.
- **해설**: $\mathcal L_D$ (p.18), $\mathcal L^{adv}_{VAE}=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log D(q_\phi(\mathbf z^u|\mathbf u))]$ (p.17). (보충) D를 학습할 땐 encoder로 gradient를 안 보내려고 `detach`해. `vae.encode`가 (mean, logvar)를 돌려준다고 가정한 자리표시야.

### F9 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
with torch.no_grad():
    z_u, _ = vae.encode(u)                       # unlabeled pool
    score = D(z_u).squeeze(-1)                   # ~1: looks labeled, ~0: looks unlabeled
idx = score.topk(b, largest=______).indices      # query these b samples
```
**Answer**: False
- **Process (EN)**: Every unlabeled sample is encoded and scored by the discriminator. A low score means the discriminator is confident the sample comes from the unlabeled pool, i.e. it is poorly represented by the labeled set, so the b samples with the lowest scores are queried, labeled, and the task learner is retrained.
- **해설**: "Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) MAL도 같은 방향이야: "A score closer to 0 is better to select unfamiliar data points." (p.30) uncertainty류는 `largest=True`야. 방향이 빈칸 포인트야.

### F10 [Blank + process]
Fill in the blank, and explain what this code does in 2–3 sentences.
```python
p = C(F(u)).softmax(-1)                          # predictions on unlabeled samples
ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean()   # L_Ent
opt_F.zero_grad(); opt_C.zero_grad(); ent.backward()
for q in C.parameters():
    q.grad = ______ q.grad                       # C does gradient ascent
opt_F.step(); opt_C.step()                       # F: descent, C: ascent
```
**Answer**: `-` (accept: `-1 *`, `q.grad.neg()`로 쓴 답)
- **Process (EN)**: The entropy of the classifier's predictions on unlabeled samples is computed and backpropagated once. F takes a normal descent step, so it minimizes the entropy and learns compact features, while C's gradient is negated so that it takes an ascent step and maximizes the entropy, revealing informative regions. This implements $\min_F\max_C\mathcal L_{Ent}$ with $\theta_F\leftarrow\theta_F-\alpha_1\nabla$ and $\theta_C\leftarrow\theta_C+\alpha_2\nabla$.
- **해설**: p.28–29. 부호를 바꿔 `step()`(= $\theta-\alpha\cdot\text{grad}$)을 하면 $\theta_C+\alpha\nabla\mathcal L_{Ent}$가 돼. (보충) 실제 구현은 gradient reversal layer 같은 다른 방법으로도 해. Step 1(labeled CE)은 이 조각 앞에 따로 돌아.

## E. Component roles

"Without it" 열은 슬라이드의 설명에서 이어지는 해석이야. 슬라이드 문장 그대로는 아니야.

| Part | What is it for? | Without it | Page |
|---|---|---|---|
| Weight distribution $q(w|\theta)$ | It represents each weight by a mean and a variance, so the model can express uncertainty about its parameters. | A single deterministic weight gives no parameter uncertainty (Figure 1 left). | p.4–5 |
| Prior $p(w)$ | It is the belief about the weights before seeing data; the KL to it keeps $q$ from drifting too far (regularizer, interpretation). | Nothing would stop the variances from collapsing to zero, i.e. back to point weights (interpretation). | p.6 |
| Likelihood $p(\mathcal D|w)$ | It measures how well the sampled weights explain the training data. | The weights would never fit the data; $q$ would just match the prior. | p.6 |
| Evidence $p(\mathcal D)$ | It is the normalization constant that makes the posterior a valid distribution. | — (it does not depend on $\theta$, so it drops out of the gradient; interpretation) | p.6 |
| Noise $\epsilon\sim\mathcal N(0,I)$ | It carries all the randomness of weight sampling, so $w$ is a differentiable function of $\mu$ and $\rho$ (reparameterization). | We could not backpropagate through the sampling step. | p.6–7 |
| $\sigma=\log(1+\exp\rho)$ | It maps any real $\rho$ to a non-negative standard deviation. | Optimizing $\sigma$ directly could make it negative, which is invalid. | p.7 |
| Multiple weight samples at inference | They act like different models, and the spread of their predictions estimates epistemic uncertainty. | One sample gives one prediction and no spread to measure. | p.8 |
| Loss prediction module | It predicts the training loss of an unlabeled sample, which serves as a learned acquisition score. | The true loss of an unlabeled sample cannot be computed without its label. | p.10–11 |
| Intermediate features as input | They give the module the backbone's internal view of the sample. | — | p.11 |
| Pairwise ranking target $\mathbb 1(l_i,l_j)$ | It uses only which of two losses is larger, so the target is independent of the scale changes of the loss. | MSE on the exact loss is unstable because the absolute loss changes during optimization. | p.12–13 |
| Margin $\epsilon$ (ranking loss) | It requires the predicted gap to be not just correct in sign but at least $\epsilon$ wide. | With $\epsilon=0$, a tiny correct gap would already give zero loss (interpretation). | p.13 |
| Top-K by predicted loss | It sends the samples that are likely most difficult to human oracles. | — | p.10, 14 |
| β-VAE (VAAL) | It encodes labeled and unlabeled data into a shared latent space where similar samples are nearby. | There is no common space in which to compare the two sets. | p.16–17 |
| $\mathcal L^{rec}_{VAE}$ (reconstruction + βKL) | It reconstructs both labeled and unlabeled images from $z$ (with βKL to the prior), so the latent features keep their information (interpretation). | — | p.17 |
| $\mathcal L^{adv}_{VAE}$ | It trains the encoder to make both labeled and unlabeled latents look "labeled" to D (fool the discriminator; interpretation). | — | p.17 |
| Discriminator D (VAAL) | It predicts whether a latent feature comes from the labeled set or the unlabeled pool; samples classified as unlabeled are queried. | There is no measure of how well the labeled set represents a sample. | p.18–19 |
| Task learner (VAAL) | It is the model we actually want, retrained on the growing labeled set. | — | p.17, 20 |
| Feature encoder F (MAL) | It learns a shared latent space for labeled and unlabeled data and reduces the distribution gap; it minimizes entropy. | — | p.24, 29 |
| Classifier C (MAL) | It maximizes prediction entropy on unlabeled samples to identify informative (uncertain) samples. | Only the representativeness score would remain, which is VAAL-like (interpretation). | p.25, 29 |
| Discriminator D (MAL) | It distinguishes labeled from unlabeled features and measures representativeness; a score closer to 0 means unfamiliar. | Only the entropy score would remain, which is plain uncertainty sampling. | p.26, 30 |
| Temperature $T$ and normalization in $\mathcal L_{CE}$ | The feature is divided by its norm and the logit by $T$, so the classifier works on scaled cosine similarity (interpretation). | — | p.28 |
| Opposite update signs ($-\alpha_1$, $+\alpha_2$) | They make F descend and C ascend the same entropy, which is the minimax game. | With the same sign, F and C would cooperate instead of compete. | p.28 |

## F. Pipelines

"Target comes from"와 "Gradient goes to" 줄은 슬라이드 문장이 아니라 해석이야.

**Bayes by Backprop — training** (p.6–7)
1. Sample $\epsilon\sim\mathcal N(0,I)$.
2. Build the weight $w=\mu+\log(1+\exp\rho)\circ\epsilon$.
3. Compute $f(w,\theta)=\log q(w|\theta)-\log p(w)p(\mathcal D|w)$ (KL to the prior − log-likelihood, by Monte Carlo).
4. Take the gradient w.r.t. $\mu$ and $\rho$ and update $\theta=(\mu,\rho)$.
- **Target comes from**: the labeled data (likelihood) and the prior.
- **Gradient goes to**: $\mu$ and $\rho$ of every weight. $\epsilon$ gets none.

**Bayes by Backprop — inference / acquisition** (p.8)
1. Sample multiple weight sets from the learned distribution.
2. Perform multiple stochastic forward passes on each unlabeled sample.
3. Measure epistemic uncertainty from the prediction variability.
4. (보충, 슬라이드 밖: 일반 AL loop) Query the most uncertain samples, get human labels, and retrain.
- **Target comes from**: human labels for the queried samples.
- **Gradient goes to**: nothing during scoring (forward passes only).

**Learning Loss for Active Learning** (p.10–14)
1. Attach a lightweight loss prediction module to the model; it reads intermediate features.
2. On labeled data, train the model with the task loss and the module with the pairwise ranking loss on the true losses. (보충: true loss = the model's own per-sample task loss on labeled data; 슬라이드엔 pair를 어떻게 만드는지 없음)
3. Predict the loss of every unlabeled sample.
4. Human oracles annotate the top-K samples with the highest predicted loss.
5. Add them to the labeled training set and repeat.
- **Target comes from**: the true task losses of labeled samples (for the module), human labels (for the model).
- **Gradient goes to**: the target model and the loss prediction module (보충: 원 논문엔 일정 epoch 뒤 module에서 backbone으로 가는 gradient를 끊는 디테일이 있는데 슬라이드 밖이야).

**VAAL** (p.17–20)
1. Train a β-VAE on labeled and unlabeled images (reconstruction + βKL) so that both live in a shared latent space.
2. Train the discriminator to tell labeled latents (1) from unlabeled latents (0), while the VAE tries to make both look labeled.
3. Score every unlabeled sample with D; query the samples classified as unlabeled (lowest scores).
4. Add the newly labeled samples and retrain the task learner.
- **Target comes from**: the input images themselves (reconstruction) and D's output (adversarial term) for the VAE; set membership (labeled 1 / unlabeled 0) for D; human labels $(x_L,y_L)$ for the task learner.
- **Gradient goes to**: the VAE ($\mathcal L_{VAE}$) and D ($\mathcal L_D$) in an adversarial game; the task learner separately on labeled data.

**MAL** (p.24–30)
1. Step 1: train F and C on labeled samples with cross-entropy.
2. Step 2: on unlabeled samples, play $\min_F\max_C\mathcal L_{Ent}$: F minimizes the entropy (descent), C maximizes it (ascent).
3. Train D to distinguish labeled from unlabeled features.
4. Query samples with high entropy from C and a D score close to 0 (likely unlabeled).
5. Get human labels, add them to the labeled set, and repeat.
- **Target comes from**: human labels (CE), the entropy of C's own predictions (no label needed), and labeled/unlabeled membership (D).
- **Gradient goes to**: F and C (opposite directions on $\mathcal L_{Ent}$), D on its BCE loss. (보충: 슬라이드엔 $L_{BCE}$의 gradient가 F까지 가는지 안 나와. F가 "Reduce the distribution gap between the two domains"(p.24)라는 문장만 있어. 시험에선 F = entropy 최소화, C = 최대화, D = labeled/unlabeled 구별만 쓰면 안전해.)

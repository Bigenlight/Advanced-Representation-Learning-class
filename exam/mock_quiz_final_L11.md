# Mock Quiz — Final, L11 (Active Learning II)

> 단원 미니 모의고사. 10문제 = **T/F 5 + MCQ 3 + code 2** (중간 실제 비율 10 : 5 : 5의 절반).
> **답은 영어로 직접 써.** T/F는 고르고 이유까지, False면 고친 문장까지. MCQ도 왜 그 답인지 한 문장. code는 빈칸 하나 + 과정 설명 2–3문장 (입력 → target은 어디서 오나 → loss → 누가 update되나).
> 헷갈리면 `False?`처럼 `?`를 붙여. 맞아도 `?` 붙은 문제는 다시 봐. 답을 다 적기 전엔 맨 아래를 열지 마.
> 출처: `exam/_parts/11_Active_Learning_II.md` C 섹션, `exam/pseudocode_final.md`. 모두 작성자와 다른 Sonnet이 정답을 가리고 먼저 푼 뒤 대조함 (code card는 numpy 미러 테스트 + 독립 검수) (2026-11-26). 슬라이드 페이지 번호는 `lectures/11_Active_Learning_II.pdf` 기준.

### 1. [T/F] `[L11]`
In the Bayes by Backprop process, $w=\mu+\log(1+\exp(\rho))\circ\epsilon$, and the noise $\epsilon$ is learned together with $\mu$ and $\rho$ by backpropagation.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 2. [T/F] `[L11]`
At inference, Bayes by Backprop samples multiple weight sets from the learned distribution, performs multiple stochastic forward passes, and measures epistemic uncertainty from the variability of the predictions.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 3. [T/F] `[L11]`
In VAAL, the samples that the discriminator classifies as labeled are queried for annotation, because they are the most similar to the current labeled set.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 4. [T/F] `[L11]`
VAAL selects representative samples by distribution coverage, not by prediction uncertainty, so it does not rely on prediction confidence or calibrated probabilities.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 5. [T/F] `[L11]`
In MAL's minimax game on unlabeled data, the feature encoder F maximizes the prediction entropy while the classifier C minimizes it.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 6. [MCQ] `[L11]`
Why is the loss prediction module trained with a pairwise ranking loss rather than MSE regression?  
(A) Because the true loss of labeled samples cannot be computed  
(B) Because the absolute training loss changes during optimization, so a good objective should be independent of the scale changes of the target loss  
(C) Because MSE requires a discriminator to distinguish labeled from unlabeled samples  
(D) Because ranking gives the exact loss value, which is needed to compute the gradient

> Answer:
>
> Why:

### 7. [MCQ] `[L11]`
What is the discriminator in VAAL for?  
(A) To classify each image into one of the task classes  
(B) To predict the training loss of each unlabeled sample  
(C) To predict, from the latent feature $z$, whether a sample comes from the labeled set or the unlabeled pool, so that samples classified as unlabeled (poorly represented) can be queried  
(D) To reconstruct the input image from the latent feature

> Answer:
>
> Why:

### 8. [MCQ] `[L11]`
Which correctly describes the roles in MAL?  
(A) F: maximize entropy, produce uncertain predictions / C: minimize entropy, pull similar samples together / D: predict the training loss  
(B) F: minimize entropy, learn compact and discriminative features / C: maximize entropy on unlabeled samples, reveal informative regions / D: distinguish labeled from unlabeled features, measure representativeness  
(C) F: distinguish labeled from unlabeled features / C: reconstruct the input / D: maximize entropy  
(D) F and C both minimize entropy, and D is not used for selection

> Answer:
>
> Why:

### 9. [Code] `[L11·PC]`
Fill in the blank, and explain what this code does in 2–3 sentences.

```python
l = F.cross_entropy(model(x), y, reduction='none').detach()   # true target loss l(x) per sample  # slide 밖: detach
l_hat = loss_net(feats).squeeze(1)                             # predicted loss l̂(x) from intermediate features (p.11)
li, lj = l[0::2], l[1::2]; hi, hj = l_hat[0::2], l_hat[1::2]   # pairs (x_i, x_j)  # slide 밖: batch를 둘씩 묶기
sign = torch.where(li > lj, 1.0, -1.0)                         # 1(l_i, l_j) = +1 if l_i > l_j, −1 otherwise (p.13)
L_loss = torch.clamp(-sign * (hi - hj) + ______, min=0).mean() # max(0, −1(l_i, l_j)·(l̂_i − l̂_j) + ε) (p.13)
```

> Blank:
>
> Process:

### 10. [Code] `[L11·PC]`
Fill in the blank, and explain what this code does in 2–3 sentences.

```python
f_l = F.normalize(Fenc(x_l), dim=1)                            # Step 1: normalized feature F(x^l)/||F(x^l)|| (p.28)
L_ce = F.cross_entropy(C(f_l) / T, y_l)                        # L_CE with σ((1/T) Wᵀ F(x)/||F(x)||): F and C on labeled data (p.28)
logp = (C(F.normalize(Fenc(u), dim=1)) / T).log_softmax(dim=1) # Step 2: log p(y = k | u) on unlabeled data (p.28)  # slide 밖: log_softmax = 안정한 log
L_ent = -(logp.exp() * logp).sum(dim=1).mean()                 # L_Ent = −Σ_k p log p (p.28)
gF = torch.autograd.grad(L_ent, list(Fenc.parameters()), retain_graph=True); gC = torch.autograd.grad(L_ent, list(C.parameters()))
with torch.no_grad():
    for w, g in zip(Fenc.parameters(), gF): w -= a1 * g        # θ_F ← θ_F − α1 ∇L_Ent: F minimizes entropy (p.28–29)
    for w, g in zip(C.parameters(), gC): w ______ a2 * g       # θ_C ← θ_C + α2 ∇L_Ent: C maximizes entropy (p.28–29)
```

> Blank:
>
> Process:

---

<details>
<summary><b>정답 · 모범 답안</b> (다 쓴 뒤에 열어)</summary>

**1.** `[L11]` **Answer**: False
- **Why (EN)**: $\epsilon$ is sampled fresh from $\mathcal N(0,I)$ and has no parameters. The learnable parameters are only $\theta=(\mu,\rho)$, and the gradient is taken with respect to $\mu$ and $\rho$.
- **Corrected (EN)**: $\epsilon\sim\mathcal N(0,I)$ is sampled, and only $\theta=(\mu,\rho)$ is updated with the gradient of $f(w,\theta)$ w.r.t. $\mu$ and $\rho$.
- **해설**: "1. Sample $\epsilon\sim\mathcal N(0,I)$ / 2. Let $w=\mu+\log(1+\exp(\rho))\circ\epsilon$ / 3. Let $\theta=(\mu,\rho)$ / … / 5. Calculate the gradient of $f(w,\theta)$ w.r.t. to $\mu$ and $\rho$ and then update $\theta$." (p.7) 무작위를 parameter 없는 $\epsilon$으로 빼는 게 reparameterization trick이야 (p.6).

← pool: `11_Active_Learning_II` Q3

**2.** `[L11]` **Answer**: True
- **Why (EN)**: Different weight samples act like different models. If their predictions vary a lot on a sample, the model is unsure about its parameters there, which is epistemic uncertainty.
- **해설**: "Inference: Sample multiple weight sets from the learned distribution. / Perform multiple stochastic forward passes. / Measure epistemic uncertainty from prediction variability." (p.8) p.7 step 6: "Uncertainty is measured by sampling different model weights during inference."

← pool: `11_Active_Learning_II` Q5

**3.** `[L11]` **Answer**: False
- **Why (EN)**: VAAL wants the samples that the labeled set does not yet cover. Samples that the discriminator classifies as unlabeled are poorly represented, so those are queried.
- **Corrected (EN)**: In VAAL, samples classified as unlabeled by the discriminator are poorly represented and are queried for annotation.
- **해설**: "③ Select informative samples: Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) "Select unlabeled samples that are most different from the labeled set." (p.16)

← pool: `11_Active_Learning_II` Q11

**4.** `[L11]` **Answer**: True
- **Why (EN)**: The score comes from a discriminator on a β-VAE latent space that separates labeled from unlabeled data, not from the task model's softmax. So VAAL works even if the task model's probabilities are poorly calibrated.
- **해설**: "Representative samples are selected by distribution coverage, not prediction uncertainty." (p.20) Why: "Selects underrepresented samples rather than merely uncertain ones. / Does not rely on prediction confidence or calibrated probabilities. / Learns the overall data distribution in the latent space." (p.22)

← pool: `11_Active_Learning_II` Q12

**5.** `[L11]` **Answer**: False
- **Why (EN)**: The roles are swapped. C maximizes the entropy to produce uncertain predictions and reveal informative regions, while F minimizes it to learn compact, discriminative features that pull similar samples together.
- **Corrected (EN)**: In MAL, $\min_F\max_C\mathcal L_{Ent}$: F minimizes the entropy ($\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$) and C maximizes it ($\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$).
- **해설**: $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$ (p.28). Roles: F "Minimize entropy", "Learn compact and discriminative feature representations.", "Pull similar samples together." / C "Maximize entropy", "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions." (p.29). p.25 "Classifier C: Maximize prediction entropy on unlabeled samples."

← pool: `11_Active_Learning_II` Q15

**6.** `[L11]` **Answer**: (B)
- **Why (EN)**: As training goes on, all losses shrink, so the exact value is a moving target and MSE is unstable. The order of two losses is much more stable, so the module only learns which sample is harder.
- **해설**: p.12 "The absolute training loss changes during optimization. / Direct regression with MSE is unstable. / A good learning objective should be independent of the scale changes of the target loss." p.13 "Ranking is more stable than predicting the exact loss value." (A) labeled sample은 label이 있어서 진짜 loss를 계산할 수 있어 (보충: 그게 module의 학습 target). (D) 반대야: "not the exact loss value".

← pool: `11_Active_Learning_II` Q19

**7.** `[L11]` **Answer**: (C)
- **Why (EN)**: VAAL measures how well the labeled set represents each sample. If the discriminator can still tell that a sample is from the unlabeled pool, the labeled set does not cover that region, so the sample is worth labeling.
- **해설**: "② Train a discriminator: Input: latent feature z. Predict whether the feature comes from labeled set / unlabeled pool." $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u|\mathbf u)))]$ (p.18). "③ … Samples classified as unlabeled are poorly represented. Query these samples for annotation." (p.19) (A) task learner, (B) Learning Loss (p.10), (D) β-VAE decoder (p.17).

← pool: `11_Active_Learning_II` Q21

**8.** `[L11]` **Answer**: (B)
- **Why (EN)**: F and C play a minimax game on the entropy of unlabeled predictions: F minimizes it and C maximizes it. D separately measures representativeness, and its score is used together with C's entropy for selection.
- **해설**: F "Learn a shared latent space for labeled and unlabeled data. Reduce the distribution gap between the two domains." (p.24), C "Maximize prediction entropy on unlabeled samples. Identify informative (uncertain) samples." (p.25), D "Distinguish labeled from unlabeled features. Measure sample representativeness." (p.26), Roles (p.29).

← pool: `11_Active_Learning_II` Q22

**9.** `[L11·PC]` Loss prediction — pair ranking loss instead of MSE. **Answer**: `eps` (accept: `margin`, `xi`, 양의 상수 ε. 핵심은 "margin". `0`을 넣으면 순서만 맞으면 차이가 아무리 작아도 loss가 0이 돼)

- **Process (EN)**: This code trains the loss prediction module of Learning Loss for Active Learning. The true losses l of a labeled mini-batch are the targets, the module predicts l̂ from the backbone's intermediate features, and samples are compared in pairs: the loss is zero only when the sample with the larger true loss also gets a larger predicted loss by at least the margin ε, so the module learns which sample is harder, not the exact loss value. The blank is `eps`, the margin ε in max(0, −1(l_i, l_j)·(l̂_i − l̂_j) + ε).

← `exam/pseudocode_final.md` AL-9

**10.** `[L11·PC]` MAL — minimax on entropy: F minimizes, C maximizes. **Answer**: `+=` (gradient **ascent**, no_grad 안에서 parameter를 in-place로 바꿔. 빈칸은 연산자 하나라 답은 `+=`뿐이야. 줄 전체를 `w.add_(a2 * g)`로 써도 같아. **`w = w + a2 * g`는 틀려**: loop 변수 이름만 새 tensor로 바뀌고 parameter는 그대로야. `-=`면 C도 entropy를 줄여서 minimax가 아니야)

- **Process (EN)**: This code is one MAL training round: in Step 1 the feature encoder F and the classifier C are trained with cross-entropy on labeled data, and in Step 2 they play a minimax game on the entropy of C's predictions for unlabeled data. F takes a gradient descent step to minimize the entropy, learning compact features that pull similar samples together, while C takes a gradient ascent step to maximize it, producing uncertain predictions that reveal informative regions. The blank is `+=`, the gradient ascent update θ_C ← θ_C + α2∇L_Ent.

← `exam/pseudocode_final.md` AL-12

</details>

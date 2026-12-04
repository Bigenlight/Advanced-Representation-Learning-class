# 기말 실전 모의고사 — L08–L12 (중간 수준)

> **중간고사 실제 모양과 난이도에 맞춘 판이야.** 20문제 = **T/F 10 + MCQ 5 + 코드 5**. 힌트·보기 없음. 연습판(`exam/mock_quiz_final_practice.md`)을 먼저 풀고 와.
> - **T/F**: 고르고 이유를 영어로. False면 무엇이 틀렸는지 + 고친 문장까지. 정의 문장("label은 누가 만드나")과 **과정 설명 문장**(2–3단계 중 한 곳이 틀릴 수 있음)이 섞여 있어.
> - **MCQ**: "What is X for?" 같은 역할 질문이 많아. 보기가 다 그럴듯해.
> - **코드**: 빈칸 하나 + `explain what this code does` 2–3문장. 순서: 입력(view) → target은 어디서 오나 → loss/score → 누가 update되나.
>
> 답안 템플릿 (`exam/midterm_recall.md` 5.3)
> - T/F True: `True. [Method] [does X] because [mechanism].`
> - T/F False: `False. [Method] does not [X]; instead, it [Y].` + 고친 문장
> - 코드: `This code implements [step] of [method]. It [step 1], then [step 2]. The blank is [token], which [role].`
>
> **채점**: 맨 아래 `채점 키워드`가 들어갔나로 봐 (○ / △ 이유 빠짐 / ✗). 실제 시험 시간은 몰라서 기준이 없어. 걸린 시간을 재서 적어 두면 다음 판 조절에 써. 답을 적어 주면 Claude가 채점해 줄게.
> 출처: 강의마다 Opus 작성자가 슬라이드로 확인해 새로 쓰고, 다른 Opus가 정답을 가린 채 먼저 푼 뒤 대조·검수함. 코드는 torch dummy tensor로 실행 확인 (`exam/_mock_final/parts/test_LNN.py`) (2026-12-03). 그다음 다른 Opus가 두 판 전체의 난이도를 따로 보고 문항 넷을 바꿨어. 페이지 번호는 `lectures/NN_*.pdf` 기준.

---

### 1. [T/F] `[L08]`
In OICR, the instance labels that supervise the instance classifier come from human-annotated bounding boxes, and they are iteratively refined during training.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 2. [T/F] `[L08]`
In the standard MIL pipeline, the windows are first initialized, and then the detector is re-trained on the currently selected windows. The re-trained detector then re-localizes the object by picking the highest-scoring window in each positive image, and these two steps are repeated.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 3. [T/F] `[L09]`
In the webly supervised pipeline, the approximate segmentation masks used to train Web-SEC on the filtered web images are drawn by human annotators.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 4. [T/F] `[L09]`
In saliency-guided weak supervision, the seeder generates class-specific seeds from CAM, the saliency model decides which class each foreground region belongs to, and the guide labeller fuses both cues into pseudo masks for training the segmentation CNN.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 5. [T/F] `[L10]`
In uncertainty sampling, the score of each unlabeled sample is computed only from the current model's predicted probabilities, and a human annotator provides its true label only after the sample has been selected.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 6. [T/F] `[L10]`
In DBAL, a classifier trained with dropout performs multiple stochastic forward passes on each unlabeled sample, BALD is estimated from these predictions, and the samples with the lowest BALD are queried for labels before the model is retrained.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 7. [T/F] `[L11]`
In Learning Loss for Active Learning, the top-K unlabeled samples with the highest predicted loss are pseudo-labeled by the target model and then added to the labeled training set.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 8. [T/F] `[L11]`
In MAL, F and C are first trained together on labeled samples with a cross-entropy loss; then, on unlabeled samples, F takes gradient descent steps on the prediction entropy while C takes gradient ascent steps on it.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 9. [T/F] `[L12]`
In MAE pre-training, the target that the decoder's output is compared with comes from human annotation.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 10. [T/F] `[L12]`
To evaluate MAE on ImageNet-1K classification, the decoder is dropped and every patch of the image (no masking) is fed to the pre-trained encoder; in "lin", the encoder stays frozen and only a single classifier on top of its features is trained.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 11. [MCQ] `[L08]`
Why is weakly supervised object detection (WSOD) ambiguous (ill-posed) when only image-level labels are given?  
(A) Because image-level labels are noisy: many training images are tagged with the wrong class, as with web images.  
(B) Because MIL requires a bounding box for at least one instance in every positive image.  
(C) Because parts, context, or several instances co-occur with the object and explain the image label just as well, so the label alone cannot tell which region is the object.  
(D) Because negative images are not available, so the detector cannot learn what the background looks like.

> Answer:
>
> Why:

### 12. [MCQ] `[L09]`
In SEC (Seed, Expand, Constrain), what is the expansion loss for?  
(A) To keep the predictions consistent with the reliable CAM seeds, so that highly confident object regions are preserved  
(B) To refine the predictions with a CRF, so that the masks align with image boundaries  
(C) To increase the resolution of the top layers, so that the activation maps are less coarse  
(D) To encourage the predictions to grow beyond the small seeds, using the image-level labels through Global Weighted Rank Pooling (GWRP)

> Answer:
>
> Why:

### 13. [MCQ] `[L10]`
Which statement about the BALD acquisition function is NOT correct?  
(A) Its first term is the entropy of a single sampled model's prediction, so it is low whenever that model is confident.  
(B) It measures the mutual information between the label y of a sample x and the model parameters θ.  
(C) Its second term averages the entropies of the T individual predictions, i.e. how uncertain each model is on its own.  
(D) With MC Dropout, its T predictions come from T stochastic forward passes of a single network with different dropout masks.

> Answer:
>
> Why:

### 14. [MCQ] `[L11]`
In Bayes by Backprop, a weight is not drawn directly from q(w|θ). Instead, parameter-free noise ε ~ N(0, I) is sampled first, and then w = μ + σ ∘ ε is computed, with σ = log(1 + exp(ρ)). Why is the randomness put into a separate ε, instead of sampling w directly from q(w|θ)?  
(A) To make every sampled weight w non-negative  
(B) To move the randomness into ε, so that gradients can flow to μ and ρ through the sampling step  
(C) To keep the standard deviation σ non-negative for any real ρ  
(D) To keep q(w|θ) close to the prior p(w), so that the weight distribution does not drift too far

> Answer:
>
> Why:

### 15. [MCQ] `[L12]`
MAE uses an asymmetric encoder-decoder design. What is this design for?  
(A) To compare the outputs of two augmented views of the same image, as in Siamese / contrastive learning.  
(B) To let the encoder see the mask tokens as well as the visible patches, as BERT's encoder does.  
(C) To make pre-training efficient with a high mask ratio: the large encoder processes only the visible patches (about 25%), and only the small decoder processes all tokens, including the mask tokens.  
(D) To keep the decoder after pre-training, because the decoder's output is used as the representation for downstream tasks.

> Answer:
>
> Why:

### 16. [Code] `[L08·PC]`
Fill in the blank and explain what this code does.
```python
s_cls = fc_cls(x).softmax(dim=1)        # x: [R, D] region features -> [R, C]
s_det = fc_det(x).softmax(dim=0)        # [R, C]
s = s_cls * s_det                       # [R, C]
y = s.______(dim=0)                     # [C]
loss = F.binary_cross_entropy(y.clamp(0, 1), labels)  # labels: [C], 0 or 1
loss.backward()
```

> Blank:
>
> Process:

### 17. [Code] `[L09·PC]`
Fill in the blank and explain what this code does.
```python
feat = backbone(img)                                     # [K, h, w] last conv feature maps
logits = fc(feat.______(dim=(1, 2)))                     # [C] class scores
loss = F.multilabel_soft_margin_loss(logits[None], labels[None])
loss.backward()                                          # update backbone and fc
with torch.no_grad():
    cam = torch.einsum('k,khw->hw', fc.weight[c], feat)  # [h, w] map of class c
    cam = F.relu(cam) / F.relu(cam).max()                # scale to 0..1
```

> Blank:
>
> Process:

### 18. [Code] `[L10·PC]`
Fill in the blank and explain what this code does.
```python
for r in range(B // b):                                  # B: labeling budget, b: batch size
    with torch.no_grad():
        p = model(x[unlabeled]).softmax(dim=1)           # P(y|x) on the unlabeled pool
    U = 1 - p.______(dim=1).values                       # acquisition score U(x)
    pick = unlabeled[U.topk(b).indices]                  # query the b highest scores
    labeled = torch.cat([labeled, pick])                 # oracle: a human labels y[pick]
    unlabeled = unlabeled[~torch.isin(unlabeled, pick)]  # remove them from the pool
    model = train(x[labeled], y[labeled])                # retrain
```

> Blank:
>
> Process:

### 19. [Code] `[L11·PC]`
Fill in the blank and explain what this code does.
```python
z_l, z_u = enc(x_l), enc(x_u)                       # β-VAE encoder, shared by both sets
d_l, d_u = D(z_l.detach()), D(z_u.detach())         # D(z) in (0, 1)
L_D = bce(d_l, torch.ones_like(d_l)) + bce(d_u, torch.______(d_u))
opt_D.zero_grad(); L_D.backward(); opt_D.step()
with torch.no_grad():
    score = D(enc(x_pool)).squeeze(1)               # x_pool: the whole unlabeled pool
pick = score.topk(b, largest=False).indices         # sent to the oracle
```

> Blank:
>
> Process:

### 20. [Code] `[L12·PC]`
Fill in the blank and explain what this code does.
```python
x = patch_embed(patchify(imgs)) + pos_embed         # (N, L, D): one token per image patch
x_vis, mask, ids_restore = random_masking(x, 0.75)  # mask: 1 = removed, 0 = kept
latent = encoder(______)                            # large ViT encoder
pred = decoder(latent, ids_restore)                 # adds mask tokens, predicts the pixels of all L patches
target = patchify(imgs)                             # original pixels of every patch
loss = ((pred - target) ** 2).mean(dim=-1)          # squared error of each patch -> (N, L)
loss = (loss * mask).sum() / mask.sum()             # averaged over the removed patches only
```

> Blank:
>
> Process:

---

<details>
<summary><b>정답 · 모범 답안 · 채점 키워드</b> (다 쓴 뒤에 열어)</summary>

**1.** `[L08]` **Answer**: False — p.36
- **Why (EN)**: False. OICR is weakly supervised, so no box annotations exist and only image-level labels are given. Its instance labels are pseudo labels: they are initially set by WSDDN's proposal scores and then iteratively refined by the instance classifiers (WSDDN → pseudo labels → instance classifier → better pseudo labels).
- **Corrected (EN)**: In OICR, the instance labels that supervise the instance classifier are initially set by WSDDN, and they are iteratively refined during training.
- **채점 키워드**: `pseudo labels` · `initially set by WSDDN` · `no box annotation (image labels only)` · `iteratively refined`
- **해설**: "target은 누가 만드나" 문제야. 바뀐 곳은 instance label의 출처 한 군데 ("Initially uses WSDDN to set instance labels" → 사람이 그린 box). 뒷부분 "iteratively refined"는 p.36 "Iteratively refines them by using an instance classifier" 그대로라 맞아. WSOD에선 bag label(image label)만 알고 instance label은 모른다는 게 출발점이야 (p.15).
- **중간 유형**: 1. label·target은 누가 만드나
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 4.2 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "OICR", Q16 (True판), F "OICR" Target comes from

**2.** `[L08]` **Answer**: True — p.16
- **Why (EN)**: True. Standard MIL uses two-step alternating optimization: re-train updates the detector with the selected windows fixed, and re-localize fixes the detector and picks argmax_b A(x_b), the highest-scoring window, as the only positive in each positive image. It alternates because the detector needs windows to train on and the windows need a detector to be found.
- **채점 키워드**: `two-step alternating optimization` · `re-train (windows fixed)` · `re-localize (detector fixed, argmax)` · `one positive per image`
- **해설**: 순서(Initialize → Re-train → Re-localize → 반복)는 p.16 그림, re-localize 규칙 "Pick the highest scoring window as positive", "Only one positive instance per image"는 p.20, "for each positive image"는 p.21 캡션 그대로야. 흔한 함정 자리(두 단계 역할 뒤집기, "window 하나" → "margin 넘는 window 전부")가 다 원문대로라 True. "detector는 window가, window는 detector가 필요해서"라는 이유 문장은 해석이야.
- **중간 유형**: 3. pipeline 순서와 방향
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 3.2, 3.5 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "Standard MIL pipeline", "Re-localize and Re-train with hard max", Q4, F "Standard MIL"

**3.** `[L09]` **Answer**: False — p.47
- **Why (EN)**: False. No human draws these masks. Web images are much cleaner, typically containing a single centered object, so approximate segmentation masks can be generated automatically; this is why webly supervised learning enables large-scale learning without manual annotation (p.44).
- **Corrected (EN)**: In the webly supervised pipeline, the approximate segmentation masks used to train Web-SEC on the filtered web images can be generated automatically, because web images are much cleaner and typically contain a single centered object.
- **채점 키워드**: `generated automatically` · `single centered object` · `web images are cleaner` · `without manual annotation`
- **해설**: p.47 "The key observation is that web images are much cleaner—typically containing a single centered object—so approximate segmentation masks can be generated automatically." "These masks are then used to train a pixel-level segmentation network, which learns generic object shapes and can later be transferred to the target dataset." "drawn by human annotators" 한 군데만 바꿨어. 이 pipeline에서 사람이 준 label은 Model-T를 학습시키는 target data의 clean image-level labels뿐이야 (p.45 step 1). web 이미지를 거르는 것도 사람이 아니라 Model-T야 (step 2).
- **중간 유형**: 1. label·target은 누가 만드나
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 3.1, 3.3 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "Webly supervised learning", C Q23 (같은 사실의 MCQ판)

**4.** `[L09]` **Answer**: False — p.34
- **Why (EN)**: False. The saliency model is class-agnostic: it only estimates foreground regions, which give the complete object extent. The class comes from the CAM seeds, and the guide labeller combines the two cues into class-specific pseudo masks.
- **Corrected (EN)**: In saliency-guided weak supervision, the seeder generates class-specific seeds from CAM, the saliency model estimates class-agnostic foreground regions that cover the complete object extent, and the guide labeller fuses both cues into pseudo masks for training the segmentation CNN.
- **채점 키워드**: `saliency is class-agnostic` · `foreground regions / complete object extent` · `class comes from CAM seeds` · `guide labeller fuses`
- **해설**: p.34 "Saliency: Provides complete object extent, Class-agnostic foreground estimation" / "Seeder: Generate class-specific seeds from CAM. Saliency: Estimate foreground regions. Guide Labeller: Fuse both cues into pseudo masks. Segmentation CNN: Learn dense pixel-wise predictions." 네 단계 중 saliency 단계 하나만 틀리게 했어. class를 정하는 건 CAM(seeder)이고, saliency는 "물체가 어디까지냐"(extent)만 맡아. p.33은 이 방법을 "Use transfer learning", "We could also use saliency cues"로 소개해. 부품 이름(seeder · guide labeller)은 몰라도 돼. saliency가 class를 아느냐만 보면 풀려.
- **중간 유형**: 3. pipeline 순서와 방향
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 2.7 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "Saliency-guided weak supervision", C Q7 (CAM ↔ saliency를 통째로 바꾼 판), F "Saliency-guided (Oh)"

**5.** `[L10]` **Answer**: True — p.5, p.10
- **Why (EN)**: True. An unlabeled sample has no label yet, so uncertainty sampling ranks it with the current model's own prediction $P_\theta(y|\mathbf x)$, e.g. least confidence, margin, or entropy. The model only chooses which samples to label; the true labels of the selected samples come from human annotation, and the model is then retrained on them.
- **채점 키워드**: `score from P_θ(y|x)` · `no label needed to score` · `human annotation` · `only selected samples` · `retrain`
- **해설**: "label·target은 누가 만드나" 유형이야. **점수**(무엇을 고를까)는 모델 예측에서 오고, **label**(정답)은 사람에게서 와. p.10 "How uncertain is this probability? $P_\theta(y|\mathbf x)$", p.7 "Assigns an informativeness score to each unlabeled sample", p.5 Workflow "Select informative samples → Human annotation → Retrain the model → Repeat". 모델 예측을 그대로 label로 쓰면 L07 pseudo labeling이지 active learning이 아니야.
- **중간 유형**: 1. label·target은 누가 만드나
- **근거**: `notes/10_Active_Learning_I.md` 1.2, 1.4, 2.1.1 · `exam/_parts/10_Active_Learning_I.md` F "Active learning loop" (Target comes from), "Uncertainty sampling"

**6.** `[L10]` **Answer**: False — p.28
- **Why (EN)**: False. Every step is right except the selection: DBAL queries the samples with the highest uncertainty. A large BALD means the sampled models disagree while each one is confident (epistemic uncertainty), so labeling such a sample is expected to give the greatest improvement. When BALD is near zero, e.g. all models are equally uncertain on a blurred image, labeling the sample is unlikely to significantly improve the model.
- **Corrected (EN)**: In DBAL, a classifier trained with dropout performs multiple stochastic forward passes on each unlabeled sample, BALD is estimated from these predictions, and the samples with the highest BALD are queried for labels before the model is retrained.
- **채점 키워드**: `highest BALD (highest uncertainty)` · `most informative` · `models disagree` · `epistemic` · `query labels and retrain`
- **해설**: p.28 Pipeline 5단계("Train a classifier with dropout → Perform multiple stochastic forward passes → Estimate predictive uncertainty (BALD) → Select the most informative unlabeled samples → Query labels and retrain")를 한 문장으로 옮기고 **highest → lowest 한 군데만** 뒤집었어. 근거: Key Idea "Query samples with the highest uncertainty" (p.28), "BALD(x) ≈ High − Low = Large → Labeling this sample is expected to provide the greatest improvement" (p.31), "BALD(x) ≈ High − High ≈ 0 (Small) → … unlikely to significantly improve the model" (p.30).
- **중간 유형**: 3. pipeline 순서와 방향
- **근거**: `notes/10_Active_Learning_I.md` 3.4, 3.5 · `exam/_parts/10_Active_Learning_I.md` A "DBAL", F "DBAL with BALD" · `exam/pseudocode_final.md` AL-4

**7.** `[L11]` **Answer**: False — p.14
- **Why (EN)**: False. The predicted loss is only a score for choosing which samples to ask about; it is not a label. The top-K samples are annotated by human oracles, and only then are they added to the labeled training set.
- **Corrected (EN)**: In Learning Loss for Active Learning, the top-K unlabeled samples with the highest predicted loss are annotated by human oracles and then added to the labeled training set.
- **채점 키워드**: `human oracles annotate` · `top-K` · `predicted loss = selection score, not a label`
- **해설**: "label은 누가 다나" 유형이야. p.14 그림이 Unlabeled pool → Predicted losses → "Human oracles annotate top-K data points" → Labeled training set이야. 바뀐 곳은 "pseudo-labeled by the target model" 한 군데고, L06–L07 pseudo label(semi-supervised)과 섞은 함정이야. active learning에서 모델은 **무엇을 물어볼지**만 정하고, label은 사람(oracle)이 달아 (p.10 "Query labels for samples with the highest predicted loss"). 실전 5(L10 uncertainty sampling)와 같은 원리야: 모델은 고르기만 하고 label은 사람이 달아.
- **중간 유형**: 1. label · target은 누가 만드나
- **근거**: `notes/11_Active_Learning_II.md` 2.1 (p.14 pipeline, 시험 함정 "The predicted losses are used as pseudo labels") · `exam/_parts/11_Active_Learning_II.md` A(Learning Loss) · F(Learning Loss pipeline)

**8.** `[L11]` **Answer**: True — p.28
- **Why (EN)**: True. Step 1 trains F and C on labeled samples with a simple cross-entropy loss. Step 2 is a minimax game on the entropy of the predictions for unlabeled samples, min over F and max over C: θ_F ← θ_F − α1∇L_Ent, so F minimizes the entropy, and θ_C ← θ_C + α2∇L_Ent, so C maximizes it.
- **채점 키워드**: `Step 1: labeled, cross-entropy` · `Step 2: unlabeled, minimax on entropy` · `F descent (minimize)` · `C ascent (maximize)`
- **해설**: 순서(labeled CE → unlabeled minimax)와 방향(F −, C +)을 둘 다 맞게 쓴 True야. 이유엔 update 식 부호를 쓰고, 역할(F: "Learn compact and discriminative feature representations", "Pull similar samples together" / C: "Produce uncertain predictions on unlabeled samples", "Reveal informative regions", p.29)까지 붙이면 좋아. 실제 시험에서 False로 나온다면 F ↔ C 뒤바꾸기나 Step 1 데이터를 unlabeled로 바꾸는 쪽일 거야.
- **중간 유형**: 3. pipeline 순서와 방향
- **근거**: `notes/11_Active_Learning_II.md` 4.3 · `exam/_parts/11_Active_Learning_II.md` A(MAL minimax) · F(MAL 1–2) · `exam/pseudocode_final.md` AL-12 · 미니 L11 Q5·MCQ8과 같은 사실 (F는 entropy 최소화, C는 최대화)

**9.** `[L12]` **Answer**: False — p.4, p.12
- **Why (EN)**: False. MAE is self-supervised: it pre-trains representations "without labels" (p.4). The target is the original image itself (the "target" in the p.12 figure), so the data provides its own supervision; human labels appear only later, in the downstream task (ImageNet-1K classification for ft / lin, p.28).
- **Corrected (EN)**: In MAE pre-training, the target that the decoder's output is compared with is the original image itself (its pixels), so no human annotation is needed.
- **채점 키워드**: `without labels` · `original image (pixels)` · `target comes from the data itself` · `labels only downstream`
- **해설**: "target은 누가 만드나" 유형이야. 바뀐 곳은 target의 출처 한 군데(human annotation ↔ 입력 image 자체)야. teacher network도, pseudo label도, 다른 view도 target을 만들지 않아. (논문 보충) loss는 가린 patch에서만 계산하지만, p.12 그림의 "target"은 원본 image 전체로 그려져 있어.
- **중간 유형**: 1. label · target은 누가 만드나
- **근거**: `notes/12_Masked_Autoencoders.md` 1.1, 2.4 · `exam/_parts/12_Masked_Autoencoders.md` Q12, F1

**10.** `[L12]` **Answer**: True — p.26, p.28
- **Why (EN)**: True. After pre-training, MAE "just throw[s] away the decoder", and the encoder is used "with full-sequence input", so it receives all patches without masking (p.26). In linear probing ("lin"), only "a single classifier on top of frozen encoder features" is trained (p.28); in "ft", by contrast, the whole encoder is tuned end-to-end with MAE as the initialization.
- **채점 키워드**: `throw away the decoder` · `full-sequence input (no masking)` · `frozen encoder features` · `single classifier` · (`ft = end-to-end`)
- **해설**: downstream 과정 세 단계(decoder 버림 → mask 없이 전체 patch → lin은 encoder 고정 + classifier 하나만 학습)가 다 맞는 True야. False 버전이면 보통 한 단계만 바뀌어: "decoder를 계속 쓴다", "75%를 가린 채 넣는다", "lin도 encoder를 update한다". pre-training(encoder는 visible 25%만)과 섞지 마: "Pre-train sees 25% of the images only, while evaluation sees 100%" (p.31).
- **중간 유형**: 3. pipeline 순서와 방향
- **근거**: `notes/12_Masked_Autoencoders.md` 3.4, 4.1 · `exam/_parts/12_Masked_Autoencoders.md` Q6, Q19, F5, F10 · card MAE-5 · 미니 L12 Q2와 같은 사실 (decoder 버림, full sequence)

**11.** `[L08]` **Answer**: (C) — p.11–13, p.40
- **Why (EN)**: An image-level label only says that the class appears somewhere in the image. Parts, context, and multiple instances co-occur with the object (a face with a person, rails with a train, several sheep together), so a region that covers only them also explains the label, and the label alone gives no signal to prefer the whole, single object. This is why the summary calls WSOD "an ill-posed problem and ambiguous due to part/whole and co-occurrence issues".
- **오답 이유**: (A) label이 틀리는 문제는 L09 webly supervision 쪽이야: "Labels are noisy, ambiguous, and incomplete" (L09 p.44). WSOD의 image label은 맞는 label이고, 모호함은 그 label이 *어느 region*인지 안 알려 줘서 생겨 / (B) MIL은 bag(이미지) label만 알고 instance(box) label은 몰라: "only the bag label (not the instance labels) is known" (p.15) / (D) negative image는 있어: "all proposals in negative images are treated as negatives" (p.21)
- **채점 키워드**: `co-occurrence` · `part/whole (face vs person)` · `context (rail vs train)` · `multiple instances (sheep)` · `image label cannot tell which region` · `ill-posed`
- **해설**: L08의 출발점("왜 어려운가")을 묻는 문제야. p.11–13은 "What is a person / a train / a sheep?" 질문으로 parts vs object, context vs object, multiple vs single instance를 보여 주고, p.40 summary 첫 줄이 "WSOD is an ill-posed problem and ambiguous due to part/whole and co-occurence issues"(슬라이드 철자 그대로)야. 뒤 방법들은 이 모호함을 하나씩 다뤄: WSDDN은 discriminative part만 잡는 약점이 남고 (p.35), PCL은 한 이미지의 여러 instance를 cluster로 따로 써 (p.37).
- **중간 유형**: 4. 부품의 목적 (변형: "Why is X hard?")
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 2.2 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A · 미니 L08엔 없는 사실

**12.** `[L09]` **Answer**: (D) — p.31
- **Why (EN)**: The CAM seeds cover only small, highly confident regions, so the predictions need a push to cover the entire object. The expansion loss pools the pixel predictions with GWRP into image-level scores and compares them with the image-level labels, which encourages the predictions to expand beyond the seeds.
- **오답 이유**: (A) seeding loss의 역할이야 ("Use CAM as reliable foreground seeds", "Preserve highly confident object regions") / (B) constrain-to-boundary loss의 역할이야 ("Refine predictions using CRF") / (C) p.29의 다른 처방 "Increase top layers resolution"이야. SEC의 loss가 아니야
- **채점 키워드**: `expand beyond the seeds` · `image-level labels` · `GWRP` · `cover the entire object`
- **해설**: p.31 "2. Expansion Loss: Encourage predictions to expand beyond the seeds. Use image-level labels via Global Weighted Rank Pooling (GWRP)", 박스 "Expand: Grow seeds to cover the entire object using image-level supervision." p.30 그림도 Segmentation CNN 출력 → Global Weighted Rank-Pooling → Expansion Loss(태그 Person, Cow)야. (A)·(B)는 같은 SEC의 다른 두 loss 역할이라 참인 문장이지만 질문의 답이 아니야. (C)는 같은 "Good, but not good enough" 시리즈에 나온 처방이라 그럴듯해. Why 첫 문장("seed만으로는 작다")은 슬라이드 문제 제기에서 이어지는 해석이야.
- **중간 유형**: 4. 부품의 목적
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 2.6 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "SEC", E "Expansion loss + GWRP (SEC)", F "SEC"

**13.** `[L10]` **Answer**: (A) — p.29
- **Why (EN)**: The first term is the entropy of the mean prediction $\bar p(y|x)$, the average of all T sampled predictions ("How uncertain is the average of all models?"), not the entropy of one model. In Case 2 each model is individually confident (low entropy), but they disagree, so the mean prediction is spread out and the first term is high (p.31).
- **오답 이유**: (B) p.29 첫 문장 그대로라 맞아 / (C) 둘째 항 $\frac1T\sum_{t=1}^{T}\mathcal H[p_t(y|x)]$ = "Mean entropy of predictions", "How uncertain is each model individually?" (p.29)라 맞아 / (D) MC Dropout은 "Single network", "multiple stochastic forward passes with different dropout masks" (p.27)이고, DBAL은 이걸로 BALD를 추정해 (p.28)라 맞아
- **채점 키워드**: `entropy of the mean prediction` · `average of the T predictions` · `not a single model` · `Case 2: each Low, average High`
- **해설**: **모델 하나의 entropy**와 **BALD 첫 항**을 섞는 헷갈림을 그대로 오답 (A)로 만들었어. p.31 그림을 보면 Model 1·2·T 아래는 각각 "Entropy: Low"(모델 하나의 entropy)인데, "Average prediction (mean over models)" 아래는 "Entropy: High"(BALD 첫 항)야. 그래서 BALD ≈ High − Low = Large. 둘째 항은 모델 하나하나의 entropy를 **평균** 낸 거야 (C). 모델 하나의 entropy는 p.13 Entropy Sampling 쪽이야.
- **중간 유형**: 4. 부품의 목적 (BALD 두 항이 각각 무엇을 재나, "Which is NOT" 형)
- **근거**: `notes/10_Active_Learning_I.md` 3.5 (두 항의 뜻, Case 2, 차이 표) · `exam/_parts/10_Active_Learning_I.md` A "BALD acquisition function", E "First / Second BALD term" · `exam/pseudocode_final.md` AL-4

**14.** `[L11]` **Answer**: (B) — p.6–7
- **Why (EN)**: Drawing w directly from q(w|θ) is a random operation, so gradients cannot pass through it. The reparameterization trick puts all the randomness into the parameter-free noise ε, so w becomes a deterministic function of μ and ρ, and the gradients of the loss with respect to μ and ρ can be computed and used to update θ by backprop ("Sample weights during optimization (reparameterization trick)", p.6).
- **오답 이유**: (C) σ ≥ 0을 보장하는 건 softplus σ = log(1+exp ρ)야 (p.7 "To ensure non-negativity"). 참인 문장이지만, ε를 따로 뽑는 이유가 아니라 다른 부품(σ를 쓰는 방식)의 목적이야 / (A) non-negative가 되는 건 표준편차 σ지 weight w가 아니야. w = μ + σ∘ε는 음수도 돼 / (D) objective의 KL[q(w|θ)‖p(w)] 항의 역할이야 (p.6)
- **채점 키워드**: `randomness moved into ε (no parameters)` · `w = deterministic function of μ, ρ` · `gradients flow through the sampling step` · `update μ and ρ by backprop`
- **해설**: 부품의 목적 유형이야. 네 보기 다 BBB(Bayes by Backprop)에 대한 말이라, 질문이 가리키는 게 **샘플링을 ε로 옮긴 것**인지 **softplus**인지 **KL 항**인지 구분해야 해. (슬라이드 밖 비유) RL의 SAC가 action을 `rsample()`로 뽑는 것과 같은 이유야: 샘플링을 거쳐서도 gradient가 policy parameter까지 흐르게 하려고. log(1+exp ρ)라는 함수 이름은 softplus야. (슬라이드엔 trick 이름(p.6)과 'gradient w.r.t. μ and ρ'(p.7 step 5)까지만 있고, '샘플링을 거치면 gradient가 못 흘러서 ε로 옮긴다'는 이유는 노트 1.3 보충이야)
- **중간 유형**: 4. 부품의 목적
- **근거**: `notes/11_Active_Learning_II.md` 1.3 "왜 softplus야?" · 시험 함정 · `exam/_parts/11_Active_Learning_II.md` Q4 · E(σ = log(1+exp ρ) 행) · `exam/pseudocode_final.md` AL-7

**15.** `[L12]` **Answer**: (C) — p.25
- **Why (EN)**: MAE puts a large encoder on the visible tokens only and a small decoder on all tokens. With a 75% mask ratio, the expensive encoder sees only about a quarter of the patches, so the design is "very efficient when coupled with high mask ratio (75%)"; the small decoder is used only during pre-training and is thrown away afterwards (p.26).
- **오답 이유**: (A) p.6 Contrastive / Siamese 쪽이야. MAE는 두 view를 비교하지 않고 한 이미지를 복원해 / (B) BERT 방식이야 (p.24 encoder-only). MAE encoder에 [M]을 넣으면 오히려 나빠지고 계산도 늘어 (p.31) / (D) p.26 "just throw away the decoder". downstream은 encoder만 써
- **채점 키워드**: `large encoder on visible tokens only` · `small decoder on all tokens (incl. mask tokens)` · `high mask ratio (75%)` · `efficient` · (`decoder thrown away after pre-training`)
- **해설**: L12의 core idea "BERT-unlike: Encoder-Decoder"(p.25)를 묻는 '설계의 목적' 유형이야. 중간의 "SimCLR g의 역할은?"처럼 '왜 이렇게 생겼나'를 영어로 설명할 수 있어야 해. p.25의 "Projection layer to connect the two"는 이 설계에서 큰 encoder와 작은 decoder를 잇는 부품이야. 미니 L12 Q3(encoder에 [M])·Q4(같은 p.25 문장의 T/F)와 사실이 겹쳐.
- **중간 유형**: 4. 부품의 목적 (설계의 목적)
- **근거**: `notes/12_Masked_Autoencoders.md` 3.3 · `exam/_parts/12_Masked_Autoencoders.md` E · card MAE-2·MAE-3

**16.** `[L08·PC]` **Answer**: `sum` — p.36
- **Process (EN)**: This is the two-stream head of WSDDN. The classification stream takes a softmax over classes (dim=1), and the localization stream takes a softmax over proposals (dim=0), so it compares regions for each class; their element-wise product gives proposal scores. The blank is `sum`: summing the proposal scores over all proposals gives one image-level score per class, so the network is trained end to end with binary cross-entropy against image-level labels only, without any bounding boxes.
- **채점 키워드**: `sum over proposals` · `image-level scores` · `image-level labels (no boxes)` · `softmax over classes × softmax over proposals` · `end-to-end`
- **해설**: p.36 그림의 "Element-wise product → Proposal scores → Sum over proposals → Image scores" 줄이야. 이 합 덕분에 box 없이 image label만으로 학습돼 (p.34 "First end-to-end WSOD method"). `s_det`는 class마다 proposal 방향 합이 1이라서 `y`는 `s_cls`의 가중 평균이 되고 (0, 1) 안에 들어와 (test). `mean`을 넣으면 `y` ≤ 1/R이라 있는 class도 1에 못 가고, `max`는 이 코드 모양에선 (values, indices) tuple이 나와 에러가 나 (test). loss 종류(class별 binary cross-entropy)는 슬라이드가 아니라 논문에서 왔고 코드에 주어져 있어.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각 (+ 1. target은 어디서 오나)
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 4.1 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "WSDDN", F8, F "WSDDN" · `exam/pseudocode_final.md` WS-2 (빈칸을 `softmax(dim=0)`에서 `sum`으로 옮김) · `exam/_mock_final/parts/test_L08.py`

**17.** `[L09·PC]` **Answer**: `mean` (부분 점수: `sum` = global sum pooling이라 CAM 모양은 같지만 슬라이드 설계는 GAP. `avg`/`average`처럼 GAP를 뜻한 답도 인정) — p.24
- **Process (EN)**: This is CAM. The classifier is trained with image-level labels only: the last conv feature maps are global-average-pooled (GAP, the blank `mean`) and scored by a linear layer, which is the 1×1 convolution of p.24. Because GAP and the linear layer are both linear, the CAM of class c is just the weighted sum of the feature maps with the fc weights of class c, so it needs no separate gradient calculation. The map is scaled to 0..1 and later thresholded: high values become foreground seeds and low values become background (p.27).
- **채점 키워드**: `GAP (global average pooling)` · `image-level labels` · `weighted sum of feature maps with class weights` · `no separate gradient calculation` · `one map per class`
- **해설**: p.24 "Step 1) eliminate the FC layer / Step 2) add GAP (Global Average Pooling) / Step 3) add a 1×1 convolution that performs a linear combination of the features", 그림 "Spatial average pooling" → "1x1 Conv layer N+1". p.25 그림 $w_1 * \text{map}_1 + w_2 * \text{map}_2 + \dots + w_n * \text{map}_n$ = Class Activation Map, "activation maps can be obtained directly without the need for separate gradient calculations". p.27 M1 Global Average Pooling → M2 Weighted Averaging. 코드의 `fc`는 pooling 뒤에 붙은 1×1 conv야 (pooled vector에선 1×1 conv = linear layer). 빈칸은 GAP야. `sum`은 global sum pooling이야. score = CAM의 합 + bias라서 CAM 자체는 똑같이 나와 (0..1로 정규화하면 `mean`과 완전히 같아). 그래도 슬라이드 설계는 "Global Average Pooling"(p.24)이라 정답은 `mean`이고, `sum`은 부분 점수야. `amax`(global max pooling)는 score가 가장 센 위치 한 곳에서만 나와서, map의 나머지 위치는 score와 상관이 없어져 (CAM 설계와 달라).
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각
- **근거**: `exam/pseudocode_final.md` WS-9 (미니 모의고사는 `fc.weight` 빈칸 + resize·threshold 줄까지. 여기선 GAP 줄을 비우고 `no_grad` 블록까지만) · `exam/_mock_final/parts/test_L09.py` · `notes/09_Weakly_Supervised_Learning_II.md` 2.3

**18.** `[L10·PC]` **Answer**: `max` — p.11
- **Process (EN)**: This code runs the active learning loop with least-confidence sampling. In each round, the current model predicts $P(y|x)$ on the unlabeled pool without labels or gradients, and the blank `max` takes the top-1 probability $P(\hat y|x)$, so $U(x)=1-P(\hat y|x)$ is high when the model is least confident. The b samples with the highest U are labeled by a human annotator (oracle) and moved from the pool to the labeled set, the model is retrained on the labeled set, and this repeats until the labeling budget B is used up.
- **채점 키워드**: `least confidence` · `top-1 probability P(ŷ|x)` · `lower confidence → higher priority` · `top-b query` · `human annotation (oracle)` · `retrain on the labeled set` · `labeling budget B`
- **해설**: p.11 $\hat y=\arg\max_y P(y|x)$, $U(x)=1-P(\hat y|x)$, "Uses only the highest predicted probability", "Lower confidence → Higher priority" → 1등 확률을 꺼내는 게 `max`야. 이걸 p.5 Workflow(Select → Human annotation → Retrain → Repeat)와 p.6 표기($B$ = "Labeling budget (the maximum number of samples to label)", $b$ = "Batch size")로 감쌌어. `min`을 넣으면 class가 2개일 때 $1-\min_y P = \max_y P$라서 **가장 확신하는** sample(decision boundary에서 먼 것)을 골라 (테스트로 확인). 점수 줄엔 label이 안 쓰이고, `y`는 고른 index(`labeled`)에서만 읽혀 (테스트로 확인). 처음 `model`은 작은 초기 labeled set으로 학습돼 있다고 가정했어.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각 (+ 1. label은 누가 만드나)
- **근거**: `exam/pseudocode_final.md` AL-1 (loop) + AL-2 (LC 줄)을 합친 조각. 카드 빈칸(`b`)·미니 모의고사 빈칸(AL-2 `False`, AL-4 `train`)과 다른 빈칸 · `notes/10_Active_Learning_I.md` 1.2, 1.3, 2.1.2 · `exam/_mock_final/parts/test_L10.py`

**19.** `[L11·PC]` **Answer**: `zeros_like` — p.18
- **Process (EN)**: This is VAAL's discriminator update and sample selection. The same β-VAE encoder maps labeled and unlabeled images into one latent space, and the discriminator D is trained with binary cross-entropy to output 1 for labeled latents and 0 for unlabeled ones; the target is set membership, not a class label, and z is detached so only D is updated. At selection time, the b pool samples with the lowest D score, the ones D still classifies as unlabeled, are the least represented by the labeled set, so they are sent to the oracle for annotation. The blank is `zeros_like`, the target 0 for unlabeled latents in L_D = −E[log D(z^l)] − E[log(1 − D(z^u))].
- **채점 키워드**: `VAAL` · `shared latent space (β-VAE)` · `D: labeled 1 / unlabeled 0` · `lowest D score = classified as unlabeled = poorly represented` · `oracle`
- **해설**: VAAL ②–③ (p.18–19)이야. 빈칸은 L_D에서 unlabeled 쪽 target 0, 식의 log(1 − D(z^u)) 자리야. D의 target은 사람이 단 class label이 아니라 "어느 set에서 왔나"야. 고르는 방향(`largest=False`, D score 낮은 쪽, p.19 "Samples classified as unlabeled are poorly represented")도 설명에 꼭 써. `ones_like`를 넣으면 D가 둘을 구분할 이유가 없어져서 점수가 의미를 잃어 (테스트로 확인). `detach`·`opt_D`로 D만 update하는 건 GAN식 구현 디테일(슬라이드 밖)이고, VAE가 D를 속이는 adversarial loss(둘 다 1로 보이게, p.17)는 이 조각에 없어.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각 (+ 1. target은 누가 만드나)
- **근거**: `exam/pseudocode_final.md` AL-11 변형 (미니 모의고사엔 없음) · `exam/_mock_final/parts/test_L11.py` (실전 코드) · `notes/11_Active_Learning_II.md` 3.2 · `exam/_parts/11_Active_Learning_II.md` F8 · F9

**20.** `[L12·PC]` **Answer**: `x_vis` — p.10, p.25
- **Process (EN)**: This code implements one pre-training step of MAE. The image is cut into patch tokens, 75% of them are randomly removed, and only the visible 25% (the blank, `x_vis`) go through the large encoder, so the encoder never sees the masked patches or any mask token. The small decoder then adds mask tokens and predicts the pixels of every patch; the target is the original pixels of the same image (no human label), and the squared error is averaged over the removed patches only. One backward pass then trains the encoder and the decoder together.
- **채점 키워드**: `random masking (75%)` · `encoder on visible tokens only` · `mask tokens added before the decoder` · `target = original pixels, no label` · `loss on removed patches only`
- **해설**: 빈칸은 encoder의 입력이야. p.10 "Encode visible patches", p.25 "Large encoder on visible tokens". `x`(전체 L개)를 넣으면 지운 patch의 pixel이 encoder로 새어 들어가서 문제가 '베끼기'가 되고, encoder가 처리하는 token도 4배가 돼 (test 확인). 전체 sequence는 **downstream** 때의 입력이야 (p.26, 실전 10과 대비). 마지막 줄의 "가린 patch에서만 loss"는 논문 보충이라 빈칸으로 안 냈어. 설명엔 써 두면 좋아. 미니 모의고사는 같은 흐름에서 `0.75`(MAE-1)와 `mask`(MAE-4)를 빈칸으로 썼어.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각 (+ 3. pipeline 순서와 방향)
- **근거**: card MAE-1–MAE-4 (빈칸 요소는 MAE-2와 같고, 조각 범위는 masking → loss 전체) · `exam/_parts/12_Masked_Autoencoders.md` F7–F9 · `notes/12_Masked_Autoencoders.md` 2.1–2.4, 3.3 · `exam/_mock_final/parts/test_L12.py` (실전 코드)

</details>

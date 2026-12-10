# 기말 연습 모의고사 — L08–L12 (워밍업, 쉬운 판)

> **실전 전에 먼저 푸는 판이야.** 형식은 실전과 같아: 20문제 = **T/F 10 + MCQ 5 + 코드 5** (중간 실제 비율).
> 실전보다 쉬운 점:
> - T/F·MCQ가 **사실 하나**만 물어. 문장도 슬라이드 정의에 가까워.
> - 코드엔 **word bank(보기 3개)**와 **설명 문장 틀**이 있어. 빈칸 몇 개만 채우면 설명이 완성돼.
> - 문제마다 **힌트**가 접혀 있어. 먼저 그냥 풀어 보고, 막히면 열어.
>
> **답은 영어로 직접 써.** 실전 연습이니까 쉬워도 이유까지 써.
> - T/F True: `True. [Method] [does X] because [mechanism].`
> - T/F False: `False. [Method] does not [X]; instead, it [Y].` + 고친 문장
> - 헷갈리면 `False?`처럼 `?`를 붙여. 맞아도 `?` 붙은 문제는 다시 봐.
>
> **채점**: 맨 아래 정답의 `채점 키워드`가 내 답에 들어갔나로 봐. ○ 키워드 다 들어감 / △ 고른 건 맞는데 이유가 빠짐 / ✗. 답을 적어 주면 Claude가 같은 기준으로 채점해 줄게.
> 다 풀면 → **`exam/mock_quiz_final_real.md`** (실전, 중간 수준).
> 출처: 강의마다 Opus 작성자가 슬라이드로 확인해 새로 쓰고, 다른 Opus가 정답을 가린 채 먼저 푼 뒤 대조·검수함. 코드는 torch dummy tensor로 실행 확인 (`exam/_mock_final/parts/test_LNN.py`) (2026-12-03). 그다음 다른 Opus가 두 판 전체의 난이도를 따로 보고 문항 넷을 바꿨어. 페이지 번호는 `lectures/NN_*.pdf` 기준.

---

### 1. [T/F] `[L08]` 맞
In weak supervision, the annotation used at train time is of a lower degree (or cheaper) than the output required at test time.

<details><summary>힌트</summary>

train 때 받는 label과 test 때 내야 하는 출력 중 어느 쪽이 더 '싼' 정보인지 떠올려.

</details>

> T/F: T
>
> Why: As it the purpose of weak supervision. 저렴한 레이블을 사용해서 고품질의 레이블 출력을 만드는게 목적.
>
> Corrected (False일 때):

### 2. [T/F] `[L08]` 틀
WSDDN tends to detect the whole object extent rather than discriminative parts.

<details><summary>힌트</summary>

WSDDN은 image label만으로 학습해. 그러면 box가 물체의 어떤 영역에 잡히기 쉬운지 떠올려 (p.35 결과 그림).

</details>

> T/F: T
>
> Why: CAM is discriminative part만, WSDDN는 이걸 극복, 
>
> Corrected (False일 때):

틀림

> T/F: F
>
> Why: WSDDN는 처음으로 엔드 투 엔드로 하는 것. class 점수와 region 점수를 매겨 곱하는거. 그리고 다 더해서 image label로 학습하는거임. 8장의 핵심 메서드. 물론 9장의 CAM 처럼 latent를 활용하기 전. 


### 3. [T/F] `[L09]` 맞
Hints are what we believe to be true independent of any particular image sample, such as object size, location, or shape.

<details><summary>힌트</summary>

p.5 "two sources of information"의 두 이름과 두 정의를 짝지어 봐. 크기·위치·모양은 p.6–17 예시 슬라이드 중 어느 제목 아래 있었지?

</details>

> T/F: F
>
> Why: 아님, 해당 예시는 prior의 것
>
> Corrected (False일 때):

### 4. [T/F] `[L09]` 맞
Masks obtained from CAMs have two problems: they are not sharp, and they focus on the discriminative area only.

<details><summary>힌트</summary>

p.28 "Good, but not good enough"에서 CAM으로 만든 mask의 한계로 무엇을 꼽았지? 뒤 슬라이드의 방법들(SEC, Hide-and-Seek …)이 각각 무엇을 고치려고 나왔는지 떠올려 봐.

</details>

> T/F: T
>
> Why: 맞자, 그게 CAM의 단점이고, 이후에 9장에서 이를 극복하려는 많은 이론들이 나온다.

 sharp하지 않은 이유는 일단 이미지 끝단의 피쳐를 사용하기에 경계 정보가 많이 흐려진 상태고, 이미지에서 객체를 인식하기 위해 사실 물체 전체를 인식할 필요가 없어서 그렇게 학습했기 때문.

### 5. [T/F] `[L10]` 맞
Entropy sampling uses the whole predicted probability distribution over all classes, and samples with higher entropy are treated as more uncertain.

<details><summary>힌트</summary>

least confidence · margin · entropy가 softmax 출력에서 각각 확률을 '몇 개'씩 보는지 떠올려.

</details>

> T/F: T
>
> Why: 맞다, 엔트로피가 높으면 불확실성이 더 높다.
>
> Corrected (False일 때):

### 6. [T/F] `[L10]` 맞
Between aleatoric and epistemic uncertainty, active learning mainly targets aleatoric uncertainty.

<details><summary>힌트</summary>

label을 더 모으면 줄어드는 uncertainty는 둘 중 어느 쪽이었지?

</details>

> T/F: F
>
> Corrected (False일 때): 아니다, 주로 epistemic을 노린다. Aleatoric은 주로 노이즈와 같은 데이터 고유의 문제라 active learning으로 해결하는 문제는 아니다.

### 7. [T/F] `[L11]` 맞
Bayes by Backprop learns a single deterministic value for each network weight.

<details><summary>힌트</summary>

p.5 그림의 왼쪽(classical backpropagation)과 오른쪽(Bayes by Backprop) 화살표에 각각 뭐가 붙어 있었는지, 그리고 θ = (μ, σ)에 σ가 왜 있는지 떠올려 봐.

</details>

> T/F: F
>
> Why: 분포로 배움


### 8. [T/F] `[L11]` 틀
MAL extends VAAL by adding uncertainty: it queries samples that are both underrepresented in the labeled set and uncertain for the classifier.

<details><summary>힌트</summary>

VAAL은 고를 때 기준 하나(labeled set이 이 sample을 덮었나)만 봤어. MAL은 고를 때 classifier C의 출력도 같이 봐. C의 출력은 무엇을 재지?

</details>

> T/F: ???
>

> T/F: True
>
> Why: ㅇㅇㅇ VAAL이 VAE 사용해서 이 데이터 가장 다른 데이터를 고르는건데, MAL이 여기서 불확실성까지 추가해서 보강함. Both 쓰는거임



### 9. [T/F] `[L12]`
In MAE, using a Vision Transformer that splits an image into non-overlapping patch tokens is a "BERT-like" part of the design.

<details><summary>힌트</summary>

MAE가 BERT와 '같은' 점 하나와 '다른' 점 둘을 슬라이드 제목(p.21, 23, 24)으로 나눠 봐.

</details>

> T/F: T
>
> Why: BERT 구조가 이렇게 생겼다.
>
> Corrected (False일 때):

### 10. [T/F] `[L12]`
MAE randomly masks about 15% of the image patches during pre-training.

<details><summary>힌트</summary>

p.23에는 BERT와 MAE의 mask ratio가 나란히 있었어. 15%가 둘 중 어느 쪽 숫자였는지 떠올려 봐.

</details>

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 11. [MCQ] `[L08]`
Which of the following describes the weakly semi-supervised setting?  
(A) Some training images have bounding boxes, and the rest have only image-level labels.  
(B) Some training images have bounding boxes, and the rest have no labels at all.  
(C) Every training image has only image-level labels, and no image has a bounding box.  
(D) A pretext task learns representations without labels, and the pre-trained weights are transferred to a downstream task.

<details><summary>힌트</summary>

semi-supervised와 weakly semi-supervised는 '나머지 이미지'에 무엇이 붙어 있느냐로 갈려.

</details>

> Answer:
>
> Why:

### 12. [MCQ] `[L09]`
What does Hide-and-Seek do during training?  
(A) It computes the gradient of the class score with respect to the input pixels.  
(B) It refines the predicted masks with a CRF so that they align with image boundaries.  
(C) It randomly hides image patches, so the classifier must also learn from the remaining visible object parts.  
(D) It asks an oracle to label the most uncertain unlabeled images.

<details><summary>힌트</summary>

이름이 '숨바꼭질'이야. 학습 이미지에서 무엇을 숨기고, 숨길 자리는 어떻게 정하는지 떠올려 봐.

</details>

> Answer:
>
> Why:

### 13. [MCQ] `[L10]`
Which of the following describes MC Dropout?  
(A) Train N networks independently from scratch and combine their predictions by averaging or voting.  
(B) Keep dropout active at inference and run multiple stochastic forward passes through one network, so that different dropout masks act like different models.  
(C) Share one feature extractor and attach multiple prediction heads as lightweight ensemble members.  
(D) Save multiple checkpoints from one training run with a cyclic learning rate, and use them as ensemble members.

<details><summary>힌트</summary>

이름을 쪼개 봐. Dropout을 학습 때만이 아니라 언제도 켜 두지? 'MC'(Monte Carlo)는 무엇을 여러 번 한다는 뜻이지? (p.27)

</details>

> Answer:
>
> Why:

### 14. [MCQ] `[L11]`
On the "Design Principles" slide, which question describes **Learning Impact**?  
(A) Which samples is the model least confident about?  
(B) Which samples best cover the unlabeled distribution?  
(C) Which samples are most similar to the current labeled set?  
(D) Which samples will improve the model the most?

<details><summary>힌트</summary>

p.32의 세 원칙(Uncertainty · Representativeness · Learning Impact)을 질문 하나씩과 짝지어 봐. 이름 그대로 읽으면 돼: 'impact'는 무엇에 대한 영향일까?

</details>

> Answer:
>
> Why:

### 15. [MCQ] `[L12]`
The slides split self-supervised learning into two families. Which of the following describes MAE?  
(A) A contrastive / Siamese method: two augmented views of the same image pass through weight-sharing encoders, and their outputs are made similar.  
(B) A weakly-supervised method: it localizes objects in an image using only image-level labels.  
(C) A reconstructive / auto-encoding method: it hides random image patches, and an encoder and a decoder reconstruct the original image.  
(D) An active learning method: it selects the most informative images for a human oracle to label.

<details><summary>힌트</summary>

p.6 위아래 두 도식을 떠올려 봐: 두 view를 서로 비교하나, 입력을 다시 그려 내나?

</details>

> Answer:
>
> Why:

### 16. [Code] `[L08·PC]`
Fill in the blank with one word from the word bank, then complete the explanation.
```python
def bag_score(s):                       # s: scores A(x_b) of all proposals in one image
    return torch.______(s, dim=0)
s_pos = A(feats_pos).squeeze(1)         # positive image
s_neg = A(feats_neg).squeeze(1)         # negative image
loss = F.relu(delta - bag_score(s_pos)) + F.relu(delta + bag_score(s_neg))
loss.backward()                         # re-train
```
Word bank: `logsumexp` · `amax` · `mean`
Explain: This code re-trains the appearance model A for MIL. The bag score is a ____ of the hard max, so ____ high-scoring proposals share the gradient instead of a single one. The hinge loss pushes the positive image's bag score above delta and the negative image's bag score below ____, which makes training less sensitive to ____.

<details><summary>힌트</summary>

MIL re-train에서 hard max 하나에 다 걸지 않고 '여러 proposal에 나눠 거는(hedge your bets)' 식을 떠올려.

</details>

> Blank:
>
> Explain (문장 틀 완성):

### 17. [Code] `[L09·PC]`
Fill in the blank with one word from the word bank, then complete the explanation.
```python
for t in range(T):                         # T = 3 steps in the p.39 figure
    net = train_classifier(x, labels)      # retrain on the current (erased) image
    heat = cam(net, x, c)                  # H_t: [H, W] heatmap in 0..1
    F_t = ______ > tau                     # F_t: region to erase
    mined |= F_t                           # accumulate the mined object region
    x[:, F_t] = mean_pixel                 # erase it: I_{t+1}
```
Word bank: `heat` · `1 - heat` · `torch.rand_like(heat)`
Explain: This code implements ____ for weakly supervised segmentation. At every step the classifier is retrained with only the ____ label as its target, the erased region F_t is the ____ region of its current heatmap, and so the next classifier must discover ____ parts of the object.

<details><summary>힌트</summary>

p.39 그림의 흐름 $H_t$ → threshold → $F_t$ → $I_t \ominus F_t = I_{t+1}$을 따라가 봐. 분류기가 지금 가장 의존하는 부분은 heatmap에서 어떻게 보일까?

</details>

> Blank:
>
> Explain (문장 틀 완성):

### 18. [Code] `[L10·PC]`
Fill in the blank with one word from the word bank, then complete the explanation.
```python
P = torch.stack([m(x_u).softmax(dim=1) for m in committee])  # [C, N, K]: each member predicts independently
votes = F.one_hot(P.______(dim=2), K).sum(dim=0)             # V(y): number of members voting for class y
U = H(votes / C)                                             # H: Shannon entropy over the last dim
pick = U.topk(b).indices                                     # b samples to send for labeling
```
Word bank: `argmax` · `argmin` · `mean`
Explain: This code computes the ____ score of query-by-committee. Each committee member casts one ____ for its predicted class, and the samples with the ____ disagreement among the members are sent to a ____ for labeling.

<details><summary>힌트</summary>

p.14 그림에서 committee의 예측을 class마다 어떻게 세었는지 떠올려. member의 확률 분포 전체를 썼나?

</details>

> Blank:
>
> Explain (문장 틀 완성):

### 19. [Code] `[L11·PC]`
Fill in the blank with one word from the word bank, then complete the explanation.
```python
model.eval(); loss_net.eval()
with torch.no_grad():
    logits, feats = model(x_u, return_features=True)   # logits: target prediction, feats: features from the backbone
    l_hat = loss_net(______).squeeze(1)                 # one predicted value per unlabeled sample
pick = unlabeled[l_hat.topk(K).indices]                 # query labels for these K samples
```
Word bank: `feats` · `logits` · `x_u`
Explain: This code is the ____ step of Learning Loss for Active Learning. The lightweight loss prediction module reads the backbone's ____ and predicts each unlabeled sample's ____, so no label is needed. The K samples with the ____ predicted loss are queried.

<details><summary>힌트</summary>

p.11 그림에서 Model 박스 **아래**에 붙은 작은 상자가 Model의 어디에서 입력을 받는지 떠올려 봐.

</details>

> Blank:
>
> Explain (문장 틀 완성):

### 20. [Code] `[L12·PC]`
Fill in the blank with one word from the word bank, then complete the explanation.
```python
target = patchify(imgs)                        # (N, L, p*p*3): original pixels, one row per patch
mean = target.mean(dim=-1, keepdim=True)       # one value per patch
std = target.std(dim=-1, keepdim=True)         # one value per patch
target = (target - ______) / (std + 1e-6)      # normalize each patch on its own
loss = ((pred - target) ** 2).mean(dim=-1)     # squared error of each patch -> (N, L)
```
Word bank: `mean` · `std` · `pred`
Explain: This code builds the ____ that the decoder's prediction is compared with. It is normalized per ____ (not over the whole image), so every patch ends up with mean ____ and standard deviation ____.

<details><summary>힌트</summary>

p.32에서 'pixels with normalization' target이 patch마다 무엇을 빼고 무엇으로 나누는지 떠올려 봐.

</details>

> Blank:
>
> Explain (문장 틀 완성):

---

<details>
<summary><b>정답 · 모범 답안 · 채점 키워드</b> (다 쓴 뒤에 열어)</summary>

**1.** `[L08]` **Answer**: True — p.4
- **Why (EN)**: True. This is the slide's definition of weak supervision: the label given during training is weaker than what the model must output at test time. For example, a WSOD detector is trained with image-level labels but must output bounding boxes.
- **채점 키워드**: `train time` · `test time` · `lower degree (cheaper) annotation` · `image label → box`
- **해설**: p.4 정의 "Lower degree (or cheaper) annotation at train time than the required output at test time" 그대로야. 흔한 함정은 train ↔ test를 뒤집는 건데, 이 문장은 원래 순서라 True. 예시(image label로 학습 → box 출력)는 p.4 그림의 annotation 단계(image label → point → box → pixel)와 강의 전체 설정에서 온 거야.
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기 (정의 문장 그대로라 True)
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 1.1 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "Weak supervision", Q1 (train/test를 뒤집은 False판), F1

**2.** `[L08]` **Answer**: False — p.35
- **Why (EN)**: False. WSDDN detects discriminative parts rather than the whole object extent, for example only a person's face or a cat's head. It is trained only with image-level labels, so the most class-revealing part is enough to give a high image score.
- **Corrected (EN)**: WSDDN tends to detect discriminative parts rather than the whole object extent.
- **채점 키워드**: `discriminative parts` · `not the whole object extent` · `image-level labels only`
- **해설**: p.35 "(-) Detects discriminative parts rather than whole object extent"의 앞뒤를 뒤집은 함정이야 (바뀐 곳은 "A rather than B"의 순서 한 군데). 얼굴·고양이 머리 예는 p.35 그림. "image label만으로 학습해서"라는 이유 문장은 슬라이드 원문이 아니라 해석이야. 이 약점을 정면으로 다룬 게 Ren et al.의 ConcreteDropBlock (p.38).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 4.1 "결과와 한계 (p.35)" · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "WSDDN", Q15 (True판)

**3.** `[L09]` **Answer**: False — p.5
- **Why (EN)**: False. This is the definition of priors, not hints. Hints are the indirect supervision received for each image, such as an image label or a scribble, while object size, location, and shape are listed as priors (p.6).
- **Corrected (EN)**: Priors are what we believe to be true independent of any particular image sample, such as object size, location, or shape.
- **채점 키워드**: `priors` · `independent of any particular image sample` · `hints = indirect supervision received for each image`
- **해설**: p.5 "Priors: what do I believe to be true independent of any particular image sample", "Hints: indirect supervision received for each image". 주어 "Priors"만 "Hints"로 바꾼 함정이야. 예시 "Size, Location, Shape"는 p.6 Priors 슬라이드 제목 그대로야. hint 예시는 image label, caption, click, box, extreme points, scribbles, eye gaze (p.11–17).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 1.2–1.3 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "Two sources of information", B "Prior vs hint", C Q1 (두 정의를 다 뒤바꾼 판)

**4.** `[L09]` **Answer**: True — p.28
- **Why (EN)**: True. The CAM comes from the small and coarse last feature map, so the resulting masks have poor object boundaries; and the classifier only needs the most discriminative part of an object to recognize the class, so the rest of the object is not activated. The following slides fix these two problems: sharper boundaries (p.29–36) and covering the whole object (p.37–41).
- **채점 키워드**: `not sharp (coarse, poor boundaries)` · `discriminative area only` · `classification needs only the discriminative part`
- **해설**: p.28 "1. Resulting masks are not sharp", "2. Focused on discriminative area only" 그대로라 True야. p.31은 같은 문제를 "Activation maps are small and coarse", "Focus only on discriminative regions", "Poor object boundaries"로 풀어 써. 문제 1 = 경계(boundary), 문제 2 = 범위(extent)로 기억해 두면 뒤 방법들의 자리가 정리돼: 1번 화살표 = resolution · SEC · saliency(transfer learning) · equivariance(SEAM = Self-supervised Equivariant Attention Mechanism, 슬라이드엔 이름 없이 "Enforce equivariance") (p.29–36), 2번 화살표 = Hide-and-Seek · adversarial erasing (p.37–41).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기 (슬라이드 문장 그대로라 True, 이유 쓰기 연습)
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 2.5 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "CAM's two problems", B "Not sharp vs discriminative only"

**5.** `[L10]` **Answer**: True — p.13
- **Why (EN)**: True. The entropy score $U(x)=-\sum_y P(y|x)\log P(y|x)$ sums over every class, so it uses the entire probability distribution, not just the top one or two probabilities. The more evenly the probability is spread, the higher the entropy, and higher entropy means higher uncertainty, so those samples are labeled first.
- **채점 키워드**: `entire probability distribution` · `all classes` · `higher entropy → higher uncertainty`
- **해설**: p.13 "Uses the entire probability distribution", "Higher entropy → Higher uncertainty"를 풀어 쓴 True 문장이야. 여기 entropy는 **모델 하나**의 softmax 출력 $P(y|x)$ 하나에 대한 값이야. 비교 대상: LC는 top-1만 (p.11), margin은 top-2만 (p.12).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기 (정의 문장 그대로라 True)
- **근거**: `notes/10_Active_Learning_I.md` 2.1.4 · `exam/_parts/10_Active_Learning_I.md` A "Entropy Sampling", Q7 (top-two로 바꾼 False판)

**6.** `[L10]` **Answer**: False — p.25
- **Why (EN)**: False. Aleatoric uncertainty is caused by data noise (sensor noise, occlusion, motion blur, intrinsic ambiguity) and cannot be reduced by collecting more data, so new labels help little. Active learning mainly targets epistemic uncertainty, which is caused by limited model knowledge and can be reduced with more labeled data.
- **Corrected (EN)**: Between aleatoric and epistemic uncertainty, active learning mainly targets epistemic uncertainty.
- **채점 키워드**: `epistemic` · `limited model knowledge` · `can be reduced with more labeled data` · `aleatoric = data noise, cannot be reduced`
- **해설**: p.25 맨 아래 굵은 문장 "Active Learning mainly targets Epistemic Uncertainty."에서 Epistemic → aleatoric 한 단어만 바꿨어. 판단 기준은 "label을 더 받으면 줄어드나"야: aleatoric "Cannot be reduced by collecting more data", epistemic "Can be reduced with more labeled data" (p.25).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기
- **근거**: `notes/10_Active_Learning_I.md` 3.1 · `exam/_parts/10_Active_Learning_I.md` A "Aleatoric vs epistemic uncertainty", F7 (4)

**7.** `[L11]` **Answer**: False — p.5
- **Why (EN)**: False. Bayes by Backprop learns a distribution over network weights, w ~ q(w|θ) with θ = (μ, σ), instead of a single deterministic weight. It can be viewed as learning the mean and variance of each weight, so it measures weight uncertainty directly.
- **Corrected (EN)**: Bayes by Backprop learns a distribution over each network weight instead of a single deterministic value.
- **채점 키워드**: `distribution over network weights` · `mean and variance (μ, σ)` · `weight uncertainty`
- **해설**: BBB 정의 문장 "Learn a distribution over network weights, instead of a single deterministic weight." (p.4–5, 두 장은 같은 슬라이드)를 뒤집었어. 바뀐 곳은 "single deterministic value" 한 군데야. weight마다 숫자 하나인 건 Figure 1 **왼쪽**(classical backpropagation)이고, BBB는 오른쪽처럼 weight마다 분포가 붙어.
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기
- **근거**: `notes/11_Active_Learning_II.md` 1.1 · `exam/_parts/11_Active_Learning_II.md` A(BBB key idea) · Q1

**8.** `[L11]` **Answer**: True — p.23
- **Why (EN)**: True. MAL keeps VAAL's representativeness criterion (the discriminator) and adds an uncertainty criterion (the classifier's entropy), so a queried sample must be both underrepresented and highly uncertain. The slide calls this "Extend VAAL by combining representativeness and uncertainty."
- **채점 키워드**: `extend VAAL` · `representativeness + uncertainty` · `both underrepresented and uncertain`
- **해설**: MAL key idea(p.23)를 거의 그대로 옮긴 True야. 이유엔 "replace"가 아니라 **extend/combine**이라는 점, 둘 중 하나가 아니라 **둘 다**라는 점을 써. p.27 "Query samples that are High entropy (uncertain) / Likely unlabeled / underrepresented"도 같은 말이야.
- **중간 유형**: 2. 방법을 정의하는 문장 (True 확인)
- **근거**: `notes/11_Active_Learning_II.md` 4.1 · `exam/_parts/11_Active_Learning_II.md` A(MAL key idea) · Q16

**9.** `[L12]` **Answer**: True — p.21
- **Why (EN)**: True. BERT is a Transformer on word tokens, and MAE also uses a Transformer (ViT) on image patch tokens, so this is the BERT-like part (slide title "BERT-like: Transformers"). ViT's "non-overlapping tokenization" makes it "easier for masked auto-encoding".
- **채점 키워드**: `BERT-like` · `Transformer (ViT)` · `non-overlapping tokenization` · `easier for masked auto-encoding`
- **해설**: p.21 제목이 "BERT-like: Transformers"야. BERT-**unlike**는 mask ratio(p.23)와 encoder-decoder(p.24–25) 두 가지야. 뒤집은 함정은 "ViT is one of the BERT-unlike design changes"(pool Q5)고, ViT 쪽 함정으로 "overlapping"·"more inductive bias"도 있어 (원문: "Non-overlapping tokenization", "Less inductive bias").
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기 (BERT-like ↔ BERT-unlike)
- **근거**: `notes/12_Masked_Autoencoders.md` 3.1 · `exam/_parts/12_Masked_Autoencoders.md` Q5, Q17

**10.** `[L12]` **Answer**: False — p.23
- **Why (EN)**: False. 15% is BERT's ratio ("BERT: 15% is enough to create a challenging task"). MAE masks a much higher ratio: "a high ratio of 75% - 80% is about optima" (p.23), and 75% is the ratio used with its encoder-decoder design (p.25).
- **Corrected (EN)**: MAE randomly masks about 75% of the image patches during pre-training.
- **채점 키워드**: `75%` · `high mask ratio` · `BERT 15%` · `challenging task`
- **해설**: 숫자 하나(15% → 75%)만 바꾼 함정이야. 15%는 BERT 쪽 숫자야. 원문은 "**about** optima"라는 hedge라서 이유에 "75% is always the best"처럼 단정하진 마 (p.30: lin 최고는 75%, ft 최고는 60%).
- **중간 유형**: 2. 방법을 정의하는 문장 뒤집기
- **근거**: `notes/12_Masked_Autoencoders.md` 3.2 · `exam/_parts/12_Masked_Autoencoders.md` Q4, F3

**11.** `[L08]` **Answer**: (A) — p.5
- **Why (EN)**: Weakly semi-supervised learning learns from a set of box-labeled images and a set of weakly labeled (image-label) images. If the rest had no labels at all, it would be plain semi-supervised learning.
- **오답 이유**: (B) semi-supervised의 정의야. 나머지가 unlabeled (p.5) / (C) 그냥 weakly supervised learning이야. box가 하나도 없어 (p.5 그림 (b)) / (D) self-supervised learning: pretext task → downstream task (p.7)
- **채점 키워드**: `bounding box + image label` · `weakly labeled images` · `semi-supervised = unlabeled`
- **해설**: p.5 두 정의의 차이는 "나머지 이미지"뿐이야. Semi: "labeled (bounding box) and unlabeled images", Weakly semi: "labeled (bounding box) and weakly labeled (image label) images". p.5 그림 (b)·(c)·(d)도 같은 차이를 보여 줘: (b)는 두 사진 다 label 글자만, (c)는 box 사진 + label 글자만 있는 사진, (d)는 box 사진 + 아무것도 없는 사진.
- **중간 유형**: 1. label·target은 누가 만드나 (어떤 label이 주어지나)
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 1.2 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "Related settings", B "Semi-supervised vs weakly semi-supervised", Q2

**12.** `[L09]` **Answer**: (C) — p.37
- **Why (EN)**: Hide-and-Seek randomly hides image patches during training. When the most discriminative patch is hidden, the classifier is forced to discover other visible object parts, so the CAM gradually covers a larger portion of the object.
- **오답 이유**: (A) gray box의 gradient saliency야 (p.21) / (B) SEC의 constrain-to-boundary loss야 (p.31) / (D) L10 active learning의 oracle query야. L09와 무관해
- **채점 키워드**: `randomly hide image patches` · `during training` · `other visible object parts` · `more complete localization maps`
- **해설**: p.37 "Solution (Hide-and-Seek): Randomly hide image patches during training. Encourage learning from the remaining visible parts. Generate more complete localization maps." 그림은 training image(W×H)를 한 변이 S인 patch들의 grid로 나누고 (그림에선 4×4칸), epoch마다 다른 patch를 무작위로 가려. CAM 문제 2(discriminative area only)를 푸는 방법이고, 숨길 곳은 **무작위**야 (adversarial erasing은 heatmap이 높은 곳을 골라 지워서 다름, p.39). ← slide cite는 "Wang et al. CVPR 2020"인데 실제 논문은 Singh & Lee, ICCV 2017이야.
- **중간 유형**: 2. 방법을 정의하는 문장 (정의·식별 MCQ)
- **근거**: `notes/09_Weakly_Supervised_Learning_II.md` 2.9 · `exam/_parts/09_Weakly_Supervised_Learning_II.md` A "Hide-and-Seek", C Q9, E "Random hiding (HaS)"

**13.** `[L10]` **Answer**: (B) — p.27
- **Why (EN)**: MC Dropout does not train multiple networks; it keeps dropout on at inference ("Instead of training multiple networks, apply dropout during inference"). Each stochastic forward pass uses a different dropout mask, which acts like a different model, so one network approximates an ensemble, and the variance of the predictions estimates epistemic uncertainty.
- **오답 이유**: (A) naïve ensemble (p.26, p.33) / (C) multi-head / split-head network (p.34) / (D) snapshot ensemble (p.34)
- **채점 키워드**: `dropout during inference` · `multiple stochastic forward passes` · `different masks ≈ different models` · `single network` · `epistemic uncertainty`
- **해설**: ensemble의 disagreement를 얻는 방법들을 "member를 어떻게 만드나"로 구분하는 문제야. naïve = 모델 N개를 따로 학습, MC Dropout = network 하나에 dropout mask만 바꿔 T번, snapshot = 학습 한 번에서 checkpoint 여러 개, DEE(Diversity Encouraging Ensemble) = 공유 backbone + dropout, multi-head = 몸통 하나 + head 여러 개 (p.27, 34). MC Dropout은 실전판의 DBAL·BALD 문제가 전제하는 방법이라 여기서 먼저 다져 둬. 미니 L10 MCQ("What is MC Dropout for?")와 사실이 겹쳐.
- **중간 유형**: 2. 방법을 정의하는 문장 (정의 식별 MCQ)
- **근거**: `notes/10_Active_Learning_I.md` 3.6 · `exam/_parts/10_Active_Learning_I.md` A "MC Dropout", "Beyond MC Dropout" · `exam/pseudocode_final.md` AL-4

**14.** `[L11]` **Answer**: (D) — p.32
- **Why (EN)**: Learning Impact asks which samples will improve the model the most. The other principles ask different questions: Uncertainty asks which samples the model is least confident about, and Representativeness asks which samples best cover the unlabeled distribution.
- **오답 이유**: (A) Uncertainty의 질문 / (B) Representativeness의 질문 / (C) 어느 원칙에도 없어. 오히려 반대 방향이야: representativeness 계열(VAAL)은 labeled set이 **덜** 덮은 sample을 찾아 (p.16 "least represented by the current labeled set").
- **채점 키워드**: `Learning Impact` · `improve the model the most` · `combine multiple acquisition criteria`
- **해설**: p.32 원칙 이름 ↔ 질문 매칭이야. Takeaway "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."도 같이 기억해. (노트 매핑, 슬라이드엔 표 없음) Learning Impact 쪽 예는 Loss Prediction(p.10 "Hard samples are expected to provide larger model improvements")이야.
- **중간 유형**: 2. 방법을 정의하는 문장 (정의·식별)
- **근거**: `notes/11_Active_Learning_II.md` 5장 · `exam/_parts/11_Active_Learning_II.md` A(Design principles) · Q23 (Q23은 Representativeness를 물어. 여기선 Learning Impact)

**15.** `[L12]` **Answer**: (C) — p.6
- **Why (EN)**: MAE is the "Reconstructive / Auto-Encoding" kind on p.6: an input goes through an encoder and a decoder, and the original image comes out as the output. MAE masks random patches and reconstructs the image from the visible ones (p.9–12); it does not compare two views.
- **오답 이유**: (A) p.6 위쪽 "Contrastive / Siamese"(cite 순서상 SimCLR [Chen et al., ICML 2020])이고, p.34 Siamese 그림의 설명이야. (B) L08–L09 weakly-supervised. (D) L10–L11 active learning. (B)·(D)는 사람 label을 쓰는 방법이야.
- **채점 키워드**: `reconstructive / auto-encoding` · `mask random patches` · `encoder + decoder` · `reconstruct the original image`
- **해설**: SSL 두 갈래 식별 문제야. p.6 아래 도식 방향은 x̂(입력) → encoder → decoder → x(출력)야. x̂를 "가린 입력"으로 읽는 건 p.9–12와 맞춘 해석이고, 슬라이드에 정의는 없어.
- **중간 유형**: 2. 방법을 정의하는 문장 (식별: MAE = reconstructive, contrastive 아님)
- **근거**: `notes/12_Masked_Autoencoders.md` 1.2 · `exam/_parts/12_Masked_Autoencoders.md` Q2

**16.** `[L08·PC]` **Answer**: `logsumexp` — p.22
- **Explain (EN)**: This code re-trains the appearance model A for MIL. The bag score is a soft relaxation (log-sum-exp) of the hard max, so multiple high-scoring proposals share the gradient instead of a single one. The hinge loss pushes the positive image's bag score above delta and the negative image's bag score below −delta, which makes training less sensitive to initialization.
- **Why not**: `amax` → 값이 hard max 그대로야. gradient가 1등 proposal 하나에만 가서 (test: nonzero 1개) p.21의 standard max formulation으로 돌아가. 첫 선택이 틀리면 그 window만 계속 학습해 / `mean` → 모든 proposal을 똑같이 1/B씩 올리고 내려 (test: 점수 낮은 배경 proposal도 같은 크기의 gradient). "high-scoring proposals에 거는" 게 아니라 positive 사진의 배경 window까지 positive처럼 올리게 돼.
- **채점 키워드**: `log-sum-exp (relaxed max)` · `multiple high-scoring proposals` · `hinge, Δ / −Δ` · `less sensitive to initialization`
- **해설**: p.22 식 $\log\sum_b \exp A(x_b^+) > \Delta$, $\log\sum_b \exp A(x_b^-) < -\Delta$를 그대로 코드로 옮긴 거야. log-sum-exp의 gradient는 점수의 softmax 비율이라서, 점수가 비슷하게 높은 proposal 여러 개가 신호를 나눠 가져 ("Hedge your bets on multiple proposals", "Leverages multiple positive samples during training"). 문장 틀 첫 칸은 "relaxation / soft version / soft-max" 다 OK (슬라이드: "Relax hard max into soft-max (log-sum-exp)"). `bag_score`는 우리가 붙인 이름이야.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각
- **근거**: `notes/08_Weakly_Supervised_Learning_I.md` 3.7 · `exam/_parts/08_Weakly_Supervised_Learning_I.md` A "Relaxing the max operator" · `exam/pseudocode_final.md` WS-4 (함수 이름만 `relaxed_max` → `bag_score`) · `exam/_mock_final/parts/test_L08.py`

**17.** `[L09·PC]` **Answer**: `heat` — p.39
- **Explain (EN)**: This code implements adversarial erasing ("adversarial peek-a-boo") for weakly supervised segmentation. At every step the classifier is retrained with only the image-level label as its target, the erased region F_t is the most discriminative (highest-scoring) region of its current heatmap, and so the next classifier must discover other parts of the object; the erased regions add up to the mined object region.
- **Why not**: `1 - heat` → heatmap이 **낮은** 곳(배경)을 지워. 가장 센 부분은 끝까지 남아서 분류기는 계속 거기에만 의존하고, mined region은 배경이 돼 (test: 머리 영역은 한 번도 안 지워지고 mined에 배경이 들어가). / `torch.rand_like(heat)` → heatmap과 상관없이 **무작위** pixel을 지워. "adversarial instead of random erasures"(p.39)가 아니라 random erasure야 (test: step 1에 지운 영역이 1등 영역과 다르고, 배경도 섞이고, seed마다 달라).
- **채점 키워드**: `adversarial erasing` · `image-level label` · `most discriminative (high heatmap) region` · `erase and retrain` · `mined object region`
- **해설**: p.39 그림: Classification Network를 image label("dog")로 학습 → heatmap $H_t$ → threshold → $F_t$ → $I_t \ominus F_t = I_{t+1}$ → 다시 입력 ("Recurrent", t = 1, 2, 3) → "The Mined Object Region". p.40 caption: "the discriminative regions are highlighted", 지운 영역은 회색. threshold를 거는 대상이 heatmap 자체여야 "지금 가장 센 곳"이 지워져. 카드 WS-11은 비교 연산자 `>`를 비웠고, 여기선 비교 대상을 비웠어. 지운 자리를 mean pixel로 채우는 건 논문 방식이야 (슬라이드엔 회색으로만 보여).
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각
- **근거**: `exam/pseudocode_final.md` WS-11 (같은 카드, 다른 빈칸) · `exam/_mock_final/parts/test_L09.py` · `notes/09_Weakly_Supervised_Learning_II.md` 2.10

**18.** `[L10·PC]` **Answer**: `argmax` — p.16
- **Explain (EN)**: This code computes the **voter entropy** score of query-by-committee. Each committee member casts one **vote** for its predicted class, and the samples with the **largest** disagreement among the members are sent to a **human annotator** for labeling.
- **Also accept**: blank 1 = `vote entropy` / `voting disagreement`; blank 3 = `highest` / `greatest` / `most`; blank 4 = `human` / `annotator` / `human annotator` (`oracle` is also correct in meaning).
- **Why not**: `argmin` → 각 member가 확률이 **가장 낮은** class에 표를 줘. 실제 예측과 다른 class의 표를 세니까 disagreement가 엉뚱하게 재져 (테스트: 5명이 3:2로 갈린 sample은 0점이 되고, 5명 모두 같은 class를 찍은 sample이 뽑혀) / `mean` → class 축으로 확률을 평균 내면 정수 class가 아니라 소수(1/K)가 나와서 `one_hot`이 에러를 내 (테스트로 확인). 확률을 평균 내는 건 consensus entropy(p.17)고, 그것도 member 축(`dim=0`) 평균이야.
- **채점 키워드**: `predicted label only` · `votes V(y)` · `fraction of votes V(y)/C` · `largest disagreement` · `human labels`
- **해설**: p.16 "Count committee votes.", $U(x)=H\!\left(\frac{V(y)}{C}\right)$, "Only considers the predicted label of each model", "High vote diversity → High uncertainty". 확률을 label 하나로 바꾸는 게 `argmax`야. 그래서 member가 cat을 0.51로 찍든 0.99로 찍든 같은 한 표야 (테스트로 확인). p.14 그림: 5명 중 Cat 3 · Dog 2 → "Vote distribution [3/5, 2/5]" → 불확실도 High → "Select this sample for labeling", 모두 Dog → low uncertainty.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각 (QBC 점수 계산)
- **근거**: `exam/pseudocode_final.md` AL-3 의 `votes` 줄 (카드 빈칸은 `P_C` 줄의 `mean`이라 다른 빈칸, 미니 모의고사엔 AL-3 없음) · `notes/10_Active_Learning_I.md` 2.2.2 · `exam/_mock_final/parts/test_L10.py`

**19.** `[L11·PC]` **Answer**: `feats` — p.11
- **Explain (EN)**: This code is the sample selection (query) step of Learning Loss for Active Learning. The lightweight loss prediction module reads the backbone's intermediate features and predicts each unlabeled sample's training loss, so no label is needed. The K samples with the highest predicted loss are queried.
- **Why not**: `logits` → module이 backbone 중간 feature가 아니라 최종 target prediction(class score)을 읽게 돼. p.11 "Input: intermediate features from the backbone"과 달라. 테스트에선 module 입력 크기(8)와 안 맞아서 RuntimeError가 나. / `x_u` → backbone을 아예 건너뛰고 원본 입력을 읽어. 역시 module 입력 크기와 안 맞아서 RuntimeError야. (크기를 일부러 맞춘 toy에선 돌아가지만 고르는 sample이 달라져.)
- **채점 키워드**: `intermediate features` · `predicted training loss` · `highest` · `no label needed`
- **해설**: loss prediction module의 입력·출력(p.11)과 고르는 방향(p.10 "Query labels for samples with the highest predicted loss")을 확인하는 워밍업이야. 첫 빈칸은 selection / query / acquisition / sampling 중 아무거나 맞아. 세 번째 빈칸은 training loss (loss, target loss도 맞아). 네 번째 빈칸은 highest (largest도 맞아). top-K 그림은 p.14. 테스트에선 namespace에 label `y`를 아예 안 넣고 돌려서, 고르는 데 label이 필요 없다는 것도 확인했어.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각
- **근거**: `exam/pseudocode_final.md` AL-10 변형 (같은 빈칸이지만 미니 모의고사엔 없음) · `exam/_mock_final/parts/test_L11.py` (연습 코드) · `notes/11_Active_Learning_II.md` 2.1–2.2 · `exam/_parts/11_Active_Learning_II.md` F7

**20.** `[L12·PC]` **Answer**: `mean` — p.32
- **Explain (EN)**: This code builds the **target** that the decoder's prediction is compared with. It is normalized per **patch** (not over the whole image), so every patch ends up with mean **0** and standard deviation **1**. (p.32: "Pixels with normalization: per-patch -- minus mean, divide by std")
- **Why not**: `std` → (x − std)/std가 돼서 patch 평균이 안 빠져. 평균 0이 안 돼 (test 확인). `pred` → target이 모델 자기 예측에 따라 움직여. target은 image에서 오는 고정값이어야 하는데, gradient가 target 쪽으로도 흘러 (test: `target.requires_grad`가 True).
- **채점 키워드**: `per-patch` · `minus mean` · `divide by std` · `mean 0, std 1` · `target = original pixels`
- **해설**: p.32 reconstruction target 비교에서 per-patch normalized pixel이 ft·lin 둘 다 제일 좋았어 (숫자는 안 외워도 돼). 정규화는 patch **하나 안의** pixel끼리 평균·std를 구하는 거야 (`dim=-1`). 사진 전체나 dataset 전체 기준이 아니야. PCA("only low-frequency component is retained")와 dVAE token("expensive to compute")은 다른 target 후보야.
- **중간 유형**: 5. 대표 방법의 학습 코드 한 조각
- **근거**: card MAE-4 (`exam/pseudocode_final.md`, 미니는 `loss * mask`의 `mask`가 빈칸이고 여기선 정규화 줄) · `exam/_parts/12_Masked_Autoencoders.md` Q11, F6, F9 · `exam/_mock_final/parts/test_L12.py` (연습 코드)

</details>

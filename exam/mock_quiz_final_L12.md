# Mock Quiz — Final, L12 (Masked Autoencoders)

> 단원 미니 모의고사. 10문제 = **T/F 5 + MCQ 3 + code 2** (중간 실제 비율 10 : 5 : 5의 절반).
> **답은 영어로 직접 써.** T/F는 고르고 이유까지, False면 고친 문장까지. MCQ도 왜 그 답인지 한 문장. code는 빈칸 하나 + 과정 설명 2–3문장 (입력 → target은 어디서 오나 → loss → 누가 update되나).
> 헷갈리면 `False?`처럼 `?`를 붙여. 맞아도 `?` 붙은 문제는 다시 봐. 답을 다 적기 전엔 맨 아래를 열지 마.
> 출처: `exam/_parts/12_Masked_Autoencoders.md` C 섹션, `exam/pseudocode_final.md`. 모두 작성자와 다른 Sonnet이 정답을 가리고 먼저 푼 뒤 대조함 (code card는 torch dummy tensor 테스트 54개 + 독립 검수) (2026-12-03). 슬라이드 페이지 번호는 `lectures/12_Masked_Autoencoders.pdf` 기준.

### 1. [T/F] `[L12]`
In MAE, the encoder processes all patches, with mask tokens in place of the masked patches, and the decoder then reconstructs only the visible patches.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 2. [T/F] `[L12]`
After MAE pre-training, the decoder is thrown away, and only the encoder is used for downstream tasks, with the full sequence of patches as input.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 3. [T/F] `[L12]`
Like BERT, MAE feeds mask tokens [M] into the encoder, because this gives the best linear probing accuracy.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 4. [T/F] `[L12]`
MAE uses a large encoder on the visible tokens and a small decoder on all tokens; this asymmetric design is very efficient when coupled with a high mask ratio (75%).

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 5. [T/F] `[L12]`
In the mask ratio analysis, linear probing accuracy keeps increasing up to 90% masking, so the highest mask ratio is always the best choice.

> T/F:
>
> Why:
>
> Corrected (False일 때):

### 6. [MCQ] `[L12]`
What is the decoder for in MAE?  
(A) It extracts the features used for downstream tasks after pre-training.  
(B) It reconstructs the image from the encoded visible tokens and the mask tokens during pre-training, and it is thrown away afterwards.  
(C) It computes the similarity between two augmented views of the same image.  
(D) It removes the mask tokens before the patches enter the encoder.

> Answer:
>
> Why:

### 7. [MCQ] `[L12]`
Why does MAE use a much higher mask ratio than BERT?  
(A) A high mask ratio removes the need for a decoder.  
(B) A high mask ratio gives more negative samples for the contrastive loss.  
(C) For images, a much higher ratio (~75%) is needed to make the task challenging, while 15% is enough for language; a high ratio also lets the large encoder process only ~25% of the patches.  
(D) BERT's 15% would make the encoder too slow for images.

> Answer:
>
> Why:

### 8. [MCQ] `[L12]`
Why is augmentation crucial for Siamese learning, while MAE can work with minimal augmentation?  
(A) Siamese learning needs two different views of the same image, which are made by augmentation; MAE's task comes from random masking of a single image.  
(B) MAE uses human labels, so it does not need augmentation.  
(C) Siamese networks do not share weights, so augmentation is needed to align them.  
(D) MAE's encoder is larger, so augmentation would overfit.

> Answer:
>
> Why:

### 9. [Code] `[L12·PC]`
Fill in the blank, and explain what this code does in 2–3 sentences.

```python
def random_masking(x, mask_ratio=______):                 # MAE: remove 75% of the patches (p.23, 25)
    N, L, D = x.shape                                     # x: patch tokens (+ position); L = 196 for 224px / 16px patches
    len_keep = int(L * (1 - mask_ratio))                  # 196 -> 49 visible
    ids_shuffle = torch.argsort(torch.rand(N, L), dim=1)  # a new random order per image, every patch equally likely  # 논문 보충: uniform
    ids_restore = torch.argsort(ids_shuffle, dim=1)       # inverse permutation, used later to unshuffle (MAE-3)
    x_vis = torch.gather(x, 1, ids_shuffle[:, :len_keep, None].expand(-1, -1, D))  # first len_keep after shuffling = visible
    mask = torch.ones(N, L); mask[:, :len_keep] = 0       # 0 = keep (visible), 1 = remove (masked)
    return x_vis, torch.gather(mask, 1, ids_restore), ids_restore   # mask put back in the original patch order
```

> Blank:
>
> Process:

### 10. [Code] `[L12·PC]`
Fill in the blank, and explain what this code does in 2–3 sentences.

```python
target = patchify(imgs)                                 # the ORIGINAL pixels of each patch are the target (p.12 "target")
mean = target.mean(dim=-1, keepdim=True)
var = target.var(dim=-1, keepdim=True)
target = (target - mean) / (var + 1e-6) ** 0.5          # "per-patch -- minus mean, divide by std" (p.32)
loss = ((pred - target) ** 2).mean(dim=-1)              # MSE per patch -> (N, L)  # 논문 보충
loss = (loss * ______).sum() / mask.sum()               # average over the MASKED patches only (mask = 1)  # 논문 보충
```

> Blank:
>
> Process:

---

<details>
<summary><b>정답 · 모범 답안</b> (다 쓴 뒤에 열어)</summary>

**1.** `[L12]` **Answer**: False
- **Why (EN)**: Two parts are wrong. The encoder sees only the visible patches; mask tokens are added after the encoder. The decoder takes all tokens (encoded visible tokens + mask tokens) and reconstructs the image, and the useful prediction is for the masked patches.
- **Corrected (EN)**: In MAE, the encoder processes only the visible patches, mask tokens are added after the encoder, and the decoder takes all tokens to reconstruct the masked patches.
- **해설**: "Encode visible patches" (p.10) → "Add mask tokens" (p.11) → "Reconstruct" (p.12). "Large encoder on visible tokens" / "Small decoder on all tokens" (p.25). (보충, 논문) loss는 masked patch에서만 계산해.

← pool: `12_Masked_Autoencoders` Q3

**2.** `[L12]` **Answer**: True
- **Why (EN)**: The decoder exists only to make the reconstruction task possible during pre-training. For downstream tasks there is no masking, so the encoder receives all patches and its output is used as the representation.
- **해설**: "After MAE pre-training, just throw away the decoder" / "Encoder is used for representations with full-sequence input" (p.26).

← pool: `12_Masked_Autoencoders` Q6

**3.** `[L12]` **Answer**: False
- **Why (EN)**: MAE's encoder does not take mask tokens. Using [M] in the encoder (the BERT default) causes a big domain gap for linear probing (59.6 vs 73.5) and costs 3.3× more FLOPs.
- **Corrected (EN)**: Unlike BERT, MAE's encoder does not take mask tokens; [M] is added only before the decoder, which is better for linear probing and 3.3× cheaper.
- **해설**: "Encoder w/[M] is default in BERT" / "Big domain gap for linear probing" / "Pre-train sees 25% of the images only, while evaluation sees 100%" (p.31). 표: w/ [M] 84.2 / 59.6 / 3.3×, w/o [M] 84.9 / 73.5 / 1×.

← pool: `12_Masked_Autoencoders` Q7

**4.** `[L12]` **Answer**: True
- **Why (EN)**: The expensive large encoder only processes the ~25% visible tokens, and only the small decoder processes the full set including mask tokens, so most of the computation is saved.
- **해설**: "Large encoder on visible tokens" / "Small decoder on all tokens" / "Projection layer to connect the two" / "Very efficient when coupled with high mask ratio (75%)" (p.25). "when coupled with"이 포인트야. 높은 mask 비율과 짝이어야 효율이 커.

← pool: `12_Masked_Autoencoders` Q8

**5.** `[L12]` **Answer**: False
- **Why (EN)**: Linear probing peaks at 75% masking (73.5) and then drops (71.8 at 80%, 66.1 at 90%). Fine-tuning also drops at 90%. A high ratio around 75% is best, not the highest possible one.
- **Corrected (EN)**: Linear probing accuracy peaks around 75% masking and drops at higher ratios such as 90%.
- **해설**: p.30 그래프: lin 54.6 (10%) → … → **73.5 (75%)** → 71.8 (80%) → 66.1 (90%), ft 83.2 (10%) → **85.0 (60%)** → 84.9 (70·75%) → 84.5 (80%) → 83.0 (90%). "75% - 80% is about optima" (p.23). (표 숫자 문제, 모양만 기억해)

← pool: `12_Masked_Autoencoders` Q13

**6.** `[L12]` **Answer**: (B)
- **Why (EN)**: The decoder takes all tokens (encoded visible + mask tokens) and predicts the pixels, which makes the reconstruction task possible. It is small, used only in pre-training, and discarded before downstream use.
- **해설**: "Reconstruct" (p.12), "Small decoder on all tokens" (p.25), "just throw away the decoder" (p.26). (A)는 encoder의 역할이야. (C)는 Siamese (p.34). (D) mask token은 encoder **뒤**에 추가돼 (p.11).

← pool: `12_Masked_Autoencoders` Q15

**7.** `[L12]` **Answer**: (C)
- **Why (EN)**: For language, 15% is enough to make a challenging task, but images need about 75% masking. Because the encoder only sees visible patches, a high ratio also makes pre-training very efficient.
- **해설**: "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima" (p.23), "Very efficient when coupled with high mask ratio (75%)" (p.25). 슬라이드 논리: mask ratio의 목적은 "challenging task"를 만드는 거고, 언어는 15%로 충분하지만 MAE(이미지)는 75–80%가 최적이야 → 이미지는 15%론 충분히 어렵지 않다는 뜻으로 읽혀 (해석). **왜** 이미지가 더 쉬운지는 슬라이드에 없어 (보충, 논문: 이미지는 공간적으로 중복(redundancy)이 커서 조금만 가리면 이웃 patch로 쉽게 메워져).

← pool: `12_Masked_Autoencoders` Q18

**8.** `[L12]` **Answer**: (A)
- **Why (EN)**: In Siamese learning, the two views $x_1$ and $x_2$ come from augmentation, so without strong augmentation the task becomes trivial. MAE creates its task by hiding random patches, so cropping alone is enough.
- **해설**: "MAE can work with minimal data augmentation" / "For Siamese learning, augmentation is crucial" (p.33–34). p.34 그림의 두 encoder는 "weight sharing"이야 → (C) 틀림. (보충, 논문) random masking이 매 iteration 새 task를 만들어서 augmentation 역할을 해.

← pool: `12_Masked_Autoencoders` Q21

**9.** `[L12·PC]` Random masking — shuffle, keep the first 25%, remember how to unshuffle. **Answer**: `0.75` (accept: `0.75`–`0.8`, "75%". p.23 "MAE: a high ratio of 75% - 80% is about optima", p.25 "high mask ratio (75%)". **틀림**: `0.15` = BERT의 비율이야, p.23 "BERT: 15% is enough to create a challenging task")

- **Process (EN)**: This code implements the first step of MAE, random masking. The image has already been cut into L patch tokens; each image gets a new random permutation, the first 25% of the shuffled patches are kept as visible tokens and the other 75% are removed, and the removed patches later become the reconstruction target, so no human label is needed. The blank is `0.75`, the mask ratio: MAE masks a much higher ratio than BERT's 15% to keep the task challenging for images (p.23: BERT needs only 15%, MAE uses about 75–80%), and the design is very efficient when the encoder runs only on the visible tokens and is coupled with this high mask ratio (p.25).

← `exam/pseudocode_final.md` MAE-1

**10.** `[L12·PC]` Loss — per-patch normalized pixels, MSE on the masked patches only. **Answer**: `mask` (accept: "mask (1 = removed)". **틀림**: `(1 - mask)` = 보이는 patch에서만 loss를 걸어서 입력에 이미 있는 걸 베끼는 문제가 되고, 분모 `mask.sum()`(지운 patch 수)과도 안 맞아서 scale까지 틀어져. 빈칸을 빼고 전체 평균을 내도 MAE 설정이 아니야)

- **Process (EN)**: This code computes the MAE loss. The target comes from the input image itself: the original pixels of each patch, normalized per patch by subtracting the patch mean and dividing by its standard deviation (p.32). The mean squared error is computed per patch and averaged only over the masked patches (mask = 1), so the encoder and decoder are trained to predict what they could not see. The blank is `mask`.

← `exam/pseudocode_final.md` MAE-4

</details>

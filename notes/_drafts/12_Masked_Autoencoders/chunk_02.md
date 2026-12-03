<!-- DRAFT | lecture: 12_Masked_Autoencoders | chunk: 02 | pages 20–43 -->

> 범위: p.20–26 Key Design Principles · p.27–34 Understanding MAE (ablation 분석) · p.35–41 Scalability and Beyond · p.42 Take-aways · p.43 Next Week.
> 원 논문: MAE = He, Chen, Xie, Li, Dollár & Girshick, "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022. 슬라이드 p.20–43의 표·그래프는 대부분 이 논문의 그림·표야.
> 슬라이드 cite 확인 (웹):
> - ViT = Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021 — 슬라이드 cite와 일치.
> - BERT = Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL 2019 — 일치.
> - DALL-E = Ramesh et al., "Zero-Shot Text-to-Image Generation", ICML 2021 — 일치. BEiT = Bao et al., "BEiT: BERT Pre-Training of Image Transformers", ICLR 2022 — 일치.
> - p.41 Hu et al. = Hu, Debnath, Xie & Chen, "Exploring Long-Sequence Masked Autoencoders", **arXiv:2210.07224** (2022-10) ← slide엔 "arXiv 2202.04639" (다른 논문 번호). 그 번호는 Bai et al., "Point-Level Region Contrast for Object Detection Pre-Training"(2022-02)이야. 저자(Hu et al.)와 내용(pre-training sequence length)이 2210.07224와 맞아서 슬라이드에 번호가 잘못 적힌 것으로 보여. 시험에선 번호 말고 "Hu et al."만 기억.
> - p.25·p.26의 cite "[Devlin et al, NAACL 2019]"는 p.24(BERT)에서 복사된 것으로 보여 ← 두 슬라이드 내용은 MAE 설계(He et al., CVPR 2022)야.

**이 chunk 전체에서 보이는 것 하나 (읽는 요령)**: p.29 · p.31 · p.32 · p.33 표의 **회색(기본값) 칸**과 p.30(75%) · p.36(800 epochs) 그래프의 해당 점은 **전부 ft 84.9 / lin 73.5**야. 즉 모든 ablation이 **같은 기본 모델**에서 한 가지만 바꿔 본 실험이야. 그 기본 모델 = ViT-Large encoder · mask ratio 75% · decoder 8 blocks × 512-dim · encoder에 [M] 없음 · target = pixel (w/o norm) · augmentation = crop, rand size · 800 epochs. (p.30의 75% 점, p.36의 800 epochs 점이 84.9 / 73.5로 일치하는 걸로 맞춰 본 해석이야. 슬라이드가 기본 설정 목록을 한 번에 적진 않아.)

---

## Key Design Principles (p.20)

섹션 표지. 슬라이드 텍스트: "Key Design Principles"

**설명**
- p.7의 "BERT-like algorithm, but with crucial design changes for vision"을 풀어 주는 섹션이야.
- 구성: **BERT-like** 한 가지 (Transformer = ViT, p.21–22) + **BERT-unlike** 두 가지 (mask ratio p.23, encoder-decoder p.24–25) + downstream 사용법 (p.26).

---

## BERT-like: Transformers (p.21)

슬라이드 텍스트:
- Vision Transformer (ViT)
  - Less inductive bias
  - Non-overlapping tokenization
  - Easier for masked auto-encoding
- Scalable
  - with larger models
  - on larger datasets

cite: [Dosovitskiy et al, ICLR 2021]

그림 (ViT 구조, 아래에서 위로 읽음):
- 사진 한 장을 **겹치지 않는 작은 정사각형 조각(patch)** 9개로 잘라 일렬로 놓음
- → **Linear Projection of Flattened Patches** (patch의 pixel을 한 줄 벡터로 펴서 linear layer로 embedding)
- → **Patch + Position Embedding**: 번호 1–9가 붙은 token + 맨 앞 **0\*** ("\* Extra learnable [class] embedding")
- → **Transformer Encoder** → 맨 앞 token 출력 → **MLP Head** → **Class** (Bird, Ball, Car, …)

**설명**
- **"BERT-like"의 뜻**: BERT(NLP)의 몸통이 Transformer였듯이, MAE도 몸통으로 Transformer를 써. vision에선 그게 **ViT**야.
- **token**: Transformer가 한 번에 처리하는 입력 단위 하나. 문장에선 단어(조각) 하나, ViT에선 **patch 하나**가 token 하나야.
- **inductive bias**: 모델 구조에 미리 박아 둔 가정. CNN은 "가까운 pixel끼리 먼저 본다(locality)", "같은 filter를 위치마다 재사용한다(weight sharing)"를 구조로 강제해. ViT는 첫 layer부터 모든 patch가 모든 patch를 볼 수 있어서 이런 가정이 **적어** ("Less inductive bias"). 장점: data에서 관계를 더 자유롭게 배움. 단점: 그만큼 data가 많이 필요해 (p.22).
- **"Non-overlapping tokenization"**: patch끼리 겹치지 않아. 그래서 patch 하나를 가리면 **그 token 하나가 통째로 빠져**. 겹치는 sliding window(CNN)라면 가린 곳 정보가 옆 window로 새거나, "token을 빼는" 연산 자체가 깔끔하지 않아. (해석: 슬라이드는 "Easier for masked auto-encoding"까지만 말함)
- **"Easier for masked auto-encoding"**: 위 두 성질 덕에 "patch를 지운다 = token을 리스트에서 뺀다"가 돼. MAE의 encoder가 **보이는 token만** 처리하는 설계(p.25)가 가능한 이유야.
- **"Scalable"**: 모델을 키우고(with larger models) data를 늘리면(on larger datasets) 성능이 계속 오른다는 뜻. 그래프는 p.22.

---

## BERT-like: Transformers — 그래프 (p.22)

슬라이드 텍스트: p.21과 같음 (그래프가 bullet을 덮고 있음).

그림 (ViT 논문 그래프):
- x축 **Pre-training dataset**: ImageNet → ImageNet-21k → JFT-300M (왼쪽에서 오른쪽으로 data가 커짐)
- y축 **ImageNet Top1 Accuracy [%]** (70–90)
- 회색 띠 = **BiT** (CNN 계열 기준선의 범위, 위·아래 회색 선)
- 동그라미 = ViT 크기별: ViT-B/32 · ViT-B/16 · ViT-L/32 · ViT-L/16 · ViT-H/14 (동그라미가 클수록 큰 모델)
- 눈으로 읽은 값 (대략): ImageNet에선 ViT-L/16 ≈ 76.5, ViT-B/16 ≈ 78로 BiT 위쪽 선(≈ 81) 아래. JFT-300M에선 ViT-H/14 ≈ 88로 맨 위.

**설명**
- 작은 data(ImageNet)에선 **큰 ViT가 오히려 작은 ViT보다 낮고**, CNN(BiT)에도 밀려. inductive bias가 적어서 data가 모자라면 손해야.
- data가 커지면(JFT-300M) 큰 ViT가 제일 높아져. 즉 ViT는 "**큰 data + 큰 모델**"에서 진가가 나와 → p.21 "Scalable".
- MAE와 연결: 그런데 사람이 label을 단 data를 300M장 모으긴 어려워. **label 없이** 큰 data를 쓸 수 있는 self-supervised 방법이 필요한 이유야 (p.5 "Scalable: use unlimited data to train unlimited-sized models"와 이어짐).
- 그래프 수치는 시험 비중 낮음. "작은 data에선 ViT가 불리, 큰 data에선 유리" 방향만.

---

## BERT-unlike: Mask Ratio (p.23)

슬라이드 텍스트:
- BERT: 15% is enough to create a challenging task
- MAE: a high ratio of 75% - 80% is about optima ← 원문 'optima' 그대로 (optimum 뜻으로 보임)

cite: [Devlin et al, NAACL 2019]

그림: 2층 버스 사진 3장. 왼쪽 = patch 대부분이 회색으로 가려진 입력, 가운데 = MAE가 복원한 결과(흐릿하지만 버스 모양), 오른쪽 = 원본.

**설명**
- **mask ratio**: 전체 patch(token) 중 가리는 비율.
- BERT는 단어의 **15%**만 가려도 "충분히 어려운 문제"가 돼. MAE는 **75%–80%**처럼 훨씬 많이 가려야 최적 근처야.
- 왜 이렇게 다를까 (해석, 슬라이드엔 이유 없음):
  - 문장의 단어는 하나하나가 의미를 많이 담아. 몇 개만 빠져도 문맥을 이해해야 맞힐 수 있어.
  - 사진은 옆 patch끼리 아주 비슷해(공간적으로 중복이 많아). 조금만 가리면 **옆 patch를 베끼거나 섞기만 해도** 복원돼. 물체가 뭔지 몰라도 풀려 → 배우는 게 적어.
  - 그래서 대부분을 가려야 "보이는 조각 몇 개로 **전체 모양**을 추론"하는 어려운 문제가 돼.
- "about optima"는 hedge야. "75% is always optimal" 같은 단정은 함정. p.30 그래프로 보면 ft 최고점은 60%(85.0), lin 최고점은 75%(73.5)야.
- RL 비유 (슬라이드 밖, 시험 범위 아님): 관측의 25%만 받고 나머지 state를 추론해야 하는 **partial observability** 문제를 일부러 만드는 셈이야. 너무 쉬운 문제(15%)는 shortcut으로 풀려.

---

## BERT-unlike: Encoder-Decoder — BERT 쪽 (p.24)

슬라이드 텍스트:
- BERT: encoder-only pre-training

cite: [Devlin et al, NAACL 2019]

그림 (아래 = 입력, 가운데 = BERT, 위 = 출력):
- 입력: [CLS] my dog is **[MASK]** [SEP] he likes **[MASK]** ##ing [SEP]
- 가운데: 큰 파란 상자 **BERT** 하나
- 출력: NSP my dog is **fat** [SEP] he likes **eat** ##ing [SEP]

**설명**
- **[MASK]**: 가린 단어 자리에 넣는 특수 token. BERT는 이 [MASK]를 **encoder 입력에 그대로 넣어**. encoder가 [MASK] 자리의 원래 단어를 맞혀 (masked language modeling).
- **[CLS]**: 문장 맨 앞 특수 token. 그 출력으로 **NSP**(Next Sentence Prediction, "두 번째 문장이 진짜 다음 문장인가?")를 해. **[SEP]** = 문장 구분 token. **##ing** = 단어를 조각낸 subword (eat + ##ing).
- 그림 출력의 "fat", "eat"은 [MASK] 자리를 맞힌 예시 단어야 (그림 그대로 옮김).
- 핵심: **"encoder-only"** = network가 encoder 하나뿐이고, 그 encoder가 **모든 token([MASK] 포함)**을 처리해. MAE는 여기서 갈라져 (p.25).

---

## BERT-unlike: Encoder-Decoder — MAE 쪽 (p.25)

슬라이드 텍스트:
- MAE:
  - Large encoder on visible tokens
  - Small decoder on all tokens
  - Projection layer to connect the two
- Very efficient when coupled
- with high mask ratio (75%)

cite: [Devlin et al, NAACL 2019] ← 앞 슬라이드(BERT)에서 복사된 것으로 보여. 내용은 MAE (He et al., CVPR 2022)

그림 (왼쪽 → 오른쪽): input(대부분 회색으로 가린 flamingo patch 격자) → **보이는 patch만** 세로로 모은 줄 → **encoder** → 파랑(cyan) token 줄 → (위쪽 화살표 "**projection layer**") → 파랑 token 사이사이에 **회색 mask token**이 끼워진 긴 줄 → **decoder** → 빨강 출력 줄 → **target**(원본 flamingo).

**설명**
- MAE는 network를 **두 개**로 나눠. 크기도, 보는 token도 달라서 "**asymmetric** encoder-decoder"라고 불러.
  | | encoder | decoder |
  |---|---|---|
  | 크기 | **Large** (p.29: 24 blocks, 1024-dim = ViT-Large) | **Small** (기본 8 blocks, 512-dim, p.28–29) |
  | 보는 token | **visible tokens**만 (75% 가리면 25%) | **all tokens** = encoder 출력(visible) + mask token |
  | 언제 쓰나 | pre-training + downstream | pre-training에만 (p.26에서 버림) |
- **"Projection layer to connect the two"**: encoder 출력은 1024차원, decoder는 512차원이라 그대로 못 이어. 사이에 linear layer 하나로 차원을 바꿔 줘. (차원 숫자는 p.28–29에서 맞춘 해석)
- **mask token 위치가 BERT와 반대**: BERT는 [MASK]를 encoder에 넣어 (p.24). MAE는 mask token을 **decoder 입력에만** 넣어. encoder는 mask token을 본 적이 없어 (p.31에서 이 선택을 실험).
- **"Very efficient when coupled with high mask ratio (75%)"**: 75%를 가리면 큰 encoder가 처리하는 token이 1/4로 줄어. 계산의 대부분을 쓰는 큰 encoder가 가벼워지고, 전체 token을 보는 decoder는 작아서 싸. → 둘이 **짝을 이뤄야** 효율이 나와. mask ratio가 낮으면 encoder가 여전히 token을 많이 봐서 이득이 작아.
- 함정: "MAE's decoder processes only the visible tokens" → False (decoder = **all tokens**). "MAE's encoder is small" → False.

> 논문 보충 (슬라이드엔 없음): mask token은 **학습되는 vector 하나**를 모든 가린 자리에 똑같이 복사해 넣어. decoder에선 모든 token에 positional embedding(위치 정보)을 더해서 "이 mask token은 몇 번 자리"인지 알게 해. decoder는 token당 계산이 encoder의 10% 미만이야.

---

## MAE for Downstream Tasks: Encoder Only (p.26)

슬라이드 텍스트:
- After MAE pre-training, just throw away the decoder
- Encoder is used for representations with full-sequence input

cite: [Devlin et al, NAACL 2019] ← p.24에서 복사된 것으로 보여 (내용은 MAE)

그림: **가리지 않은** flamingo 격자 전체(input) → encoder → 화살표(출력 representation)

**설명**
- **downstream task**: pre-training 뒤에 실제로 풀고 싶은 일(분류, detection, segmentation …).
- decoder는 "pixel 복원"이라는 **연습 문제**(pretext task)를 풀기 위한 부품이었어. 연습이 끝나면 필요 없어서 버려.
- downstream에선 encoder에 **전체 patch(full sequence, 100%)**를 넣어. pre-training 때는 25%만 봤던 encoder야. (이 차이가 p.31 [M] 분석과 이어짐)
- 중간 범위 연결: L02 p.18 SSL 평가 pipeline도 "pretext task로 feature extractor 학습 → 그 위에 shallow network를 붙여 target task 학습"이었어. pretext 쪽 head를 downstream에 안 쓰는 건 같은 구조야 ("head를 버린다"는 말은 L02 슬라이드엔 없고 해석).
- 함정: "The decoder is kept and fine-tuned for downstream tasks" → False. "At downstream, the encoder still receives only 25% of the patches" → False (full-sequence input).

---

## Understanding MAE (p.27)

섹션 표지. 슬라이드 텍스트: "Understanding MAE"

**설명**: p.28–34는 **ablation**(설계 요소를 하나씩 바꿔 보는 실험)이야. 무엇을 바꿨나: decoder 크기(p.29) · mask ratio(p.30) · encoder에 [M]을 넣나(p.31) · 복원 target(p.32) · augmentation(p.33–34).

---

## Experimental Protocols (p.28)

슬라이드 텍스트:
- Pre-training dataset: ImageNet-1K
- Architecture: ViT-Large encoder, 512-dim decoder
- Transfer task: ImageNet-1K classification
  - "ft": end-to-end tuning with MAE as an initialization
  - "lin": linear probing, a single classifier on top of frozen encoder features

**설명**
- **ImageNet-1K**: 1000 class 분류 dataset. pre-training 땐 **사진만** 쓰고 label은 안 써. transfer(평가) 땐 같은 dataset의 label로 분류를 학습해.
- 평가 두 가지:
  - **ft (fine-tuning)**: MAE로 학습한 weight를 **출발점(initialization)**으로 놓고, encoder 전체를 분류 label로 **다시 학습**(end-to-end). → "좋은 출발점인가?"를 재.
  - **lin (linear probing)**: encoder를 **얼려(frozen)** 두고, 그 출력 feature 위에 **linear classifier 하나**만 학습. → "feature가 **그대로** 분류에 쓸 만한가(선형으로 나뉘나)?"를 재.
- 왜 둘 다 봐? lin은 encoder를 못 고치니까 representation 품질을 정직하게 보여 줘. ft는 encoder를 고칠 수 있어서 웬만한 차이를 메워. 그래서 아래 ablation들에서 **ft는 거의 안 변하는데 lin은 크게 움직이는** 패턴이 반복돼.
- 중간 범위 연결: L02 p.48 "Linear classifiers on 'fixed' features"가 lin과 같은 평가야.
- 함정: "In linear probing, the encoder is fine-tuned together with the classifier" → False (frozen). "ft trains only a single classifier" → False (end-to-end).
- RL 비유 (시험 범위 아님): lin ≈ pretrained vision encoder를 얼려 두고 policy head만 학습, ft ≈ encoder까지 policy loss로 같이 학습.

---

## Analysis: Decoder Size (p.29)

슬라이드 텍스트:
- Encoder has 24-blocks, 1024-dimensional

표 (회색 칸 = 기본값, 굵은 숫자 = 그 열에서 높은 값):

| Decoder depth (blocks) | ft | lin |
|---|---|---|
| 1 | 84.8 | 65.5 |
| 2 | **84.9** | 70.0 |
| 4 | **84.9** | 71.9 |
| **8** (기본) | **84.9** | **73.5** |
| 12 | 84.4 | 73.3 |

| Decoder width (dim) | ft | lin |
|---|---|---|
| 128 | **84.9** | 69.1 |
| 256 | 84.8 | 71.3 |
| **512** (기본) | **84.9** | **73.5** |
| 768 | 84.4 | 73.1 |
| 1024 | 84.3 | 73.1 |

**설명**
- encoder는 24 blocks · 1024-dim으로 고정(= ViT-Large). decoder의 **깊이(block 수)**와 **폭(차원)**만 바꿨어.
- **ft**: 84.3–84.9로 거의 평평해. decoder를 1 block으로 줄여도 84.8이야.
- **lin**: depth 1 → 8에서 **65.5 → 73.5**로 8점 올라. width도 128 → 512에서 69.1 → 73.5.
- 기본값 = **8 blocks, 512-dim** (encoder 1024-dim보다 좁고, 24 blocks보다 얕아 → "Small decoder", p.25).
- 왜 깊은 decoder가 lin에 중요할까 (해석, 슬라이드엔 설명 없음): decoder가 얕으면 pixel 복원에 필요한 "세부 묘사" 일을 **encoder 마지막 layer들이 떠맡아**. 그러면 encoder 출력이 복원용으로 치우쳐서, 얼린 채 분류하면(lin) 덜 좋아. decoder가 충분히 깊으면 그 일을 decoder가 가져가고, encoder 출력은 더 추상적인 의미 쪽에 남아. ft는 encoder 마지막 layer를 어차피 다시 학습하니까 이 차이가 거의 사라져.
- 함정: "A larger decoder always improves accuracy" → False (12 blocks, 768/1024-dim에서 오히려 조금 내려감). "Decoder depth matters more for fine-tuning than for linear probing" → False (반대).

---

## Analysis: Mask Ratio (p.30)

슬라이드 텍스트: "Analysis: Mask Ratio" (그래프 두 개)

그래프 (x축 masking ratio %, 점: 10/20/30/40/50/60/70/75/80/90):

| ratio | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 75 | 80 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|
| fine-tuning | 83.2 | 83.4 | 83.4 | 84.7 | 84.9 | **85.0** | 84.9 | 84.9 | 84.5 | 83.0 |
| linear probing | 54.6 | 58.9 | 61.7 | 67.0 | 69.9 | 71.8 | 73.2 | **73.5** | 71.8 | 66.1 |

**설명**
- **ft**: 40–75%에서 84.7–85.0으로 넓게 평평해. 최고점은 **60%(85.0)**, 75%는 84.9. 10–30%(BERT 근처)에선 83.2–83.4, 90%에선 83.0.
- **lin**: 비율을 올릴수록 꾸준히 올라 **75%에서 최고 73.5**, 그 뒤로 80% 71.8, 90% 66.1로 떨어져. 10%(54.6)와 75%(73.5)의 차이가 **약 19점**이야. ft는 최저–최고 차이가 2점뿐.
- 결론: **75%**가 두 평가 모두에서 좋은 값이야. BERT의 15% 근처(10–20%)는 둘 다 나빠. → p.23 "a high ratio of 75% - 80% is about optima"의 근거 그래프.
- 너무 많이 가리면(90%) 남은 정보가 너무 적어서 다시 나빠져. "가릴수록 좋다"도 아니야.
- 함정: "Fine-tuning accuracy peaks exactly at 75%" → False (그래프상 최고는 60%의 85.0, 50%·70%·75%는 84.9로 0.1 차이). "Linear probing is less sensitive to the mask ratio than fine-tuning" → False (lin이 훨씬 민감). "A 15% mask ratio, as in BERT, works best for MAE" → False.

---

## Analysis: Mask Token [M] in Encoder (p.31)

슬라이드 텍스트:
- Encoder w/[M] is default in BERT
- Big domain gap for linear probing
  - Pre-train sees 25% of the images only, while evaluation sees 100%

표 (회색 칸 = 기본값):

| case | ft | lin | FLOPs |
|---|---|---|---|
| encoder w/ [M] | 84.2 | 59.6 | 3.3× |
| **encoder w/o [M]** (기본, MAE) | **84.9** | **73.5** | **1×** |

**설명**
- 바꾼 것: mask token [M]을 **encoder 입력에도 넣나**(BERT 방식) vs **decoder에만 넣나**(MAE 방식).
- **w/ [M]** (BERT 방식): encoder가 가린 자리에도 [M] token을 받아서 전체 token(100%)을 처리해. → lin **59.6**, ft 84.2, 계산량 **3.3×**.
- **w/o [M]** (MAE): encoder는 보이는 25% token만 처리. → lin **73.5**, ft 84.9, 계산량 **1×**. **더 정확하고 더 싸.**
- "Big domain gap for linear probing" 읽는 법:
  - **domain gap** = 학습 때 본 입력과 평가 때 보는 입력의 **분포 차이**.
  - w/ [M]이면 pre-training 때 encoder 입력 token의 75%가 **[M]이라는 인공 token**이야. 평가(downstream) 때는 사진을 다 보여 주니까 **[M]이 하나도 없어**. encoder가 학습 때 한 번도 못 본 모양의 입력을 받는 거야. (해석)
  - lin은 encoder를 얼려서 이 차이를 못 메워 → 59.6으로 크게 떨어져. ft는 encoder를 다시 학습하니까 차이를 대부분 메워 → 84.2로 조금만 떨어져. (해석, 슬라이드엔 "for linear probing"까지만)
  - ← 슬라이드 sub-bullet "Pre-train sees 25% of the images only, while evaluation sees 100%"는 w/ [M] encoder의 gap을 설명한 문장이야 (학습 땐 가려진 입력, 평가 땐 전체 입력). **시험 답안엔 이 슬라이드 문장을 그대로 써도 돼.** 같은 현상을 더 풀면 "[M] token이 학습 땐 encoder 입력의 75%인데 평가 땐 0%"라서, encoder가 학습 때 못 본 입력 분포를 평가에서 받는다는 뜻이야 (해석, 슬라이드엔 없음). MAE(w/o [M])도 학습 땐 visible patch 25%만, 평가 땐 전체를 받지만 둘 다 진짜 patch라서 이 gap이 훨씬 작아 (해석).
- FLOPs (Floating-point operations, 계산량): w/ [M]은 encoder가 4배 많은 token을 처리해서 전체 계산이 3.3×야 (분해 방식은 슬라이드에 없음).
- 함정: "Putting [M] in the encoder, as in BERT, improves linear probing" → False (59.6 vs 73.5). "MAE's encoder processes mask tokens" → False. "The w/ [M] encoder is cheaper" → False (3.3×).
- RL 비유 (시험 범위 아님): 학습 관측에만 있고 배치(deploy) 환경엔 없는 인공 신호 → **sim-to-real gap**과 같은 종류의 문제야. frozen 상태로 쓰면(lin) 그 gap을 그대로 맞아.

---

## Analysis: Reconstruction Target (p.32)

슬라이드 텍스트:
- Pixels with normalization: per-patch -- minus mean, divide by std
- PCA: only low-frequency component is retained
- dVAE token: from DALLE, expensive to compute

cite: [Ramesh et al, ICML 2021] [Bao et al, ICLR 2022]

표 (회색 칸 = ablation 기본값, 굵은 숫자 = 최고):

| case | ft | lin |
|---|---|---|
| pixel (w/o norm) (회색 기본) | 84.9 | 73.5 |
| **pixel (w/ norm)** | **85.4** | **73.9** |
| PCA | 84.6 | 72.3 |
| dVAE token | 85.3 | 71.6 |

**설명**
- 바꾼 것: decoder가 **무엇을** 복원하나(= 복원 target).
- **pixel (w/o norm)**: 가린 patch의 원래 pixel 값 그대로.
- **pixel (w/ norm)**: patch **하나마다** pixel 값의 평균(mean)을 빼고 표준편차(std)로 나눈 값. "per-patch"라서 patch별 밝기·대비 차이를 없애고, patch 안의 **상대적인 무늬·명암 변화**를 맞히게 해. → **최고 85.4 / 73.9**.
- **PCA** (Principal Component Analysis): patch를 분산이 큰 몇 개 방향(주성분)으로만 표현하는 압축. 큰 성분 = 느리게 변하는 성분 = **low-frequency**(부드러운 색 덩어리)라서 세부 무늬(high-frequency)가 빠져. → 84.6 / 72.3으로 pixel보다 낮아. "디테일을 버린 target은 손해".
- **dVAE token**: DALL-E가 쓰는 dVAE(discrete VAE, 사진을 정해진 단어장의 번호들로 바꾸는 tokenizer)로 patch를 **번호(discrete token)**로 바꾸고 그 번호를 맞히게 함. BERT가 단어 번호를 맞히는 것과 같은 방식이고, BEiT [Bao ICLR 2022]가 쓴 target이야. → ft 85.3으로 norm pixel과 비슷하지만 lin 71.6으로 더 낮아. 게다가 tokenizer를 따로 미리 학습해야 해서 비싸 ("expensive to compute", 이유 부분은 해석).
- 결론: **단순한 normalized pixel**이 tokenizer 같은 추가 부품 없이도 제일 좋아.
- ← 슬라이드는 최종 모델이 어느 target을 쓰는지 말하지 않아. 회색(이 ablation들의 기본값)은 w/o norm이고, 최고 성능은 w/ norm이야.
- p.40과 연결: 표의 **BEiT** 행 pre-train data가 "IN1K+DALLE"인 이유가 이 dVAE tokenizer(DALL-E 쪽 data로 학습됨)야.
- 함정: "PCA retains the high-frequency components" → False (low-frequency only). "dVAE tokens give the best linear probing accuracy" → False (71.6, 가장 낮음). "Pixel normalization is computed over the whole image" → False (**per-patch**). "dVAE token targets are cheap to compute" → False.
- RL·VLA 비유 (시험 범위 아님): continuous 값 회귀(pixel MSE) vs **discrete token 분류**(dVAE) 선택은 VLA의 action head가 action을 **bin token**으로 낼지 **continuous**(flow matching 등)로 낼지와 같은 결의 선택이야. MAE에선 continuous 회귀가 이겼어.

---

## Analysis: Augmentations (p.33)

슬라이드 텍스트:
- MAE can work with minimal data augmentation

표 (회색 칸 = 기본값):

| case | ft | lin |
|---|---|---|
| none | 84.0 | 65.7 |
| crop, fixed size | 84.7 | 73.1 |
| **crop, rand size** (기본) | **84.9** | **73.5** |
| crop + color jit | 84.3 | 71.9 |

**설명**
- **data augmentation**: 같은 사진을 자르거나 색을 바꿔 변형본을 만들어 학습에 쓰는 것.
- MAE는 **crop(무작위 크기로 자르기)만**으로 최고야. **color jitter**(밝기·색조 흔들기)를 더하면 오히려 내려가(84.3 / 71.9).
- augmentation을 **아예 안 해도(none)** ft 84.0으로 크게 무너지지 않아. 단 lin은 65.7로 떨어져.
- "**minimal**"이 핵심 단어야. "no augmentation"이 아니야. 기본값은 crop이 들어가 있어.
- 왜 적은 augmentation으로 될까 (해석, 슬라이드엔 이유 없음): 매 iteration **random masking**이 다른 patch를 가려서 매번 다른 문제가 돼. masking 자체가 augmentation 역할을 해.

## Analysis: Augmentations — Siamese 비교 (p.34)

슬라이드 텍스트:
- MAE can work with minimal data augmentation
- For Siamese learning, augmentation is crucial

그림: 표(p.33과 같음) + 오른쪽 도식 — 강아지 사진 → **1st view** $x_1$ / **2nd view** $x_2$ → 각각 **encoder** (둘 사이 "**weight sharing**") → $p_1$, $p_2$ → "**similarity**"

**설명**
- **Siamese**: 같은 weight를 공유하는 encoder 두 갈래에 **같은 사진의 서로 다른 view**를 넣고 출력이 비슷하게 만드는 구조. SimCLR · BYOL 같은 contrastive / Siamese 방법이 이 모양이야 (p.6, L04 p.23).
- Siamese에선 **augmentation이 곧 문제 정의**야. augmentation이 없으면 두 view가 똑같아서 "같은 걸 같다고 하기"라는 너무 쉬운 문제가 돼. 그래서 "crucial". (해석, 슬라이드엔 이유 없음. L04 p.4 "Proper data augmentation setup is critical …"과 같은 맥락)
- 중간 범위 연결: L04 p.4 "Proper data augmentation setup is **critical** for learning good and generalizable embedding features" (contrastive learning의 heavy augmentation).
- 대비 한 줄: **Siamese = augmentation이 학습 신호를 만듦**, **MAE = masking이 학습 신호를 만듦** → MAE는 augmentation에 덜 의존해.
- 함정: "MAE requires heavy data augmentation such as color jittering" → False. "For Siamese learning, augmentation is optional" → False (crucial). "MAE uses no data augmentation at all" → False (minimal = crop).

---

## Scalability and Beyond (p.35)

섹션 표지. 슬라이드 텍스트: "Scalability and Beyond"

**설명**: p.42 take-away "Masked auto-encoders can serve as scalable vision learners"의 근거 섹션이야. 더 오래(p.36), 더 큰 모델로(p.37–40), 더 긴 token 열로(p.41) 키워도 성능이 계속 오르나?

---

## Scalability: Longer Training (p.36)

슬라이드 텍스트:
- Wall-clock speed still efficient thanks to MAE design

그래프 (x축 epochs, **log-scale**):

| epochs | 100 | 200 | 400 | 800 | 1600 |
|---|---|---|---|---|---|
| fine-tuning | 82.3 | 83.3 | 84.3 | 84.9 | **85.1** |
| linear probing | 57.3 | 64.4 | 69.7 | 73.5 | **75.1** |

**설명**
- **epoch**: 전체 data를 한 번 다 보는 단위. **wall-clock**: 실제 걸린 시간(시계 기준).
- 1600 epochs까지 ft·lin 둘 다 **계속 올라**. 포화(saturation)가 안 보여. x축이 log라서 epoch를 2배씩 늘린 거야. ft는 오름폭이 줄어들지만(84.9 → 85.1) lin은 1600에서도 +1.6.
- 기본값 800 epochs의 점이 84.9 / 73.5 = 다른 ablation 표의 회색 칸과 같아.
- "Wall-clock speed still efficient thanks to MAE design": 슬라이드는 "MAE design" 덕이라고만 해. 구체적으로는 **큰 encoder가 25% token만** 보는 설계(p.25)로 이해하면 돼 (연결은 해석).
- 함정: "MAE's accuracy saturates after 400 epochs" → False. "Long training is impractical because MAE's encoder processes all patches" → False.

---

## Scalability: Larger Models (p.37)

슬라이드 텍스트: "Scalability: Larger Models" (그래프)

그래프:
- x축 **params (M)** (모델 parameter 수, 백만 단위: 0–600+), y축 **fine-tuning accuracy** (76–88)
- 선 4개:
  - **MAE, IN1K** (파랑 실선 ×): ViT-B/16 ≈ 83.6 → ViT-L/16 ≈ 85.9 → ViT-H/14 ≈ 86.9
  - **supervised, IN1K, our impl.** (점선-대시 ×): ≈ 82.3 → 82.6 → 83.1
  - **supervised, IN1K [16]** (긴 대시 ○): ViT-B ≈ 77.9 → ViT-L ≈ 76.5 (큰 모델이 **더 낮음**)
  - **supervised, JFT300M [16]** (점선 +): ≈ 84.2 → 87.6 → 88.4
  - (값은 그래프에서 눈으로 읽은 대략값. [16]은 원 논문 참고문헌 번호 그대로)

**설명**
- **ViT-B/16, L/16, H/14**: Base < Large < Huge 순으로 커지는 ViT. 뒤 숫자 16·14 = patch 한 변의 pixel 수.
- **supervised, IN1K**: ImageNet-1K label로 처음부터 학습. [16]에선 ViT-L이 ViT-B보다 **낮아**. 원인은 슬라이드에 없지만, 큰 모델을 작은 labeled data로만 학습하면 생기는 과적합(overfitting, 학습 data에만 맞춰짐)이 흔한 설명이야 (일반 배경). "our impl." = MAE 저자들이 직접 구현해 학습한 supervised baseline (슬라이드엔 범례 이름만)이고, 이것도 B → H에서 약 +0.8뿐이야.
- **MAE, IN1K**: **같은 ImageNet-1K 사진만**(label 없이) pre-training하고 fine-tuning했는데 모델이 클수록 꾸준히 올라. 300M장 label data(JFT300M)로 supervised 학습한 선 바로 아래(약 0.6–1.7점 차이)까지 따라가. 단 JFT300M supervised가 여전히 위야.
- 즉 "**extra data 없이도** 큰 모델을 제대로 키울 수 있게 해 준다"가 이 그래프의 메시지야.

## Scalability: Larger Models — +4% · SOTA (p.38)

슬라이드 텍스트:
- +4%
- new SOTA on ImageNet-1K (no extra data): 87.8%

그래프: p.37과 같음 + 오른쪽 위아래 화살표 "**+4%**". 화살표는 ViT-H/14 쪽에서 MAE 선(≈ 86.9)과 supervised IN1K our impl. 선(≈ 83.1) 사이를 가리키는 걸로 보여 (해석: 86.9 − 83.1 ≈ 3.8 ≈ 4. 슬라이드엔 어느 선끼리인지 안 적혀 있음).

**설명**
- **+4%**: 슬라이드엔 비교 대상 표기가 없어. 그래프로는 가장 큰 모델(ViT-H)에서 MAE pre-training이 supervised(IN1K, our impl.)보다 fine-tuning accuracy가 약 4점 높다는 뜻으로 읽혀 (해석). 확실한 건 "**label 없는 MAE가 같은 IN1K의 supervised보다 높다**"까지야.
- **SOTA** (State Of The Art): 그 시점 최고 기록. "no extra data" = ImageNet-1K 말고 다른 data를 안 씀.
- ← **87.8%는 그래프의 ViT-H/14 점(≈ 86.9)보다 높아**. 그래프 밖 설정의 숫자로 보여 (p.39 표의 ViT-H₄₄₈처럼 입력 해상도를 키운 설정일 가능성, 슬라이드엔 설명 없음). 시험에선 "87.8% on ImageNet-1K without extra data"로만 기억.
- 함정: "MAE's new SOTA on ImageNet-1K used JFT-300M as extra data" → False (no extra data). "Supervised training on IN1K scales better with model size than MAE" → False.

---

## Scalability: Larger Models — transfer 분류 · robustness (p.39)

슬라이드 텍스트:
- new SOTA on 5 large-scale classification datasets
- new SOTA on 4 ImageNet robust evaluations

표 1 (분류 transfer):

| dataset | ViT-B | ViT-L | ViT-H | ViT-H₄₄₈ | prev best |
|---|---|---|---|---|---|
| iNat 2017 | 70.5 | 75.7 | 79.3 | **83.4** | 75.4 [50] |
| iNat 2018 | 75.4 | 80.1 | 83.0 | **86.8** | 81.2 [49] |
| iNat 2019 | 80.5 | 83.4 | 85.7 | **88.3** | 84.1 [49] |
| Places205 | 63.9 | 65.8 | 65.9 | **66.8** | 66.0 [19]† |
| Places365 | 57.9 | 59.4 | 59.8 | **60.3** | 58.0 [36]‡ |

표 2 (robustness):

| dataset | ViT-B | ViT-L | ViT-H | ViT-H₄₄₈ | prev best |
|---|---|---|---|---|---|
| IN-Corruption ↓ [27] | 51.7 | 41.8 | **33.8** | 36.8 | 42.5 [32] |
| IN-Adversarial [28] | 35.9 | 57.1 | 68.2 | **76.7** | 35.8 [41] |
| IN-Rendition [26] | 48.3 | 59.9 | 64.4 | **66.5** | 48.7 [41] |
| IN-Sketch [60] | 34.5 | 45.3 | 49.6 | **50.9** | 36.0 [41] |

**설명**
- 표 1: ImageNet에서 pre-training한 MAE encoder를 **다른 분류 dataset**(iNat = 생물 종 분류, Places = 장소 분류)에 fine-tuning. **ViT-H₄₄₈ 기준으로** 5개 모두 이전 최고(prev best)를 넘음 (Places205는 ViT-H 65.9가 66.0에 못 미치고, H₄₄₈ 66.8에서 넘어). B → L → H → H₄₄₈로 갈수록 올라.
- 표 2: **robustness**(변형된 입력에도 버티는 힘) 평가. ImageNet 사진을 망가뜨리거나(Corruption) 일부러 헷갈리게 고르거나(Adversarial) 그림·스케치로 바꾼(Rendition, Sketch) 버전. 4개 모두 prev best를 넘음.
- **IN-Corruption ↓**: 화살표 ↓ = **낮을수록 좋은** 값(오류율 계열). 여기선 최고가 ViT-H(33.8)야. H₄₄₈(36.8)이 아니야.
- **ViT-H₄₄₈**: 아래첨자 448 = 입력 해상도 448×448로 보여 (해석, 슬라이드엔 설명 없음).
- 숫자 자체는 시험 비중 낮음. "ViT-H₄₄₈ 기준 5개 분류 + 4개 robustness에서 SOTA, 대체로 모델이 클수록 좋아짐"만. 단 IN-Corruption(낮을수록 좋음)은 ViT-H(33.8)가 H₄₄₈(36.8)보다 좋아.

---

## Scalability: Larger Models — detection · segmentation (p.40)

슬라이드 텍스트:
- COCO detection: +4.0%
- ADE20K segmentation: +3.7%

표 (빨간 동그라미 = 비교 기준 두 칸):

| method | pre-train data | COCO ViT-B | COCO ViT-L | ADE20K ViT-B | ADE20K ViT-L |
|---|---|---|---|---|---|
| supervised | IN1K w/ labels | 47.9 | (49.3) | 47.4 | (49.9) |
| MoCo v3 | IN1K | 47.9 | 49.3 | 47.3 | 49.1 |
| BEiT | IN1K+DALLE | 49.8 | **53.3** | 47.1 | 53.3 |
| MAE | IN1K | **50.3** | **(53.3)** | **48.1** | **(53.6)** |

(슬라이드엔 두 표가 따로 있음. 지표 이름은 슬라이드에 없음.)

**설명**
- **COCO detection**: 사진 속 물체를 box로 찾는 task. **ADE20K segmentation**: pixel마다 class를 매기는 task. MAE encoder를 이 task들의 backbone으로 옮겨서 학습.
- +4.0% = MAE ViT-L 53.3 − supervised ViT-L 49.3. +3.7% = 53.6 − 49.9. 둘 다 **supervised pre-training(label 있는 IN1K) 대비** 차이야.
- **MoCo v3**: L05 MoCo 계열의 후속으로, contrastive 학습을 ViT에 쓴 방법 (슬라이드엔 표의 이름만). MAE보다 낮아.
- **BEiT**: 앞 p.32의 dVAE token target 방식. pre-train data에 **DALLE**가 붙은 건 dVAE tokenizer를 쓰기 때문. COCO ViT-L에선 MAE와 같은 53.3이지만 MAE는 **IN1K만** 써.
- 함정: "MAE's +4.0% on COCO is measured against MoCo v3" → False (슬라이드 동그라미는 supervised 칸). "MAE needs the DALL-E tokenizer like BEiT" → False.

---

## Scalability: Sequence Length (p.41)

슬라이드 텍스트:
- Longer sequence length during pre-training, but fixed length during downstream transfers

cite: [Hu et al, arXiv 2202.04639] ← slide엔 "arXiv 2202.04639" (다른 논문 번호). 그 번호는 Bai et al., "Point-Level Region Contrast for Object Detection Pre-Training"(2022-02)이야. 저자(Hu et al.)와 내용(pre-training sequence length)이 2210.07224와 맞아서 슬라이드에 번호가 잘못 적힌 것으로 보여. 시험에선 번호 말고 "Hu et al."만 기억. 실제 논문: "Exploring Long-Sequence Masked Autoencoders", Hu, Debnath, Xie & Chen, arXiv:2210.07224 (2022-10).

그래프 두 개 (x축 **pretraining sequence length L**: 200–1000, y축 **COCO detection box AP^b**: 50–55):
- 왼쪽 **COCO pre-training**: ViT-L ≈ 52.1 → 53.0 → 53.6 → 54.1 → 54.3 (계속 오름) · ViT-B ≈ 50.4 → 51.1 → 51.5 → 51.7 → 51.4 (중간에 최고, 끝에서 살짝 내림)
- 오른쪽 **ImageNet-1K pre-training**: ViT-L ≈ 53.2 → 53.7 → 53.9 → 54.0 → 54.0 · ViT-B ≈ 50.4 → 50.7 → 51.2 → 51.0 → 50.6
- (값은 눈으로 읽은 대략값)
- x축 점 위치: 눈금은 200 단위지만 점은 눈금에서 조금씩 어긋나 있어. 눈금 간격으로 환산하면 ≈ 196 / 400 / 576 / 784 / 1024 부근이야 (추정, 슬라이드엔 값 없음). 아래 값은 이 점 순서대로야.

**설명**
- **sequence length L**: 사진을 patch로 나눈 token 열의 길이로 보여 (해석, 슬라이드엔 정의 없음). MAE encoder는 이 중 visible token만 받으니 "encoder가 실제로 처리하는 token 수"와는 다를 수 있어. 정확한 정의와 L을 늘린 방법은 슬라이드에 없어.
- 실험 설정: pre-training 때만 L을 길게 하고, downstream(COCO detection) 때는 L을 **고정**해. 그래서 downstream 계산량은 안 늘어.
- 결과: pre-training L을 늘리면 detection이 대체로 좋아져. **ViT-L**은 COCO로 pre-training한 왼쪽 그래프에선 끝까지 오르고(≈ 52.1 → 54.3), ImageNet-1K로 pre-training한 오른쪽에선 L ≈ 784 부근 이후 평평해(54.0 → 54.0). **ViT-B**는 두 그래프 모두 중간(COCO 쪽 ≈ 784, IN1K 쪽 ≈ 576 부근)에 최고였다가 내려가. 패널 제목은 pre-training에 쓴 dataset이고, 평가는 둘 다 COCO detection AP^b야 (y축 라벨).
- 의미: 모델 크기(p.37–40)·학습 길이(p.36)에 더해 **token 수**도 키울 수 있는 축이야. 단 효과는 큰 모델에서 더 분명해.
- 함정: "Longer sequences are used during both pre-training and downstream transfer" → False (downstream은 fixed). "Longer pre-training sequences help ViT-B more than ViT-L" → False (그래프상 반대).

---

## Take-aways (p.42)

슬라이드 텍스트:
- Self-supervised learning aims at scalable representation learning
- Masked auto-encoders can serve as scalable vision learners
- Exciting years ahead in this direction!

**설명**
- 한 줄 정리: label 없이(self-supervised) **키울수록 계속 좋아지는**(scalable) representation을 배우는 게 목표고, MAE가 vision에서 그 역할을 할 수 있다.
- "scalable"의 근거 = p.36(더 오래) · p.37–40(더 큰 모델, 더 많은 downstream task) · p.41(더 긴 sequence, 단 p.41은 MAE 원 논문이 아니라 **후속 연구(Hu et al., 2022)**의 결과야.). 효율의 근거 = p.25 · p.31(encoder가 visible token만).
- 두 번째 문장은 원 논문 제목 "Masked Autoencoders Are **Scalable Vision Learners**"와 같은 말이야.

---

## Next Week.. (p.43)

슬라이드 텍스트:
- Self-supervised learning from masked video and audio..

**설명**
- 슬라이드는 "다음 주 = masked video and audio"라고 하지만, L01 p.4 일정표상 W15(12/10)는 **Final Quiz**이고 VideoMAE+는 그다음 W16(12/17)이야. 즉 이 내용은 일정상 **기말 뒤** 강의라 **기말 시험 범위 아님** (기말 범위 W10–W14).

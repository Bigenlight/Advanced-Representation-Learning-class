<!-- DRAFT | lecture: 12_Masked_Autoencoders | chunk: 01 | pages 1–19 -->

## Title (p.1)

슬라이드 텍스트:
- Advanced Representation Learning (고급표현학습)
- Instructor: Donghyeon Cho
- The Department of Computer Science
- Hanyang University

**설명**
- 강의 12 표지야. 주제는 **Masked Autoencoders (MAE)**이고, 기말 범위(W10–W14)의 **마지막 강의**(W14, 12/3)야.
- L08–L11은 "label을 **덜** 쓰는" 방법이었어 (약한 label · 골라서 다는 label). L12는 아예 **label을 하나도 안 쓰는** self-supervised learning으로 돌아와.
  - 중간 범위 L02–L05가 self-supervised였어. L02의 pretext task, L03–L05의 contrastive learning이 그쪽이야.
  - MAE는 그중 **"가린 부분을 복원하기"** 계열이야. L02의 Context Encoders(inpainting, L02 p.24–28)가 같은 계열의 조상이야.
- 표지엔 강의 제목이 따로 없어. 제목은 PDF 메타데이터 제목("[W12] Masked Auto Encoders")과 p.2 목차에서 와.
  - 메타데이터의 [W12]는 원본 슬라이드 덱 번호야. 이 수업 일정(L01 일정표)으론 **W14 (12/3)** 강의야.

---

## Contents of Table (p.2)

슬라이드 텍스트:
- 1. Introduction to Masked Autoencoders
- 2. How Masked Autoencoders Work
- 3. Key Design Principles
- 4. Understanding MAE
- 5. Scalability and Beyond

**설명**
- 제목 "Contents of Table"은 L08–L11과 같은 표기야 ← "Table of Contents"의 순서가 바뀐 표기, 원문 유지.
- 목차 다섯 항목이 본문 섹션 구분 슬라이드(p.3, 8, 20, 27, 35)와 그대로 맞아. 노트·학습 페이지 파트도 이 다섯 개야.
- 이 chunk(p.1–19)는 1번(무엇이고 왜 필요한가)과 2번(어떻게 동작하나)까지야. 3–5번(왜 이렇게 설계했나, 분석, scaling)은 chunk_02.

---

## Section: Introduction to Masked Autoencoders (p.3)

슬라이드 텍스트:
- Introduction to Masked Autoencoders

**설명**
- 섹션 구분 슬라이드야. p.4–7이 이 섹션이야: self-supervised learning이 뭔지(p.4–5) → 두 갈래(p.6) → 그중 MAE가 뭔지(p.7).

---

## Self-Supervised Learning (p.4)

슬라이드 텍스트:
- Pre-train representations without labels for downstream tasks
- 그림: 케이크 단면 사진이 든 큰 원 안에 "unsupervised pre-training". 케이크 맨 위 체리를 빨간 화살표가 가리켜. 원에서 오른쪽으로 선 세 개가 뻗어 작은 원 세 개로 이어져:
  - "image classification" (고양이 사진)
  - "object detection and segmentation" (거리 사진 위에 색칠된 물체 영역)
  - "⋮"
  - "human understanding" (사람 두 명 위에 관절 skeleton)

**설명**
- 한 문장이 self-supervised learning(SSL)의 정의야: label 없이 representation을 먼저 학습(**pre-train**)해 두고, 그걸 여러 **downstream task**에 가져다 써.
  - **representation**: 사진 같은 raw data를 network가 바꿔 놓은 feature vector. 좋은 representation이면 그 위에 작은 classifier만 얹어도 일이 잘 돼.
  - **pre-train**: 본래 하려는 일 전에, 큰 data로 network를 미리 학습해 두는 단계.
  - **downstream task**: pre-train한 network를 가져다 실제로 풀려는 일. 여기선 분류 · detection/segmentation · 사람 자세 이해.
- 그림 읽기: 큰 원(케이크) = label 없이 하는 pre-training. 한 번 만든 pre-training이 오른쪽 여러 task로 **갈라져** 쓰인다는 게 요점이야. "⋮"는 이 밖에도 더 있다는 뜻이야.
- L02 p.16 "Pretext task → Downstream task"와 같은 틀이야. 차이는 L12의 pretext가 "가린 patch 복원" 하나라는 점이야.

> 보충 (슬라이드 밖, 시험 범위 아님): 케이크 그림은 Yann LeCun의 유명한 비유(NIPS 2016)에서 온 것으로 보여. "지능이 케이크라면 몸통은 unsupervised(self-supervised) learning, 겉의 icing은 supervised learning, 위의 체리는 reinforcement learning"이야. RL이 체리라서, 정보량으로 보면 RL reward 신호가 제일 적다는 농담이야. 슬라이드엔 이 설명이 없어서 그림의 빨간 화살표가 정확히 무슨 뜻인지는 확인 못 했어.

---

## Self-Supervised Representation Learning (p.5)

슬라이드 텍스트:
- Scalable: use unlimited data to train unlimited-sized models
- Tremendously successful in NLP
- 그림: 둥근 상자 두 개
  - "Language": Google 로고 + BERT 캐릭터, OpenAI GPT-3
  - "Vision": 빨간 물음표 옆에 선 사람 인형
- cite: [Devlin et al, NAACL 2019] [Brown et al, NeurIPS 2020]

**설명**
- **Scalable**: 슬라이드 정의는 "use unlimited data to train unlimited-sized models"야. SSL은 label이 필요 없으니 data를 **사실상 무한히** 쓸 수 있고, 그래서 model도 **아주 크게** 키울 수 있다는 뜻이야.
  - "키울수록 성능이 계속 오른다"는 주장은 이 슬라이드가 아니라 p.21(ViT "Scalable — with larger models — on larger datasets")과 5장 scaling(p.35–)에서 나와.
  - supervised learning은 label 단 data만큼만 쓸 수 있어. label을 다는 비용이 data 크기의 상한이 돼 (L02 p.6–8 labeling의 어려움).
- NLP에서 대성공: 두 cite가 그 예야.
  - [Devlin et al, NAACL 2019] = **BERT** ("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"). 문장 속 단어 일부를 가리고 맞히게 해 (masked language modeling, L02 p.14).
  - [Brown et al, NeurIPS 2020] = **GPT-3** ("Language Models are Few-Shot Learners"). 다음 단어를 예측해.
  - 둘 다 정답 단어가 문장 안에 이미 있어서 label이 필요 없어.
- (해석) "Vision" 상자엔 빨간 물음표 그림뿐이고 질문 문장은 없어. "vision에서는 어떻게 하나?"를 던지는 그림으로 읽혀. p.7이 "BERT-like algorithm, but with crucial design changes for vision"으로 답하는 흐름이야.

---

## Self-Supervised Learning: two families (p.6)

슬라이드 텍스트:
- Contrastive / Siamese
  - 도식: $x$에서 화살표 두 개가 $x'$, $x''$로 갈라져. 각자 오른쪽으로 좁아지는 사다리꼴(encoder)로 들어가고, 두 출력 끝을 휘어진 양방향 화살표가 이어.
- Reconstructive / Auto-Encoding
  - 도식: $\hat{x}$ → 오른쪽으로 좁아지는 큰 사다리꼴 → 작은 사각형 → $x$
- cite: [Chen et al, ICML 2020] [He et al, CVPR 2022]

**설명**
- SSL을 두 갈래로 나눴어.
- **Contrastive / Siamese** ([Chen et al, ICML 2020] = SimCLR, L04 p.23–29)
  - $x$ 한 장을 augmentation(자르기·색 바꾸기 같은 변형)으로 두 view $x'$, $x''$로 만들어.
  - 두 view를 같은 모양의 encoder 두 개(보통 weight를 공유)에 넣어. **Siamese**는 "쌍둥이 network"라는 뜻이야 (L03 p.8).
  - 휘어진 화살표 = 두 출력을 **비교**해서 가깝게 만든다는 표시야. 학습 신호는 "두 view의 **representation**이 서로 맞나"에서 와.
- **Reconstructive / Auto-Encoding** ([He et al, CVPR 2022] = MAE)
  - 화살표 방향: $\hat{x}$ → 큰 사다리꼴 → 작은 사각형 → $x$. 도식엔 글자 라벨이 없어서 아래는 **읽는 법(해석)**이야.
  - $\hat{x}$는 **망가뜨린(가린) 입력**, $x$는 **복원 대상(원본)**으로 읽혀 ← 슬라이드가 $\hat{x}$를 정의하진 않아. 원본을 넣어 원본을 내는 게 아니라는 점이 요점이야.
  - 큰 사다리꼴은 encoder(입력을 representation으로 바꿈), 작은 사각형은 decoder(representation에서 다시 원본을 그려 냄)로 읽혀 (p.12 MAE 그림과 맞춰 본 해석).
  - 학습 신호는 "출력이 원본 **pixel**과 맞나"에서 와. 비교 대상이 다른 view가 아니라 **data 자체**야.
- 그림에서 decoder 사각형이 encoder 사다리꼴보다 작게 그려져 있어 ← MAE의 "큰 encoder + 작은 decoder"(p.25)를 미리 보여 주는 모양으로 읽혀 (해석).
- **autoencoder**: encoder로 representation을 만들고 decoder로 원래 입력을 다시 만드는 network (고전적 autoencoder는 보통 작게 압축해). 입력이 곧 정답이라 label이 필요 없어. 입력을 일부러 망가뜨리고 원본을 맞히게 하면 그냥 복사로는 못 풀어서, 더 쓸모 있는 feature를 배워 (해석).

| | Contrastive / Siamese | Reconstructive / Auto-Encoding |
|---|---|---|
| 입력 | 같은 사진의 두 view $x'$, $x''$ | 망가뜨린 사진 $\hat{x}$ |
| 무엇과 비교 | 두 view의 representation끼리 | 출력과 원본 $x$ (pixel) |
| 대표 (이 슬라이드 cite) | SimCLR (Chen, ICML 2020) | MAE (He, CVPR 2022) |
| 중간 범위 | L03–L05 contrastive 계열 (SimCLR는 L04 p.23–29) | L02 Context Encoders (inpainting, p.24–28) |

- 시험 함정: "MAE is a contrastive method that compares two augmented views" → False. MAE는 reconstructive / auto-encoding 쪽이야.

---

## What is MAE? (p.7)

슬라이드 텍스트:
- Very simple method, but highly effective
- BERT-like algorithm, but with crucial design changes for vision
- Intriguing properties – better scalability and more from analysis
- cite: [Devlin et al, NAACL 2019] [He et al, CVPR 2022]

**설명**
- MAE = **M**asked **A**uto**e**ncoders. 원 논문: He et al., "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022. 슬라이드 cite와 일치.
- 세 bullet이 강의 나머지의 목차 역할을 해.
  1. **"Very simple method, but highly effective"** → 2장(p.8–19). 방법 전체가 "가린다 → 보이는 것만 encode → mask token 채움 → 복원" 네 단계야.
  2. **"BERT-like algorithm, but with crucial design changes for vision"** → 3장(p.20–26).
     - BERT-like: Transformer(ViT)를 써 (p.21–22). BERT처럼 입력 일부를 가리고 맞히는 것도 같아 (p.9–12의 masking; 슬라이드가 "BERT-like"라고 부르는 이유로 읽혀 ← 해석).
     - BERT-unlike: 가리는 비율이 훨씬 높고 (BERT "15% is enough" vs MAE "75% - 80% is about optima", p.23), encoder–decoder 구조가 달라 (p.24–25).
  3. **"Intriguing properties – better scalability and more from analysis"** → 4장 분석(p.27–34) + 5장 scaling(p.35–43).
- "BERT-like"의 BERT는 cite [Devlin et al, NAACL 2019]야. MAE를 "vision판 BERT"로 소개하되, **그대로 옮기면 안 되고 vision에 맞게 바꿨다**는 게 이 강의의 핵심 메시지야.
- "simple"인 이유 (해석): contrastive 방법(L03–L05)에 필요했던 negative sample, 큰 batch, momentum encoder 같은 장치가 없어. 2장 그림에도 그런 부품은 안 나와.

---

## Section: How Masked Autoencoders Work (p.8)

슬라이드 텍스트:
- How Masked Autoencoders Work

**설명**
- 섹션 구분 슬라이드야. p.9–12가 같은 그림을 한 단계씩 늘려 가며 pipeline을 보여 주고, p.13–19는 복원 예시야.

---

## How MAE Works? — Random masking (p.9)

슬라이드 텍스트:
- Random masking
- 그림: 홍학 사진을 5×5 격자로 나눈 "input". 대부분 칸이 회색(가려짐)이고 몇 칸만 사진이 보여.

**설명**
- 1단계: 사진을 겹치지 않는 작은 정사각형 조각(**patch**)으로 나누고, 그중 **무작위로** 대부분을 가려.
  - 회색 칸 = 가려진(masked) patch. 사진이 보이는 칸 = 남긴(visible) patch.
  - 이 그림에선 25칸 중 8칸이 보여 ← 그림 칸 수는 도식용이야. 실제 비율은 p.23·25의 75%.
- "Random"이 포인트야. 어디를 가릴지 규칙 없이 고르니까, network가 특정 위치만 외워서 풀 수가 없어 (해석).
- L02 Context Encoders와 비교 (L02 p.24–25): Context Encoder는 주로 사진 **중앙의 큰 block**을 가렸어. MAE는 **작은 patch 여러 개를 흩어서** 많이 가려. 둘 다 loss는 가려진 영역에서만 계산해 (Context Encoder는 L02 p.25 식의 $\hat{M}\odot$, MAE는 논문).

> 논문 보충 (슬라이드엔 없음): patch를 uniform random으로 고른다. 구현은 patch 순서를 무작위로 섞고(shuffle) 앞쪽 일부만 남긴(keep) 뒤, decoder 앞에서 원래 순서로 되돌려(unshuffle).

---

## How MAE Works? — Encode visible patches (p.10)

슬라이드 텍스트:
- Encode visible patches
- 그림: input 격자 → 화살표 → **보이는 patch 8개만** 세로로 한 줄 → "encoder"(회색 둥근 상자) → 하늘색 네모 8개 세로 한 줄

**설명**
- 2단계: **보이는(visible) patch만** encoder에 넣어. 가려진 patch는 encoder 입력에 아예 없어.
  - 그림에서 encoder로 들어가는 세로줄이 8칸뿐이야. 회색(가려진) 칸은 이 줄에 없어.
  - patch 순서는 격자를 왼쪽 위부터 줄 단위로 읽은 순서야 (그림에서 확인).
- 하늘색 네모 = encoder가 patch마다 만든 **token**(patch 하나를 나타내는 feature vector). 입력 8개 → 출력 8개로 개수가 같아.
- 왜 이렇게 하나 (p.25에서 다시 나와): encoder가 처리하는 token 수가 전체의 일부(75%를 가리면 1/4)라서 계산이 크게 줄어. 그래서 **encoder를 크게** 만들 여유가 생겨. "Large encoder on visible tokens" (p.25).
- encoder는 ViT(Vision Transformer)야 (p.21). ViT는 patch마다 위치 정보(position embedding)를 더해서 넣으니까, 보이는 patch가 원래 어디 있었는지 encoder도 알아 (p.21 그림 "Patch + Position Embedding").

> 논문 보충 (슬라이드엔 없음): encoder는 mask token을 **안 봐**. BERT와 다른 점이야 (p.31 "Encoder w/[M] is default in BERT"). p.31 분석이 이 선택을 실험으로 비교해: 슬라이드가 든 이유는 "Big domain gap for linear probing"이야.

---

## How MAE Works? — Add mask tokens (p.11)

슬라이드 텍스트:
- Add mask tokens
- 그림: p.10 그림 오른쪽에 화살표 → 긴 세로줄. 하늘색 네모(encoder 출력)와 **회색 네모**가 섞여 있고 중간에 "⋮"

**설명**
- 3단계: encoder 출력(하늘색) 사이사이에 **mask token**(회색)을 끼워 넣어서 **전체 patch 수**만큼의 줄을 만들어.
  - **mask token**: "여기 patch가 하나 비어 있어, 채워야 해"를 뜻하는 자리표시 vector야.
  - 하늘색이 끼는 자리 = 원래 보이던 patch 위치. 회색 자리 = 가려진 patch 위치. 줄 길이가 원래 patch 수와 같아져 ("⋮"는 생략 표시).
- 이 단계는 encoder **뒤**에 와. encoder는 mask token을 본 적이 없어 (p.10).
- 이 그림엔 안 나오지만, encoder와 decoder 사이엔 **projection layer**가 있어: "Projection layer to connect the two" (p.25). 순서는 encoder → projection → mask token 추가 → decoder야.

> 논문 보충 (슬라이드엔 없음): mask token은 모든 빈자리에 똑같이 쓰는 **공유 학습 vector 하나**야. 모양이 다 같으니 자리를 구분하려고, decoder에서 모든 token에 positional embedding을 더해. 끼워 넣을 때 shuffle했던 순서를 원래대로 되돌려(unshuffle).

---

## How MAE Works? — Reconstruct (p.12)

슬라이드 텍스트:
- Reconstruct
- 그림: input → encoder → 하늘색 줄 → 하늘색 + 회색 섞인 긴 줄 → "decoder"(작은 회색 둥근 상자) → **분홍(빨강) 네모** 긴 줄 → "target"(가린 데 없는 원본 홍학 사진 격자)

**설명**
- 4단계: decoder가 전체 token 줄을 받아서 patch마다 **pixel 값**을 다시 그려 내. 분홍 줄 = patch마다의 예측이야.
- 정답(**target**) = 원본 사진의 pixel. 그림 맨 오른쪽 "target" 격자는 가린 칸이 없는 원래 홍학이야.
  - 즉 학습 target은 **data 자체**에서 와. teacher network나 pseudo label이 target을 만들지 않아.
  - p.32에선 target 후보를 비교해: raw pixel · patch별 정규화 pixel("minus mean, divide by std") · PCA · dVAE token. 정규화 pixel도 data에서 바로 만든 target이야.
- 그림에서 decoder 상자가 encoder 상자보다 **작아** ← "Small decoder on all tokens" (p.25).
- 전체 흐름 (p.9–12):

```
input 사진 ─ patch로 나눔 ─ random masking (대부분 가림)
   └─ visible patch만 ─▶ encoder (큼) ─▶ visible token
                                  └─ + mask token (빈자리) ─▶ 전체 token 줄
                                                   └─▶ decoder (작음) ─▶ patch별 pixel 예측 ⟷ target (원본 pixel)
```

> 논문 보충 (슬라이드엔 없음): loss는 예측 pixel과 원본 pixel의 **MSE**(평균 제곱 오차)이고, **가려진 patch에서만** 계산해. decoder는 pre-training에만 쓰여 (p.26: 끝나면 버림).

---

## MAE Reconstruction Example (p.13)

슬라이드 텍스트:
- 그림 왼쪽: 나비 사진, 대부분 회색 칸 — "Masked input: 80%"
- 그림 오른쪽: 점선 상자 안 큰 "?" — "You guess?"

**설명**
- 사진의 80%를 가린 입력이야. 남은 20% 조각만 보고 원래 사진을 맞혀 보라는 퀴즈 형식 슬라이드야.
- 사람 눈으로도 주황 띠 조각, 초록 잎 조각 정도만 보여. "나비"라고 짐작하기 쉽지 않아.

---

## MAE Reconstruction Example (p.14)

슬라이드 텍스트:
- "Masked input: 80%" | "MAE's guess"

**설명**
- MAE의 복원 결과가 나와: 날개 모양, 검정–주황 무늬, 초록 배경이 다 자리 잡혀 있어.
- 대신 **흐릿해**. 세밀한 결(texture)은 없어.
  - (해석) pixel MSE로 학습하면, 확실하지 않은 곳은 여러 가능성의 **평균값**을 내는 쪽이 loss가 작아서 흐린 그림이 나와. L02 p.27에서 L2 loss만 쓴 Context Encoder 복원이 흐렸던 것과 같은 현상이야.

---

## MAE Reconstruction Example (p.15)

슬라이드 텍스트:
- "Masked input: 80%" | "MAE's guess" | "Ground truth"

**설명**
- 정답(원본)을 같이 보여 줘. 큰 구조(날개 위치·주황 띠 배치)는 맞고, 더듬이 · 몸통 · 날개 가장자리의 작은 주황 점 · 잎맥 같은 세부는 사라지거나 흐려.
- 요점: MAE는 남은 조각을 **복사**하는 게 아니라, 물체가 어떻게 생겼는지 알아야 채울 수 있는 부분을 채워 (해석).
- 시험 함정: MAE의 목적은 **예쁜 복원 그림이 아니야.** 복원은 학습 신호일 뿐이고, 남겨서 쓰는 건 encoder의 representation이야 (p.26: decoder는 버림).

---

## ImageNet val set (unseen) (p.16)

슬라이드 텍스트:
- ImageNet val set (unseen)
- 그림: 세 장짜리 묶음 8개 (왼쪽 열 4개, 오른쪽 열 4개). 각 묶음은 왼쪽부터 가린 입력 · MAE 복원 · 원본.
  - 시계, 치타, 2층 버스, 그릇장, 요크셔테리어, 곰, 램프, 커피잔

**설명**
- **val set** = validation set. 학습에 쓰지 않은 사진이라 "(unseen)"이야. 학습 사진을 외워서 복원한 게 아니라는 뜻이야.
- 대부분 물체의 윤곽·색·대략적 배치는 맞지만, 개수나 세부는 흐리거나 틀려. 곰 마릿수, 치타 얼굴 무늬, 그릇장 안 그릇처럼 작은 것들이 뭉개져.
- 가린 비율은 이 슬라이드에 적혀 있지 않아 ← 그림만 보면 p.13–15처럼 대부분 가려져 있어.

---

## COCO val set (unseen) (p.17)

슬라이드 텍스트:
- COCO val set (unseen)
- 그림: 세 장짜리 묶음 8개 (가린 입력 · 복원 · 원본). 노란 픽업트럭, 말 타는 기수, 서퍼, 야구 타자, 개, 분홍 배경의 두 사람, 오토바이 많은 거리, 털 긴 소

**설명**
- **COCO** = 여러 물체가 한 장면에 섞인 사진이 많은 dataset이야 (detection·segmentation에 많이 씀).
- ImageNet 사진은 보통 물체 하나가 가운데 있어. COCO는 사람·말·차가 여러 개 섞여 있어서 더 어려운 장면이야.
- (해석) p.28의 pre-training dataset이 ImageNet-1K라는 점과 합쳐 보면, ImageNet으로 학습한 MAE가 **다른 dataset의 복잡한 장면**도 대체로 그럴듯하게 채운다는 걸 보여 주는 슬라이드야.
- 다만 맨 아래 왼쪽 오토바이 거리 장면처럼 사물이 많으면 복원이 회색으로 크게 번져. 소 얼굴·뿔도 뭉개져.

---

## MAE Can Generalize (p.18)

슬라이드 텍스트:
- MAE Can Generalize
- 그림: 왼쪽 "original" (노란 스쿨버스). 오른쪽에 계단식으로 세 쌍: "75% mask" · "85% mask" · "95% mask". 각 쌍은 가린 입력 + 복원.

**설명**
- 같은 버스 사진을 75% → 85% → 95%로 점점 더 많이 가렸어.
  - 75%: 버스 모양·창문 줄·도로가 꽤 또렷해.
  - 85%: 여전히 노란 버스지만 더 흐려.
  - 95%: 남은 조각이 몇 개뿐인데도 "노란 버스 앞면 + 회색 도로"를 내놔 (파란 하늘은 75·85%에서만 보이고, 95%에선 윗부분이 회색으로 흐려져). 아주 흐리고, 버스 모양·각도도 원본과 달라.
- 요점: 단서가 거의 없어도 **그럴듯한(plausible)** 답을 내. 원본을 정확히 맞혔다기보다 "버스는 대략 이렇게 생겼다"를 알고 채우는 거야 (해석).

> 논문 보충 (슬라이드엔 없음, 원 논문 Figure 4 설명): 이 그림은 **75%로 pre-train한** MAE에 그보다 더 많이 가린 입력을 넣은 결과야. 그래서 "generalize"는 "학습 때보다 더 어려운 입력에도 그럴듯하게 답한다"는 뜻으로 읽혀.

---

## MAE Can Generalize (p.19)

슬라이드 텍스트:
- MAE Can Generalize
- 그림: 같은 구성. "original" (버섯 여러 개) → "75% mask" · "85% mask" · "95% mask"

**설명**
- p.18과 같은 실험을 버섯 사진으로 해.
- 75%·85%에선 버섯 여러 개가 유지돼. 95%에선 연분홍 갓 + 갈색 줄기를 가진 버섯 **하나**가 크게 나오고, 원본의 여러 버섯과 배치는 사라져 (배경은 흐린 초록·어두운 색).
- p.18–19 두 장의 메시지: 단서가 아주 적어도 **그럴듯한(plausible) 물체**를 채워 넣어. 원본과 같지는 않아 (버스는 모양이 바뀌고, 버섯은 한 개로 줄어).
- 이 chunk 끝. 다음(p.20–)은 "왜 이렇게 설계했나": BERT와 같은 점(Transformer)과 다른 점(mask ratio, encoder–decoder).

> RL 짝 (슬라이드 밖, 시험 범위 아님): 가린 patch를 채우는 건 partial observability(POMDP)에서 일부만 보고 안 보이는 state를 추론하는 것과 닮았어. MAE target(원본 pixel)은 data에서 바로 오는 정답이라 bootstrapping이 없어. 그래서 TD target처럼 target network·stop-gradient가 필요 없어 (Monte Carlo return이 실제 rollout에서 바로 오는 것과 같은 결).

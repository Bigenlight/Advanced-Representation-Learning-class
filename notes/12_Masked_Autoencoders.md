# 12. Masked Autoencoders (MAE) — 가리고 복원해서 배우는 scalable vision learner

> **한 줄 요약**: label이 하나도 없을 때, **사진의 patch 대부분(75%)을 무작위로 가리고 그 pixel을 복원**하게 시키면 좋은 representation이 생겨. BERT의 "가리고 맞히기"를 vision으로 옮기되, vision에 맞게 두 군데를 바꿨어: **mask 비율을 아주 높게**(BERT 15% → MAE 75%), **큰 encoder는 보이는 patch만, 작은 decoder가 전부**를 봐. 그래서 단순하고, 빠르고, model을 키울수록 계속 좋아져(scalable).
> - **Introduction** (p.3–7): SSL = "Pre-train representations without labels for downstream tasks"(p.4), 매력은 **scalable**(p.5). SSL 두 갈래: Contrastive / Siamese(SimCLR) vs **Reconstructive / Auto-Encoding(MAE)** (p.6). MAE = "BERT-like algorithm, but with crucial design changes for vision" (p.7).
> - **How MAE works** (p.8–19): Random masking → Encode **visible** patches → Add **mask tokens** → Reconstruct (p.9–12). 80%를 가려도 물체 모양을 그럴듯하게 복원하고, 안 본 이미지(ImageNet·COCO val)에서도 돼. 75% · 85% · 95% mask 복원 예시도 있어("MAE Can Generalize", 95%는 많이 흐려짐) (p.13–19).
> - **Key design principles** (p.20–26): BERT-**like** = Transformer(**ViT**, non-overlapping patch token) (p.21–22). BERT-**unlike** = **mask ratio 75%** (p.23) + **asymmetric encoder-decoder** (p.24–25). pre-training 뒤엔 **decoder를 버리고 encoder만** full-sequence input으로 써 (p.26).
> - **Understanding MAE** (p.27–34): ft vs lin (p.28). decoder는 작아도 돼(512-dim, depth는 lin에 중요) (p.29). mask ratio ~75%가 좋아 (p.30). **[M]을 encoder에 안 넣는 게** 더 좋고 3.3배 싸 (p.31). target은 **per-patch normalized pixel**이 최고 (p.32). augmentation은 **minimal**로도 돼("can work"), Siamese는 augmentation이 crucial (p.33–34).
> - **Scalability** (p.35–43): 오래 학습할수록(1600 epochs), model이 클수록(ViT-B → L → H 계속 상승) 좋아져. IN-1K만으로 new SOTA **87.8%** (p.38 박스, 모델 표기 없음 ← 그래프의 ViT-H/14 점은 약 86.9), COCO detection +4.0%, ADE20K segmentation +3.7% (supervised IN-1K 대비, ViT-L, p.40). sequence length는 pre-training 때만 늘려 (p.41). "Masked auto-encoders can serve as scalable vision learners" (p.42).

> 출처: Donghyeon Cho 교수, 고급표현학습 강의자료 `lectures/12_Masked_Autoencoders.pdf` (43p, W14 12/3).
> - PDF 메타데이터 제목은 `[2026][W12] Masked Auto Encoders.pptx`인데, 일정표(`exam/PLAYBOOK.md` 0.2, L01 p.4)엔 **W14 12/3**이야. L08–L11처럼 두 칸 밀려 있어. 시험과는 무관해.
> - 슬라이드 대부분이 그림·그래프·표야. 숫자는 확대해서 읽었어.
> - p.25–26의 cite가 "[Devlin et al, NAACL 2019]"(BERT)로 붙어 있어 ← 그림은 MAE 것인데, 앞 슬라이드(BERT, p.24)의 cite가 복사된 것으로 보여.
> - p.41 cite "[Hu et al, arXiv 2202.04639]" ← 내용(sequence length, COCO box AP)이 맞는 논문은 Hu et al. "Exploring Long-Sequence Masked Autoencoders"이고 arXiv 번호는 **2210.07224**야 (검색 기준). slide의 2202.04639는 다른 논문(Point-Level Region Contrast)의 번호야 (검수자 확인).
> - p.43 "Next Week.. Self-supervised learning from masked video and audio.." ← 기말(W15 12/10) **뒤** 내용이야 (L01 일정: MAE → (Final) → VideoMAE+). **시험 범위 아님.**

> 보충: 원 논문 (웹 확인)
> - **MAE** — He, Chen, Xie, Li, Dollár & Girshick, "Masked Autoencoders Are Scalable Vision Learners", **CVPR 2022** (p.6–7, slide 일치)
> - **ViT** — Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", **ICLR 2021** (p.21–22, slide 일치)
> - **BERT** — Devlin, Chang, Lee & Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", **NAACL 2019** (p.5, 7, 23–24, slide 일치)
> - **GPT-3** — Brown et al., "Language Models are Few-Shot Learners", **NeurIPS 2020** (p.5, slide 일치)
> - **SimCLR** — Chen, Kornblith, Norouzi & Hinton, "A Simple Framework for Contrastive Learning of Visual Representations", **ICML 2020** (p.6, slide 일치, L04 p.23–29)
> - **DALL-E** — Ramesh et al., "Zero-Shot Text-to-Image Generation", **ICML 2021** (p.32, slide 일치). dVAE tokenizer가 여기서 나와.
> - **BEiT** — Bao, Dong, Piao & Wei, "BEiT: BERT Pre-Training of Image Transformers", **ICLR 2022** (p.32, 40, slide 일치). DALL-E의 dVAE token을 target으로 쓰는 masked image modeling이야.
> - **Long-sequence MAE** — Hu, Debnath, Xie & Chen, "Exploring Long-Sequence Masked Autoencoders", arXiv **2210.07224** (2022) (p.41, ← slide엔 arXiv 2202.04639 (다른 논문 번호))

**기말 흐름에서 이 강의의 자리**: 기말 범위(W10–W14)의 **마지막 강의**야.
1. 기말 범위는 "**annotation을 덜 쓰면서 모자란 supervision을 어떻게 메우나?**" 한 질문으로 꿸 수 있어.
   - L08–L09 (weakly-supervised): label을 **약하게** 줘 (image label → box·pixel target은 모델이 찾음).
   - L10–L11 (active learning): label은 사람이 정식으로 달되, **어느 sample에 달지**를 모델이 골라.
   - **L12 (MAE)**: label을 **아예 안 줘(0개)**. **data 자체를 가려서** 가린 patch의 원래 pixel을 target으로 써.
2. 중간 범위와 이어져. 같은 계열을 이미 봤어.
   - L02 p.14: BERT = "Fill in the blanks is a powerful signal to learn representations" (masked language modeling).
   - L02 p.24–28: **Context Encoders** (inpainting) = 가린 영역을 주변 context로 복원하는 pretext task. MAE의 선배야. 둘 다 reconstruction loss를 **가린 곳에서만** 봐 (Context Encoders: L02 p.25의 $\hat M\odot(\cdot)$, MAE: 논문 보충, 슬라이드엔 없음). Context Encoders는 여기에 adversarial loss가 더해져 (L02 p.26).
   - L02 p.16: pretext head는 버리고 encoder만 downstream으로 transfer. p.18·48: 그 encoder로 평가 (linear classifier on fixed features) → MAE의 "throw away the decoder"(p.26), "lin"(p.28)과 같은 틀.
   - L04 p.23–29: SimCLR = contrastive / Siamese. MAE와 **반대편 갈래**야 (p.6). augmentation 의존도가 핵심 차이 (L04 p.4 "Heavy Data Augmentation" ↔ L12 p.33 "minimal data augmentation").
   - L01 p.8: 대표 모델 개요에 MAE가 이미 나왔어 (masked reconstruction).

> Physical AI 연결 (**시험 범위 아님**): 로봇 manipulation용 visual encoder를 MAE 방식으로 pre-training하는 연구들이 있어 (예: MVP "Masked Visual Pre-training for Motor Control", VC-1). label 없는 로봇·egocentric 영상이 많으니 "가리고 복원"이 잘 맞아. 자세한 연결은 학습 페이지 `#bridge`에.

---

## 이 강의의 큰 그림

```
질문: label이 0개면 target은 어디서 오나?  → "사진 자체를 가려서, 가린 부분이 target"

Part 1. Introduction to Masked Autoencoders (p.3–7)
 │  SSL: "Pre-train representations without labels for downstream tasks" (p.4)
 │       "Scalable: use unlimited data to train unlimited-sized models" (p.5)
 │       NLP는 BERT·GPT-3로 성공 ↔ Vision은 "?" (p.5)
 │  두 갈래 (p.6):  Contrastive / Siamese   x → x′, x″ → 두 encoder 출력 비교   [SimCLR, ICML 2020]
 │                  Reconstructive / Auto-Encoding
 │                      x̂ → 큰 encoder → 작은 decoder → x   [MAE, CVPR 2022]
 │                      ← 입력 쪽이 x̂, 출력(target) 쪽이 x야. x̂를 "가린/망가뜨린 입력"으로 읽는 건 해석 (슬라이드에 정의 없음)
 │  MAE = "Very simple method, but highly effective"
 │        "BERT-like algorithm, but with crucial design changes for vision" (p.7)
 │
Part 2. How Masked Autoencoders Work (p.8–19)
 │  ① Random masking (p.9)          patch를 무작위로 가림
 │  ② Encode visible patches (p.10)  encoder는 보이는 patch만
 │  ③ Add mask tokens (p.11)        encoder 뒤에 [M]을 빈 자리에 끼움
 │  ④ Reconstruct (p.12)            decoder가 전체 token → pixel, target = 원본 이미지
 │     (보충, 논문: loss = MSE, masked patch에서만)
 │  예시: 80% 가림 → "MAE's guess" vs "Ground truth" (p.13–15)
 │        ImageNet val · COCO val (unseen) (p.16–17)
 │        "MAE Can Generalize": 75% · 85% · 95% mask 입력의 복원 예시, 95%는 많이 흐려짐 (p.18–19)
 │        (보충, 논문: 75%로 학습한 모델이라 85·95%는 학습 때보다 높은 비율)
 │
Part 3. Key Design Principles (p.20–26)
 │  BERT-like:   Transformers = ViT  "Less inductive bias" · "Non-overlapping tokenization"
 │               · "Easier for masked auto-encoding" · "Scalable" (p.21–22)
 │  BERT-unlike: Mask Ratio  BERT 15% ↔ MAE 75% - 80% "about optima" (p.23)
 │  BERT-unlike: Encoder-Decoder
 │               BERT = encoder-only, [MASK]도 encoder에 (p.24)
 │               MAE  = Large encoder on visible tokens
 │                      + Small decoder on all tokens
 │                      + Projection layer to connect the two
 │                      → "Very efficient when coupled with high mask ratio (75%)" (p.25)
 │  Downstream: "just throw away the decoder", encoder + full-sequence input (p.26)
 │
Part 4. Understanding MAE (p.27–34)   [ViT-L encoder, IN-1K, ft / lin]
 │  protocol: ft = end-to-end tuning  /  lin = single classifier on frozen features (p.28)
 │  decoder size: 8 blocks · 512-dim면 충분, depth는 lin에 크게 영향 (p.29)
 │  mask ratio: ~75%가 ft·lin 모두 좋음, lin이 훨씬 민감, 90%는 둘 다 하락 (p.30)
 │  [M] in encoder: w/ [M] lin 59.6 · 3.3× FLOPs  ↔  w/o [M] lin 73.5 · 1× (p.31)
 │  target: pixel w/ norm(per-patch mean/std) 최고, PCA·dVAE token은 아님 (p.32)
 │  augmentation: MAE는 minimal(crop)로 충분 ↔ Siamese는 crucial (p.33–34)
 │
Part 5. Scalability and Beyond (p.35–43)
 │  longer training: 1600 epochs까지 계속 오름, wall-clock은 여전히 효율적 (p.36)
 │  larger models: ViT-B → L → H 계속 상승, "+4%" vs supervised (our impl.) (p.37–38)
 │                 "new SOTA on ImageNet-1K (no extra data): 87.8%" (p.38 박스, 모델 표기 없음)
 │  transfer: 5 classification datasets · 4 robust evals SOTA,
 │            COCO detection +4.0% · ADE20K segmentation +3.7% (supervised IN-1K 대비, ViT-L) (p.39–40)
 │  sequence length: pre-training 때만 길게, downstream은 고정 (p.41)
 │  take-away: "Masked auto-encoders can serve as scalable vision learners" (p.42)
 │
Next (p.43): masked video and audio → 기말 뒤 (시험 범위 아님)
```

**핵심 질문**
1. Self-supervised learning은 무엇을 하고, 왜 "scalable"이 중요해?
   - label 없이 representation을 pre-train해서 downstream에 써 (p.4). label이 필요 없으니 data와 model을 계속 키울 수 있어 (p.5).
2. SSL의 두 갈래는 뭐고, MAE는 어디야?
   - Contrastive / Siamese(두 view 비교, SimCLR; Siamese network 정의는 L03 p.8) vs Reconstructive / Auto-Encoding(입력 $\hat x$ → encoder → decoder → 출력 $x$ 복원, **MAE**) (p.6). $\hat x$를 가린 입력으로 읽는 건 해석이야.
3. MAE의 네 단계는? target은 어디서 와?
   - Random masking → Encode visible patches → Add mask tokens → Reconstruct (p.9–12). target = **가린 patch의 원래 pixel** (label 없음).
4. MAE는 BERT와 어디가 같고 어디가 달라?
   - 같은 곳(BERT-like): Transformer = ViT (p.21). 다른 곳(BERT-unlike): **mask ratio 15% → 75%** (p.23), **encoder-only → asymmetric encoder-decoder** (p.24–25).
5. encoder와 decoder는 각각 무엇을 보고, 왜 효율적이야?
   - Large encoder on **visible** tokens, small decoder on **all** tokens. 75% masking이면 큰 encoder가 25%만 처리해 (p.25).
6. downstream엔 무엇을 써?
   - decoder는 버리고 encoder만, **full-sequence input**으로 (p.26).
7. 분석에서 나온 설계 결론 다섯 개는?
   - decoder는 작아도 됨(depth는 lin에 중요) (p.29) · mask ratio ~75% (p.30) · **[M]은 encoder에 넣지 않음** (p.31) · target = **normalized pixel** (p.32) · augmentation은 **minimal** (p.33).
8. ft와 lin은 뭐가 다르고, 어느 쪽이 설계에 더 민감해?
   - ft = end-to-end tuning, lin = frozen features 위 classifier 하나 (p.28). decoder depth·mask ratio·[M]에서 **lin이 훨씬 크게 움직여** (p.29–31).
9. 왜 Siamese 학습엔 augmentation이 crucial한데 MAE는 minimal로 돼?
   - 슬라이드는 "MAE can work with minimal data augmentation" / "For Siamese learning, augmentation is crucial"까지만 말해 (p.33–34). 이유는 해석이야: p.34 그림처럼 Siamese는 augmentation으로 만든 두 view($x_1$, $x_2$)를 비교하니까 augmentation이 곧 task야. MAE는 가린 patch를 복원하는 게 task라 minimal로도 돼 (보충, 논문: random masking이 augmentation 역할도 해).
10. "scalable vision learner"의 근거는?
    - 더 오래(1600 epochs), 더 크게(ViT-B → L → H) 갈수록 좋아지고, IN-1K만으로 new SOTA 87.8% (p.38 박스), detection·segmentation transfer에서도 supervised IN-1K보다 좋아 (COCO +4.0%, ADE20K +3.7%, ViT-L) (p.36–40).

---

## 1. Introduction to Masked Autoencoders (p.3–7)

> 원 논문: He, Chen, Xie, Li, Dollár & Girshick, "Masked Autoencoders Are Scalable Vision Learners", CVPR 2022. 슬라이드 cite "He et al, CVPR 2022"와 일치.
> 중간 범위와 이어지는 강의야. L02(pretext task)와 L03–L05(contrastive)가 self-supervised learning이었고, L08–L11은 "label을 **덜** 쓰는" 쪽(weak label, active learning)이었어. L12는 다시 **label을 하나도 안 쓰는** 쪽으로 돌아와. 그중 L02 Context Encoders(inpainting, L02 p.24–28)와 같은 **"가리고 복원하기"** 계열이야.

```
1.1 SSL: label 없이 pre-train → 여러 downstream task에 재사용      ── "Scalable", NLP(BERT · GPT-3)는 성공, Vision은 "?"
1.2 SSL 두 갈래: Contrastive / Siamese (두 view 비교, SimCLR)
              vs Reconstructive / Auto-Encoding (가린 입력 x̂ → 원본 x, MAE)
1.3 MAE = "BERT-like, but with crucial design changes for vision"
       → 2장 어떻게 · 3장 왜 이렇게(BERT와 같은 점/다른 점) · 4–5장 분석과 scaling
```

### 1.0 먼저 깔 용어

- **representation**: 사진 같은 raw data를 network가 바꿔 놓은 feature vector. 좋은 representation이면 그 위에 작은 classifier만 얹어도 분류·검출이 잘 돼. 과목 이름의 그 representation이야 (L01).
- **pre-training / downstream task**: 큰 data로 network를 **미리** 학습해 두는 단계가 pre-training, 그 network를 가져다 실제로 풀려는 일(분류, detection, segmentation …)이 downstream task야 (L02 p.16–18).
- **self-supervised learning (SSL)**: label 없이 data 자체에서 정답을 만들어 학습하는 방법. "pretext task"(가짜 문제)를 풀게 해서 representation을 얻어 (정의 L02 p.12, pretext task → downstream 틀은 L02 p.16).
- **autoencoder**: 입력을 **encoder**로 representation으로 바꾸고, **decoder**로 원래 입력을 다시 그려 내는 network. 입력이 곧 정답이라 label이 필요 없어. 고전적인 autoencoder는 보통 입력을 작게 **압축**하지만, MAE encoder는 token 개수를 그대로 둬 (입력 8개 → 출력 8개, p.10).
  - encoder = 입력 → representation (남겨서 쓰는 쪽)
  - decoder = representation → 입력 복원 (학습용 도우미)
- **token**: Transformer가 다루는 입력 단위 하나를 나타내는 vector. 문장이면 단어(조각) 하나, 사진이면 patch 하나가 token 하나야.
- **patch**: 사진을 바둑판처럼 겹치지 않게 자른 작은 정사각형 조각. ViT는 patch 하나를 token 하나로 바꿔서 넣어 (p.21).
- **BERT / masked language modeling**: 문장 속 단어 일부를 [MASK]로 가리고 그 단어를 맞히게 하는 NLP pre-training (L02 p.14, "Fill in the blanks is a powerful signal to learn representations").
- **Siamese network**: 같은 모양(보통 weight 공유)의 network 두 개에 입력 두 개를 넣어 출력을 비교하는 구조. "쌍둥이 network" (L03 p.8).
- **scalable**: data와 model을 키울수록 성능이 계속 좋아지는 성질.

---

### 1.1 Self-Supervised Learning: pre-train without labels (p.4–5)

**한 줄**: label 없이 큰 data로 representation을 미리 배워 두고, 그걸 여러 downstream task에 가져다 쓰는 방식. 그리고 이 방식이 NLP에선 크게 성공했는데 vision에선 아직 물음표라는 문제 제기.

**슬라이드 원문**
- "Pre-train representations **without labels** for downstream tasks" (p.4)
- "**Scalable**: use unlimited data to train unlimited-sized models" (p.5)
- "Tremendously successful in NLP" (p.5) — [Devlin et al, NAACL 2019] [Brown et al, NeurIPS 2020]

<img src="../assets/lecture12/p004_ssl_pretrain.png" width="440">

> 그림 읽기: 왼쪽 큰 원(케이크) 안에 "unsupervised pre-training"이 적혀 있어. 거기서 오른쪽으로 선 세 개가 뻗어 "image classification", "object detection and segmentation", "human understanding"(사람 관절 skeleton)으로 이어져. "⋮"는 그 밖에도 더 있다는 뜻이야. 핵심은 **한 번 한 pre-training이 여러 task로 갈라져 쓰인다**는 거야 (p.4).

**문제**
- supervised pre-training(예: ImageNet label로 학습)은 label을 단 data만큼만 쓸 수 있어. label을 다는 비용이 data 크기의 상한이 돼 (L02 p.6–8).
- (해석) 그러면 model을 키워도 data가 모자라서 성능이 막히기 쉬워.

**핵심**
- label이 필요 없으면 data를 **사실상 무한히** 쓸 수 있어 → model도 **아주 크게** 키울 수 있어. 이게 "Scalable: use unlimited data to train unlimited-sized models"야.
- NLP가 그 증거야 (p.5 그림의 "Language" 상자).
  - **BERT** [Devlin et al, NAACL 2019]: 단어 일부를 가리고 맞히기 (masked language modeling).
  - **GPT-3** [Brown et al, NeurIPS 2020]: 다음 단어 맞히기.
  - 둘 다 정답 단어가 문장 안에 이미 있어서 label이 필요 없어.
- p.5 그림의 "Vision" 상자엔 **빨간 물음표**만 있어. → "vision에서도 이렇게 scalable한 SSL이 되나?"가 이 강의의 출발 질문이야.

**차이**: L02 p.16의 "pretext task → downstream task" 틀과 같아. L02는 pretext task를 사람이 여러 개 설계했고(위치 맞히기, jigsaw, rotation …), L12는 **"가린 patch 복원"** 하나로 scalable하게 키운다는 점이 달라.

> 보충 (슬라이드 밖, 시험 범위 아님): 케이크 그림은 Yann LeCun의 비유(NIPS 2016)에서 온 것으로 보여. "지능이 케이크라면 몸통은 self-supervised(unsupervised) learning, icing은 supervised learning, 위의 체리는 reinforcement learning"이야. RL은 reward 숫자 하나가 신호라서 정보량이 제일 적다는 뜻이야. 슬라이드엔 출처·설명이 없어서 그림 속 빨간 화살표의 뜻은 확인 못 했어.

---

### 1.2 Contrastive / Siamese vs Reconstructive / Auto-Encoding (p.6)

**한 줄**: self-supervised learning을 "같은 사진의 두 view를 비교하는 쪽"과 "망가뜨린 사진에서 원본을 복원하는 쪽" 두 갈래로 나누고, MAE를 뒤쪽에 놓는 슬라이드.

**슬라이드 원문**
- "Contrastive / Siamese" — 도식 $x \to x', x''$ → encoder 두 개 → 출력끼리 휘어진 화살표 [Chen et al, ICML 2020]
- "Reconstructive / Auto-Encoding" — 도식 $\hat{x}$ → 큰 사다리꼴 → 작은 사각형 → $x$ [He et al, CVPR 2022]

<img src="../assets/lecture12/p006_siamese_vs_autoencoding.png" width="300">

> 그림 읽기: 위 도식은 **왼쪽에서 오른쪽**으로 읽어. $x$ 한 장이 두 view $x'$, $x''$로 갈라져 각자 encoder(오른쪽으로 좁아지는 사다리꼴)로 들어가. 오른쪽 휘어진 양방향 화살표는 두 출력을 **비교**한다는 표시야. 아래 도식은 $\hat{x}$가 큰 사다리꼴과 작은 사각형을 지나 $x$가 돼. **화살표 방향이 $\hat{x} \to x$**라는 걸 놓치지 마 (p.6). 도식엔 글자 라벨이 없어. $\hat{x}$ = 망가뜨린(가린) 입력, $x$ = 복원 대상(원본), 큰 사다리꼴 = encoder, 작은 사각형 = decoder로 읽는 건 p.9–12 MAE 그림과 맞춰 본 **해석**이야 (슬라이드가 $\hat{x}$를 정의하진 않아).

**두 갈래 풀기**
- **Contrastive / Siamese** — [Chen et al, ICML 2020] = **SimCLR** (L04 p.23–29)
  1. 사진 $x$에 augmentation(자르기·색 바꾸기 같은 변형)을 두 번 걸어 view $x'$, $x''$를 만들어.
  2. 두 view를 Siamese encoder(weight 공유)에 넣어.
  3. 두 출력(representation)이 서로 가까워지게 학습해. SimCLR는 여기에 다른 사진(negative)과는 멀어지게 하는 InfoNCE loss를 써 (L04).
  - 학습 신호: "두 view의 **representation**이 서로 맞나".
- **Reconstructive / Auto-Encoding** — [He et al, CVPR 2022] = **MAE**
  1. 사진 $x$를 일부러 망가뜨려 $\hat{x}$를 만들어 (MAE에선 patch 대부분을 가림, 2장).
  2. encoder가 $\hat{x}$를 representation으로 바꾸고, decoder가 거기서 $x$를 다시 그려 내.
  3. 출력이 원본 $x$의 **pixel**과 같아지게 학습해.
  - 학습 신호: "출력이 원본 data와 맞나". 비교 대상이 다른 view가 아니라 **data 자체**야.

| | Contrastive / Siamese | Reconstructive / Auto-Encoding |
|---|---|---|
| 입력 | 같은 사진의 두 view $x'$, $x''$ | 망가뜨린 사진 $\hat{x}$ |
| 비교 대상 | 두 view의 representation끼리 | decoder 출력 ↔ 원본 $x$ (pixel) |
| network 모양 | 같은 encoder 두 개 (Siamese) | encoder + decoder로 읽힘 (라벨 없음, 그림에서 뒤쪽 상자가 더 작음) |
| augmentation | "For Siamese learning, augmentation is crucial" (p.34) | "MAE can work with **minimal** data augmentation" (p.33) ← 없어도 된다는 말이 아님 |
| 대표 (p.6 cite) | SimCLR (Chen, ICML 2020) | MAE (He, CVPR 2022) |
| 중간 범위 | L03–L05 (SimCLR · MoCo · BYOL · DINO …) | L02 Context Encoders (inpainting, p.24–28) |

**왜 복원이 representation을 가르치나?** (해석)
- 입력을 그대로 내는 autoencoder는 그냥 복사만 배울 수도 있어. 그래서 입력을 **망가뜨려서** 넣어. 가려진 부분은 복사할 수 없으니, "이 물체는 대략 이렇게 생겼다"는 지식을 써야 채울 수 있어.
- 그 지식이 encoder representation에 담겨. 복원 자체가 목적이 아니라 **복원을 하려고 배운 encoder**가 목적이야.

**차이**
- L02 Context Encoders도 reconstructive였어 (가린 영역을 주변 context로 생성, L02 p.24). MAE는 같은 계열에서 (1) **ViT**로 (2) **작은 patch를 무작위로 아주 많이** 가리고 (3) **보이는 patch만** encoder에 넣는다는 점이 달라 (2–3장).
- 그림에서 decoder 사각형이 encoder 사다리꼴보다 작아 ← MAE의 "큰 encoder + 작은 decoder"(p.25)를 미리 보여 주는 모양으로 읽혀 (해석).

**함정**
- "MAE is a contrastive method that compares two augmented views." → **False.** MAE는 reconstructive / auto-encoding 쪽이야. 비교 대상은 원본 pixel이야.
- "In auto-encoding SSL, the clean image $x$ is the input and the corrupted image $\hat{x}$ is the target." → **False.** 입력이 $\hat{x}$(망가뜨린 것), target이 $x$(원본)야.

---

### 1.3 What is MAE? (p.7) — He et al., CVPR 2022

**한 줄**: 사진 patch 대부분을 무작위로 가리고, 보이는 조각만으로 가린 부분의 pixel을 복원하게 해서 encoder를 학습하는 방법. "vision판 BERT"인데 vision에 맞게 중요한 설계를 바꿨어.

**이름**: **M**asked **A**uto**e**ncoders — "가린(masked) 입력을 쓰는 autoencoder"라는 뜻이야. 논문 제목은 "Masked Autoencoders Are Scalable Vision Learners".

**슬라이드 원문** (p.7)
- "Very **simple** method, but highly effective"
- "**BERT-like** algorithm, but with **crucial design changes for vision**"
- "Intriguing properties – better **scalability** and more from analysis"
- cite: [Devlin et al, NAACL 2019] (BERT) [He et al, CVPR 2022] (MAE)

**문제**
- p.5의 물음표: NLP는 "가리고 맞히기"(BERT)로 scalable한 SSL에 성공했는데, vision에선 같은 게 바로 안 됐어.
- 그렇다고 BERT를 그대로 사진에 옮기면 안 된다는 게 이 강의의 주장이야. 사진과 문장은 성질이 달라서야 (3장에서 이유가 나와).

**핵심** — 세 bullet이 강의 나머지의 목차야.
1. **"Very simple method, but highly effective"** → 2장 (p.8–19). 방법 전체가 네 단계뿐이야: random masking → visible patch만 encode → mask token 추가 → 복원.
2. **"BERT-like algorithm, but with crucial design changes for vision"** → 3장 (p.20–26).
   - **BERT-like**: Transformer(ViT)를 써 (p.21–22). BERT처럼 입력 일부를 가리고 맞히는 것도 같아 (p.9–12의 masking; 슬라이드가 "BERT-like"라고 부르는 이유로 읽혀 ← 해석).
   - **BERT-unlike**: 가리는 비율이 훨씬 높고 (BERT "15% is enough" vs MAE "a high ratio of 75% - 80% is about optima", p.23), encoder–decoder 구조가 달라 (BERT는 encoder-only, MAE는 큰 encoder + 작은 decoder, p.24–25).
3. **"Intriguing properties – better scalability and more from analysis"** → 4장 분석 (p.27–34) + 5장 scaling (p.35–43).

**왜 "simple"인가** (해석)
- contrastive 방법(L03–L05)에 있던 장치가 없어: negative sample, 큰 batch, momentum(EMA) encoder, 강한 augmentation 조합. 2장 그림(p.9–12)에도 그런 부품은 안 나와.
- target도 network가 만들지 않아. 가린 patch의 pixel(data 자체)이 target이야 (2.4. pixel을 patch마다 정규화한 변형 등은 p.32).

**차이**
- vs **BERT**: 아이디어(가리고 맞히기)는 같고, mask ratio와 encoder–decoder 구조가 달라 (3장).
- vs **SimCLR 같은 contrastive**: 두 view를 비교하지 않고 원본을 복원해 (1.2).
- vs **L02 Context Encoders**: 같은 복원 계열이지만 ViT + 흩어진 patch 대량 masking + visible patch만 encode (2장).

> 보충 (슬라이드 밖, 시험 범위 아님): 로봇 쪽에선 MAE로 pre-train한 ViT encoder를 robot policy의 vision encoder로 쓴 연구가 있어 (예: MVP "Masked Visual Pre-training for Motor Control", VC-1). 학습 페이지 Physical AI 연결 블록에서 다뤄.

---

## 2. How Masked Autoencoders Work (p.8–19)

> p.9–12는 같은 그림을 한 단계씩 늘려 가며 보여 줘: 홍학 사진 → 가림 → encoder → mask token → decoder → 원본. p.13–19는 복원 예시야.
> 이 장의 질문은 중간고사 때 범위를 꿰던 질문 그대로야: **"학습 target은 어디서 오나?"** MAE의 답은 **"가린 patch의 pixel"**, 즉 data 자체야 (L02의 pretext task와 같은 쪽). p.32는 raw pixel 말고 patch별 정규화 pixel · PCA · dVAE token 같은 target 후보도 비교해 (4.5).

```
input 사진 ─ patch로 나눔 (겹치지 않게)
  2.1 random masking      : 무작위로 대부분 가림 (75%, p.23·25)
  2.2 encode visible      : 보이는 patch만 encoder(ViT, 큼) ─▶ visible token
  2.3 add mask tokens     : visible token 사이사이 빈자리에 mask token ─▶ 전체 token 줄
  2.4 reconstruct         : decoder(작음) ─▶ patch별 pixel 예측 ⟷ target = 가린 patch의 pixel (p.32 변형)
  2.5–2.6 결과            : 80% 가려도 큰 구조 복원 (흐림), 처음 보는 사진 · 95% mask까지 그럴듯
```

### 2.0 먼저 깔 용어

- **visible patch / masked patch**: 남겨서 보여 주는 patch / 가려서 지운 patch. 슬라이드 그림에서 masked patch는 **회색 칸**이야.
- **mask ratio (masking ratio)**: 전체 patch 중 가리는 비율. MAE 기본은 **75%** (p.25 "high mask ratio (75%)").
- **encoder / decoder**: 1.0 참고. MAE에선 encoder = ViT(큼), decoder = 작은 Transformer (p.25 "Large encoder … Small decoder").
- **mask token**: "여기 patch가 비어 있어"를 뜻하는 자리표시 token. encoder 뒤에서 빈자리마다 끼워 넣어 (p.11).
- **positional embedding**: token이 원래 사진의 **어느 자리**에서 왔는지 알려 주는 vector. token에 더해서 넣어 (ViT 그림 "Patch + Position Embedding", p.21). Transformer는 순서를 모르는 구조라 이게 없으면 위치를 못 구분해.
- **target**: loss를 계산할 때 비교하는 정답. MAE의 target은 원본 사진의 pixel이야.
- **MSE (mean squared error)**: 예측과 정답의 차이를 제곱해서 평균 낸 값. 회귀(값 맞히기)의 기본 loss야.
- **validation set (val set)**: 학습엔 안 쓰고 평가에만 쓰는 data. 슬라이드의 "(unseen)"이 이 뜻이야.

---

### 2.1 Random masking (p.9)

**한 줄**: 사진을 patch로 자르고, 그중 **무작위로 대부분**을 가려.

**슬라이드 원문**: "Random masking" (p.9)

<img src="../assets/lecture12/p009_random_masking.png" width="220">

> 그림 읽기: 홍학 사진을 5×5 격자로 나눈 "input"이야. **회색 칸 = 가려진 patch**, 사진이 보이는 칸 = 남긴 patch야. 이 그림에선 25칸 중 8칸이 보여 ← 칸 수는 도식용이고, 실제 기본 비율은 75% (p.23·25).

**어떻게**
1. 사진을 겹치지 않는 patch로 나눠 (ViT의 "Non-overlapping tokenization", p.21).
2. patch 중 일부를 **무작위로** 골라 남기고, 나머지는 지워 (masked).

> 논문 보충 (슬라이드엔 없음): 고르는 방식은 uniform random이야. 구현은 patch 순서를 무작위로 섞고(shuffle) 앞쪽 일부만 남긴(keep) 다음, 나중에 decoder 앞에서 원래 순서로 되돌려(unshuffle).

**예시로 보면** (설명용 숫자, 슬라이드 수치 아님)
- 사진을 14×14 = 196개 patch로 나눴다고 해 보자.
- mask ratio 75%면 196 × 0.25 = **49개**만 남고 147개가 가려져.
- BERT 비율 15%라면 167개가 남아. MAE는 훨씬 적게 남겨 (3.2).

**왜 random인가** (해석)
- 가릴 자리를 규칙 없이 고르니까 network가 "늘 가운데가 비어 있다" 같은 위치 규칙을 외워서 풀 수 없어.
- 흩어진 patch를 많이 가리면, 바로 옆 patch를 베껴서(interpolation) 채우기도 어려워져. 물체 전체가 어떻게 생겼는지 알아야 채울 수 있어. 그래서 비율을 높게 잡아 (p.23, 3.2에서 자세히).

**차이**: L02 Context Encoders는 주로 사진 **중앙의 큰 block**을 가렸어 (L02 p.24–25). MAE는 **작은 patch 여러 개를 흩어서**, 그것도 대부분을 가려.

---

### 2.2 Encode visible patches (p.10)

**한 줄**: **보이는 patch만** encoder에 넣어서 patch마다 representation(token)을 만들어. 가려진 patch는 encoder에 아예 안 들어가.

**슬라이드 원문**: "Encode visible patches" (p.10)

<img src="../assets/lecture12/p010_encode_visible.png" width="360">

> 그림 읽기: 왼쪽에서 오른쪽으로 읽어. input 격자 → **보이는 patch 8개만** 세로로 한 줄 → "encoder" → 하늘색 네모 8개. 회색(가려진) 칸은 encoder로 가는 줄에 **없어**. 입력 8개 → 출력 8개로 개수가 같아 (p.10).

**어떻게**
1. 보이는 patch만 골라 한 줄로 세워 (격자를 왼쪽 위부터 줄 단위로 읽은 순서, 그림에서 확인).
2. 각 patch를 token으로 바꾸고 위치 정보를 더해 (ViT 방식: "Linear Projection of Flattened Patches" + "Patch + Position Embedding", p.21 그림).
3. encoder(ViT)가 이 token들만 처리해서 하늘색 token(visible patch의 representation)을 내.

**왜 이렇게?**
- encoder가 처리하는 token 수가 확 줄어. 75%를 가리면 전체의 **1/4**만 처리해 (예: 196개 중 49개, 설명용 숫자).
- Transformer 계산량은 token 수가 늘수록 커지니까, encoder가 훨씬 싸져. 그 여유로 **encoder를 크게** 만들 수 있어: "Large encoder on visible tokens", "Very efficient when coupled with high mask ratio (75%)" (p.25).
- 위치 정보를 더해서 넣으니, 보이는 patch 몇 개만 받아도 "이 조각이 원래 어디 있었나"를 encoder가 알아.

> 논문 보충 (슬라이드엔 없음): encoder는 mask token을 **안 봐**. BERT는 [MASK]를 encoder 입력에 넣는데(p.24, p.31 "Encoder w/[M] is default in BERT"), MAE는 안 넣어. 이 선택이 왜 좋은지는 p.31 분석(4.4)이 보여 줘.

**차이**: BERT는 [MASK] 자리까지 포함한 **전체 문장**을 encoder에 넣어. MAE encoder는 **보이는 patch만** 봐 (3.3에서 다시).

---

### 2.3 Add mask tokens (p.11)

**한 줄**: encoder 출력 사이사이, 가려졌던 자리에 **mask token**을 끼워서 전체 patch 수만큼의 token 줄을 다시 만들어.

**슬라이드 원문**: "Add mask tokens" (p.11)

> 그림 읽기 (p.11, 그림은 2.4의 p.12 그림에 포함돼): encoder 오른쪽에 긴 세로줄이 생겨. **하늘색** = encoder가 만든 visible token, **회색** = 새로 끼운 mask token이야. 하늘색이 끼는 자리가 원래 보이던 patch 위치야. 중간 "⋮"는 생략 표시고, 줄 전체 길이 = 원래 patch 수야.

**어떻게**
1. encoder가 낸 visible token을 원래 patch 위치에 놓아. encoder와 decoder는 폭(차원)이 달라서 둘 사이에 **projection layer**가 있어: "Projection layer to connect the two" (p.25, 3.3). 순서는 encoder → projection → mask token 추가 → decoder야.
2. 나머지 빈자리(가려진 patch 위치)마다 mask token을 넣어.
3. 이제 token 줄 길이가 전체 patch 수와 같아져서, decoder가 **모든 자리**에 대해 답을 낼 수 있어.

> 논문 보충 (슬라이드엔 없음):
> - mask token은 모든 빈자리에 똑같이 쓰는 **공유 학습 vector 하나**야. 학습되는 값이지만 자리마다 다르지 않아.
> - 그래서 decoder에서 **모든 token에 positional embedding을 더해**. 안 그러면 mask token끼리 구분이 안 돼서 "어느 자리를 채워야 하는지" 몰라.
> - 2.1에서 섞은 순서를 여기서 원래대로 되돌려(unshuffle).

**왜 encoder 뒤에 넣나?**
- 슬라이드 근거는 p.31이야: "Encoder w/[M] is default in BERT" · "Big domain gap for linear probing" · "Pre-train sees 25% of the images only, while evaluation sees 100%".
  - (해석) encoder에 [M]을 넣으면 pre-train 땐 입력의 75%가 [M]인데, 평가(linear probing) 땐 [M] 없는 전체 사진을 봐. 입력 분포가 달라져서 linear probing에 불리해 (4.4에서 자세히).
- 계산 쪽 이유 (논문 보충, 슬라이드엔 없음): mask token을 encoder에 넣으면 encoder가 다시 전체 token을 처리하니까 p.25의 효율 이점("Large encoder on visible tokens")이 사라져.
- 그래서 정보 있는 patch는 큰 encoder가, 빈자리 채우기는 작은 decoder가 맡는 분업이야 (p.25).

**차이**: BERT는 [MASK]를 **encoder 입력**에 넣어. MAE는 mask token을 **encoder 출력 뒤, decoder 입력**에만 넣어.

---

### 2.4 Reconstruct (p.12)

**한 줄**: 작은 decoder가 전체 token 줄을 받아 patch마다 **pixel 값**을 예측하고, 그걸 **원본 사진의 pixel**(target)과 비교해서 학습해.

**슬라이드 원문**: "Reconstruct" (p.12)

<img src="../assets/lecture12/p012_mae_pipeline.png" width="480">

> 그림 읽기: 왼쪽에서 오른쪽으로 읽어. input(대부분 회색) → visible patch 줄 → **encoder** → 하늘색 token → 하늘색 + **회색 mask token**이 섞인 긴 줄 → **decoder** → **분홍 줄**(patch마다 예측한 pixel) → "**target**"(가린 데 없는 원본 홍학). decoder 상자가 encoder 상자보다 **작게** 그려져 있어 ("Small decoder", p.25). 이 한 장이 MAE pipeline 전체야 (p.12).

**어떻게** (p.9–12 전체)
1. **Random masking**: 사진을 patch로 나누고 무작위로 대부분(75%)을 가려 (p.9).
2. **Encode visible patches**: 보이는 patch만 큰 encoder(ViT)에 넣어 token을 만들어 (p.10).
3. **Add mask tokens**: 빈자리에 mask token을 끼워 전체 token 줄을 만들어 (p.11).
4. **Reconstruct**: 작은 decoder가 patch마다 pixel을 예측하고, 원본 pixel과 비교해 (p.12).

**loss** (논문 보충, 슬라이드엔 식 없음)

$$
\mathcal{L}_{\text{MAE}} = \frac{1}{|M|}\sum_{i \in M} \big\| y_i - x_i \big\|_2^2
$$

- $M$: 가려진(masked) patch의 index 집합. $|M|$은 그 개수.
- $x_i$: patch $i$의 **원본 pixel** 값 (target). p.32에선 이걸 patch마다 정규화한 버전("minus mean, divide by std")도 비교해 (4.5).
- $y_i$: decoder가 예측한 patch $i$의 pixel 값. ← 기호 주의: p.6의 $\hat{x}$는 "망가뜨린 입력"이라 예측엔 다른 글자를 썼어.
- $\|y_i - x_i\|_2^2$는 patch 안 pixel 제곱오차의 합이고, $\frac{1}{|M|}$로 masked patch 개수에 대해 평균 내. 구현은 patch 안 pixel 평균(MSE)을 써서 상수배만 달라.
- 합이 **$M$에서만** 돌아: **가려진 patch에서만** loss를 계산해. 보이는 patch는 이미 입력으로 줬으니 맞혀 봐야 베끼기라 학습 신호가 안 돼 (해석).
- 차이가 작을수록 loss가 작아져. 학습하면 encoder · decoder · mask token이 같이 update돼.
- L02 Context Encoder도 같은 생각이었어. reconstruction loss $\|\hat{M}\odot(x - F((1-\hat{M})\odot x))\|_2^2$의 $\hat{M}\odot$가 "가려진 영역에서만"이라는 뜻이야 (L02 p.25).

**target은 어디서 오나?** ← 중간고사 범위를 꿰던 질문
- MAE target = **가린 patch의 pixel**. data 자체에서 와.
- p.32에선 target 후보를 비교해: raw pixel(회색 기본값) · patch별 정규화 pixel("per-patch -- minus mean, divide by std") · PCA · dVAE token. 시험에 "normalized pixel"이 나와도 같은 계열이야. 정규화는 patch 자기 자신의 평균·표준편차로 하는 거라 target은 여전히 data에서 와 (4.5).
- teacher network(BYOL · DINO · Mean Teacher), pseudo label(FixMatch), 다른 view의 representation(SimCLR)이 target을 만들지 않아.
- 그래서 target 쪽에 stop-gradient나 EMA 같은 장치가 필요 없어. target이 network 출력이 아니라 고정된 data라서야 (해석).

**왜 돼?** (해석)
- 75%가 비어 있으면 주변 patch를 베껴서는 못 채워. "홍학은 목이 S자로 휘고 분홍색이다" 같은 물체 수준의 지식이 있어야 채울 수 있어.
- 그 지식을 담는 곳이 encoder가 만드는 visible token이야. decoder는 작아서 스스로 많이 못 하니, 복원에 필요한 정보가 encoder 출력에 담기도록 압박받아.

> 논문 보충 (슬라이드엔 없음): decoder는 **pre-training에만** 쓰여. 끝나면 버리고 encoder만 downstream에 써 (p.26 "just throw away the decoder", 3.4).

**함정**
- "MAE computes the reconstruction loss on the visible patches." → **False.** loss는 **masked patch에서만** (논문). 보이는 patch는 입력으로 줬어.
- "The target of MAE is produced by a momentum (EMA) teacher." → **False.** target은 가린 patch의 pixel이야 (data 자체, p.32 정규화 변형 포함).
- "After pre-training, the decoder is used for downstream tasks." → **False.** decoder는 버리고 encoder만 써 (p.26).

> RL 짝 (슬라이드 밖, 시험 범위 아님):
> - MAE target은 bootstrapping이 아니야. TD target $r + \gamma Q_{\bar\theta}(s',a')$는 network 출력이라 target network · stop-gradient가 필요하지만, MAE target은 실제 pixel이라 Monte Carlo return처럼 data에서 바로 와.
> - "학습용으로만 쓰고 버리는 decoder"는 pixel-based RL의 reconstruction auxiliary loss(예: SAC-AE의 decoder)와 같은 역할이야. policy는 encoder feature만 써.

---

### 2.5 Reconstruction examples: ImageNet · COCO val (p.13–17)

**한 줄**: 80%를 가린 사진도, 처음 보는 사진도 **큰 구조는 대체로 맞게** 복원해. 대신 흐리고, 물체가 많은 복잡한 장면일수록 더 크게 번져.

**슬라이드 원문**
- p.13–15: "Masked input: 80%" → "You guess?" → "MAE's guess" → "Ground truth" (나비 사진)
- p.16: "ImageNet val set (unseen)"
- p.17: "COCO val set (unseen)"

<img src="../assets/lecture12/p015_recon_example.png" width="500">

> 그림 읽기: 왼쪽부터 가린 입력(80%) · MAE 복원 · 원본이야. 복원은 날개 모양, 검정–주황 띠 배치, 초록 배경이 맞아. 더듬이 · 몸통 · 날개 가장자리의 작은 주황 점 · 잎맥 같은 **세부는 사라지거나 흐려** (p.15).

<details><summary>p.16 ImageNet val set (unseen) — 복원 예시 8개</summary>

<img src="../assets/lecture12/p016_imagenet_val.png" width="480">

> 그림 읽기: 세 장 묶음 8개야. 각 묶음은 왼쪽부터 가린 입력 · MAE 복원 · 원본 (시계, 치타, 2층 버스, 그릇장, 요크셔테리어, 곰, 램프, 커피잔). 대부분 물체의 윤곽·색·대략적 배치는 맞지만, 개수나 세부(곰 몇 마리인지, 치타 무늬, 그릇장 안 그릇)는 흐리거나 틀려 (p.16).

</details>

**무엇을 보여 주나**
- **p.13–15 퀴즈 형식**: 80%를 가리면 사람 눈으로도 무슨 사진인지 짐작이 어려워. MAE는 나비 모양을 꽤 맞혀.
- **p.16 "unseen"**: validation set 사진, 즉 학습에 안 쓴 사진이야. 학습 사진을 **외워서** 복원한 게 아니라는 뜻이야.
- **p.17 COCO**: COCO는 사람·말·차 같은 물체 여러 개가 한 장면에 섞인 dataset이야. ImageNet은 보통 물체 하나가 가운데 있어. (해석) p.28의 pre-training dataset이 ImageNet-1K라는 점과 합쳐 보면, **다른 dataset의 복잡한 장면**에서도 대체로 그럴듯하게 채운다는 걸 보여 줘. 다만 맨 아래 왼쪽 오토바이 거리 장면처럼 사물이 많으면 복원이 회색으로 크게 번져.

**왜 흐린가?** (해석)
- pixel MSE로 학습하면, 확실하지 않은 자리는 여러 가능성의 **평균**을 내는 쪽이 loss가 작아. 그래서 세밀한 결 대신 흐린 평균 그림이 나와.
- L02 p.27에서도 L2 loss만 쓴 Context Encoder 복원이 흐렸어. Context Encoder는 선명하게 만들려고 adversarial loss를 더했지만(L02 p.26), MAE는 pixel MSE만 써 (논문 보충).
- 그래도 괜찮아. 목적은 사진을 예쁘게 그리는 게 아니라 encoder가 **물체 수준의 구조**를 배우는 거야.

**함정**
- "The goal of MAE is to generate high-quality, sharp reconstructions." → **False.** 복원은 학습 신호일 뿐이야. 쓰는 건 encoder representation이고 decoder는 버려 (p.26).
- p.16에는 mask 비율이 적혀 있지 않아 ← 80%는 p.13–15의 나비 예시에만 적혀 있어.

---

### 2.6 MAE can generalize: 75% · 85% · 95% mask (p.18–19)

**한 줄**: 가리는 비율을 75% → 85% → 95%로 올려도, 남은 조각 몇 개로 **그럴듯한(plausible)** 전체 모습을 채워.

**슬라이드 원문**: "MAE Can Generalize" — original → "75% mask" · "85% mask" · "95% mask" (p.18 버스, p.19 버섯)

<img src="../assets/lecture12/p018_generalize_mask_ratio.png" width="460">

> 그림 읽기: 왼쪽이 원본(노란 스쿨버스)이고, 오른쪽 계단식 세 쌍이 각각 "가린 입력 + 복원"이야. 위에서 아래로 갈수록 더 많이 가렸어. 75%는 창문 줄까지 보이고, 95%는 조각이 몇 개뿐인데도 "노란 버스 앞면 + 회색 도로"가 나와 (파란 하늘은 75·85%에서만 보이고, 95%에선 윗부분이 회색으로 흐려져). 버스 모양·각도도 원본과 달라 (p.18).

**무엇을 보여 주나**
- 단서가 줄수록 복원은 흐려지고 원본에서 멀어져. 그래도 끝까지 **그럴듯한(plausible) 물체**를 내놔. 원본과 같지는 않아 (버스는 모양이 바뀌고, 버섯은 한 개로 줄어).
- 95% 복원은 원본과 똑같지 않아. 그래도 "버스는 대략 이렇게 생겼다"에 맞는 답을 내. 원본을 기억해서 내는 게 아니라 물체에 대한 지식으로 채운다는 증거로 읽혀 (해석).
- p.19 버섯: 75%·85%에선 버섯 여러 개가 유지돼. 95%에선 연분홍 갓 + 갈색 줄기를 가진 버섯 **하나**가 크게 나오고, 원본의 여러 버섯과 배치는 사라져 (배경은 흐린 초록·어두운 색).

> 논문 보충 (슬라이드엔 없음, 원 논문 Figure 4 설명): 이 그림은 **75%로 pre-train한** MAE에 그보다 더 많이 가린 입력을 넣은 결과야. 그래서 "generalize"는 "학습 때보다 더 어려운 입력에도 그럴듯하게 답한다"는 뜻으로 읽혀.

**차이**: 2.5는 "처음 보는 **사진**"으로의 일반화(unseen val set, 다른 dataset)고, 2.6은 "더 많이 가린 **입력**"으로의 일반화야.

---

### 1–2장 한눈에 정리

| 단계 | 무엇이 들어가나 | 무엇이 나오나 | 누가 | 슬라이드 |
|---|---|---|---|---|
| Random masking | patch 전체 | visible patch (기본 25%) | 규칙 (무작위) | p.9 |
| Encode visible | **visible patch만** (+ 위치) | visible token | **encoder (ViT, 큼)** | p.10, 21, 25 |
| Add mask tokens | visible token | visible token + mask token = 전체 줄 | (끼워 넣기) | p.11 |
| Reconstruct | 전체 token 줄 | patch별 pixel 예측 | **decoder (작음)** | p.12, 25 |
| Loss | 예측 ↔ **가린 patch의 pixel** (p.32 정규화 변형) | MSE, masked patch에서만 (논문) | — | p.12, 32 (+ 논문) |
| Downstream | 전체 patch (가리지 않음) | representation | **encoder만** (decoder 버림) | p.26 |

| | SimCLR (contrastive) | L02 Context Encoders | MAE |
|---|---|---|---|
| target은 어디서 | 같은 사진의 다른 view (representation) | 가린 영역의 원본 pixel | 가린 patch의 pixel (raw 또는 patch별 정규화, p.32) |
| 가리는 방식 | 안 가림 (augmentation으로 view) | 주로 중앙의 큰 block | 흩어진 작은 patch, 대부분 (75%) |
| encoder 입력 | view 전체 | 가린 사진 전체 | **보이는 patch만** |
| loss · 장치 | InfoNCE + negative, 큰 batch, 강한 augmentation | reconstruction(가린 영역만) + adversarial (L02 p.25–26) | pixel MSE(masked patch만, 논문)뿐 ("Very simple", p.7) |


---

## 3. Key Design Principles (p.20–26)

> p.7 "**BERT-like** algorithm, but with **crucial design changes** for vision"을 풀어 주는 섹션이야. BERT에서 **가져온 것** 하나(Transformer 몸통)와 **바꾼 것** 둘(mask ratio, encoder-decoder 구조), 그리고 다 배운 뒤 무엇을 쓰나(encoder only)로 나뉘어.
> 슬라이드 cite 메모: p.25·p.26에 붙은 "[Devlin et al, NAACL 2019]"는 p.24(BERT 그림)에서 복사된 것으로 보여 ← 두 슬라이드 내용은 MAE 설계 (He et al., CVPR 2022).

```
BERT (NLP)                                   MAE (vision)
몸통: Transformer          ── BERT-like ──   ViT (patch = token)                 3.1
mask ratio 15%             ── unlike ──→     75% (75–80% "about optima")          3.2
encoder-only, [MASK]도 encoder 입력 ── unlike ──→ 큰 encoder(visible만) + 작은 decoder(전부)  3.3
downstream: encoder                          decoder 버리고 encoder에 full input   3.4
```

### 3.0 먼저 깔 용어

- **token**: Transformer가 처리하는 입력 단위 하나. 문장에선 단어(조각) 하나, ViT에선 **patch 하나**야.
- **patch**: 사진을 바둑판처럼 자른 작은 정사각형 조각. ViT는 겹치지 않게 잘라.
- **encoder / decoder**: encoder는 입력을 representation(feature 벡터)으로 바꾸고, decoder는 representation에서 원하는 출력(여기선 pixel)을 만들어. autoencoder = 입력을 encoder로 압축했다가 decoder로 **자기 자신을 복원**하는 구조.
- **[MASK] / mask token [M]**: 가린 자리를 표시하는 특수 token. BERT 그림에선 "[MASK]", MAE 슬라이드 p.31에선 "[M]"으로 적어.
- **inductive bias**: 모델 구조에 미리 넣어 둔 가정. 가정이 맞으면 data가 적어도 잘 배우고, 가정이 틀리거나 너무 강하면 data가 많아도 한계가 생겨.
- **pretext task / downstream task**: pretext = label 없이 스스로 만든 연습 문제(MAE에선 가린 patch 복원). downstream = 실제로 풀고 싶은 일(분류·detection …). L02 p.16–18의 그 구분이야.

---

### 3.1 BERT-like: Transformers (ViT) (p.21–22) — Dosovitskiy et al., ICLR 2021

> 원 논문: Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", ICLR 2021. 슬라이드 cite와 일치.

**슬라이드 원문** (p.21)
- Vision Transformer (ViT)
  - "**Less inductive bias**"
  - "**Non-overlapping tokenization**"
  - "**Easier for masked auto-encoding**"
- "**Scalable**" — "with larger models" · "on larger datasets"

<img src="../assets/lecture12/p021_vit_architecture.png" width="340">

*p.21 — 아래에서 위로 읽어. 사진을 겹치지 않는 patch 9개로 자르고 → 각 patch를 펴서 linear layer로 embedding(Linear Projection of Flattened Patches) → 위치 번호 1–9를 더하고 맨 앞에 학습되는 [class] token(0\*)을 붙여 → Transformer Encoder → [class] 자리 출력이 MLP Head를 거쳐 class(Bird, Ball, Car …)가 돼.*

**ViT 동작 (그림 순서)**
1. 사진을 **겹치지 않는** 정사각형 patch로 잘라 (예: 16×16 pixel).
2. patch 하나를 pixel 한 줄 벡터로 펴고, linear layer로 $D$차원 벡터로 바꿔 → 이게 **token** 하나.
3. 각 token에 **position embedding**(몇 번째 자리인지 알려 주는 학습 벡터)을 더해. Transformer는 순서를 모르니까 위치를 따로 알려 줘야 해.
4. Transformer encoder가 모든 token 사이의 관계(self-attention)를 계산해.
5. (분류할 땐) [class] token 출력을 MLP head에 넣어 class를 예측해.

**세 bullet을 풀면**
- **Less inductive bias**: CNN은 "가까운 pixel끼리 먼저 본다(locality)", "같은 filter를 모든 위치에 재사용한다(weight sharing)"를 구조로 강제해. ViT는 첫 layer부터 **아무 patch나 아무 patch를** 볼 수 있어서 이런 가정이 적어. → data에서 더 자유롭게 배우지만, data가 많이 필요해 (p.22).
- **Non-overlapping tokenization**: patch가 안 겹쳐. 그래서 patch 하나를 가리면 **token 하나가 통째로 빠져**. 정보가 이웃 token으로 새지 않아. (해석: 겹치는 sliding window를 쓰는 CNN이면 가린 영역이 주변 계산에 섞이고, "token을 뺀다"는 연산도 자연스럽지 않아.)
- **Easier for masked auto-encoding**: 그래서 "patch를 가린다 = token 리스트에서 뺀다"가 돼. MAE encoder가 **보이는 token만** 받는 설계(3.3)가 여기서 가능해져.

**p.22 그래프: 왜 "Scalable"인가**

- x축 = **Pre-training dataset** (ImageNet → ImageNet-21k → JFT-300M, 오른쪽일수록 data가 커), y축 = ImageNet Top1 Accuracy [%].
- 회색 띠 = **BiT**(CNN 계열 기준선), 동그라미 = ViT 크기별(B/32, B/16, L/32, L/16, H/14, 클수록 큰 동그라미).
- 읽는 법 (대략값):
  - **ImageNet(작은 data)**: 큰 ViT(L/16 ≈ 76.5)가 작은 ViT(B/16 ≈ 78)보다 낮고, BiT 위쪽 선(≈ 81)에도 못 미쳐.
  - **JFT-300M(큰 data)**: ViT-H/14 ≈ 88로 제일 높아.
- 메시지: inductive bias가 적은 ViT는 **data가 커져야** 큰 모델의 이점이 살아나. → "Scalable — with larger models — on larger datasets".
- MAE로 가는 다리: 그런데 300M장에 사람이 label을 달기는 어려워. **label 없이** 큰 data·큰 모델을 쓰게 해 주는 self-supervised 방법이 필요해 (p.5 "Scalable: use unlimited data to train unlimited-sized models"). MAE가 그 답이고, 5.2에서 "IN1K만으로도 큰 ViT가 계속 좋아진다"를 보여 줘.

**시험 포인트**
- "ViT has **more** inductive bias than CNNs." → **False.** "Less inductive bias" (p.21).
- "ViT tokenizes an image into overlapping patches." → **False.** "Non-overlapping tokenization."
- "What is ViT's patch tokenization for in MAE?" → masking 한 patch = token 하나를 통째로 빼는 것이 돼서, encoder가 visible token만 처리할 수 있어 ("Easier for masked auto-encoding").

---

### 3.2 BERT-unlike: Mask Ratio (p.23)

**슬라이드 원문**
- "BERT: **15%** is enough to create a challenging task"
- "MAE: a high ratio of **75% - 80%** is about optima" ← 원문 'optima' 그대로 (optimum 뜻으로 보임)

<img src="../assets/lecture12/p023_mask_ratio_examples.png" width="480">

*p.23 — 왼쪽은 patch 대부분이 회색으로 가려진 입력, 가운데는 MAE가 복원한 결과, 오른쪽은 원본이야. 보이는 조각이 적은데도 버스의 전체 모양이 복원돼. 흐릿한 건 pixel 평균에 가까운 값을 내기 때문으로 보여 (해석).*

**정의**: **mask ratio** = 전체 patch 중 가리는 비율 $r$. 보이는 patch 수는

$$N_{\text{vis}} = (1-r)\,N$$

- 설명용 숫자 (슬라이드 수치 아님): 224×224 사진을 16×16 patch로 자르면 $N = 14\times14 = 196$. $r = 0.75$면 $N_{\text{vis}} = 49$개만 encoder로 가. BERT식 $r = 0.15$면 약 167개가 보여.

**왜 vision은 많이 가려야 하나** (해석, 슬라이드엔 "challenging task"까지만)
- 문장: 단어 하나하나가 의미를 많이 담아. 15%만 빠져도 문맥을 이해해야 맞혀 → "15% is enough to create a challenging task".
- 사진: 옆 patch끼리 아주 비슷해 (공간적 중복이 많아). 조금만 가리면 **옆 patch를 베끼거나 평균만 내도** 복원돼. 물체가 뭔지 몰라도 되는 shortcut이 생겨.
- 그래서 75%쯤 가려서, **남은 25% 조각으로 전체 장면을 추론**해야만 풀리게 만들어. 이게 이해(representation)를 강제해.
- 단, 너무 많이 가리면(90%) 남은 단서가 부족해서 다시 나빠져 (4.3 그래프).

**차이 (vs BERT)**: 같은 "가리고 맞히기"인데 가리는 양이 5배 차이. 이유는 **정보 밀도**(단어는 dense, pixel은 redundant)라는 게 노트의 해석이야.

> RL 비유 (슬라이드 밖, 시험 범위 아님): 일부러 **partial observability**를 크게 만드는 셈이야. 관측의 25%만 주고 나머지 state를 추론하게 하면, 너무 쉬운 문제(15%)에서 쓰던 "옆 칸 베끼기" shortcut이 안 통해.

**시험 포인트**
- "MAE uses a low mask ratio of 15%, like BERT." → **False.** "a high ratio of 75% - 80% is about optima" (p.23).
- "BERT needs a high mask ratio to make the task challenging." → **False.** "15% is enough" (p.23).
- hedge "**about** optima": "75% is always the optimal ratio" 같은 단정은 함정. (4.3: ft 최고는 60%, lin 최고는 75%)

---

### 3.3 BERT-unlike: Encoder-Decoder (p.24–25)

**BERT 쪽 (p.24)**: "BERT: **encoder-only** pre-training"

<img src="../assets/lecture12/p024_bert_encoder_only.png" width="480">

*p.24 — 아래가 입력, 위가 출력이야. 입력엔 [CLS] my dog is **[MASK]** [SEP] he likes **[MASK]** ##ing [SEP]처럼 가린 자리에 [MASK] token이 그대로 들어가고, 가운데 BERT 상자 **하나**가 전부를 처리해. 위 출력에서 [MASK] 자리가 "fat", "eat"으로 채워지고, [CLS] 자리 출력은 NSP에 쓰여.*

- **[CLS]**: 문장 맨 앞 특수 token. 그 출력으로 **NSP**(Next Sentence Prediction: 두 번째 문장이 진짜 이어지는 문장인가)를 판정해. **[SEP]**: 문장 경계. **##ing**: 단어를 잘게 나눈 subword 조각.
- 핵심: network가 **encoder 하나**고, 그 encoder가 **[MASK]를 포함한 모든 token**을 처리해.

**MAE 쪽 (p.25)**

**슬라이드 원문**
- MAE:
  - "**Large encoder on visible tokens**"
  - "**Small decoder on all tokens**"
  - "**Projection layer to connect the two**"
- "Very efficient **when coupled with** high mask ratio (75%)"

<img src="../assets/lecture12/p025_mae_encoder_decoder.png" width="340">

*p.25 — 왼쪽에서 오른쪽으로 읽어. 가린 입력에서 **보이는 patch만** 세로로 모아 큰 encoder에 넣고(파랑 출력), 위로 뻗은 화살표 자리(projection layer)에서 차원을 맞춘 뒤, 회색 **mask token**을 원래 자리에 끼워 넣은 긴 줄을 작은 decoder에 넣어. decoder 출력(빨강)을 target(원본)과 비교해. mask token이 **decoder 입력에만** 있다는 게 BERT와의 차이야.*

**asymmetric(비대칭) encoder-decoder**

| | encoder | decoder |
|---|---|---|
| 크기 | **Large** — 24 blocks, 1024-dim (ViT-Large, p.28–29) | **Small** — 기본 8 blocks, 512-dim (p.28–29) |
| 입력 token | **visible tokens**만 (75% 가리면 25%) | **all tokens** = encoder 출력 + mask token |
| mask token | **안 봄** | 가린 자리마다 넣음 |
| 언제 쓰나 | pre-training + **downstream** | **pre-training에만** (3.4에서 버림) |

**어떻게 (한 step)**
1. patch로 자르고 75%를 무작위로 가려 (2.1).
2. **보이는 patch만** encoder에 넣어 → visible token의 representation.
3. **projection layer**: encoder 출력(1024-dim)을 decoder 폭(512-dim)으로 바꾸는 linear layer. 두 network의 차원이 달라서 필요해. (차원 숫자는 p.28–29에서 맞춘 해석)
4. 가린 자리마다 **mask token**을 끼워 원래 순서의 **전체 token 열**을 만들어 → 작은 decoder.
5. decoder가 가린 patch의 pixel을 예측 → 원본과 비교해 loss.

> 논문 보충 (슬라이드엔 없음):
> - mask token은 **학습되는 vector 하나**를 모든 가린 자리에 똑같이 복사해 넣어. decoder에선 모든 token에 positional embedding을 더해서 "몇 번째 자리의 mask token인지" 알려 줘.
> - loss는 **MSE**이고, **가린(masked) patch에서만** 계산해:
>   $$\mathcal{L} = \frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}} \big\|\hat{x}_i - x_i\big\|_2^2$$
>   $\mathcal{M}$ = 가린 patch의 번호 집합, $\hat{x}_i$ = decoder가 낸 patch $i$의 pixel 예측, $x_i$ = 원래 pixel (또는 4.5의 normalized pixel). 보이는 patch는 답을 이미 봤으니 맞혀도 배울 게 없어서 loss에서 빼.
> - decoder는 token당 계산이 encoder의 10% 미만이야.

**왜 "Very efficient when coupled with high mask ratio"인가**
- Transformer 계산은 token 수에 따라 커져 (MLP 부분은 token 수에 비례, attention은 token 수의 제곱에 비례 ← 일반 배경).
- 75%를 가리면 **큰 encoder**가 처리하는 token이 1/4로 줄어. 계산의 대부분을 쓰는 쪽이 가벼워져.
- 전체 token을 보는 건 **작은 decoder**뿐이라 싸.
- 그래서 둘이 **짝(coupled)**이어야 해 (이하는 해석). mask ratio가 낮으면 encoder가 여전히 token을 많이 봐서 이득이 작고, encoder에 mask token을 넣으면(BERT식) encoder가 다시 전체를 봐야 해 (4.4: FLOPs 3.3×).

**차이 (vs BERT)**

| | BERT | MAE |
|---|---|---|
| 구조 | encoder-only | **asymmetric** encoder + decoder |
| mask token이 들어가는 곳 | **encoder** 입력 | **decoder** 입력만 |
| encoder가 보는 token | 전부 ([MASK] 포함) | **visible만** |
| 복원하는 것 | 가린 **단어** (단어장 번호 분류) | 가린 **patch의 pixel** (회귀) |
| mask ratio | 15% | 75% |

**시험 포인트**
- "MAE's encoder processes both visible patches and mask tokens." → **False.** "Large encoder on **visible** tokens"; mask token은 decoder에만 (p.25).
- "MAE's decoder processes only the visible tokens." → **False.** "Small decoder on **all** tokens" (p.25).
- "MAE uses a small encoder and a large decoder." → **False.** Large encoder, small decoder.
- "What is the projection layer for?" → encoder 출력 차원(1024)을 decoder 차원(512)으로 맞춰 두 network를 잇는 것 ("connect the two").
- "Like BERT, MAE is encoder-only." → **False.** BERT가 encoder-only (p.24).

---

### 3.4 MAE for Downstream Tasks: Encoder Only (p.26)

**슬라이드 원문**
- "After MAE pre-training, **just throw away the decoder**"
- "Encoder is used for representations with **full-sequence input**"

<img src="../assets/lecture12/p026_encoder_only_downstream.png" width="260">

*p.26 — 이번엔 입력 patch를 **하나도 가리지 않고** 전부 encoder에 넣어. decoder는 그림에 없어.*

**설명**
- decoder는 "pixel 복원"이라는 **pretext task**용 부품이었어. 연습이 끝나면 버려.
- downstream(분류·detection·segmentation)에선 encoder에 **전체 patch(full sequence, 100%)**를 넣어 representation을 뽑아.
- 학습 때 25%만 보던 encoder가 평가 때 100%를 받아도 괜찮을까? → 4.4에서 이 질문을 다시 봐. 핵심은 (해석) MAE encoder가 학습 때도 **진짜 patch만** 봤다는 거야.
- 중간 범위 연결: L02 p.18 SSL 평가 pipeline — "pretext task로 feature extractor 학습 → 그 위에 shallow network를 붙여 target task 학습". pretext 쪽 head를 downstream에 안 쓰는 구조가 같고, MAE의 decoder가 그 "안 쓰는 head" 자리야 ("head를 버린다"는 말은 L02 슬라이드엔 없고 해석).

> RL 비유 (슬라이드 밖, 시험 범위 아님): RL에서 encoder에 **보조 reconstruction loss**(decoder로 관측 복원)를 붙여 학습하고, 실제 행동은 encoder + policy만 쓰는 구성이 있어. decoder는 encoder에게 학습 신호를 주는 **보조 head**일 뿐이라는 점이 같아.

**시험 포인트**
- "After pre-training, the MAE decoder is used together with the encoder for downstream tasks." → **False.** "just throw away the decoder" (p.26).
- "During downstream use, the MAE encoder still receives only 25% of the patches." → **False.** "full-sequence input" (p.26).

---

## 4. Understanding MAE (p.27–34)

> p.28–34는 **ablation**(설계 요소를 하나씩 바꿔서 효과를 보는 실험)이야. 각 소절은 "무엇을 바꿨나 → 표/그래프 → 기본값 → 해석" 순서로 읽어.
> **표 읽는 요령**: p.29 · p.30 · p.31 · p.32 · p.33 · p.36의 **기본값(회색 칸 / 해당 점)은 전부 ft 84.9 / lin 73.5**야. 즉 모든 실험이 **같은 기본 모델**에서 한 가지만 바꾼 거야. 기본 모델 = ViT-Large encoder · mask ratio 75% · decoder 8 blocks × 512-dim · encoder에 [M] 없음 · target = pixel (w/o norm) · augmentation = crop, rand size · 800 epochs. (슬라이드가 목록으로 적진 않았고, 숫자가 일치하는 걸로 맞춘 해석이야.)
> **반복되는 패턴**: 거의 모든 실험에서 **ft는 1–2점 안에서만** 움직이고 **lin은 크게** 움직여. lin이 representation 품질을 더 정직하게 보여 주기 때문이야 (4.1).

### 4.0 먼저 깔 용어

- **ablation**: 다른 건 그대로 두고 요소 하나만 바꾸거나 빼서 "이게 얼마나 중요한가"를 재는 실험.
- **fine-tuning (ft)**: pre-training한 weight에서 출발해 network 전체를 새 task label로 다시 학습.
- **linear probing (lin)**: encoder를 얼려(frozen) 두고 feature 위에 linear classifier 하나만 학습.
- **frozen**: 학습 중 weight를 고정해서 gradient로 바꾸지 않는 상태.
- **domain gap**: 학습 때 입력 분포와 평가 때 입력 분포의 차이.
- **FLOPs** (Floating-point operations): 연산 횟수. 계산량(비용)의 척도.
- **PCA** (Principal Component Analysis): data를 분산이 큰 몇 방향(주성분)으로만 표현하는 선형 압축.
- **dVAE** (discrete VAE): 사진을 정해진 단어장(codebook)의 **번호들**로 바꾸는 tokenizer. DALL-E가 썼어.
- **data augmentation**: crop(잘라내기), color jitter(색 흔들기) 같은 변형으로 학습 data를 늘리는 것.
- **Siamese**: weight를 공유하는 encoder 두 갈래에 같은 사진의 다른 view를 넣고 출력을 비슷하게 만드는 구조 (SimCLR · BYOL, L04).

---

### 4.1 Experimental Protocols: ft vs lin (p.28)

**슬라이드 원문**
- "Pre-training dataset: **ImageNet-1K**"
- "Architecture: **ViT-Large encoder, 512-dim decoder**"
- "Transfer task: ImageNet-1K classification"
  - "**ft**": "end-to-end tuning with MAE as an initialization"
  - "**lin**": "linear probing, a single classifier on top of **frozen** encoder features"

**설명**
- pre-training과 transfer가 **같은 ImageNet-1K**야. pre-training 땐 사진만 쓰고 **label은 안 써**. transfer 땐 1000 class label로 분류를 학습해.
- 두 평가가 묻는 것이 달라:

| | ft (fine-tuning) | lin (linear probing) |
|---|---|---|
| 무엇을 학습 | encoder **전체** + classifier (end-to-end) | classifier **하나만** (encoder frozen) |
| MAE weight의 역할 | **출발점**(initialization) | 그대로 쓰는 **feature extractor** |
| 무엇을 재나 | 좋은 출발점인가 | feature가 그대로 선형으로 나뉘나 |
| 설정 차이에 대한 민감도 | 둔함 (encoder가 고쳐서 메움) | **예민함** |

- 그래서 4.2–4.6에서 "**ft는 평평, lin은 크게 움직임**"이 반복돼. lin의 움직임이 "pre-training 설계가 representation을 얼마나 바꿨나"를 더 잘 보여 줘.
- 중간 범위 연결: L02 p.48 "Linear classifiers on 'fixed' features" — fine-tuning보다 가혹하지만 representation 품질을 정직하게 보여 주는 평가였어.

> RL·VLA 비유 (슬라이드 밖, 시험 범위 아님): lin ≈ pretrained vision encoder를 얼려 두고 **policy head만** 학습하는 것. ft ≈ encoder까지 policy loss로 같이 학습하는 것. 얼려 쓰는 쪽은 encoder의 feature 품질이 그대로 성능을 좌우해.

**시험 포인트**
- "In linear probing, both the encoder and the classifier are trained." → **False.** encoder는 frozen, "a single classifier on top of frozen encoder features" (p.28).
- "In the ft protocol, MAE weights serve as an initialization for end-to-end tuning." → **True.** "end-to-end tuning with MAE as an initialization" (p.28).

---

### 4.2 Analysis: Decoder Size (p.29)

**무엇을 바꿨나**: encoder는 "Encoder has **24-blocks, 1024-dimensional**"(= ViT-Large)로 고정하고, decoder의 **깊이**(block 수)와 **폭**(차원)만 바꿨어.

<img src="../assets/lecture12/p029_decoder_size_tables.png" width="440">

*p.29 — 왼쪽 표는 decoder 깊이, 오른쪽 표는 decoder 폭이야. 회색 칸이 기본값(8 blocks, 512-dim)이고, 두 표 모두 **lin 열**의 숫자가 크게 변하고 ft 열은 거의 그대로야.*

| depth (blocks) | 1 | 2 | 4 | **8** | 12 |
|---|---|---|---|---|---|
| ft | 84.8 | 84.9 | 84.9 | **84.9** | 84.4 |
| lin | 65.5 | 70.0 | 71.9 | **73.5** | 73.3 |

| width (dim) | 128 | 256 | **512** | 768 | 1024 |
|---|---|---|---|---|---|
| ft | 84.9 | 84.8 | **84.9** | 84.4 | 84.3 |
| lin | 69.1 | 71.3 | **73.5** | 73.1 | 73.1 |

**기본값**: **8 blocks, 512-dim**. encoder(24 blocks, 1024-dim)보다 얕고 좁아 → 3.3의 "Small decoder".

**읽을 점**
- **ft**: 84.3–84.9. decoder를 **1 block**으로 줄여도 84.8이야. ft 기준으로는 아주 작은 decoder로도 충분해.
- **lin**: depth 1 → 8에서 **65.5 → 73.5 (+8.0)**. width 128 → 512에서 69.1 → 73.5.
- 너무 크면(12 blocks, 768·1024-dim) 오히려 조금 내려가. "클수록 좋다"가 아니야.

**왜 깊은 decoder가 lin에 중요한가** (해석, 슬라이드엔 설명 없음)
- pixel 복원엔 "세부 묘사"를 그리는 일이 필요해. decoder가 얕으면 그 일을 **encoder 마지막 layer들이 떠맡아**.
- 그러면 encoder 출력이 "복원용 세부 정보" 쪽으로 치우쳐. 얼린 채 class를 구분하는(lin) 데엔 덜 좋아.
- decoder가 충분히 깊으면 복원 전용 일을 decoder가 가져가고, encoder 출력은 **더 추상적인 의미** 쪽에 남아.
- ft는 encoder 마지막 layer까지 다시 학습하니까 이 치우침을 고쳐 → 차이가 거의 안 보여.

**시험 포인트**
- "Decoder depth matters more for fine-tuning than for linear probing." → **False.** lin 65.5 → 73.5, ft 84.8 → 84.9 (p.29).
- "The MAE decoder is as large as the encoder." → **False.** 기본 decoder 8 blocks · 512-dim vs encoder 24 blocks · 1024-dim.
- "A deeper/wider decoder always gives higher accuracy." → **False.** 12 blocks, 768/1024-dim에서 조금 내려가.

---

### 4.3 Analysis: Mask Ratio (p.30)

**무엇을 바꿨나**: masking ratio를 10%부터 90%까지 (10/20/30/40/50/60/70/75/80/90).

<img src="../assets/lecture12/p030_mask_ratio_curves.png" width="420">

*p.30 — 위가 fine-tuning, 아래가 linear probing이야. 두 그래프의 y축 범위가 다르다는 데 주의해: 위는 83–85(2점 폭), 아래는 50–75(25점 폭)야. 그래서 같은 모양으로 보여도 lin이 훨씬 크게 움직여.*

| ratio (%) | 10 | 20 | 30 | 40 | 50 | 60 | 70 | **75** | 80 | 90 |
|---|---|---|---|---|---|---|---|---|---|---|
| ft | 83.2 | 83.4 | 83.4 | 84.7 | 84.9 | **85.0** | 84.9 | **84.9** | 84.5 | 83.0 |
| lin | 54.6 | 58.9 | 61.7 | 67.0 | 69.9 | 71.8 | 73.2 | **73.5** | 71.8 | 66.1 |

**기본값**: **75%** (84.9 / 73.5).

**읽을 점**
- **ft**: 40–75%에서 84.7–85.0으로 넓게 평평해. 최고점은 **60%의 85.0**. BERT 근처(10–20%)는 83.2–83.4, 90%는 83.0.
- **lin**: 비율을 올릴수록 꾸준히 올라서 **75%에서 최고 73.5**. 그 뒤 80% 71.8, 90% 66.1로 떨어져.
- 움직임 폭: lin은 54.6 ↔ 73.5로 **약 19점**, ft는 83.0 ↔ 85.0으로 **2점**.
- 결론: **75%**가 ft·lin **둘 다 좋은** 값이야. BERT의 15% 근처는 둘 다 나쁘고, 90%처럼 너무 많이 가려도 나빠져.
- p.23 "75% - 80% is about optima"의 근거야. 다만 이 그래프에서 80%는 75%보다 둘 다 조금 낮아. "about"이 붙은 이유로 보여.

**왜 높은 비율이 좋은가**: 3.2 해석 그대로 — 사진은 중복이 많아서, 많이 가려야 "옆 칸 베끼기"로 못 풀고 전체를 이해해야 풀려.

**시험 포인트**
- "MAE's fine-tuning accuracy peaks exactly at 75%." → **False.** 그래프상 최고는 60%의 85.0 (50%·70%·75%는 84.9로 0.1 차이) (p.30).
- "Linear probing is less sensitive to the mask ratio than fine-tuning." → **False.** lin ≈ 19점 vs ft ≈ 2점.
- "The higher the mask ratio, the better." → **False.** 90%에서 ft 83.0, lin 66.1로 떨어져.

---

### 4.4 Analysis: Mask Token [M] in Encoder (p.31)

**무엇을 바꿨나**: mask token [M]을 **encoder 입력에도 넣나**(BERT 방식) vs **decoder에만 넣나**(MAE 방식).

**슬라이드 원문**
- "Encoder w/[M] is **default in BERT**"
- "**Big domain gap for linear probing**"
  - "Pre-train sees 25% of the images only, while evaluation sees 100%"

<img src="../assets/lecture12/p031_mask_token_table.png" width="400">

*p.31 — 회색 줄(encoder w/o [M])이 MAE 기본값이야. FLOPs 열은 기본값을 1×로 놓은 상대 계산량이야.*

| case | ft | lin | FLOPs |
|---|---|---|---|
| encoder w/ [M] (BERT식) | 84.2 | 59.6 | 3.3× |
| **encoder w/o [M]** (MAE 기본) | **84.9** | **73.5** | **1×** |

**읽을 점**
- MAE 방식(w/o [M])이 **더 정확하고(lin +13.9, ft +0.7) 더 싸(1× vs 3.3×)**. 정확도와 효율을 동시에 얻는 드문 경우야.
- lin 차이(73.5 vs 59.6)가 ft 차이(84.9 vs 84.2)보다 훨씬 커 → 4.1의 패턴.
- FLOPs 3.3×: w/ [M]이면 encoder가 가린 자리까지 전체 token(4배)을 처리해야 해. 전체 계산은 3.3×야 (분해 방식은 슬라이드에 없음).

**"Big domain gap for linear probing"은 무슨 뜻?**
- **w/ [M]**: pre-training 때 encoder 입력 token의 **75%가 [M]**(인공 token)이야. downstream 평가 땐 사진을 다 보여 주니까 **[M]이 0개**야. encoder가 학습 때 거의 늘 보던 [M]을 평가 때 한 번도 못 보는 거야 → 입력 분포가 달라 (domain gap). (해석)
- **lin**은 encoder를 얼려서 이 gap을 못 메워 → 59.6으로 크게 떨어져.
- **ft**는 encoder를 다시 학습하니까 새 입력에 적응해 → 84.2로 조금만 떨어져. (위 두 줄은 해석, 슬라이드엔 "for linear probing"까지만)
- **w/o [M] (MAE)**: encoder는 학습 때도 평가 때도 **진짜 patch token만** 받아. 받는 개수만 다르지(25% vs 100%) 종류가 같아서 gap이 작아.
- ← 슬라이드 sub-bullet "Pre-train sees 25% of the images only, while evaluation sees 100%"는 w/ [M] encoder의 gap을 설명한 문장이야 (학습 땐 가려진 입력, 평가 땐 전체 입력). **시험 답안엔 이 슬라이드 문장을 그대로 써도 돼.** 같은 현상을 더 풀면 "[M] token이 학습 땐 encoder 입력의 75%인데 평가 땐 0%"라서, encoder가 학습 때 못 본 입력 분포를 평가에서 받는다는 뜻이야 (해석, 슬라이드엔 없음). MAE(w/o [M])도 학습 땐 visible patch 25%만, 평가 땐 전체를 받지만 둘 다 진짜 patch라서 이 gap이 훨씬 작아 (해석).

> RL 비유 (슬라이드 밖, 시험 범위 아님): 학습 관측에만 있고 배치(deploy) 환경엔 없는 인공 신호 → **sim-to-real gap**과 같은 종류야. frozen encoder로 쓰면(lin) gap을 그대로 맞고, fine-tuning하면(ft) 상당 부분 메워져.

**시험 포인트**
- "Putting mask tokens in the encoder, as in BERT, improves MAE's linear probing accuracy." → **False.** w/ [M] 59.6 vs w/o [M] 73.5 (p.31).
- "Removing [M] from the encoder reduces both accuracy and efficiency." → **False.** 둘 다 좋아져 (84.9/73.5, 1× vs 3.3×).
- "The domain gap caused by [M] mainly hurts linear probing." → **True.** "Big domain gap **for linear probing**"; lin −13.9 vs ft −0.7.

---

### 4.5 Analysis: Reconstruction Target (p.32)

**무엇을 바꿨나**: decoder가 **무엇을** 복원하나 (= 복원 target).

**슬라이드 원문**
- "**Pixels with normalization**: per-patch -- minus mean, divide by std"
- "**PCA**: only low-frequency component is retained"
- "**dVAE token**: from DALLE, expensive to compute"

cite: [Ramesh et al, ICML 2021] (DALL-E, "Zero-Shot Text-to-Image Generation") · [Bao et al, ICLR 2022] (BEiT, "BEiT: BERT Pre-Training of Image Transformers") — 둘 다 웹 확인, 일치.

<img src="../assets/lecture12/p032_recon_target_table.png" width="360">

*p.32 — 회색 줄(pixel w/o norm)은 이 ablation 시리즈의 기본값이고, 굵은 숫자(pixel w/ norm)가 최고야.*

| target | ft | lin | 한 줄 |
|---|---|---|---|
| pixel (w/o norm) (회색 기본) | 84.9 | 73.5 | 원래 pixel 값 그대로 |
| **pixel (w/ norm)** | **85.4** | **73.9** | patch마다 평균 빼고 std로 나눈 pixel |
| PCA | 84.6 | 72.3 | 큰 주성분(= low-frequency)만 남긴 patch |
| dVAE token | 85.3 | 71.6 | DALL-E tokenizer가 준 patch 번호 (BEiT 방식) |

**각 target 풀이**
- **pixel (w/ norm), per-patch normalization**: 가린 patch $i$의 pixel들 $\{x_{i,k}\}$에 대해

  $$\mu_i = \frac{1}{K}\sum_k x_{i,k},\qquad \sigma_i = \sqrt{\frac{1}{K}\sum_k (x_{i,k}-\mu_i)^2},\qquad \tilde{x}_{i,k} = \frac{x_{i,k}-\mu_i}{\sigma_i}$$

  - $K$ = patch 하나의 pixel 값 개수, $\mu_i$·$\sigma_i$ = **그 patch 하나**의 평균·표준편차 (식은 슬라이드 문장 "minus mean, divide by std"를 옮긴 것).
  - 사진 전체가 아니라 **patch마다** 따로 해. patch별 밝기·대비 차이가 없어지고, patch 안의 **상대적인 무늬·명암 변화**를 맞혀야 해 (해석).
- **PCA**: patch를 분산이 큰 몇 개 주성분으로만 표현. 큰 성분은 천천히 변하는 **low-frequency**(부드러운 색 덩어리)야. 세부 무늬(high-frequency)가 빠진 target → 84.6 / 72.3으로 pixel(w/o norm 84.9 / 73.5)보다 낮아. 디테일을 버리면 손해라는 해석이 가능해 (슬라이드엔 이유 설명 없음).
- **dVAE token**: DALL-E의 dVAE tokenizer로 patch를 **단어장 번호(discrete token)**로 바꾸고, 그 번호를 **분류**로 맞혀. BERT가 단어 번호를 맞히는 것과 같은 방식이고, BEiT가 쓴 target이야.
  - ft 85.3으로 norm pixel(85.4)과 비슷하지만 lin은 **71.6으로 가장 낮아**.
  - "**expensive to compute**": dVAE tokenizer를 따로 미리 학습해야 하고, target을 만들 때마다 그 network를 거쳐야 해 (해석, 슬라이드엔 "expensive"까지만).

**결론**: 단순한 **normalized pixel**이 tokenizer 같은 추가 부품 없이 ft·lin 둘 다 최고야. MAE는 "pixel을 그냥 회귀"해도 된다는 걸 보여 줘.
- ← 슬라이드는 최종 모델이 어느 target을 쓰는지 말하지 않아. 회색(이 ablation들의 기본값)은 w/o norm이고, 최고는 w/ norm이야.
- 5.2(p.40)와 연결: BEiT의 pre-train data가 "IN1K**+DALLE**"인 이유가 이 dVAE tokenizer야. MAE는 IN1K만 써.

> RL·VLA 비유 (슬라이드 밖, 시험 범위 아님)
> - per-patch normalization ≈ RL의 **observation normalization**(평균 빼고 std로 나누기). 단 RL은 보통 전체 관측 통계로 하고, MAE는 **patch 하나 안에서** 해.
> - pixel 회귀(continuous, MSE) vs dVAE 번호(discrete, 분류) ≈ VLA action head가 action을 **bin token**으로 낼지 **continuous**(regression, flow matching)로 낼지의 선택과 같은 결이야. MAE에선 continuous 쪽이 이겼어.

**시험 포인트**
- "PCA retains only the high-frequency components." → **False.** "only **low-frequency** component is retained" (p.32).
- "Pixel normalization in MAE is computed over the whole image." → **False.** "**per-patch** — minus mean, divide by std".
- "dVAE tokens give the best linear probing accuracy." → **False.** 71.6, 넷 중 최저.
- "dVAE tokens are cheap to obtain." → **False.** "expensive to compute".

---

### 4.6 Analysis: Augmentations (p.33–34)

**무엇을 바꿨나**: pre-training 때 쓰는 data augmentation 종류.

**슬라이드 원문**
- "MAE can work with **minimal** data augmentation" (p.33–34)
- "For **Siamese** learning, augmentation is **crucial**" (p.34)

<img src="../assets/lecture12/p034_aug_vs_siamese.png" width="460">

*p.34 — 왼쪽 표가 MAE의 augmentation 실험(회색 = 기본값 crop, rand size), 오른쪽 도식이 Siamese 학습이야. Siamese 도식은 강아지 사진 하나에서 1st view $x_1$, 2nd view $x_2$를 만들고, weight를 공유하는 encoder 두 개의 출력 $p_1$, $p_2$를 비슷하게(similarity) 만들어. 두 view를 다르게 만드는 게 augmentation이라서, Siamese에선 augmentation이 곧 학습 문제 자체야.*

| case | ft | lin |
|---|---|---|
| none | 84.0 | 65.7 |
| crop, fixed size | 84.7 | 73.1 |
| **crop, rand size** (기본) | **84.9** | **73.5** |
| crop + color jit | 84.3 | 71.9 |

**읽을 점**
- **crop만**(무작위 크기로 잘라서 resize)으로 최고야.
- **color jitter**(밝기·대비·색조 흔들기)를 더하면 오히려 **내려가** (84.3 / 71.9).
- augmentation을 **아예 안 해도(none)** ft 84.0으로 크게 안 무너져. 단 lin은 65.7로 떨어져 (또 lin이 더 민감).
- 슬라이드 단어는 "**minimal**"이야. "**no** augmentation"이 아니야. 기본 설정엔 crop이 들어가 있어.

**왜 MAE는 augmentation이 덜 필요한가** (해석, 슬라이드엔 이유 없음)
- 매 iteration **random masking**이 매번 다른 patch를 가려. 같은 사진이어도 매번 다른 문제가 돼서, masking 자체가 강한 augmentation 역할을 해.
- 학습 신호(target)는 **원본 pixel 그 자체**라서, 다른 view가 없어도 문제가 성립해.

**Siamese는 왜 crucial한가**
- Siamese 방법(SimCLR · BYOL 등)은 "같은 사진의 **다른 두 view**는 가깝게"가 학습 신호야. augmentation이 없으면 두 view가 똑같아서 "같은 걸 같다고 하기" = 아무것도 안 배워도 풀리는 문제가 돼 (해석, 슬라이드엔 "crucial"까지만).
- 중간 범위 연결: L04 p.4 "Proper data augmentation setup is **critical** for learning good and generalizable embedding features" · L04 p.23 SimCLR "differently augmented views of the same sample".

**차이 한 줄**: **Siamese = augmentation이 학습 신호를 만들고, MAE = masking이 학습 신호를 만들어.** 그래서 MAE는 augmentation에 덜 기대.

**시험 포인트**
- "MAE uses no data augmentation at all." → **False.** "**minimal**" — 기본 설정은 crop, rand size (p.33).
- "Adding color jittering improves MAE." → **False.** 84.3 / 71.9로 crop만보다 낮아 (p.33).
- "For Siamese learning, augmentation is optional." → **False.** "augmentation is **crucial**" (p.34).

---

### 4.7 ft vs lin 한눈에 (4.2–4.6 모아 보기)

| 실험 (p.) | 바꾼 것 | ft 범위 | lin 범위 | 기본값 |
|---|---|---|---|---|
| Decoder depth (p.29) | 1–12 blocks | 84.4–84.9 | **65.5–73.5** | 8 blocks |
| Decoder width (p.29) | 128–1024 dim | 84.3–84.9 | **69.1–73.5** | 512 |
| Mask ratio (p.30) | 10–90% | 83.0–85.0 | **54.6–73.5** | 75% |
| Mask token (p.31) | w/ vs w/o [M] | 84.2–84.9 | **59.6–73.5** | w/o [M] |
| Recon. target (p.32) | pixel / norm / PCA / dVAE | 84.6–85.4 | 71.6–73.9 | pixel (w/o norm) |
| Augmentation (p.33) | none / crop / color | 84.0–84.9 | **65.7–73.5** | crop, rand size |

- 모든 줄에서 **ft는 0.5–2점(대부분 1점 안팎), lin은 최대 약 19점(mask ratio)** 움직여. 시험에서 "어느 평가가 더 민감한가?"가 나오면 답은 **linear probing**.
- 예외적으로 recon target에선 lin 폭도 작아 (71.6–73.9, 약 2.3점). 이 표 안에서는 mask ratio · mask token · decoder depth · augmentation 쪽이 lin을 훨씬 크게 흔들어.

---

## 5. Scalability and Beyond (p.35–43)

> p.42 take-away "Masked auto-encoders can serve as **scalable** vision learners"의 근거 섹션이야. 세 축으로 키워 봐: **더 오래**(5.1) · **더 큰 모델**(5.2) · **더 긴 token 열**(5.3). 그리고 키워도 **계산이 감당되는 이유**는 3.3·4.4의 설계(encoder가 visible token만)야.

### 5.0 먼저 깔 용어

- **epoch**: 전체 학습 data를 한 번 다 보는 단위. **wall-clock (time)**: 실제로 걸린 시간(시계 기준).
- **params (M)**: 모델 parameter 수, 백만(Million) 단위.
- **ViT-B / L / H**: Base < Large < Huge 순으로 큰 ViT. "/16", "/14"는 patch 한 변의 pixel 수.
- **SOTA** (State Of The Art): 그 시점 최고 기록.
- **overfitting**: 학습 data에만 맞춰져서 새 data에서 성능이 떨어지는 것. 큰 모델 + 작은 data에서 잘 생겨.
- **transfer**: 한 data로 pre-training한 모델을 다른 task·data에 옮겨 학습하는 것.
- **robustness**: 망가지거나 낯선 입력(노이즈, 그림, 스케치 …)에도 성능을 유지하는 힘.
- **COCO detection / ADE20K segmentation**: 물체를 box로 찾는 대표 benchmark / pixel마다 class를 매기는 대표 benchmark.
- **sequence length L**: 사진을 patch로 나눈 token 열의 길이로 보여 (해석, 슬라이드엔 정의 없음, 5.3).

---

### 5.1 Longer Training (p.36)

**슬라이드 원문**: "**Wall-clock speed still efficient** thanks to MAE design"

<img src="../assets/lecture12/p036_longer_training.png" width="340">

*p.36 — x축이 **log-scale**이라 눈금마다 epoch가 2배씩 늘어 (100 → 1600). 위가 fine-tuning, 아래가 linear probing이야. 둘 다 오른쪽 끝까지 꺾이지 않고 올라가.*

| epochs | 100 | 200 | 400 | **800** | 1600 |
|---|---|---|---|---|---|
| ft | 82.3 | 83.3 | 84.3 | **84.9** | 85.1 |
| lin | 57.3 | 64.4 | 69.7 | **73.5** | 75.1 |

**읽을 점**
- 1600 epochs까지 ft·lin 둘 다 **계속 올라**. 포화(saturation)가 안 보여.
- ft는 오름폭이 줄어(800 → 1600: +0.2), lin은 1600에서도 +1.6.
- 800 epochs = 4장 ablation들의 기본값 (84.9 / 73.5).
- "Wall-clock speed still efficient": 1600 epochs처럼 오래 돌려도 시간이 감당되는 건 슬라이드 표현으로는 "MAE design" 덕이야. 구체적으로는 **큰 encoder가 25% token만** 처리하는 설계(3.3, p.25)로 이해하면 돼 (연결은 해석).

**시험 포인트**
- "MAE's accuracy saturates after 400 epochs." → **False.** 1600까지 계속 올라 (p.36).
- "MAE can be trained longer efficiently because its encoder processes only the visible patches." → **True** (p.36 "thanks to MAE design" + p.25, 둘의 연결은 해석).

---

### 5.2 Larger Models (p.37–40)

**(a) 모델 크기 vs fine-tuning accuracy (p.37–38)**

**슬라이드 원문** (p.38)
- "**+4%**"
- "new SOTA on ImageNet-1K (**no extra data**): **87.8%**"

<img src="../assets/lecture12/p038_larger_models_sota.png" width="440">

*p.38 — x축은 parameter 수(백만), y축은 ImageNet-1K fine-tuning accuracy야. 파랑 실선(×)이 MAE(IN1K로만 pre-training), 점선-대시(×)가 supervised IN1K(저자 구현), 긴 대시(○)가 supervised IN1K(ViT 논문 수치), 점선(+)이 supervised JFT300M이야. 오른쪽 화살표 +4%는 ViT-H 쪽에서 MAE 선과 supervised IN1K(저자 구현) 선 사이를 가리키는 걸로 보여 (해석: 86.9 − 83.1 ≈ 3.8 ≈ 4. 슬라이드엔 어느 선끼리인지 안 적혀 있음).*

| 선 (대략값, 그래프 판독) | ViT-B/16 | ViT-L/16 | ViT-H/14 |
|---|---|---|---|
| **MAE, IN1K** | ≈ 83.6 | ≈ 85.9 | ≈ 86.9 |
| supervised, IN1K, our impl. | ≈ 82.3 | ≈ 82.6 | ≈ 83.1 |
| supervised, IN1K [16] | ≈ 77.9 | ≈ 76.5 | — |
| supervised, JFT300M [16] | ≈ 84.2 | ≈ 87.6 | ≈ 88.4 |

([16] = 원 논문 참고문헌 번호 그대로. 숫자는 시험 비중 낮음.)

**읽을 점**
- **supervised, IN1K**: label 있는 ImageNet-1K로 처음부터 학습하면 모델을 키워도 별로 안 올라. [16] 수치에선 ViT-L이 ViT-B보다 **낮아**. 원인은 슬라이드에 없지만, 큰 모델을 작은 labeled data로만 학습하면 생기는 overfitting이 흔한 설명이야 (일반 배경). "our impl."(MAE 저자들이 직접 구현해 학습한 supervised baseline, 슬라이드엔 범례 이름만)도 B → H에서 약 +0.8뿐.
- **MAE, IN1K**: **같은 IN1K 사진**(label 없이 pre-training)인데 모델이 클수록 **꾸준히 올라**. MAE 선이 300M장 label data(JFT300M) supervised 선 바로 아래까지 올라와 (격차 ≈ 0.6 / 1.7 / 1.5). 단 JFT300M supervised가 여전히 위야.
- **+4%**: 슬라이드엔 비교 대상 표기가 없어. 그래프로는 ViT-H에서 MAE(≈ 86.9)와 supervised IN1K 저자 구현(≈ 83.1)의 차이 ≈ 3.8에 해당하는 걸로 읽혀 (해석). 확실한 건 "**label 없는 MAE가 같은 IN1K의 supervised보다 높다**"까지야.
- **87.8%**: extra data 없이 ImageNet-1K 최고 기록.
  - ← 그래프의 ViT-H/14 점(≈ 86.9)보다 높아. 그래프 밖 설정의 숫자로 보여 (p.39 표의 ViT-H₄₄₈처럼 입력 해상도를 키운 설정일 가능성, 슬라이드엔 설명 없음). 시험에선 "87.8% on ImageNet-1K **without extra data**"로 기억.
- 메시지: 3.1(p.22)에서 "ViT는 큰 data가 있어야 큰 모델이 산다"고 했지. MAE는 **label 없는 같은 data**로 그 문제를 상당 부분 풀어 줘.

**(b) 다른 분류 dataset · robustness (p.39)**

**슬라이드 원문**
- "new SOTA on **5** large-scale classification datasets"
- "new SOTA on **4** ImageNet robust evaluations"

- 분류 5개: iNat 2017 · 2018 · 2019 (생물 종 분류), Places205 · 365 (장소 분류). 모두 ViT-H₄₄₈이 prev best를 넘어 (예: iNat 2017 83.4 vs 75.4).
- robustness 4개: IN-Corruption ↓ (노이즈·blur 등으로 망가뜨린 ImageNet) · IN-Adversarial (일부러 헷갈리는 사진) · IN-Rendition (그림·만화 등) · IN-Sketch (스케치). 모두 prev best를 넘어.
  - **↓ = 낮을수록 좋은 값**이야 (IN-Corruption). 여기선 최고가 ViT-H(33.8, prev 42.5)이고 ViT-H₄₄₈(36.8)이 아니야.
- 공통: **B → L → H로 갈수록 좋아져**. 크기를 키우는 효과가 다른 data·망가진 입력에서도 이어져.
- ViT-H₄₄₈: 아래첨자 448 = 입력 해상도 448×448로 보여 (해석, 슬라이드엔 설명 없음).

**(c) detection · segmentation transfer (p.40)**

**슬라이드 원문**
- "COCO detection: **+4.0%**"
- "ADE20K segmentation: **+3.7%**"

<img src="../assets/lecture12/p040_coco_ade20k.png" width="500">

*p.40 — 왼쪽이 COCO detection, 오른쪽이 ADE20K segmentation 표야. 빨간 동그라미 두 칸(supervised ViT-L, MAE ViT-L)의 차이가 +4.0%, +3.7%야. 표에 지표 이름은 안 적혀 있어.*

| method | pre-train data | COCO ViT-B | COCO ViT-L | ADE20K ViT-B | ADE20K ViT-L |
|---|---|---|---|---|---|
| supervised | IN1K **w/ labels** | 47.9 | 49.3 | 47.4 | 49.9 |
| MoCo v3 | IN1K | 47.9 | 49.3 | 47.3 | 49.1 |
| BEiT | IN1K**+DALLE** | 49.8 | 53.3 | 47.1 | 53.3 |
| **MAE** | IN1K | **50.3** | **53.3** | **48.1** | **53.6** |

- +4.0 = MAE ViT-L 53.3 − supervised ViT-L 49.3, +3.7 = 53.6 − 49.9. 비교 기준은 **label로 학습한 supervised** pre-training이야.
- **MoCo v3**: L05 MoCo 계열의 후속으로, contrastive(Siamese) 학습을 ViT에 쓴 방법이야 (슬라이드엔 표의 이름만). MAE보다 낮아.
- **BEiT**: 4.5의 dVAE token target 방식. COCO ViT-L에선 MAE와 같은 53.3이지만, **DALL-E tokenizer(추가 data로 학습)**가 필요해. MAE는 IN1K만.
- 의미: MAE encoder는 분류뿐 아니라 **위치·pixel 단위 task**로 옮겨도 잘해.

**시험 포인트**
- "MAE's new SOTA on ImageNet-1K required extra data such as JFT-300M." → **False.** "**no extra data**" (p.38).
- "With supervised IN1K pre-training, larger ViTs keep improving as much as with MAE." → **False.** supervised는 거의 평평하거나 오히려 내려가.
- "MAE's +4.0% on COCO is measured against MoCo v3." → **False.** 동그라미는 supervised (IN1K w/ labels) 칸 (p.40).
- "Like BEiT, MAE requires a DALL-E tokenizer." → **False.** MAE pre-train data = IN1K만 (p.40).

---

### 5.3 Sequence Length (p.41) — Hu et al., 2022

> 원 논문: Hu, Debnath, Xie & Chen, "Exploring Long-Sequence Masked Autoencoders", **arXiv:2210.07224** (2022) ← slide엔 "arXiv 2202.04639" (다른 논문 번호). 그 번호는 Bai et al., "Point-Level Region Contrast for Object Detection Pre-Training"(2022-02)이야. 저자(Hu et al.)와 내용(pre-training sequence length)이 2210.07224와 맞아서 슬라이드에 번호가 잘못 적힌 것으로 보여. 시험에선 번호 말고 "Hu et al."만 기억.

**슬라이드 원문**: "**Longer** sequence length during **pre-training**, but **fixed** length during **downstream** transfers"

<img src="../assets/lecture12/p041_sequence_length.png" width="480">

*p.41 — 두 그래프 모두 x축이 pre-training 때의 sequence length L(200–1000), y축이 COCO detection box AP야. 왼쪽은 COCO 사진으로 pre-training, 오른쪽은 ImageNet-1K로 pre-training. 파랑(ViT-L)은 왼쪽(COCO pre-training)에선 끝까지 오르고 오른쪽(IN1K pre-training)에선 후반에 평평해져. 주황(ViT-B)은 두 그래프 모두 중간에 최고였다가 조금 내려가.*

| L (점 위치, 눈금 환산 추정) | ≈ 196 | ≈ 400 | ≈ 576 | ≈ 784 | ≈ 1024 |
|---|---|---|---|---|---|
| ViT-L, COCO pre-train | ≈ 52.1 | ≈ 53.0 | ≈ 53.6 | ≈ 54.1 | ≈ 54.3 |
| ViT-B, COCO pre-train | ≈ 50.4 | ≈ 51.1 | ≈ 51.5 | ≈ 51.7 | ≈ 51.4 |
| ViT-L, IN1K pre-train | ≈ 53.2 | ≈ 53.7 | ≈ 53.9 | ≈ 54.0 | ≈ 54.0 |
| ViT-B, IN1K pre-train | ≈ 50.4 | ≈ 50.7 | ≈ 51.2 | ≈ 51.0 | ≈ 50.6 |

**설명**
- **sequence length L**: 사진을 patch로 나눈 token 열의 길이로 보여 (해석, 슬라이드엔 정의 없음). MAE encoder는 이 중 visible token만 받으니 "encoder가 실제로 처리하는 token 수"와는 다를 수 있어. 정확한 정의와 L을 늘린 방법은 슬라이드에 없어.
- x축 점 위치: 눈금은 200 단위지만 점은 눈금에서 조금씩 어긋나 있어. 눈금 간격으로 환산하면 ≈ 196 / 400 / 576 / 784 / 1024 부근이야 (추정, 슬라이드엔 값 없음). 위 표의 열이 이 점 순서대로야.
- 실험 설정: **pre-training 때만** L을 늘리고, downstream(COCO detection) 때는 L을 **고정**. → downstream 계산량은 그대로야.
- 결과: pre-training L을 늘리면 detection이 대체로 좋아져. **ViT-L**은 COCO로 pre-training한 왼쪽 그래프에선 끝까지 오르고(≈ 52.1 → 54.3), ImageNet-1K로 pre-training한 오른쪽에선 L ≈ 784 부근 이후 평평해(54.0 → 54.0). **ViT-B**는 두 그래프 모두 중간(COCO 쪽 ≈ 784, IN1K 쪽 ≈ 576 부근)에 최고였다가 내려가. 패널 제목은 pre-training에 쓴 dataset이고, 평가는 둘 다 COCO detection AP^b야 (y축 라벨).
- p.41은 MAE 원 논문이 아니라 **후속 연구(Hu et al., 2022)**의 결과야.
- 의미: 학습 길이(5.1) · 모델 크기(5.2)에 더해 **token 수**도 키울 수 있는 축이야. 단 큰 모델일수록 이득이 커.

**시험 포인트**
- "Longer sequences are used during both pre-training and downstream transfer." → **False.** "**fixed** length during downstream transfers" (p.41).
- "Longer pre-training sequences help ViT-B more than ViT-L." → **False.** 그래프상 ViT-L이 더 꾸준히 오르고(COCO pre-training은 끝까지, IN1K는 후반 평평) ViT-B는 중간 이후 내려가.

---

### 5.4 Take-aways · Next Week (p.42–43)

**슬라이드 원문** (p.42)
- "Self-supervised learning aims at **scalable** representation learning"
- "Masked auto-encoders can serve as **scalable vision learners**"
- "Exciting years ahead in this direction!"

**설명**
- 한 줄: label 없이(self-supervised) **키울수록 계속 좋아지는**(scalable) representation을 배우는 게 목표고, MAE가 vision에서 그 역할을 할 수 있다.
- 근거 모음:
  - **효율** (키울 수 있는 이유): encoder는 visible token만 (p.25), [M]을 encoder에서 빼서 3.3× → 1× (p.31), 그래서 wall-clock이 감당돼 (p.36).
  - **scalable** (키우면 좋아지는 증거): 더 오래 (p.36), 더 큰 모델 + extra data 없이 SOTA (p.37–39), detection·segmentation transfer (p.40), 더 긴 sequence (p.41, 후속 연구 Hu et al.).
- 두 번째 문장은 원 논문 제목 "Masked Autoencoders Are **Scalable Vision Learners**"와 같은 말이야.

**Next Week (p.43)**: "Self-supervised learning from masked video and audio.."
- 슬라이드는 "다음 주 = masked video and audio"라고 하지만, L01 p.4 일정표상 W15(12/10)는 **Final Quiz**이고 VideoMAE+는 그다음 W16(12/17)이야. 즉 이 내용은 일정상 **기말 뒤** 강의라 **기말 시험 범위 아님** (기말 범위 W10–W14).

**시험 포인트**
- "MAE is presented as a scalable vision learner because it keeps improving with larger models and longer training while staying efficient." → **True** (p.36–42).
- "According to the take-aways, self-supervised learning mainly aims to reduce model size." → **False.** "aims at **scalable** representation learning" (p.42).

---

## 한눈에 비교: MAE vs BERT vs Context Encoders vs SimCLR (Siamese)

"가리고 맞히기"(reconstructive) 셋과 "두 view 비교"(contrastive) 하나를 같은 축으로 놓은 표야. L12 슬라이드에 없는 칸은 중간 범위 노트 근거를 붙였고, 그것도 없으면 **보충**이라고 적었어.

| | **MAE** (L12) | **BERT** (L12 p.23–24, L02 p.14) | **Context Encoders** (L02 p.24–28) | **SimCLR / Siamese** (L12 p.6, 34 · L04 p.23–29) |
|---|---|---|---|---|
| **갈래** (p.6) | Reconstructive / Auto-Encoding | (masked language modeling, 같은 "가리고 맞히기") | Reconstructive (inpainting) | Contrastive / Siamese |
| **입력 단위** | 겹치지 않는 image **patch** token (ViT) | (sub)word token (p.24 그림의 "##ing") | 이미지 전체 (CNN) | augmented 이미지 두 장 |
| **무엇을 가리나 · 얼마나** | **random** patch **75%** (p.9, 23) | token 약 **15%**를 골라 [MASK] 등으로 가림 (p.23–24; 80/10/10 세부는 논문 보충) | 보통 **중앙 block** 하나 (L02 p.24) | 가리지 않아. 대신 **augmentation**으로 두 view (p.34) |
| **target** | 가린 patch의 원래 **pixel** (per-patch normalized가 최고, p.32) | 가린 자리의 원래 **token**(word) | 가린 영역의 원래 **pixel** | **같은 이미지의 다른 view** (+ 다른 이미지는 negative, L04) |
| **loss가 걸리는 곳** | **masked patch만** (보충, 논문: MSE) | masked 자리 (보충) | **masked 영역만**, $\mathcal L_{rec}=\Vert\hat M\odot(x-F((1-\hat M)\odot x))\Vert_2^2$ + adversarial (L02 p.25–26) | 두 view의 projection head 출력 $z=g(h)$ 사이 (NT-Xent/InfoNCE, L04 p.24) ← downstream엔 $g$를 버리고 $h$를 써 |
| **encoder가 보는 것** | **visible patch만 (~25%)**, [M] 없음 (p.25, 31) | **전체 token + [MASK]** ("encoder-only", p.24, "Encoder w/[M] is default in BERT" p.31) | 구멍 난 전체 이미지 (가린 곳은 0) (L02 p.25) | augmented view 전체 |
| **mask token [M]의 자리** | **decoder 입력에만** (p.11) | encoder 입력 | 없음 (pixel을 0으로) | 해당 없음 |
| **decoder** | **작은** Transformer decoder, all tokens, pre-training 전용 (p.25–26) | 별도 decoder 없음 (encoder 위 prediction head로 바로 예측) | CNN decoder (channel-wise FC로 연결) (L02 p.25) | 없음. 대신 projection head $g$ (L04 p.28) |
| **augmentation 의존** | **minimal** (crop만) (p.33) | — | 슬라이드에 언급 없음 | **crucial** (p.34), "Heavy Data Augmentation" (L04 p.4) |
| **downstream에서 쓰는 것** | **encoder만**, full-sequence input, decoder는 버림 (p.26) | encoder 전체 | encoder (L02 p.28 transfer) | encoder $f$, $g$는 버림 (L04 p.28) |
| **효율 포인트** | 큰 encoder가 25%만 처리 → "Very efficient" (p.25) | — | 14시간 pre-training (L02 p.28) | 큰 batch가 필요 (L04 p.5) |
| **한 줄** | 많이 가리고, 보이는 것만 크게 encode, 작게 복원 | 조금 가리고, 전부 encode해서 맞힘 | 가운데를 가리고 주변으로 채움 (CNN 시절 선배) | 두 view가 같은 사진임을 맞힘 |

- **"target은 어디서 오나?"** 로 보면: MAE · BERT · Context Encoders는 **같은 입력의 가린 부분**, SimCLR은 **같은 입력의 다른 view**야. 넷 다 사람 label은 안 써.
- **MAE가 BERT와 다른 두 곳** (= 슬라이드의 "BERT-unlike"): mask ratio (15% → 75%), encoder-decoder (encoder-only → large encoder on visible + small decoder on all). Transformer를 쓰는 건 **같은 곳**(BERT-like)이야.
- **MAE가 Context Encoders와 다른 곳** (보충, 해석): CNN → ViT(patch token이라 가린 patch를 아예 빼 버릴 수 있음), 중앙 block 하나 → random patch 75%, adversarial loss 없음. "가린 곳에서만 loss"는 **같아**.
- **MAE가 SimCLR와 다른 곳**: 두 view가 필요 없고 augmentation은 minimal이야 (p.33–34). negative도 쓰지 않아 (구조상 그래, 슬라이드엔 명시 없음). 대신 decoder가 있어.

---

## 시험 대비 핵심 정리

### 꼭 외울 수식·숫자

슬라이드엔 수식이 거의 없어. 아래 식은 **보충**(원 논문 기준)이고, 시험엔 "어디서 loss를 거나", "어떻게 normalize하나"를 말로 쓰는 게 더 중요해.

| 이름 | 식 / 값 | 기억할 것 | 어디 있나 |
|---|---|---|---|
| encoder가 처리하는 token 수 | $L_{vis}=L\,(1-r)$, $r$ = mask ratio | $r=0.75$면 **25%**만 encoder로. 예: $L=196$ → 49 (설명용 숫자) | 해석 (p.25 "visible tokens", p.31 "25%") |
| per-patch normalization | $\tilde x_{patch}=\dfrac{x_{patch}-\mu_{patch}}{\sigma_{patch}}$ | patch **하나마다** 자기 평균·표준편차로. 이게 target일 때 최고 (85.4 / 73.9) | 슬라이드 문장 p.32, 식은 해석 |
| MAE loss | $\mathcal L=\dfrac{1}{\lvert M\rvert}\sum_{i\in M}\dfrac{1}{P}\Vert\hat y_i-\tilde x_i\Vert_2^2$ | $M$ = **가린** patch 집합만. 보이는 patch엔 loss 없음 | **보충** (논문) |
| Context Encoder (비교) | $\mathcal L_{rec}=\Vert\hat M\odot(x-F((1-\hat M)\odot x))\Vert_2^2$ | 같은 생각: $\hat M$으로 가린 곳만 | L02 p.25 |
| mask ratio | BERT **15%** ↔ MAE **75%** ("75% - 80% is about optima") | 시험 1순위 숫자 | p.23 |
| 기본 설정 | encoder ViT-L (24 blocks, 1024-dim), decoder **8 blocks, 512-dim** | decoder가 encoder보다 훨씬 작아 | p.28–29 |
| [M] in encoder | w/ [M] 84.2 / 59.6 / **3.3×** FLOPs ↔ w/o [M] 84.9 / 73.5 / 1× | lin 차이가 큼, 계산도 3.3배 | p.31 |
| 기타 숫자 (비중 낮음) | IN-1K only new SOTA **87.8%** (p.38 박스, 모델 표기 없음; 그래프의 ViT-H/14 점은 약 86.9) · COCO **+4.0%** · ADE20K **+3.7%** · 1600 epochs까지 상승 | "scalable"의 근거 | p.36–40 |

**기호 주의**
- $\hat x$: p.6 도식은 $\hat x$ → encoder → decoder → $x$야 (**입력이 $\hat x$, 출력이 $x$**). 흔히 쓰는 "$\hat x$ = 복원 결과" 표기와 반대라서 헷갈리기 쉬워. $\hat x$를 "가린/망가뜨린 입력"으로 읽는 건 해석이야 (슬라이드에 정의 없음). 시험에선 "입력 쪽이 $\hat x$, 복원 target이 $x$"까지만 쓰면 안전해.
- "token": BERT에선 word, MAE에선 **image patch**. "mask token [M]"은 가린 patch 자리에 넣는 **학습되는 vector**야 (보충).
- "ft" vs "lin": ft = fine-tuning(end-to-end), lin = linear probing(frozen + classifier 하나) (p.28).
- "ViT-B/16", "ViT-H/14"의 /16, /14는 patch 크기(16×16, 14×14 pixel)야 (보충).

### 꼭 외울 정의 (슬라이드 원문)

**Part 1 (p.3–7) Introduction**
- **SSL** (p.4): "Pre-train representations without labels for downstream tasks"
- **Why SSL** (p.5): "Scalable: use unlimited data to train unlimited-sized models" / "Tremendously successful in NLP"
- **두 갈래** (p.6): "Contrastive / Siamese" / "Reconstructive / Auto-Encoding"
- **What is MAE?** (p.7): "Very simple method, but highly effective" / "BERT-like algorithm, but with crucial design changes for vision" / "Intriguing properties – better scalability and more from analysis"

**Part 2 (p.8–19) How MAE works**
- (p.9–12): "Random masking" → "Encode visible patches" → "Add mask tokens" → "Reconstruct"
- (p.13–19): "Masked input: 80%" / "MAE's guess" / "Ground truth" / "ImageNet val set (unseen)" / "COCO val set (unseen)" / "MAE Can Generalize" (75% · 85% · 95% mask)

**Part 3 (p.20–26) Key design principles**
- **BERT-like: Transformers** (p.21): "Vision Transformer (ViT)" — "Less inductive bias" / "Non-overlapping tokenization" / "Easier for masked auto-encoding" / "Scalable — with larger models — on larger datasets"
- **BERT-unlike: Mask Ratio** (p.23): "BERT: 15% is enough to create a challenging task" / "MAE: a high ratio of 75% - 80% is about optima"
- **BERT-unlike: Encoder-Decoder** (p.24–25): "BERT: encoder-only pre-training" / "Large encoder on visible tokens" / "Small decoder on all tokens" / "Projection layer to connect the two" / "Very efficient when coupled with high mask ratio (75%)"
- **Downstream** (p.26): "After MAE pre-training, just throw away the decoder" / "Encoder is used for representations with full-sequence input"

**Part 4 (p.27–34) Understanding MAE**
- **Protocols** (p.28): "Pre-training dataset: ImageNet-1K" / "ViT-Large encoder, 512-dim decoder" / "'ft': end-to-end tuning with MAE as an initialization" / "'lin': linear probing, a single classifier on top of frozen encoder features"
- **Decoder size** (p.29): "Encoder has 24-blocks, 1024-dimensional"
- **Mask token** (p.31): "Encoder w/[M] is default in BERT" / "Big domain gap for linear probing" / "Pre-train sees 25% of the images only, while evaluation sees 100%"
- **Reconstruction target** (p.32): "Pixels with normalization: per-patch -- minus mean, divide by std" / "PCA: only low-frequency component is retained" / "dVAE token: from DALLE, expensive to compute"
- **Augmentations** (p.33–34): "MAE can work with minimal data augmentation" / "For Siamese learning, augmentation is crucial"

**Part 5 (p.35–42) Scalability**
- (p.36): "Wall-clock speed still efficient thanks to MAE design"
- (p.38–40): "new SOTA on ImageNet-1K (no extra data): 87.8%" / "new SOTA on 5 large-scale classification datasets" / "new SOTA on 4 ImageNet robust evaluations" / "COCO detection: +4.0%" / "ADE20K segmentation: +3.7%"
- (p.41): "Longer sequence length during pre-training, but fixed length during downstream transfers"
- **Take-aways** (p.42): "Self-supervised learning aims at scalable representation learning" / "Masked auto-encoders can serve as scalable vision learners" / "Exciting years ahead in this direction!"

### 비교 포인트 (뒤집기 쉬운 짝)

| 짝 | 맞는 쪽 |
|---|---|
| MAE의 갈래 | **Reconstructive / Auto-Encoding** (p.6). Contrastive / Siamese는 SimCLR |
| p.6 도식 방향 | **$\hat x$(입력) → encoder → decoder → $x$(출력 = 복원 target)**. 방향 주의 ($\hat x$ = 가린 입력은 해석) |
| BERT-like ↔ BERT-unlike | like = **Transformer(ViT)** (p.21) / unlike = **mask ratio**, **encoder-decoder** (p.23–25) |
| mask ratio | BERT **15%** ↔ MAE **75%** (75–80% "about optima") (p.23) |
| encoder 입력 | **visible patch만** (p.10, 25). 전체 patch + [M]은 BERT식 |
| decoder 입력 | **all tokens** (encoded visible + mask tokens) (p.25) |
| encoder ↔ decoder 크기 | **Large** encoder ↔ **Small** decoder (p.25). 반대로 쓰면 틀려 |
| mask token 위치 | encoder **뒤**, decoder **앞** (p.11). encoder 안이 아님 (p.31) |
| 효율의 조건 | "Very efficient **when coupled with** high mask ratio (75%)" (p.25) |
| downstream | **decoder 버림**, **encoder만**, **full-sequence** input (p.26). 버리는 건 encoder가 아님 |
| ft ↔ lin | ft = **end-to-end**, MAE는 initialization / lin = **frozen** encoder + **single classifier** (p.28) |
| decoder depth의 영향 | **lin**에 큼(65.5 → 73.5), ft엔 거의 없음 (p.29) |
| decoder width | **512**면 충분. 1024(encoder와 같은 폭)가 더 좋지 않음 (p.29) |
| mask ratio 곡선 | ~**75%**에서 lin 최고(73.5), ft는 60–75%에서 평평(85.0 / 84.9), **90%는 둘 다 하락** (p.30) |
| ft ↔ lin 민감도 | **lin이 훨씬 민감** (mask ratio, decoder depth, [M]) (p.29–31) |
| [M] in encoder | **w/o [M]**가 더 좋고 1×, w/ [M]은 lin 59.6 + **3.3×** FLOPs (p.31) |
| domain gap 이유 | "Pre-train sees **25%** of the images only, while evaluation sees **100%**" (p.31) |
| 가장 좋은 target | **pixel w/ norm** (per-patch, minus **mean**, divide by **std**) (p.32) |
| PCA | **low-frequency**만 남김 (p.32) |
| dVAE token | from **DALLE**, **expensive** to compute (p.32). 더 좋지도 않음 (lin 71.6) |
| augmentation | MAE = **minimal** (crop, rand size 최고) / color jitter는 **손해** / none도 돌아가지만 lin 65.7 (p.33) |
| Siamese | augmentation is **crucial** (p.34) |
| 오래 학습 | **1600 epochs**까지 계속 오름, wall-clock은 여전히 효율적 (p.36) |
| model 크기 | ViT-B → L → H로 **계속 오름**, IN-1K **no extra data** new SOTA 87.8% (p.38 박스, 모델 표기 없음) (p.37–38) |
| transfer | COCO **+4.0%**, ADE20K **+3.7%** (supervised IN1K 대비, ViT-L) (p.40) |
| sequence length | **pre-training 때만 길게**, downstream은 **고정** (p.41) |
| label은? | pre-training엔 **0개**. downstream(ft, lin)에서만 label 사용 (p.4, 28) |

**슬라이드 표기 주의** (원문 유지, 시험 지문은 슬라이드 표기를 따를 수 있어)
- p.23 "about optima" ← 원문 그대로. optimum의 뜻으로 보여.
- p.25–26 cite "[Devlin et al, NAACL 2019]" ← MAE 그림인데 BERT cite가 붙어 있어.
- p.29 "24-blocks" ← 원문 표기.
- p.32 "DALLE" ← 원문 표기 (논문 이름은 DALL·E).
- p.41 "[Hu et al, arXiv 2202.04639]" ← 다른 논문(Point-Level Region Contrast)의 번호야. 내용과 맞는 논문은 arXiv 2210.07224 (검색 기준).
- p.38 박스 "87.8%" ← 그래프의 MAE ViT-H/14 점(약 86.9)과 다른 값이야. 슬라이드엔 어느 모델인지 안 적혀 있어 (보충, 논문: 448 해상도 ViT-H).
- p.43 "Next Week" ← 기말 뒤 내용. 시험 범위 아님.

### 예상 질문 + 모범답안 방향

**Q1. What is MAE, and what is its key idea?**
MAE (Masked Autoencoders) is a self-supervised method that randomly masks a large portion (about 75%) of image patches and trains the model to reconstruct the missing pixels. The encoder sees only the visible patches, mask tokens are added afterwards, and a small decoder reconstructs the image. It is "a BERT-like algorithm, but with crucial design changes for vision". (p.7, 9–12)

**Q2. Where does the training target come from in MAE?**
From the image itself: the original pixels of the masked patches (normalized per patch) are the target, so no human label is needed during pre-training. (p.4, 12, 32)

**Q3. [T/F] "MAE is a contrastive (Siamese) method that compares two augmented views."**
**False.**
- Why: MAE belongs to the reconstructive / auto-encoding family; it reconstructs the original image from a masked input instead of comparing two views.
- Corrected: MAE is a reconstructive (auto-encoding) method; contrastive / Siamese methods such as SimCLR compare two views. (p.6)

**Q4. In what ways is MAE BERT-like and BERT-unlike?**
It is BERT-like because it uses a Transformer (ViT) on tokens, which has less inductive bias and non-overlapping tokenization, so masked auto-encoding is easy. It is BERT-unlike in two ways: a much higher mask ratio (75% vs 15%) and an asymmetric encoder-decoder instead of encoder-only pre-training. (p.21–25)

**Q5. Why is MAE efficient?**
The large encoder processes only the visible tokens, which are about 25% of the patches with a 75% mask ratio, and only a small decoder processes all tokens. So the design is "very efficient when coupled with high mask ratio (75%)", and its wall-clock speed stays efficient even for long training. (p.25, 36)

**Q6. [T/F] "Like BERT, MAE feeds mask tokens into the encoder."**
**False.**
- Why: Using [M] in the encoder causes a big domain gap for linear probing, because pre-training would see mostly mask tokens while evaluation sees full images, and it costs 3.3× FLOPs.
- Corrected: MAE's encoder takes only visible patches; mask tokens are added before the decoder. (p.11, 31)

**Q7. What happens to the decoder after pre-training?**
It is thrown away. Only the encoder is used for downstream tasks, and it receives the full sequence of patches without masking. (p.26)

**Q8. What is the difference between "ft" and "lin", and which is more sensitive to MAE's design choices?**
"ft" fine-tunes the whole encoder end-to-end with MAE as the initialization, and "lin" trains a single linear classifier on top of the frozen encoder features. Linear probing is much more sensitive: it changes a lot with the decoder depth, the mask ratio, and whether [M] is used in the encoder, while fine-tuning changes much less (e.g., 84.2 vs 84.9 with/without [M], versus 59.6 vs 73.5 for linear probing). (p.28–31)

**Q9. Which reconstruction target works best?**
Pixels with per-patch normalization, where each patch's mean is subtracted and it is divided by its standard deviation. PCA keeps only low-frequency components, and dVAE tokens from DALL-E are expensive to compute and not better. (p.32)

**Q10. [T/F] "MAE needs strong data augmentation, just like Siamese learning."**
**False.**
- Why: MAE can work with minimal data augmentation; random-size cropping is best and color jitter even hurts. Siamese learning compares two augmented views (p.34), so augmentation is crucial there.
- Corrected: MAE can work with minimal data augmentation, while for Siamese learning augmentation is crucial. (p.33–34)

**Q11. Why can MAE be called a "scalable vision learner"?**
It keeps improving with longer training (up to 1600 epochs) and larger models (ViT-B → ViT-L → ViT-H), reaching a new state of the art of 87.8% on ImageNet-1K without extra data, while staying efficient in wall-clock time. It also transfers well, for example COCO detection +4.0% and ADE20K segmentation +3.7% over supervised ImageNet-1K pre-training with ViT-L. (p.36–40, 42)

**Q12. (code) Explain a random-masking + loss snippet.**
"This code implements MAE pre-training. It shuffles the patches with random noise, keeps the first 25% as visible patches for the encoder, and saves `ids_restore` to unshuffle later. After the decoder predicts all patches, the MSE to the per-patch normalized pixels is multiplied by the binary mask, so the loss is computed only on the masked patches. The blank is `mask`, which selects the removed patches." (보충: shuffle 방식과 masked-only loss는 원 논문 구현)

### 함정 Top 10 (한 줄씩)
1. MAE = **Reconstructive / Auto-Encoding**, contrastive 아님. 도식은 **$\hat x$(입력) → $x$(출력 target)** (p.6)
2. BERT-**like** = **Transformer(ViT)** / BERT-**unlike** = **mask ratio** + **encoder-decoder** (p.21–25)
3. mask ratio: BERT **15%** ↔ MAE **75%** ("about optima") (p.23)
4. **Large encoder on visible** · **Small decoder on all** · projection layer로 연결 (p.25)
5. **[M]은 decoder에만**. encoder에 넣으면 lin ↓, FLOPs **3.3×** (p.31)
6. downstream: **decoder 버림**, encoder + **full-sequence** input (p.26)
7. ft = end-to-end / lin = **frozen** + single classifier. **lin이 더 민감** (p.28–31)
8. target 최고 = **per-patch normalized pixel**. dVAE token은 **expensive** (p.32)
9. augmentation: MAE **minimal**, Siamese **crucial**, color jitter는 MAE에 손해 (p.33–34)
10. sequence length: **pre-training만 길게**, downstream 고정 (p.41)

### 숫자 체크리스트 (비중 낮음, 방향만)
- [ ] mask ratio 15% (BERT) vs 75% (MAE) — **이건 꼭**
- [ ] 75% masking → encoder는 25%만 봐
- [ ] 기본 decoder 8 blocks · 512-dim, encoder ViT-L 24 blocks · 1024-dim
- [ ] [M] in encoder: lin 59.6 vs 73.5, FLOPs 3.3×
- [ ] mask ratio 곡선: lin peak 75% (73.5), 90%에서 둘 다 하락
- [ ] 87.8% (IN-1K, no extra data, p.38 박스 — 모델 표기 없음), COCO +4.0%, ADE20K +3.7% (supervised IN-1K 대비, ViT-L)
- [ ] 1600 epochs까지 계속 상승

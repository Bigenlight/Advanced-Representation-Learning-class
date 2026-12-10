# 기말고사 복기 — 2026-12-10

> - 범위: L08–L12 (비누적). 형식 예상은 `midterm_recall.md`, 준비 과정은 `PLAYBOOK.md` 참고.
> - 문제를 복원하는 문서가 아니야. 시험 직후 기억난 **주제와 핵심**만 적고, 정답을 슬라이드 기준으로 확인해 뒀어.
> - 시험 직후 원본 메모는 [부록](#memo)에 그대로 있어.

## 0. 한 줄 결론

**T/F·객관식은 중간과 같은 모양이었고, 난이도는 연습판 모의고사 수준이었어. 달랐던 건 마지막 파트야: 코드 빈칸은 1개(MAE)뿐이고, 나머지는 표·숫자를 보고 고르거나 개념을 설명하는 서술형이었어.**

준비는 벼락치기에 가까웠어 (화요일 밤 L08–L09 일부, 목요일 오전 정독 + 마지막 체크 + 연습판). 그래도 "적당한 성적" 목표엔 충분했어.

---

## 1. 시험 프로필

| 유형 | 실제 모양 | 예상과 비교 |
|---|---|---|
| **T/F** | 방법마다 **정의**를 살짝 비튼 문장 + 이유 서술 | 예상대로. 마지막 체크의 함정 짝(encoder ↔ decoder, aleatoric ↔ epistemic)이 그대로 나옴 |
| **객관식** | 개념 MCQ | 연습판과 난이도 차이 거의 없음. 객관식은 다 맞힘 |
| **코드** | **1문제**: MAE 코드 아래 함수 호출에 빈칸 + 꼬리 서술 1개 | 중간(코드 여러 개)과 달리 1개뿐. 예상 카드 MAE-4가 그대로 나옴 |
| **서술** | **3문제**: 개념 설명 1 + 표·숫자 보고 고르기 2 | 중간엔 없던 "계산해서 고르기" 유형 |

---

## 2. 기억난 문제와 정답 확인

### 코드 (MAE)

- 모양: MAE 코드가 있고, 그 아래 `predict(...[____], target[____])` 비슷한 호출에 빈칸. 정확한 모양은 기억이 흐려.
- 정답 (추정): **`mask`**. reconstruction loss(MSE)를 **가린 patch에서만** 계산해. 보이는 patch는 입력에 이미 있어서 맞힐 게 없어. ← `pseudocode_final.md` MAE-4 그대로. 단 이 디테일은 **슬라이드엔 없고 논문 구현**이야 (마지막 체크 76번 줄 "논문 보충").
- 꼬리 문제: **downstream task에서 MAE를 쓸 때 무엇이 빠지나?**
  - **decoder를 버려** ("just throw away the decoder", L12 p.26).
  - **masking도 안 해**: encoder가 안 가린 **전체 patch**(full-sequence input)를 받아 (p.26).

### T/F (정의 비틀기)

| 지문 (기억한 내용) | 정답 | 근거 |
|---|---|---|
| MIL 정의 | (정의 그대로면 T) | MIL: image = bag of windows, bag label만 앎. L08 p.15 |
| CAM 정의 | (정의 그대로면 T) | FC 대신 GAP, class weight로 feature map 가중합. L09 p.24–26 |
| SEC 정의 | (정의 그대로면 T) | Seed(CAM) · Expand(GWRP) · Constrain(CRF). GWRP ↔ CRF 바꾸면 F. L09 p.31 |
| MAE **decoder**는 visible과 masked 둘 다가 아니라 **visible만** 본다 | **F** | visible만 보는 건 **encoder**야. decoder는 encoded visible + mask token **전부**를 봐. L12 p.10–12, p.25 |
| Active learning은 **aleatoric**을 해결한다 | **F** | "Active Learning mainly targets **Epistemic** Uncertainty". aleatoric은 data noise라 label을 더 받아도 안 줄어. L10 p.25 |

- 지문 세부(MIL·CAM·SEC가 어떻게 비틀렸는지)는 기억 안 남.

### 객관식

- **OICR vs PCL 차이** ← 시험장에서 헷갈렸음. 정리:
  - **공통점**: 둘 다 WSDDN 위에 instance classifier를 붙이고, 앞 단계 점수로 만든 pseudo label로 단계별로 고쳐 가 (refinement).
  - **OICR** (L08 p.36): pseudo object가 사진(논문은 class)당 **하나**. 점수가 제일 높은 proposal과 그 주변(겹치는 것)만 positive야.
  - **PCL** (L08 p.37): 한 사진에 같은 class 물체가 **여러 개**일 수 있다는 관찰에서 출발. 점수 높은 proposal들로 graph를 만들고, **연결이 제일 많은** vertex를 cluster 중심으로 골라. cluster 하나하나를 **독립된 pseudo object**로 써.
  - 한 줄: **OICR = single pseudo object, PCL = multiple pseudo objects (clusters)**. 함정은 "PCL은 점수가 제일 높은 proposal을 cluster 중심으로" (틀림: 연결이 제일 많은 것).
- 나머지는 연습판과 비슷해서 괜찮았어.

### 서술

1. **Co-occurrence와 생기는 이유** (L08 p.11–13)
   - 정의: 두 가지가 늘 같이 나타나는 것. 세 유형: parts vs object(얼굴 ↔ 사람), context vs object(철로 ↔ 기차), multiple vs single instance(양 무리 ↔ 양 한 마리).
   - 이유: **image-level label만** 받으면 model이 "무엇이 물체인지" 가릴 근거가 없어. 철로만 찾아도 "train이 있다"를 잘 맞히니까 그쪽으로 학습돼.
2. **MAL: 표에서 어떤 sample을 고르나** (L11 p.23, p.27, p.30–31)
   - 표: sample마다 entropy와 representation 점수.
   - 답: **entropy가 높고**(C가 헷갈림 = informative) **representation 점수가 낮은**(labeled set이 덜 덮음 = D 점수가 0에 가까움) sample.
3. **Margin: 어느 sample이 더 불확실한가** (L10 p.12)
   - 예: A (0.50, 0.45), B (0.8, 0.1), …
   - margin = top-1 − top-2. A = 0.05, B = 0.7. **margin이 작을수록 불확실** → **A**.
   - 다른 점수(LC·entropy)와 달리 U가 **작은** sample을 골라.

---

## 3. 교훈 (다음 시험용)

- **잘 맞은 준비**: 마지막 체크 68줄(정의 문장 + 함정 짝)과 연습판 모의고사가 실제 시험과 가장 가까웠어. 객관식을 다 맞힌 건 연습판 덕이 커.
- **과했던 준비**: pseudo code 20장. 실제론 1문제였어. 다음엔 **계열 대표 몇 장 + 빈칸 핵심 요소 한 줄**이면 충분해 (시험 직전 압축표처럼).
- **모자랐던 준비**: 표·숫자를 주고 "어떤 sample을 고르나"를 묻는 **계산형 서술**. 모의고사에 점수 방향(작은 게 좋나 큰 게 좋나) 계산 문제를 더 넣어.
- **코드 빈칸은 슬라이드 밖 논문 구현에서도 나와** (MAE loss의 mask). 대표 방법은 논문 공식 구현의 핵심 줄까지 보는 게 맞았어.
- **학습 페이지는 처음부터 한국어 풀이 + 분량 제한**으로 만들어. v1(영어 인용 사슬)은 시험 이틀 전에 다시 만들어야 했어 (`PLAYBOOK.md` 2.1).

---

<a id="memo"></a>
## 부록. 원본 메모 (시험 직후, 그대로)

> 일단 TF 문제와 객관식 문제 구조는 똑같았어. 다만 이번에는 코드 문제는 단 1개만 나왔어. 그것도 MAE에서 빈칸 하나. 음.. 뭐였더라...대충 MAE 코드 있다가 아래에 이 함수에 빈칸을 뚫어놨더라고: predict(??? 여기 부분이 기억 안남 대충 무슨 말 있고 [<빈칸>]이였음 ,target[<빈칸>]). 그리고 그 아래 꼬리 문제로 MAE를 downstream task에서 쓸 때 뭐가 빠지는지 서술하라고 했어.
>
> TF는 예상대로 각 논문의 정의에 대해서 이야기하기 그게 맞는지 아닌지에 대해서 나왔어. MIL 정의, CAM 정의, SEC 정의, 뭐 이런거랑, 음... MAE에서 decoder은 visible랑 mascked 둘다 보는게 아니라 visible만 보는거다, Active learning은 aleatoric을 해결하는거다 뭐 이런거. 객관식은 좀 헷갈렸던게 OICD인가?랑 PCL? 의 차이? 사실 이거는 아직도 잘 모르겠어. 그리고는 생각보다 객관식은 괘찮았어. 너가 준 practice 문제랑 큰 난이도 차이는 없었음.
>
> 코드 문제는 1개만 있었고, 서술형 문제가 3개 있었어. co-occurence에 대해와 발생하는 이유, MAL일 때 다음 표에서 어떤 샘플을 고르게 될지(각 샘플별 entroy와 representation 점수가 있음, 당연하 entropy는 높고 rep은 낮은걸 택해야함), 그리고 Margin 일 때 top 2개 (A: 0.45, 0.50 ; B: 0.8, 0.1 ; ...) 데이터들이 이렇게 있는데 어떤 샘플리 더 불확실성이 높은지. 이 정도?

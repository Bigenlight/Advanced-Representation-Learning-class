# Pseudo code · code card — 기말 범위 (W10–W14)

> **이 파일은 뭐야**: 기말 범위(Weakly-Supervised I·II, Active Learning I·II, MAE)의 코드 조각 모음이야. 강의가 끝날 때마다 블록을 이어 붙여.
> **왜 새 파일이야**: 기말이 비누적(L08–L12, 12/3 공지)이라 중간고사용 `pseudocode.md`와 따로 둬.
> **L08 스캔 결과**: 41p 전수 스캔에서 **Algorithm·코드 박스 0개**야. 수식은 p.20, 21, 22, 28, 38에만 있어.
> **그래도 카드를 만든 이유**: 중간고사 코드 문제 4개 중 3개가 **슬라이드에 코드가 없는 방법**이었어 (`PLAYBOOK.md` 7장). 그래서 슬라이드의 pipeline 문장과 수식을 코드로 옮겼어.
> **코드는 전부 dummy tensor로 돌려 봤어.** `A`, `iou`, `train_detector` 같은 helper는 카드에서 뺐고, 핵심 줄만 남겼어.
> **L09 스캔 결과**: 96p 전수 스캔에서도 **Algorithm·코드 박스 0개**야. 수식은 전부 그림 안에 있어. 카드는 WS-9–WS-19 (11장, 1순위 4장)이고 이 파일 뒤쪽 `## L09` 블록에 있어.
> **참고**: `midterm_recall.md`가 weakly-supervised 후보로 꼽은 **CAM 계산은 L09의 WS-9**야 (L08엔 CAM이 없어).
> **L10 스캔 결과**: 36p 전수 스캔에서도 **Algorithm·코드 박스 0개**야. 수식은 p.6(표기), p.11–13, 16–18, 29에 있고 전부 그림이야. 카드는 AL-1–AL-6 (6장, 1순위 4장)이고 이 파일 뒤쪽 `## L10` 블록에 있어.
> **L11 스캔 결과**: 33p 전수 스캔에서도 **Algorithm·코드 박스 0개**야 (준-알고리즘은 p.7 BBB 6단계뿐). 카드는 AL-7–AL-13 (7장, 1순위 4장). **이 PC에선 torch가 OS 정책으로 안 떠서 L11 카드는 numpy 미러 + finite difference로만 검증했어** (`exam/_tools/test_cards_L11.py`, 31/31). torch 문법 자체는 미실행이야.
> **L12 스캔 결과**: 43p 전수 스캔에서도 **Algorithm·코드 박스 0개, 수식도 0개**야 (거의 그림·표). 방법이 MAE 하나라서 카드는 pipeline 단계별로 MAE-1–MAE-6 (6장, 1순위 5장)이고 이 파일 뒤쪽 `## L12` 블록에 있어. 이 PC(Linux)에선 torch가 떠서 **카드 코드 블록을 이 파일에서 그대로 뽑아 torch로 실행**했어 (`exam/_tools/test_cards_L12.py`).

**연습 방법**: 조각을 보고 ① 빈칸을 채우고 ② 아래 순서로 영어 2–3문장을 직접 써 봐. 빈칸은 가볍고 무게는 설명에 있어.

1. 어떤 입력이 들어가나
2. target은 어디서 오나
3. 어떤 loss를 쓰나
4. 누가 update되나

**용어 먼저**

- **proposal / window**: 사진 안에서 "여기 물체가 있을지도 몰라" 하고 뽑은 후보 네모 칸이야. MIL에선 이게 instance야.
- **bag**: 후보 칸을 담은 사진 한 장이야. label은 bag 단위로만 있어.
- **IoU(Intersection over Union)**: 두 네모가 얼마나 겹치는지 나타내는 값이야. 겹친 넓이 ÷ 합친 넓이고, 0–1 사이야.

---

## L08 Weakly-Supervised Learning I — 한눈에 보기

| 카드 | 방법 (p.N) | 우선순위 | 꼭 기억할 핵심 줄 | 빈칸 | core idea 한 줄 |
|---|---|---|---|---|---|
| WS-1 | Standard MIL (p.16, 20–21) | **1** | `b_star = scores.argmax()` | `argmax` | 1등 window 하나를 positive로 정하고 다시 학습해 |
| WS-2 | WSDDN (p.34, 36) | **1** | `fc_det(x).softmax(dim=0)` | `0` | class 비교 × proposal 비교를 곱하고, 합해서 image label로 학습해 |
| WS-3 | OICR (p.36–37) | **1** | `top = s_prev[:, c].argmax()` | `no_grad` | 이전 stage 점수로 pseudo label을 만들어 다음 stage를 학습해 |
| WS-4 | Relaxing max (p.22) | 2 | `torch.logsumexp(s, dim=0)` | `logsumexp` | hard max를 부드럽게 해서 여러 proposal에 걸어 |
| WS-5 | Multifold MIL (p.24) | 2 | `(fold != k)` | `!=` | 이미지를 학습한 적 없는 detector로 re-localize해 |
| WS-6 | Objectness (p.28) | 2 | `lam * appearance + (1 - lam) * obj` | `1 - lam` | class와 무관한 "물체다움"을 점수에 섞어 |
| WS-7 | PCL (p.37) | 2 | `c = deg.argmax()` | `argmax` | 연결이 가장 많은 proposal을 cluster 중심으로 뽑아 |
| WS-8 | Ren et al. (p.38) | 2 | `theta += lr * g_th` | `+=` | detector는 loss를 줄이고 DropBlock은 loss를 키워 |

---

## 1순위: 계열 대표 방법

### WS-1. Standard MIL — re-localize + re-train

```python
scores = A(feats_pos).squeeze(1)        # A(x_b) for every proposal of a positive image
b_star = scores.______()                # re-localize
s_pos = A(feats_pos[b_star]).squeeze()  # only one positive instance per image
s_neg = A(feats_neg).squeeze(1).max()   # best window of a negative image
loss = F.relu(delta - s_pos) + F.relu(delta + s_neg)  # hinge with margin delta
loss.backward()                         # re-train
```

**Answer**: `argmax` (same meaning: `scores.argmax(dim=0)`, `torch.argmax(scores)`)

**Process (EN)**: This code implements one re-localize and re-train round of the standard MIL pipeline. It scores every proposal of a positive image with the appearance model A and keeps the top window as the only positive instance, then applies a hinge loss that pushes this window above Δ and the best window of a negative image below −Δ, and this loss updates A. The blank is `argmax`, which re-localizes the object by selecting the highest-scoring window.

**풀이**: 이 줄이 "이 사진의 물체는 여기야"라고 정해. 없으면 어떤 window가 positive인지 정해지지 않아서 학습할 instance-level target이 사라져.

- **왜 negative에도 max야?** 슬라이드 식이 $\max_b A(x_b) < -\Delta$야. 1등 window까지 $-\Delta$ 아래면 나머지도 전부 아래니까, "모든 window가 negative"라는 뜻이 돼.
- **다른 빈칸 후보**: `delta`(margin), `.max()`(negative 쪽), `delta - s_pos`의 부호.

**근거**: p.16 "Two step alternating optimization", p.20 $\arg\max_b A(x_b)$ · "Only one positive instance per image", p.21 hinge 식.

**단순화**: 슬라이드 코드가 아니라 식을 옮긴 거야. positive 사진 1장, negative 사진 1장만 넣었고, re-train을 gradient 한 번으로 줄였어. 실제로는 전체 데이터로 detector를 다시 학습해. p.21엔 cross-entropy 형태도 같이 있어.

### WS-2. WSDDN — two-stream head

```python
s_cls = fc_cls(x).softmax(dim=1)        # x: [R, D] region features -> [R, C]
s_det = fc_det(x).softmax(dim=______)   # localization stream
s = s_cls * s_det                       # proposal scores [R, C]
y = s.sum(dim=0)                        # image-level scores [C]
loss = F.binary_cross_entropy(y.clamp(0, 1), labels)
loss.backward()
```

**Answer**: `0` (accept: the proposal dimension, `-2`)

**Process (EN)**: This code implements the two-stream head of WSDDN. It takes the RoI-pooled region features, turns them into a softmax over classes and a softmax over proposals, multiplies the two into proposal scores, and sums over proposals to get image-level scores, then trains the whole network end to end with a binary cross-entropy against the image labels, the only target available. The blank is `0`, the proposal dimension, which makes the localization stream compare regions with each other for each class.

**풀이**: `dim=0`이 class마다 proposal끼리 경쟁시켜. `dim=1`로 바꾸면 두 stream이 둘 다 class만 비교해서, 어느 region이 그 class를 설명하는지 가리지 못해.

- **왜 sum 뒤에 softmax가 없어?** 한 사진에 class가 여러 개 있을 수 있어서야. 그래서 class마다 따로 binary loss를 걸어.
- **왜 $y$가 0–1 사이야?** `s_det`는 proposal 방향으로 합이 1이고 `s_cls`는 1 이하라서, `y`는 `s_cls`의 가중 평균이야. `clamp`는 반올림 오차만 막는 안전장치고 개념은 아니야.
- **다른 빈칸 후보**: `dim=1`(classification stream), `sum`, `dim=0`(sum 쪽), `*`.

**근거**: p.34 "Two stream architecture", "Classification: Associates each region with a class score", "Localization: Compares regions for each class". p.36 그림의 "Softmax over classes", "Softmax over proposals", "Element-wise product", "Sum over proposals".

**단순화**: 슬라이드엔 식이 없어서 구조는 p.36 그림에서, loss는 논문(Bilen & Vedaldi, CVPR 2016)에서 가져왔어. 논문 loss는 class별 binary log-loss의 **합**이고, 여기 `binary_cross_entropy`는 **평균**이라 상수배 차이가 나. 논문 label은 {−1, 1}이고 여기선 {0, 1}을 썼어 (같은 loss야). RoI pooling과 backbone은 뺐어.

### WS-3. OICR — one refinement stage

```python
with torch.______():                    # build the pseudo label
    top = s_prev[:, c].argmax()         # highest scoring proposal of class c
    near = iou(boxes, boxes[top:top + 1]).squeeze(1) > t  # plus surrounding ones
target = torch.full((R,), C)            # C = background, the (C+1)-th class
target[near] = c
loss = F.cross_entropy(head_k(x), target)  # stage-k instance classifier
loss.backward()
```

**Answer**: `no_grad` (accept: `inference_mode`)

**Process (EN)**: This code implements one refinement stage of OICR. For a class c in the image, it labels the previous stage's top-scoring proposal and the proposals overlapping it as class c and every other proposal as background, then applies cross-entropy to the stage-k classifier, whose gradient also reaches the shared proposal features. The blank is `no_grad`, which treats these pseudo labels as a fixed target, so no gradient flows back through them.

**풀이**: 이 블록은 "target은 고정이고, gradient는 `head_k(x)` 쪽으로만 흘러"를 코드로 드러내. 다만 이 조각에서 빼도 결과는 같아. label이 `argmax`와 IoU 비교로 만들어져서 원래 gradient가 안 흐르거든.

- **target은 어디서 와?** 어느 class인지는 **image-level label**이, 어느 proposal인지는 **이전 stage** 점수가 정해. WSDDN → pseudo label → instance classifier → 더 나은 pseudo label로 이어져 (p.36).
- **누가 update돼?** `head_k`와 공유 proposal feature야. 이전 stage가 멈추는 건 아니야. 실제로는 모든 stage의 loss를 더해서 한 network로 같이 학습해 ($L = L_b + \sum_k L_r^k$, 논문 Eq. 5). 그래서 "Online"이고, Standard MIL의 alternating과 달라.
- **positive 사진 안에 negative가 생겨.** IoU가 threshold 이하인 proposal은 background가 돼. WSDDN엔 없던 신호야 (p.35 한계 참고).
- **다른 빈칸 후보**: `argmax`, `t`(IoU threshold), `C`(background label), `s_prev`.

**근거**: p.36 "Initially uses WSDDN to set instance labels", "Iteratively refines them by using an instance classifier". p.37 "highest scoring proposal + surrounding ones as positives".

**단순화**:
- `no_grad`는 **우리가 넣은 표시**야. OICR 논문은 detach를 말하지 않아. 후속 PCL 논문은 supervision이 "only computed in the forward process"이고 gradient를 계산하지 않는다고 적어 (Sec. III-C).
- 원래는 사진에 있는 class마다 반복하는데, 여기선 class `c` 하나만 썼어.
- background는 논문처럼 마지막 index `C`((C+1)번째 class)로 뒀어. 그래야 `s_prev[:, c]`가 `[R, C]`인 WSDDN 점수와 `[R, C+1]`인 refinement 점수에서 같은 class를 가리켜.
- IoU threshold와 background 규칙은 슬라이드가 아니라 논문(Tang et al., CVPR 2017)에서 왔어. 논문의 loss 가중치는 뺐어.

---

## 2순위: 같은 계열의 변형

### WS-4. Relaxing max — log-sum-exp

```python
def relaxed_max(s):                     # s: scores of all proposals of one image
    return torch.______(s, dim=0)
s_pos = A(feats_pos).squeeze(1)
s_neg = A(feats_neg).squeeze(1)
loss = F.relu(delta - relaxed_max(s_pos)) + F.relu(delta + relaxed_max(s_neg))
loss.backward()
```

**Answer**: `logsumexp`

**Process (EN)**: This code implements the relaxed max of MIL training. It scores all proposals of a positive and a negative image, replaces the hard max with log-sum-exp, then applies the same hinge loss, which updates A. The blank is `logsumexp`, which spreads the gradient over several high-scoring proposals instead of sending it all to one window.

**풀이**: 한 window에 올인하지 않고 여러 proposal에 나눠 걸어 ("Hedge your bets"). hard max로 돌아가면 첫 선택이 틀렸을 때 그 window만 계속 학습해서 초기값에 민감해져.

**근거**: p.22 $\log\sum_b \exp A(x_b^+) > \Delta$, $\log\sum_b \exp A(x_b^-) < -\Delta$, "Less sensitive to initialization", "Leverages multiple positive samples during training".

**단순화**: 슬라이드 식을 코드로 옮긴 거고, `relaxed_max`라는 이름은 우리가 붙였어.

### WS-5. Multifold MIL

```python
for k in range(K):
    train_ids = (fold ______ k).nonzero().squeeze(1)              # positives
    det = train_detector(feats[train_ids, box[train_ids]], negs)  # + all negatives
    for i in (fold == k).nonzero().squeeze(1):                    # held-out fold
        box[i] = det(feats[i]).squeeze(1).argmax()                # re-localize
```

**Answer**: `!=` (같은 뜻: `fold.ne(k)`)

**Process (EN)**: This code implements the training loop of Multifold MIL. For each fold k, it trains a detector on the current positive windows of all folds but k and on all negative examples, then re-localizes the images of fold k with that detector. The blank is `!=`, which keeps fold k out of training, so each image is localized by a detector that has never seen it.

**풀이**: fold k를 학습에서 빼는 줄이야. 빼지 않으면 detector가 자기가 외운 box를 다시 고르는 **locking**이 그대로 남아.

- **나뉘는 건 positive뿐이야.** negative는 매번 전부 써. "all folds but k, and all negative examples"라는 문장이 함정 포인트야.

**근거**: p.24 "Train using positive examples in all folds but k, and all negative examples", "localize each image with a detector that has never seen that image during training". ← slide 크레딧은 [Sangineto PAMI 17]인데, Multifold MIL은 실제로 Cinbis et al., TPAMI 2017이야.

**단순화**: `train_detector`는 작은 linear classifier로 대신했어. 실제로는 이 loop 전체를 여러 번 반복하고, 매번 fold를 새로 나눠. fold loop 뒤엔 window 전체로 detector를 다시 학습하고 hard-negative mining을 해 (논문 Algorithm 1의 2(c), 2(d)). 여기선 `box`를 바로 덮어써서 뒤 fold 학습에 앞 fold의 새 window가 들어가. 논문은 이 순서를 못박지 않았어.

### WS-6. Objectness — class-independent prior

```python
appearance = A(feats).squeeze(1)        # A(x_b): class-specific score
obj = objectness(boxes)                 # Obj(b): class-independent score
score = lam * appearance + (______) * obj
b_star = score.argmax()                 # re-localize with both cues
```

**Answer**: `1 - lam`

**Process (EN)**: This code implements re-localization with an objectness cue. It mixes the class-specific appearance score A(x_b) with the class-independent objectness score Obj(b), then picks the proposal with the highest combined score as the new positive window. The blank is `1 - lam`, the weight of objectness, which steers the choice toward whole objects and away from background and object parts.

**풀이**: 두 점수의 비중을 나누는 줄이야. objectness 항이 없으면 appearance만 남아서, 배경이나 물체 일부(discriminative part) 쪽으로 쏠리기 쉬워.

**근거**: p.28 $\arg\max_b\ \lambda A(x_b) + (1-\lambda)\,\mathrm{Obj}(b)$, "Steers re-localization towards objects and away from background", "Pushes towards whole objects instead of sub-regions".

**단순화**: `objectness`는 dummy 함수야. 슬라이드는 EdgeBoxes, Selective Search, BING을 예로 들어.

### WS-7. PCL — cluster centres

```python
adj = iou(top_boxes, top_boxes) > t     # undirected graph of top-ranking proposals
alive = torch.ones(len(top_boxes), dtype=torch.bool)
centres = []
while alive.any():
    deg = (adj & alive[None, :]).sum(1) * alive  # connections among remaining ones
    c = deg.______()                    # next cluster centre
    centres.append(c.item())
    alive &= ~adj[c]                    # remove the centre and its neighbours
```

**Answer**: `argmax` (accept: `argmax(dim=0)`)

**Process (EN)**: This code implements the cluster-centre selection of PCL. It builds an undirected graph over the top-ranking proposals, then repeatedly picks the vertex with the most connections as a cluster centre and removes it with its neighbours, so one image can yield several centres, each leading to one pseudo object. The blank is `argmax`, which selects the most connected vertex.

**풀이**: 연결이 가장 많은 proposal을 중심으로 뽑는 줄이야. 이걸 반복해서 중심이 여러 개 나오니까, 사진 안의 물체 여러 개를 따로 잡을 수 있어. OICR처럼 pseudo object 하나로 끝나지 않아.

**근거**: p.37 "builds an undirected graph of top- ranking proposals", "iteratively selects vertices which have most connections to be the cluster centres", "each cluster as an independent pseudo object".

**단순화**: 슬라이드엔 edge 기준과 제거 단계가 없어. `IoU > t`로 연결하는 규칙(Eq. 4)과 중심·이웃을 지우는 줄(Algorithm 3)은 논문(Tang et al., PAMI 2018)에서 왔어. 논문은 사진에 있는 class마다 graph를 따로 만들고, top-ranking proposal은 점수를 k-means로 나눠서 뽑아. cluster는 graph 이웃이 아니라, 모든 proposal을 가장 많이 겹치는 중심에 붙여서 따로 만들어 (Algorithm 4). 이 뒷부분과 loss는 뺐어.

### WS-8. Ren et al. — adversarial update

```python
loss = L_img(w, theta) + L_roi(w, theta)
g_w, g_th = torch.autograd.grad(loss, [w, theta])
with torch.no_grad():
    w -= lr * g_w                       # detector
    theta ______ lr * g_th              # Concrete DropBlock
```

**Answer**: `+=`

**Process (EN)**: This code implements the adversarial update of Ren et al. It computes one loss from the image-level and ROI-level terms, takes a gradient step that lowers the loss for the detector w, then a step that raises the loss for the Concrete DropBlock θ. The blank is `+=`, gradient ascent on θ, which makes the module learn to drop the most discriminative regions so that the detector must use the whole object.

**풀이**: θ를 loss가 **커지는** 쪽으로 움직이는 줄이야. `-=`로 바꾸면 DropBlock도 detector를 돕는 쪽이 돼서, 가장 눈에 띄는 부분을 가리는 방해꾼이 사라져.

**근거**: p.38 $w^*, \theta^* = \arg\min_w \max_\theta \sum_I \mathcal{L}_{\text{img}}(w,\theta) + \mathcal{L}_{\text{roi}}(w,\theta)$, "Adversarial optimization", "drop the most relevant regions". ← slide의 Σ 아래 첨자는 잘려 있어서 $I$로 읽었어.

**단순화**: 슬라이드엔 $w$, $\theta$ 정의가 없어. $w$ = detector parameter, $\theta$ = Concrete DropBlock parameter는 논문(Ren et al., CVPR 2020)에서 확인했어. `L_img`, `L_roi`는 테스트에선 toy 함수고, optimizer 대신 손으로 gradient step을 적었어. 논문은 update 순서를 적지 않았어. 공식 코드는 $w$를 먼저 update하고 forward를 다시 돌린 뒤 `-weight * loss`로 $\theta$를 update해. 여기선 gradient를 한 번만 구한 동시 step으로 줄였어.

---

## 방법 간 비교

### `max` vs `logsumexp` vs `softmax(dim=0)`

"proposal 여러 개를 어떻게 하나로 합치나?"가 이 강의 코드의 공통 질문이야.

| 연산 | 모양 변화 | gradient가 가는 곳 | 어디서 |
|---|---|---|---|
| `s.max()`, `s.argmax()` | `[B]` → 값 1개 / index 1개 | 1등 window 하나 (`argmax`는 index라서 gradient 없음) | Standard MIL (p.20–21) |
| `torch.logsumexp(s, dim=0)` | `[B]` → 값 1개 | 점수의 softmax 비율로 여러 window | Relaxing max (p.22) |
| `s_cls * s.softmax(dim=0)` 후 `sum(dim=0)` | `[R, C]` → `[R, C]` → `[C]` | 모든 proposal | WSDDN (p.34, 36) |

설명용 숫자로 보면, 점수가 `A = [3, 2.9, -1]`일 때 gradient가 이렇게 달라. 슬라이드 수치가 아니라 직접 돌린 값이야.

- hard max: `[1, 0, 0]`
- log-sum-exp: `[0.52, 0.47, 0.01]` (값은 3.65, 상한 $\max + \log 3$ = 4.10)

### softmax는 어느 dim으로?

`x`가 `[R, C]`(행 = proposal, 열 = class)일 때야.

| stream | 무엇을 비교하나 | 슬라이드 표현 | dim |
|---|---|---|---|
| classification | region 하나 안에서 class끼리 | "Associates each region with a class score" | `dim=1` |
| localization | class 하나 안에서 region끼리 | "Compares regions for each class" | `dim=0` |

**번호를 외우지 말고 shape를 봐.** p.34 그림과 논문은 행 = class, 열 = region(`C × |R|`)이라, 그 배치면 번호가 뒤집혀.

---

## 함정 Top 5

1. **WSDDN softmax 축**: classification = class 방향, localization = proposal 방향이야. 뒤바꾼 문장이 나오기 쉽고, 코드에선 tensor shape에 따라 번호가 달라져.
2. **`logsumexp` ≠ `softmax`**: p.22의 "soft-max"는 log-sum-exp야. 값 하나를 내는 **max의 대체**고, softmax는 그 **gradient**에서 나와.
3. **Multifold의 "all but k"**: positive만 fold로 나눠. negative는 전부 쓰고, re-localize는 빠진 fold k에만 해.
4. **OICR의 target**: instance label을 사람이 붙이지 않고, 같은 stage의 출력도 아니야. class는 **image-level label**에서, proposal은 **이전 stage**의 점수에서 와. IoU가 threshold 이하인 proposal은 background라서, positive 사진 안에서도 negative가 생겨.
5. **min–max 방향**: $w$는 **minimize**, $\theta$는 **maximize**야. Concrete DropBlock은 **가장 relevant한** 부분을 가려.

---

## L09 Weakly-Supervised Learning II — 한눈에 보기

> **L09 스캔 결과**: 96p 전수 스캔에서 **Algorithm·코드 박스 0개**야. 수식은 전부 그림 안에 있어서 글자로는 안 잡혀. 수식이 있는 쪽: p.21–22 ($\partial S_c/\partial I$), p.27 (CAM weighted averaging, $>\tau_{loc}$), p.67, 69, 70, 72 (CD-CLIP), p.81–83 (web learning), p.87–89, 91–92 (WISH). p.36·p.39 그림엔 loss 이름과 $I_t, H_t, F_t$ 같은 기호만 있어.
> **고른 기준**: 1순위는 슬라이드 목차 계열마다 대표 하나야. gray box(WS-10), white box CAM(WS-9), CAM 넓히기(WS-11), boxly(WS-12). 2순위는 같은 계열의 변형, webly, 넓히기 논문 중 수식이 있는 두 편이야.
> **이어 돌린 카드**: WS-9(CAM) → WS-13(seed) → WS-14(SEC)는 앞 카드 출력을 뒤 카드 입력으로 넣어서 같이 돌렸어. WS-11(AE)은 3 step, WS-12(Boxly)는 3 round를 이어서 돌렸어 (L08 OICR 교훈).
> **CAM은 여기서 처음 나와.** `midterm_recall.md`가 weakly-supervised 후보로 꼽은 "CAM 계산"이 WS-9야.

| 카드 | 방법 (p.N) | 우선순위 | 꼭 기억할 핵심 줄 | 빈칸 | core idea 한 줄 |
|---|---|---|---|---|---|
| WS-9 | CAM (p.24–27) | **1** | `torch.einsum('k,khw->hw', fc.weight[c], feat)` | `weight` | 분류에 쓰던 FC weight로 feature map을 가중합하면 class 위치 지도가 나와 |
| WS-10 | Gradient saliency · SmoothGrad (p.21–22) | **1** | `torch.stack(grads).mean(dim=0)` | `mean` | noise를 넣고 구한 입력 gradient를 평균해서 잡음을 줄여 |
| WS-11 | Adversarial Erasing (p.39–41) | **1** | `F_t = heat > tau` → `x[:, F_t] = mean_pixel` | `>` | 가장 센 부분을 지우고 다시 학습해서 다른 부분을 찾게 해 |
| WS-12 | Boxly: recursive training (p.55–59) | **1** | `label = pred` | `pred` | 채운 box로 시작하고, network 예측을 다음 round의 label로 써 |
| WS-13 | Seeds (p.27) | 2 | `seed = torch.full_like(cls, 255)` | `255` | 확실한 곳만 seed로 쓰고 애매한 중간은 비워 둬 |
| WS-14 | SEC (p.30–32) | 2 | `f.flatten(1).sort(dim=1, descending=True)` | `sort` | seed로 시작해서, GWRP로 image label까지 넓히고, CRF로 경계에 맞춰 |
| WS-15 | SEAM (p.35–36) | 2 | `(A(cam_o) - cam_t).abs().mean()` | `A` | 입력을 변환하면 CAM도 똑같이 변환되게 맞춰 |
| WS-16 | Hide-and-Seek (p.37–38) | 2 | `torch.rand(B, 1, H // S, W // S) > p_hide` | `rand` | 학습 때 patch를 무작위로 가려서 다른 부분도 보게 해 |
| WS-17 | Webly: Model-T filter (p.44–47) | 2 | `conf = p[torch.arange(N), query]` | `query` | 검색어 label을 깨끗한 data로 학습한 Model-T로 걸러 |
| WS-18 | CD-CLIP: CDA (p.65–69) | 2 | `S_d = (1 - D_js) / tau` | `1` | class 분포가 비슷한 patch끼리 affinity를 살려서 CAM을 퍼뜨려 |
| WS-19 | WISH: matching cost (p.88–90, 94) | 2 | `.min(dim=-1).values` | `min` | class · prompt · mask cost를 더해서 Hungarian으로 짝지어 |

---

## L09 1순위: 계열 대표 방법

### WS-9. CAM — GAP classifier + class activation map

```python
feat = backbone(img)                     # F: [K, h, w], last conv feature maps
logits = fc(feat.mean(dim=(1, 2)))       # GAP -> FC -> class scores [C]
loss = F.multilabel_soft_margin_loss(logits[None], labels[None])  # image labels only
loss.backward()                          # train backbone + fc as a classifier
cam = torch.einsum('k,khw->hw', fc.______[c], feat)  # M_c = sum_k w_{k,c} F_k
cam = F.relu(cam) / F.relu(cam).max()    # [h, w], scaled to 0..1
cam = F.interpolate(cam[None, None], size=img.shape[-2:], mode='bilinear')[0, 0]  # resize
fg = cam > tau                           # B_c: confident foreground
```

**Answer**: `weight` (`fc.weight[c]` = class c의 FC weight 벡터 $w_{\cdot,c}$, shape `[K]`)

**Process (EN)**: This code trains a classifier with global average pooling on image-level labels and then reads out the class activation map of class c. The feature maps are averaged by GAP and scored by the FC layer, and a multi-label loss against the image labels, the only target, updates the backbone and the FC layer; afterwards the FC weights of class c re-weight the K feature maps, and the map is resized and thresholded into a foreground mask. The blank is `weight`, because the CAM is the weighted sum of the last feature maps with the FC weights of class c, so no extra gradient computation is needed.

**풀이**: 분류에 쓰던 weight를 위치 지도에 그대로 다시 써. $M_c(x,y)=\sum_k w_{k,c}\,F_k(x,y)$야. GAP와 FC가 둘 다 선형이라 순서를 바꿔도 돼서, class 점수 = CAM의 평균 + bias야 (직접 돌려서 확인). 그래서 CAM 값이 큰 곳 = class 점수를 많이 올린 곳이야.

- **gradient가 필요 없어.** CAM은 forward에서 나온 feature map과 weight만 써 ("without the need for separate gradient calculations", p.25). backward가 필요한 건 gray box(WS-10)야.
- **p.24의 1×1 conv 관점**: 슬라이드는 GAP **다음에** 1×1 conv(= FC)를 붙여. 둘 다 선형이라 1×1 conv를 GAP 앞으로 옮겨도 값이 같아. 그때 conv 출력 `[C, h, w]`가 class별 CAM이고 그 평균이 class 점수야 (직접 돌려서 확인. 순서 바꾸기는 슬라이드에 없는 보충).
- **해상도가 거칠어.** CAM은 마지막 conv 해상도(p.29 그림의 14×14)라서 resize한 뒤 threshold해 (p.27 M3). "Resulting masks are not sharp"(p.28)가 여기서 나와.
- **누가 update돼?** target은 image label뿐이고, update되는 건 backbone과 `fc`야. CAM 계산 줄은 학습된 weight를 읽기만 해.
- **다른 빈칸 후보**: `mean`(GAP), `dim=(1, 2)`, `c`, `tau`($\tau_{loc}$), `relu`.

**근거**: p.24 "Step 1) eliminate the FC layer", "Step 2) add GAP (Global Average Pooling)", "Step 3) add a 1×1 convolution that performs a linear combination of the features". p.25 "since the network itself is designed to preserve spatial information, activation maps can be obtained directly without the need for separate gradient calculations", 그림 $w_1\cdot + w_2\cdot + \dots + w_n\cdot = $ Class Activation Map. p.27 그림 "M1: Global Average Pooling", "M2: Weighted Averaging" ($w_{1,k}F_1 + \dots + w_{C,k}F_C = M_k$), "M3: Thresholding" (resize → $>\tau_{loc}$ → $B_k$).

**단순화**:
- 슬라이드 코드가 아니라 p.24–27 그림을 옮긴 거야.
- **기호 주의**: p.27 그림은 $k$가 class, $C$가 channel 수야. 이 카드는 `K` = channel 수, `c` = class로 바꿔 썼어.
- 원 논문(Zhou et al., CVPR 2016)은 ImageNet 단일 label이라 softmax를 써. WSSS는 사진에 class가 여러 개라 multi-label loss로 바꿨어.
- `relu` 후 최댓값으로 나누는 정규화는 흔한 구현이고 슬라이드엔 없어. optimizer step은 뺐어.
- `relu(cam).max()`가 0이면 0으로 나누니까 실제 구현은 작은 `eps`를 더해. CAM 읽는 줄은 학습이 끝난 뒤 `torch.no_grad()` 안에서 해.

### WS-10. Gradient saliency · SmoothGrad — gray box

```python
grads = []
for _ in range(n):                                  # p.22: repeat 50 times
    x = (img + sigma * torch.randn_like(img)).requires_grad_()  # add small random noise
    score = classifier(x[None])[0, c]               # S_c
    g, = torch.autograd.grad(score, x)              # dS_c / dI: [3, H, W]
    grads.append(g)
sal = torch.stack(grads).______(dim=0).abs().amax(dim=0)  # combine the n gradients, then |.| max over RGB
```

**Answer**: `mean` (accept: `sum`, 지도 모양은 같고 크기만 n배야. `max`·`median`은 안 돼. 슬라이드 단어가 "Average"야)

**Process (EN)**: This code computes a SmoothGrad saliency map for class c with an already trained classifier. It adds small random noise to the image n times, takes the gradient of the class score S_c with respect to each noisy input, and averages these gradients before taking the absolute value and the maximum over color channels; there is no label target and no loss, and no weight is updated because the gradient goes to the input, not to the network. The blank is `mean`, the averaging step that cancels the pixel-level noise of single gradients and gives a cleaner saliency map.

**풀이**: gradient 하나는 pixel 단위 민감도라 "salt-and-pepper"처럼 지저분해 (p.21). noise를 넣은 여러 장의 gradient를 평균하면 우연한 잡음은 상쇄되고 일관된 부분만 남아 (p.22).

- **`n = 1`, `sigma = 0`이면 Simonyan의 vanilla gradient saliency(p.21)야.** 직접 돌려서 같은 값인 걸 확인했어. SmoothGrad는 그 위에 "noise + 평균"만 더한 거야.
- **누가 update돼?** 아무것도 안 돼. `torch.autograd.grad(score, x)`는 입력 `x`에 대한 gradient만 구하고 weight엔 손대지 않아. classifier는 Step 1에서 이미 학습된 거야.
- **gray box의 한계는 그대로야.** 분류기를 억지로 localization에 쓰는 거라 "classification에 필요한 부분만" 밝혀 (p.23 "Asking apples from the oranges tree"). 평균으로 잡음은 줄어도 이 한계는 안 없어져.
- **다른 빈칸 후보**: `randn_like`(noise), `autograd.grad`, `abs`, `amax`(RGB 중 최대), `requires_grad_`.

**근거**: p.21 "Step 2) Calculate how much the score changes when the input is slightly modified", $\frac{\partial S_c}{\partial I}\big|_{I_0}$, "it is extremely noisy", "salt-and-pepper". p.22 "Step 2) Add small random noise to the images", "Step 3) Calculate the gradient for each", "Step 4) Average", 그림 "Step 4: Repeat 50 times step 2&3, average result", "calculating the gradient multiple times and averaging it removes noise".

**단순화**: `abs().amax(dim=0)`(RGB 채널 중 절댓값 최대)는 Simonyan et al.(2014)의 saliency map 정의를 따랐어. 슬라이드엔 없어. 절댓값을 평균 전에 할지 뒤에 할지는 구현마다 달라. noise 크기 `sigma`도 슬라이드엔 없어.

### WS-11. Adversarial Erasing — erase, retrain, repeat

```python
mined = torch.zeros(H, W, dtype=torch.bool)    # union of erased regions
x = img.clone()                                # I_1
for t in range(T):                             # T = 3 steps in the p.39 figure
    net = train_classifier(x, labels)          # retrain on the erased image
    heat = cam(net, x, c)                      # H_t: [H, W], scaled to 0..1
    F_t = heat ______ tau                      # F_t: most discriminative region
    mined |= F_t                               # accumulate the mined object region
    x[:, F_t] = mean_pixel                     # erase it: I_{t+1}
```

**Answer**: `>` (같은 뜻: `>=`, `heat.gt(tau)`)

**Process (EN)**: This code implements the object-region mining loop of adversarial erasing. At each step a classification network is retrained on the current (erased) image with a classification loss against the image-level label, the only target, and only this network is updated; then the heatmap of class c is thresholded into the most discriminative region, which is added to the mined region and erased from the image with the mean pixel value, so the next network must find other object parts. The blank is `>`, because the region to erase is where the heatmap is high, not low.

**풀이**: CAM이 가장 센 곳(예: 강아지 얼굴)을 지우면 분류기는 남은 부분(몸통, 다리)으로 맞혀야 해. 그 부분이 다음 heatmap에서 켜지고, 그걸 또 지워. 지운 영역을 모두 합친 `mined`가 물체 전체에 가까운 영역이 돼 (p.39 "The Mined Object Region").

- **target은?** step마다 분류 target은 image label 하나야. pixel target은 없고, 지운 영역의 합집합이 결과물이야.
- **이어 돌린 결과**: 설명용 toy 사진(물체 120 pixel, 가운데가 특히 밝음)으로 3 step 돌리면 누적 mined pixel이 10 → 84 → 106이야. 한 번 지운 pixel은 끝까지 지워진 채로 남아.
- **Hide-and-Seek(WS-16)와 차이**: HaS는 **무작위** patch를 가리고, AE는 **CAM이 높은 곳**을 골라 지워 ("adversarial instead of random erasures", p.39). HaS는 network 하나를 학습하면서 매 iteration 새로 가리고, AE는 지우고 다시 학습하는 step을 반복해.
- **너무 많이 돌리면?** 이 코드에선 heat를 최댓값으로 나누니까, 물체를 다 지운 뒤에도 (heat가 전부 0이 아니면) 어딘가는 `tau`를 넘어. 그러면 배경을 지우기 시작해. 그래서 step 수를 정해 둬 (슬라이드 그림은 t = 1, 2, 3).
- **다른 빈칸 후보**: `train_classifier`(retrain), `|=`(합집합), `mean_pixel`, `tau`.

**근거**: p.39 "Let us play adversarial peek-a-boo!", 그림 "Object Regions Mining with Adversarial Erasing" ($H_t$ → threshold → $F_t$, $I_t \ominus F_t \to I_{t+1}$, "Recurrent", t = 1, 2, 3, "The Mined Object Region"), "(adversarial instead of random erasures)". p.40 Figure 6 "AE-Step1–3", "Erased Regions", "the discriminative regions are highlighted". ← slide 크레딧은 [Wei et al. 2017]이고, 논문은 Wei et al., CVPR 2017 "Object Region Mining with Adversarial Erasing: A Simple Classification to Semantic Segmentation Approach"야.

**단순화**:
- 슬라이드 그림을 코드로 옮긴 거야. 실제로는 사진 한 장이 아니라 학습 data 전체로 step마다 classification network를 다시 학습해.
- 지운 자리를 mean pixel 값으로 채우는 건 논문 방식이야. `mean_pixel`은 `[3, 1]`(RGB 평균)이야.
- 논문은 mined region으로 segmentation label을 만들어서 segmentation network를 따로 학습해 (p.41 표의 AE-PSL). 그 뒷부분은 뺐어.
- `train_classifier`, `cam`은 helper야. `cam`은 WS-9의 CAM 계산이야.

### WS-12. Boxly — recursive training from boxes

```python
label = box_lbl.clone()                  # round 0: filled boxes, [B, H, W], 0 = background
for r in range(R):
    net = train_segnet(imgs, label)      # learn from the noisy masks
    with torch.no_grad():
        pred = net(imgs).argmax(dim=1)   # [B, H, W] predicted classes
    pred[box_lbl == 0] = 0               # outside every box -> background
    label = ______                       # next round's training label
```

**Answer**: `pred` (같은 뜻: `pred.clone()`, `pred.detach()`)

**Process (EN)**: This code implements recursive training for box-supervised segmentation. The first labels are the boxes filled with their class, a noisy mask; in every round a segmentation network is trained with a per-pixel loss on the current labels, its predictions become the next labels, and pixels outside every box are reset to background. The blank is `pred`, the network's own prediction, which replaces the noisy label in the next round because convnets are robust to noisy supervision.

**풀이**: 첫 label은 box를 통째로 칠한 거라 box 안 배경도 물체로 잘못 들어가. 그래도 network는 다수의 pixel에 맞춰 학습해서 예측이 label보다 깔끔해져 ("Segmentation networks are robust to noisy supervision", p.56). 그 예측을 다음 label로 쓰면 round마다 mask가 물체 모양에 가까워져 (p.56 그림: Output after 1 training round → After 5 rounds → After 10 rounds).

- **box 밖은 왜 background로 되돌려?** box는 "물체가 이 밖엔 없다"는 확실한 정보야. 예측이 box 밖으로 번지면 그 정보로 잘라 내. 이 줄이 없으면 틀린 예측이 round마다 다음 label로 넘어가 쌓여 (L07 confirmation bias와 같은 구조).
- **이어 돌린 결과**: 설명용 toy(물체가 box보다 작은 사진 2장)로 3 round 돌리면 box 안 pixel 정확도가 0.44(채운 box) → 0.96이 돼.
- **시작 label이 좋을수록 좋아.** p.58–59 그래프에서 Rectangles보다 20% Bbox, Grabcut+, MCG, MCG ∩ Grabcut+로 시작한 쪽이 높아. p.60 제목: "We reach ~95% of full supervision by using GrabCut++" (그림 열 이름은 M ∩ G+).
- **L08과 같은 구조야.** 모델이 고른 결과를 다음 학습의 target으로 쓰는 건 L08 MIL의 re-localize ↔ re-train과 같아. 여기선 단위가 box가 아니라 pixel이야.
- **다른 빈칸 후보**: `argmax`, `0`(background), `box_lbl == 0`, `no_grad`.

**근거**: p.55 "What we want: / What we have:" 그림. p.56 "Initially, training is performed using a noisy mask, but the CNN's predictions are then used as pseudo-labels for retraining.", "Segmentation networks are robust to noisy supervision.", "Approximate masks are sufficient for training.", "Iteratively refine pseudo masks during training.", "Better masks lead to better segmentation." p.57–59 그래프(Training rounds × mIoU). p.60.

**단순화**: box 밖을 background로 되돌리는 줄은 논문(Khoreva et al., CVPR 2017 "Simple Does It") 보충이야. 슬라이드엔 "Iteratively refine"까지만 있어. 논문은 round 사이에 다른 후처리도 더 해. 겹친 box 처리는 뺐고, `train_segnet`은 helper야. 실제로는 학습 data 전체로 round마다 학습해.

---

## L09 2순위: 같은 계열의 변형 + 넓히기

### WS-13. Seeds — CAM to confident labels

```python
cam = cams * labels[:, None, None]             # [C, H, W] in 0..1, absent classes -> 0
score, cls = cam.max(dim=0)                    # strongest class per pixel
seed = torch.full_like(cls, ______)            # value for pixels that are not seeds (ignored by the loss)
seed[score > tau_fg] = cls[score > tau_fg] + 1 # foreground seeds: 1..C
seed[score < tau_bg] = 0                       # background seeds: 0
```

**Answer**: `255` (accept: loss의 `ignore_index`와 같은 상수면 뭐든 돼. `255`, `IGNORE`, `ignore_label`. 255는 PASCAL VOC 관례야)

**Process (EN)**: This code turns class activation maps into seed labels for a segmentation network. It keeps only the classes in the image label, takes the strongest class at each pixel, marks pixels with a high score as foreground seeds of that class and pixels with a low score as background seeds, and leaves everything else unlabeled; there is no loss or update here, because these seeds are the target for the next network. The blank is `255`, the ignore label, so that uncertain pixels between the two thresholds are left out of the segmentation loss.

**풀이**: seed는 "확실한 곳"만이야. CAM이 높으면 foreground, 낮으면 background야 (p.27). 그 사이를 비워 두는 건 슬라이드에 없는 구현 관례야. 애매한 pixel까지 억지로 정하면 틀린 label이 많이 섞이니까.

- **`255`는 슬라이드에 없는 구현 관례(PASCAL VOC)야.** 시험에선 "loss가 무시하는(ignore) 값"이라고 설명하면 돼.

- **`labels`를 곱하는 이유**: image label에 없는 class는 CAM이 켜져도 seed가 되면 안 돼. class는 image label이, 위치는 CAM이 정해.
- **WS-9 → WS-13 → WS-14로 이어져.** CAM이 seed가 되고, seed가 SEC seeding loss의 target이 돼. `255`는 WS-14의 `ignore_index=255`와 짝이야.
- **threshold 두 개**: `tau_fg`를 높이면 foreground seed는 정확해지지만 작아져. `tau_bg`를 낮추면 background seed가 줄어. 어느 쪽이든 비워 둔 영역(255)이 커져.
- **다른 빈칸 후보**: `tau_fg`, `tau_bg`, `+ 1`(0번을 background로 비우려고 class 번호를 한 칸 밀어), `labels`.

**근거**: p.27 "The Class Maps are Thresholded, to Generate Training Data", "High value scores → Foreground areas", "Low value scores → Background areas", "(This confident regions are commonly named "seeds")" (slide 문법 원문 유지), 그림 M3 "$>\tau_{loc}$". p.31 "Use CAM as reliable foreground seeds".

**단순화**: background threshold와 ignore 값 255는 흔한 구현 관례고 슬라이드엔 없어. 슬라이드 그림은 class 하나의 threshold $\tau_{loc}$만 보여 줘.

### WS-14. SEC — Seed, Expand, Constrain

```python
f = seg_net(img).softmax(dim=0)                    # [C+1, H, W], channel 0 = background
L_seed = F.nll_loss(f.log()[None], seed[None], ignore_index=255)  # seeds only
p, _ = f.flatten(1).______(dim=1, descending=True) # [C+1, HW]
w = d ** torch.arange(p.shape[1])                  # rank weights 1, d, d^2, ...
G = (p * w).sum(dim=1) / w.sum()                   # GWRP: image-level scores [C+1]
L_expand = F.binary_cross_entropy(G, present)      # image labels (+ background)
L_constrain = (Q * (Q.log() - f.log())).sum(dim=0).mean()  # KL(Q || f), Q = CRF(img, f) > 0
loss = L_seed + L_expand + L_constrain
```

**Answer**: `sort` (같은 뜻: `torch.sort(…)`)

**Process (EN)**: This code computes the three SEC losses for one image. The segmentation network predicts per-pixel class probabilities; the seeding loss is a cross-entropy only on the CAM seeds, the expansion loss compares image-level scores pooled by GWRP with the image labels, and the constrain-to-boundary loss is a KL divergence to the CRF-refined output, and the sum of the three updates the segmentation network. The blank is `sort`, because global weighted rank pooling first ranks the pixels of each class from the highest score down and then gives them decaying weights.

**풀이**: GWRP는 점수가 높은 pixel부터 weight 1, d, d², …를 줘. d = 0이면 1등 pixel만 보는 max pooling이고, d = 1이면 전부 같은 weight인 average pooling(GAP)이야 (둘 다 직접 확인). 그 사이 값이라 확실한 pixel 위주로 보되 seed 밖으로도 넓어지게 해.

- **세 loss의 target**: Seeding = CAM seed(pixel 일부), Expansion = image label(사진 단위), Constrain = CRF 출력 Q(pixel 전체)야. 셋 다 segmentation network 하나를 update해.
- **왜 GAP나 max가 아니야?** max는 1등 pixel 하나에만 gradient를 줘서 물체를 작게 잡고, GAP는 모든 pixel을 똑같이 밀어서 크게 잡아. GWRP는 그 사이야 (논문 보충).
- **설명용 숫자**: 한 class의 pixel 점수가 `[0.9, 0.8, 0.1, 0.0]`이면 d = 0 → 0.9, d = 0.5 → 0.71, d = 1 → 0.45야 (직접 계산).
- **background도 image label처럼 다뤄.** `present`의 0번(background)은 늘 1이야. 논문은 background를 label 집합 밖의 별도 항 $-\log G_{bg}$로 쓰는데, BCE에서 target 1인 항과 같은 꼴이야.
- **Constrain은 KL(Q‖f)야.** Q = CRF(줄인 image, f)가 앞이야. **카드는 Q를 상수(target)로 단순화했지만, 원 논문은 CRF를 통해서도 gradient를 흘려** (end-to-end, p.30 그림의 회색 화살표가 CRF를 지나가).
- **다른 빈칸 후보**: `ignore_index=255`(seed만), `descending=True`, `d`, `present`, `Q`.

**근거**: p.30 "Use boundary-aware propagation", 그림 (Weak Localization → Seeding Loss, Global Weighted Rank-Pooling → Expansion Loss, Downscale → CRF → Constrain-to-boundary Loss). p.31–32 "1. Seeding Loss: Use CAM as reliable foreground seeds, Preserve highly confident object regions", "2. Expansion Loss: Encourage predictions to expand beyond the seeds, Use image-level labels via Global Weighted Rank Pooling (GWRP)", "3. Constrain-to-boundary Loss: Refine predictions using CRF, Encourage masks to align with image boundaries", "SEC (Seed, Expand, Constrain)".

**단순화**:
- 세 loss의 식과 GWRP 식은 논문(Kolesnikov & Lampert, ECCV 2016) 보충이야. 슬라이드엔 이름과 역할만 있어.
- 논문은 d를 셋으로 나눠: 사진에 있는 class $d_+=0.996$, 없는 class $d_-=0$ (max pooling, "되도록 적은 pixel만 예측"), background $d_{bg}=0.999$. 여기선 d 하나로 줄였어 (없는 class에도 같은 d가 걸려).
- 논문 expansion loss는 있는 class와 없는 class를 따로 평균하는데, 여기선 `binary_cross_entropy` 평균 하나로 줄였어.
- `Q = crf(img, f).detach()`는 카드 밖에서 만들었어. **Q를 상수로 둔 건 우리 단순화야.** 원 논문은 CRF의 gradient까지 계산해서 end-to-end로 학습해 (Sec. 3.2). 줄인 해상도에서 CRF를 도는 부분(p.30 그림의 Downscale)도 뺐어.
- `Q`에 정확히 0이 있으면 `0 * log 0`이 nan이 돼. 실제 CRF 출력은 0보다 커서 괜찮고, toy로 돌릴 땐 `F.kl_div`를 쓰면 안전해.

### WS-15. SEAM — equivariant regularization

```python
cam_o = cam_net(img)                         # ŷ^o: [C, h, w], CAM of the original image
cam_t = cam_net(A(img))                      # ŷ^t: CAM of the transformed image
L_cls = cls_loss(cam_o, labels) + cls_loss(cam_t, labels)  # image labels, both branches
L_er = (______(cam_o) - cam_t).abs().mean()  # ER loss (L1)
loss = L_cls + L_er                          # (+ ECR loss with PCM, not shown)
```

**Answer**: `A` (accept: 이미지에 건 것과 같은 기하 변환이면 이름은 상관없어. `transform`, `T`, `flip`, `affine` 등)

**Process (EN)**: This code implements the equivariant regularization of SEAM with a siamese pair of the same CAM network. It computes the CAM of the original image and the CAM of the affine-transformed image, applies the image-label classification loss to both, and adds an L1 loss between the transformed original CAM and the CAM of the transformed image, which updates the shared network. The blank is `A`: the CAM of the original image must be transformed in the same way before the comparison, because activation maps should be equivariant, not invariant, to the input transformation.

**풀이**: 사진을 뒤집으면 CAM도 같이 뒤집혀야 해 ("Activation maps should be equivariant to the input", p.35). 그래서 원본 CAM에 같은 변환 A를 걸어 놓고 비교해. A 없이 비교하면 서로 다른 위치끼리 맞추라는 엉뚱한 loss가 돼.

- **target은?** 사람이 준 건 image label뿐이야(`L_cls`). ER loss의 target은 다른 branch의 CAM이야. 두 branch가 같은 network라 서로를 맞춰.
- **equivariance ↔ invariance**: invariance는 "입력이 바뀌어도 출력이 그대로"고, equivariance는 "입력이 바뀐 만큼 출력도 같이 바뀜"이야. 분류 점수는 invariant해야 하고, 위치 지도는 equivariant해야 해. L08 p.29 "Priors: Equivariance"와 같은 생각이야.
- **ECR과 PCM**: PCM(Pixel Correlation Module)은 pixel끼리의 affinity로 CAM을 같은 물체 안으로 퍼뜨려 (p.36). ECR loss는 한 branch의 PCM 결과와 다른 branch의 CAM을 (A로 위치를 맞춘 뒤) L1로 맞춰 (p.35 그림). 이 카드에선 뺐어.
- **다른 빈칸 후보**: `abs`(L1), `cam_t`, `labels`.

**근거**: p.35 "Enforce equivariance", "Activation maps should be equivariant to the input", 그림 (Siamese Network, Affine Transform, $\hat y^o, \hat y^t, y^o, y^t$, ER Loss = L1($\hat y^o$, $\hat y^t$), ECR Loss, Cls Loss). p.36 "Apply geometric transformations (e.g., affine transform)", "Predict CAMs for both original and transformed images", "Enforce consistency after compensating for the transformation", "Equivariant Regularization (ER) Loss: Encourage transformation-consistent CAMs", "Cross-view Consistency (ECR) Loss: Align CAMs across different views" ← slide 이름은 "Cross-view Consistency"인데 논문 이름은 Equivariant Cross Regularization이야.

**단순화**: ER loss 식 $\lVert A(\hat y^o) - \hat y^t\rVert_1$은 논문(Wang et al., CVPR 2020 "Self-supervised Equivariant Attention Mechanism for Weakly Supervised Semantic Segmentation") 보충이야. 테스트에선 A로 좌우 flip을 썼어. A는 이미지와 CAM 둘 다에 걸 수 있어야 해 (해상도가 다르면 크기를 맞춰서). `cls_loss`는 CAM을 GAP해서 multi-label loss를 거는 helper야.

### WS-16. Hide-and-Seek — random patch hiding

```python
keep = (torch.______(B, 1, H // S, W // S) > p_hide).float()  # one keep/hide flag per S×S patch (S = patch side, p.37)
mask = F.interpolate(keep, size=(H, W), mode='nearest')  # [B, 1, H, W], 1 = visible
x = img * mask + mean_pixel * (1 - mask)               # hidden patches -> mean pixel value
loss = F.cross_entropy(classifier(x), labels)          # training only; test uses the full image
loss.backward()
```

**Answer**: `rand` (`randn`은 정규분포라 `> p_hide`가 "확률 p_hide로 숨김"이 안 돼)

**Process (EN)**: This code implements one training step of Hide-and-Seek. It splits each training image into a grid of S×S-pixel patches, hides patches at random by filling them with the mean pixel value, and trains the classifier on the hidden image with the image-level label as the target, which updates the classifier; at test time the full image is used. The blank is `rand`, because the hidden patches are chosen randomly in every iteration, which forces the network to discover other visible object parts instead of relying on one discriminative region.

**풀이**: 얼굴이 가려진 iteration에선 몸통으로 맞혀야 해. 매번 다른 patch가 가려지니까 network가 물체 여러 부분을 다 쓰게 돼. 그래서 CAM이 물체를 더 넓게 덮어 ("CAM gradually covers a larger portion of the object", p.37).

- **왜 mean pixel로 채워?** 평균값으로 채우면 첫 conv layer의 기대 activation이 학습(일부 가림)과 test(안 가림)에서 같아져. 0(검정)으로 채우면 학습 때만 보는 값 분포가 생겨서 test와 어긋나 (논문 보충).
- **AE(WS-11)와 차이**: HaS는 **무작위**, AE는 **CAM이 높은 곳**을 골라 지워. HaS는 network 하나를 학습하면서 iteration마다 새로 가리고, AE는 지우고 다시 학습하는 step을 반복해.
- **test 땐 안 가려.** 가리는 건 학습 때만이야.
- **다른 빈칸 후보**: `p_hide`, `mean_pixel`, `nearest`, `1 - mask`.

**근거**: p.37 "Problem: CAM activates only the most discriminative regions.", "Solution (Hide-and-Seek): Randomly hide image patches during training. Encourage learning from the remaining visible parts. Generate more complete localization maps.", "Effect: The classifier is forced to discover other visible object parts. CAM gradually covers a larger portion of the object.", "Random hiding encourages the network to discover complementary object parts instead of relying on a single discriminative region." p.38 "Let us play peek-a-boo!" ← slide 크레딧은 [Wang et al. CVPR 2020]인데, Hide-and-Seek은 실제로 Singh & Lee, ICCV 2017 "Hide-and-Seek: Forcing a Network to be Meticulous for Weakly-supervised Object and Action Localization"이야.

**단순화**: grid 분할과 mean pixel 채우기는 논문 방식이야. 숨기는 확률 `p_hide`는 슬라이드에 없고, 논문(Singh & Lee, ICCV 2017)은 0.5를 썼어. `mean_pixel`은 `[1, 3, 1, 1]`(RGB 평균)이야.

### WS-17. Webly — Model-T filters noisy web images

```python
with torch.no_grad():
    p = model_T(web_imgs).sigmoid()           # [N, C], Model-T: multi-label classifier
conf = p[torch.arange(N), ______]             # one score per web image: [N]
web_clean = web_imgs[conf > tau]              # drop noisy web images -> train Web-SEC on the rest
```

**Answer**: `query` (각 web 이미지를 검색할 때 쓴 class 번호, shape `[N]`. 이름은 상관없어: `labels`, `web_labels`, `search_cls` 등)

**Process (EN)**: This code implements the filtering step of the webly supervised pipeline. Each web image comes with a noisy label, the class name used to search for it, so Model-T, a classifier trained on clean image-level labels of the target dataset, scores every web image without gradients, and only images whose score for their search class passes the threshold are kept to train the pixel labeler Web-SEC; nothing is updated in this step. The blank is `query`, the search class, which is the only noisy label a web image has.

**풀이**: web 이미지의 label은 검색어뿐이라 "Labels are noisy, ambiguous, and incomplete"야 (p.44). 깨끗한 target data로 학습한 Model-T가 "이 사진이 정말 그 class야?"를 판정해서 걸러 내 (p.46 그림: noisy web images → clean web images).

- **6단계 중 어디?** 2단계 "Use Model-T to filter noisy web images"야. 이렇게 거른 web 이미지로 3단계에서 Web-SEC를 학습해. web 이미지는 대개 가운데에 물체 하나만 있어서 대략적인 mask를 자동으로 만들 수 있어 (p.47).
- **Model-T는 두 번 나와.** 2단계에선 web 이미지를 거르고, 5단계에선 target 이미지의 CAM을 만들어. 6단계에서 Web-SEC의 pixel label과 CAM을 합쳐서 최종 segmentation model을 학습해.
- **Web-SEC vs CAM**: "Unlike CAM-based methods, Web-SEC actually learns a pixel classifier" (p.47).
- **다른 빈칸 후보**: `no_grad`, `tau`, `sigmoid`.

**근거**: p.44 "A learning method that uses data collected from the web as supervision", "Labels are noisy, ambiguous, and incomplete". p.45–50 "Pipeline" 1–6. p.45 그림 (Target domain / Web domain, Model-T, Model-W, Filter, Enhance). p.46 그림. p.47 bullets.

**단순화**: 슬라이드엔 거르는 기준이 없어. 여기선 "검색 class의 Model-T 점수 > tau"로 단순화했어. 실제 기준은 논문(Shen et al., CVPR 2018 "Bootstrapping the Performance of Webly Supervised Semantic Segmentation")을 따라. 논문의 Model-T는 target data의 image-level label로 학습한 weakly supervised network고, web 이미지 중 label이 틀린 것과 segment하기 어려운 것을 걸러 쉬운 이미지만 남긴대 (검수자의 웹 요약, 원문 기준은 미확인). Model-T는 사진 하나에 class가 여러 개일 수 있어서 `sigmoid`로 썼어.

### WS-18. CD-CLIP — class-distribution-aware affinity (CDA)

```python
P = S_a.softmax(dim=-1)                              # [N, C'] class distribution of each patch
M = 0.5 * (P[:, None] + P[None, :])                  # [N, N, C'] pairwise mixtures
D_js = 0.5 * (kl(P[:, None], M) + kl(P[None, :], M)) # [N, N] JS divergence
S_d = (______ - D_js) / tau                          # similar distributions -> large score
A_d = S_d.softmax(dim=-1) * A_init                   # correct the original (MHSA) affinity
cam_re = cam_init @ torch.matrix_power(A_d, t)       # propagate: M_re = M_init (A_d)^t
```

**Answer**: `1` (accept: `0`, `ln 2` 같은 아무 상수. 뒤의 softmax가 상수 shift를 지워서 결과가 같아. 중요한 건 `- D_js`의 부호고, 슬라이드 식이 $1 - D_{JS}$라 `1`을 정답으로 둬)

**Process (EN)**: This code implements the class-distribution-aware affinity of CD-CLIP. Each patch is described by a softmax distribution over CLIP target classes and super-classes, the pairwise Jensen–Shannon divergence between these distributions becomes a similarity that filters the original attention affinity, and the initial CAM is propagated through the corrected affinity t times; there is no loss or update here, and the refined CAM later serves as the pseudo label for the segmentation decoder. The blank is `1`, the slide's constant in 1 − D_JS: what matters is that the divergence enters with a minus sign, so a small JS divergence (similar class distributions) gives a large affinity score.

**풀이**: 머리는 CAM이 세고 몸통은 약해도, 둘의 class 분포(모든 class에 대한 점수 모양)는 비슷해. 분포가 비슷한 patch끼리의 연결은 살리고 다른 patch끼리의 연결은 줄인 뒤 CAM을 퍼뜨리면, 머리의 activation이 몸통으로 번져 (p.69).

- **JS(Jensen–Shannon) divergence**: 두 분포의 평균 M에 대한 KL을 둘 다 구해서 평균한 거야. 대칭이고, 0 이상이고, 자연로그 기준 ln 2 이하야. 같은 분포면 0이야 (직접 확인).
- **왜 target class 점수 하나가 아니야?** "Similar appearance does not always imply the same class" (p.65). 한 class 점수만 보면 점수가 비슷한 다른 물체가 섞여. 분포 전체를 비교하면 더 잘 가려 ("The full distribution can be more informative than one target-class score").
- **`1`은 사실 상수라 softmax가 지워 줘.** 중요한 건 `- D_js`(거리를 점수로 뒤집기)야. 슬라이드 식이 $1 - D_{JS}$라 `1`을 정답으로 뒀어. 로그 밑이 2면 $D_{JS}\in[0,1]$이라 $1 - D_{JS}$가 [0, 1] 유사도가 되는데, 슬라이드엔 밑이 없어.
- **`tau`**: 작을수록 softmax가 뾰족해져서 가장 비슷한 patch에 affinity가 몰려. temperature 역할이야.
- **SBE와 짝**: CDA는 CAM을 **넓히고**(completeness), SBE는 어디서 **멈출지**(boundary)를 정해 (p.74).
- **다른 빈칸 후보** (의미가 더 큰 순): `-`(부호), `softmax(dim=-1)`, `tau`, `t`(전파 횟수), `*`, `0.5`.

**근거**: p.65 "Every patch has scores over multiple classes", "Patches of the same semantic class show similar class distributions". p.67 $S_a = \text{Min-max}(\text{CosSim}(F, T_{all}))$. p.69 "Small JS divergence: similar class distributions", "Large JS divergence: different class distributions", "Correct the original affinity", "Propagate CAM activation", $S_d = \frac{1 - D_{JS}(\text{Softmax}(S_a)\,\Vert\,\text{Softmax}(S_a)^\top)}{\tau}$, $A_d = \text{Softmax}(S_d)\cdot A_{init}$, $M^c_{re} = M^c_{init}\cdot(A_d)^t$.

**단순화**: 슬라이드 식 $A_d$의 `·`는 "Distribution similarity filters unreliable relationships in the original affinity"(p.69)에 맞춰 원소별 곱으로 읽었어. 논문 원문은 확인 못 했어. `A_init`은 CLIP의 MHSA(Multi-Head Self-Attention) affinity야 (p.66 그림 "Initial Affinity ← MHSA"). `kl`은 helper야.

### WS-19. WISH — multi-stage matching cost

```python
c_cls = -p_cls[:, cls_j]                                  # [Q, J] class matching
c_prompt = kld(Z_hat[:, None], Z[None])                   # [Q, J] prompt matching (KLD)
c_mask = dist(M_hat[:, None, None], M_sam[None]).______(dim=-1).values  # [Q, J, 3] -> [Q, J]
cost = alpha * c_cls + beta * c_prompt + gamma * c_mask
q_idx, j_idx = linear_sum_assignment(cost.detach().numpy())  # Hungarian matching: one query per weak label
```

**Answer**: `min` (`torch.min(…, dim=-1).values` 형태. `max`·`mean`은 shape은 맞지만 슬라이드의 $\min_n$이 아니야)

**Process (EN)**: This code computes the matching cost between object queries and weak labels in WISH. For each query and weak label it adds a class cost from the predicted class probability, a prompt cost as the KL divergence between the predicted prompt latent and the SAM prompt latent of the label, and a mask cost from the closest of SAM's three candidate masks, then Hungarian matching assigns one query to each weak label so that the matched pairs can supervise the model; nothing is updated in this step. The blank is `min`, which selects the SAM candidate mask closest to the predicted instance mask, the adaptive mask selection.

**풀이**: SAM은 prompt 하나에 mask를 3개 줘. 어느 수준이 맞는지 미리 정하지 않고 지금 예측에 가장 가까운 걸 고르니까, 물체마다 알맞은 mask가 골라져 ("Adaptive selection outperforms using a fixed mask level", p.94).

- **세 cost가 묻는 것**: class = "무엇인가", prompt = "어디 있나", mask = "어느 SAM mask가 맞나" (p.90 "what it is, where it is, and which SAM mask fits it best").
- **왜 prompt latent로 비교해?** tag, point, box는 모양이 달라서 바로 비교할 수 없어. SAM prompt encoder가 point와 box를 같은 latent 공간에 넣어 주니까 거기서 비교해 (p.88). tag는 CAM peak를 point prompt로 바꿔서 써 (p.91).
- **Hungarian matching**: 총 cost가 가장 작은 1:1 짝을 찾아. query 수 Q가 weak label 수 J보다 많아도 돼.
- **다른 빈칸 후보**: `kld`, `linear_sum_assignment`, `-`(class cost 부호), `None`(broadcast 축).

**근거**: p.88 "SAM's prompt space serves as a common representation for heterogeneous supervision", $\hat Z = \mathcal{H}_{prompt}(Q)$. p.89 $\text{Cost}^{i,j}_{cls} = \hat y^i_{cls}(c^j)$, $\text{Cost}^{i,j}_{prompt} = \text{KLD}(\hat Z^i, Z^j)$, $\text{Cost}^{i,j}_{mask} = \min_{n\in\{1,2,3\}} d(\hat M^i, M^{j,n}_{SAM})$, $\text{Cost}^{i,j} = \alpha\text{Cost}^{i,j}_{cls} + \beta\text{Cost}^{i,j}_{prompt} + \gamma\text{Cost}^{i,j}_{mask}$. p.90 "Hungarian matching assigns predictions to weakly labeled instances". p.94 "SAM returns three masks for each prompt.", "WISH selects the candidate closest to the current prediction."

**단순화**:
- 슬라이드의 class cost엔 마이너스가 없어. Hungarian은 cost가 **최소**인 짝을 찾으니까, 확률이 클수록 cost가 작아지게 `-`를 붙였어 (DETR 계열 관례). 논문의 정확한 부호는 확인 못 했어.
- `kld`(latent를 softmax로 분포로 바꾼 뒤 KL)와 mask 거리 `dist`는 helper야.
- 논문: Kweon & Yoon, CVPR 2025 "WISH: Weakly Supervised Instance Segmentation using Heterogeneous Labels". 슬라이드엔 cite가 없어서 웹으로 확인했어.

---

## L09 방법 간 비교

### Gray box vs White box

| | Gray box (WS-10) | White box: CAM (WS-9) |
|---|---|---|
| 무엇을 쓰나 | 입력에 대한 gradient $\partial S_c/\partial I$ | 마지막 feature map + FC weight |
| 계산 | backward 필요 (SmoothGrad는 n번) | forward만 ("without the need for separate gradient calculations") |
| network | 아무 분류기나 그대로 | 구조를 바꿔: FC 제거 → GAP → 1×1 conv |
| 지도 모양 | pixel 단위, 잡음이 많아 | 마지막 conv 해상도, 거칠어 |
| 공통 한계 | 분류에 필요한 부분만 밝혀 (p.23) | discriminative area만 덮어 (p.28) |

### 물체 전체로 넓히기: 어디를 가리나

| 방법 | 가리는 곳 | 누가 정하나 | 반복 |
|---|---|---|---|
| Hide-and-Seek (WS-16, p.37) | 무작위 grid patch | 난수 | 학습 iteration마다 새로 |
| Adversarial Erasing (WS-11, p.39) | CAM이 높은 곳 | 직전 step의 분류기 | 지우고 다시 학습 (t = 1, 2, 3) |
| Ren et al. (L08 WS-8, L08 p.38) | 가장 relevant한 region | 같이 학습되는 Concrete DropBlock θ | min–max로 동시에 학습 |

### GAP vs GWRP vs max

| pooling | 하는 일 | 어디서 | gradient가 가는 곳 |
|---|---|---|---|
| GAP | 모든 pixel 평균 (d = 1) | CAM 분류기 (WS-9, p.24) | 모든 pixel에 똑같이 |
| GWRP | 순위대로 weight 1, d, d², … | SEC expansion (WS-14, p.31) | 점수가 높은 pixel 위주 |
| max | 1등 pixel만 (d = 0) | L08 Standard MIL의 max와 같은 연산 | pixel 하나 |

설명용 숫자 `[0.9, 0.8, 0.1, 0.0]`: max 0.9, GWRP(d = 0.5) 0.71, GAP 0.45.

### target은 어디서 오나

| 카드 | 학습 target | update되는 것 |
|---|---|---|
| WS-9 CAM | image label | backbone + `fc` |
| WS-10 SmoothGrad | 없음 (분석만) | 없음 |
| WS-11 AE | step마다 image label. 지운 영역의 합이 결과물 | step마다 새 classifier |
| WS-12 Boxly | 채운 box → 그 뒤엔 network 자기 예측 (box 밖은 background) | segmentation net |
| WS-13 Seeds | 없음 (target을 만드는 쪽) | 없음 |
| WS-14 SEC | seed · image label · CRF 출력 | segmentation net |
| WS-15 SEAM | image label + 다른 branch의 CAM | 공유 CAM net |
| WS-16 HaS | image label | classifier |
| WS-17 Webly filter | 없음 (거르기) | 없음 |
| WS-18 CDA | 없음 (CAM 다듬기) | 없음 |
| WS-19 WISH | 없음 (짝짓기). 짝이 다음 loss의 target을 정해 | 없음 |

---

## L09 함정 Top 8

1. **CAM은 gradient를 안 써.** white box는 forward의 feature map과 FC weight로 바로 나와 (p.25). gradient를 쓰는 건 gray box야 (p.21–22).
2. **CAM weight = 그 class의 FC weight야.** feature map의 단순 평균이 아니야. p.27 그림은 $k$가 class, $C$가 channel 수라서 기호가 카드와 달라.
3. **seed는 확실한 곳만이야.** 높으면 foreground, 낮으면 background, 중간은 비워 둬 (p.27).
4. **AE는 높은 곳을 지워.** HaS는 **무작위**로 가려 ("adversarial instead of random erasures", p.39). HaS는 학습 때만 가리고 test 땐 사진 전체를 써.
5. **SEC 세 loss의 target**: Seeding = CAM seed, Expansion = image label(GWRP), Constrain = CRF. GWRP는 d = 0이면 max, d = 1이면 GAP야.
6. **SEAM은 equivariance야.** 원본 CAM에 변환 A를 걸어서 변환된 이미지의 CAM과 비교해. "변환해도 CAM이 그대로"(invariance)가 아니야.
7. **Boxly**: 첫 label은 box를 채운 noisy mask고, 그다음부터는 network 예측이야. box 밖은 늘 background야.
8. **CD-CLIP은 JS divergence가 작을수록 affinity가 커** ($1 - D_{JS}$). **WISH mask cost는 SAM mask 3개 중 min**이야.

---

## L10 Active Learning I — 한눈에 보기

> **L10 스캔 결과**: 36p 전수 스캔에서 **Algorithm·코드 박스 0개**야. 수식은 전부 그림이라 글자로는 안 잡혀. 수식이 있는 쪽: p.6 (Notations 표: $U(\mathbf{x})$, $P_\theta(y|\mathbf{x})$, $\hat y$, $B$, $b$), p.11 (LC), p.12 (Margin), p.13 (Entropy), p.16 (Voter), p.17 (Consensus), p.18 (KL), p.29 (BALD).
> **고른 기준**: 1순위는 슬라이드 목차 흐름마다 대표 하나야. 전체 loop(AL-1), 한 모델의 uncertainty(AL-2), 여러 모델의 disagreement(AL-3), deep AL의 MC Dropout + BALD(AL-4). 2순위는 p.34 "Efficient Ensemble Approximations" 중 코드로 차이가 보이는 두 개야 (Snapshot, Multi-head). DEE는 helper 호출뿐이라 카드에서 뺐어.
> **이어 돌린 카드**: AL-1 loop는 3 round를 이어 돌려서 labeled ∩ unlabeled = ∅, 매 round b개씩, 총 B개만 썼는지 확인했어. AL-1 loop의 U 자리에 AL-4 BALD를 넣어서도 3 round 돌렸어. AL-3의 KL 평균 = BALD 꼴 항등식은 random committee 50개 sample로 확인했어.
> **이 강의 코드는 "학습"보다 "고르기"야.** L08–L09 카드는 target을 만들고 loss로 update하는 코드였어. L10 카드는 대부분 **score를 계산해서 top-b를 고르는** 코드고, update는 사람이 label을 단 뒤 다시 학습할 때만 일어나.

**L10 용어 먼저**

- **pool (unlabeled pool)**: label이 아직 없는 sample 모음이야 ($\mathcal U$, p.6). 여기서 골라 사람에게 보내.
- **acquisition function $U(\mathbf{x})$**: unlabeled sample 하나에 "label 달 가치" 점수를 매기는 함수야 ("Assigns an informativeness score to each unlabeled sample", p.7). 고르는 규칙 전체는 sampling strategy / query strategy라고 불러.
- **$B$ vs $b$**: $B$ = labeling budget, label을 달 수 있는 **최대 개수**. $b$ = batch size, **한 round에** 고르는 개수야 (p.6). 이름이 비슷해서 헷갈려.
- **committee**: 같은 문제를 따로 푸는 모델 여러 개야 (QBC, p.14). $C$ = committee 크기.
- **MC Dropout**: test 때도 dropout을 켠 채 같은 입력을 $T$번 넣는 방법이야 (p.27). mask가 매번 달라서 모델 $T$개를 쓰는 것처럼 돼. MC = Monte Carlo(무작위로 여러 번 뽑아서 평균 내기).

| 카드 | 방법 (p.N) | 우선순위 | 꼭 기억할 핵심 줄 | 빈칸 | core idea 한 줄 |
|---|---|---|---|---|---|
| AL-1 | Active learning loop (p.5–7) | **1** | `pick = unlabeled[scores.topk(b).indices]` | `b` | 점수가 높은 b개만 사람에게 label 받고, 다시 학습하고, 반복해 |
| AL-2 | Uncertainty: LC · Margin · Entropy (p.9–13) | **1** | `U_margin.topk(b, largest=False)` | `False` | 한 모델의 softmax가 덜 확신하는 sample을 골라. margin만 작은 쪽을 골라 |
| AL-3 | QBC: Voter · Consensus · KL (p.14–19) | **1** | `P_C = P.mean(dim=0)` | `mean` | 모델 여러 개가 가장 크게 엇갈리는 sample을 골라 |
| AL-4 | MC Dropout + BALD (p.27–31) | **1** | `model.train()` → `H(p_bar) - H(P).mean(dim=0)` | `train` | dropout을 켠 채 T번 돌려서, 평균의 entropy − entropy의 평균이 큰 sample을 골라 |
| AL-5 | Snapshot Ensemble (p.34) | 2 | `if t == iters_per_cycle - 1: snapshots.append(...)` | `iters_per_cycle - 1` | 학습 한 번에 cyclic lr로 local minimum마다 checkpoint를 모아 ensemble로 써 |
| AL-6 | Multi-head / Split-head (p.34) | 2 | `h(feat) for h in heads` | `feat` | feature extractor 하나를 공유하고 head 여러 개를 ensemble member로 써 |

모든 카드에서 entropy helper는 이거야 (빈칸 아님):

```python
import torch, torch.nn.functional as F
H = lambda q: -torch.special.xlogy(q, q).sum(dim=-1)   # Shannon entropy over the last dim, 0·log0 = 0
```

---

## L10 1순위: 계열 대표 방법

### AL-1. Active learning loop — select, annotate, retrain, repeat

```python
labeled = init_idx.clone()                             # small labeled set X (p.6)
unlabeled = all_idx[~torch.isin(all_idx, labeled)]     # unlabeled pool U (p.6)
for r in range(B // b):                                # labeling budget B, b samples per round (p.6)
    model = train(x[labeled], y[labeled])              # retrain the model on labeled data only (p.5)
    scores = U(model, x[unlabeled])                    # acquisition function: informativeness score (p.7)
    pick = unlabeled[scores.topk(______).indices]      # select the most informative samples (p.5)
    labeled = torch.cat([labeled, pick])               # human annotation: y[pick] is revealed (p.5)
    unlabeled = unlabeled[~torch.isin(unlabeled, pick)]  # repeat with a smaller pool (p.5)
```

**Answer**: `b` (accept: `k=b`, `batch_size`. `B`는 틀려. `B`는 전체 budget이라 한 round에 다 써 버려)

**Process (EN)**: This code runs the active learning loop. In each round the model is retrained on the labeled set only, the acquisition function U(x) gives every sample in the unlabeled pool an informativeness score, and the b samples with the highest scores are sent to a human annotator and moved from the pool to the labeled set, until the labeling budget B is spent. The blank is `b`, the number of samples labeled per round, so B // b rounds use exactly the budget.

**풀이**: active learning은 "다 label하지 말고, **모델이 고른 것만** label하자"야. 목표는 "Achieve the highest accuracy / With the fewest labeled examples"(p.5)고, 고르는 규칙이 `U`야. `U` 자리에 AL-2, AL-3(QBC), AL-4(BALD)가 들어가.

- **`U`는 "클수록 label 달 가치가 큼"으로 맞춰서 넣어.** 이 loop는 `topk`(큰 쪽)로 고르니까 LC·Entropy·QBC·BALD는 그대로 넣으면 돼. **Margin은 부호를 뒤집어 `-U_margin`으로** 넣어야 해. p.12 식 그대로 넣으면 margin이 큰 것, 즉 **가장 확신하는** sample을 골라 (직접 확인).
- **target은 어디서 와?** 사람(oracle)이야. `y`는 숨겨진 정답이고, `y[labeled]`처럼 **고른 index에서만** 읽어. score 계산(`U`)엔 label이 필요 없어.
- **누가 update돼?** `model`만, round마다 `train`에서 다시 학습돼. score를 매기고 고르는 줄은 아무것도 update 안 해.
- **왜 train이 loop 맨 앞이야?** 슬라이드 순서는 Select → Human annotation → Retrain → Repeat(p.5)야. 그런데 고르려면 score를 낼 모델이 먼저 있어야 해서, 처음엔 작은 초기 labeled set으로 학습하고 시작해. 원을 어디서 끊어 읽느냐의 차이야.
- **이어 돌린 결과**: 설명용 toy(점 100개, 초기 label 5개, b = 10, B = 30)로 3 round 돌리면 labeled가 15 → 25 → 35가 되고, labeled와 pool이 안 겹치고, 정확히 B개만 새로 label해. entropy를 U로 쓰면 고른 점들이 decision boundary(x0 = 0) 쪽에 몰려. 고른 점의 |x0| 평균이 전체 평균보다 작은 걸 확인했어 (p.9 그림과 같은 경향).
- **비용이 여기 숨어 있어**: round마다 다시 학습해야 해. p.23 Limitations의 "Retraining after every acquisition round"가 이 `train` 줄이야.
- **다른 빈칸 후보**: `topk`(top-b 고르기), `B // b`(round 수), `isin`, `labeled`(학습은 labeled에서만).

**근거**: p.4 "If we can label only a small subset, which samples should we choose?", "Select the most informative unlabeled samples", "Maximize model improvement with minimum annotation cost". p.5 "Workflow • Select informative samples • Human annotation • Retrain the model • Repeat", 그림 "Which to label? → Active learning → Let's label! → Valuable labeled dataset → Better model". p.6 $\mathcal X$ "Labeled dataset", $\mathcal U$ "Unlabeled dataset", $U(\mathbf x)$ "Scoring function for active learning selection", $B$ "Labeling budget (the maximum number of samples to label)", $b$ "Batch size". p.7 "Assigns an informativeness score to each unlabeled sample.", "sampling strategy" / "query strategy".

**단순화**:
- 슬라이드 코드가 아니라 p.5 workflow와 p.6 표기를 코드로 옮긴 거야. `train`, `U`는 helper야.
- 슬라이드는 $B$가 초기 labeled set까지 포함하는지 말하지 않아. 이 카드는 **새로 label하는 개수**로 읽었어.
- 마지막 round에서 고른 label로 한 번 더 학습하는 줄은 뺐어. 실제로는 loop가 끝난 뒤 최종 모델을 다시 학습해.
- `B`가 `b`로 안 나눠떨어지면 마지막 round에 남은 만큼만 고르면 돼. 카드에선 생략했어.

### AL-2. Uncertainty sampling — Least Confidence · Margin · Entropy

```python
p = model(x_u).softmax(dim=1)                          # P(y|x): [N, K] for unlabeled samples (p.10)
top2 = p.topk(2, dim=1).values                         # P(ŷ1|x), P(ŷ2|x)
U_lc = 1 - top2[:, 0]                                  # least confidence: 1 - P(ŷ|x) (p.11)
U_margin = top2[:, 0] - top2[:, 1]                     # margin: P(ŷ1|x) - P(ŷ2|x) (p.12)
U_ent = -(p * p.log()).sum(dim=1)                      # entropy: -Σ_y P(y|x) log P(y|x) (p.13)
pick_lc = U_lc.topk(b).indices                         # lower confidence -> higher priority (p.11)
pick_margin = U_margin.topk(b, largest=______).indices # small margin -> high uncertainty (p.12)
pick_ent = U_ent.topk(b).indices                       # higher entropy -> higher uncertainty (p.13)
```

**Answer**: `False` (accept: `(-U_margin).topk(b)`, `U_margin.argsort()[:b]`. 핵심은 "작은 margin부터")

**Process (EN)**: This code computes three uncertainty scores from the softmax output P(y|x) of one trained model on unlabeled samples. Least confidence uses only the top-1 probability, margin uses the gap between the top-2 probabilities, and entropy uses the whole distribution; least confidence and entropy select the samples with the highest score, but margin selects the samples with the smallest gap. The blank is `False`, because a small margin means high uncertainty; no model is updated here, and the selected samples are labeled by a human and used to retrain the model.

**풀이**: 셋 다 "모델이 **덜 확신하는** sample을 고르자"(p.9)야. 차이는 확률 분포에서 **어디까지 보느냐**야.

| | 보는 것 | 식 | 고르는 쪽 |
|---|---|---|---|
| Least Confidence | top-1 확률 하나 | $1 - P(\hat y\|x)$ | **큰** U |
| Margin | top-2 확률 둘 | $P(\hat y_1\|x) - P(\hat y_2\|x)$ | **작은** U |
| Entropy | 분포 전체 | $-\sum_y P(y\|x)\log P(y\|x)$ | **큰** U |

- **margin만 방향이 반대야.** LC와 entropy는 "점수 = 불확실도"라서 큰 걸 골라. margin은 "점수 = 1등과 2등의 차이"라서 **작을수록** 불확실해 ("Small margin → High uncertainty", p.12). `largest=True`로 두면 거꾸로 가장 확신하는 sample을 골라 (직접 돌려서 확인).
- **셋이 순위가 다를 수 있어.** 설명용 숫자, class 3개:
  - A = [0.50, 0.30, 0.20]: LC 0.5, margin 0.20, entropy 1.03
  - B = [0.50, 0.49, 0.01]: LC 0.5, margin 0.01, entropy 0.74
  - LC는 둘이 같아 (top-1만 보니까). margin은 B를 골라 (1·2등이 거의 붙었어). entropy는 A를 골라 (확률이 세 class에 더 퍼져 있어).
- **class가 2개면 셋이 같은 순위야.** top-1이 정해지면 나머지가 다 정해지니까 (직접 확인).
- **최댓값**: 균등 분포 [1/3, 1/3, 1/3]이면 entropy = $\log K$ = log 3 ≈ 1.10으로 최대, margin = 0으로 최소야. 셋 다 이 sample을 1등으로 골라.
- **누가 update돼?** 이 코드에선 아무것도. `model`은 이미 학습된 하나고, 고른 sample이 사람에게 label 받은 뒤 AL-1 loop에서 다시 학습돼.
- **다른 빈칸 후보**: `1 -`(LC), `topk(2`(margin은 top-2), `log`(entropy), `sum(dim=1)`, `[:, 1]`.

**근거**: p.9 "Label the samples that the current model is least confident about.", "Not all unlabeled samples are equally informative.", "Samples near the decision boundary often provide the greatest learning benefit." p.10 "How uncertain is this probability? $P_\theta(y|\mathbf x)$", "Three common measures • Least Confidence • Margin Sampling • Entropy". p.11 $\hat y = \arg\max_y P(y|x)$, $U(x) = 1 - P(\hat y|x)$, "Uses only the highest predicted probability", "Lower confidence → Higher priority". p.12 "Use the top two probabilities", $U(x) = P(\hat y_1|x) - P(\hat y_2|x)$, "Small margin → High uncertainty". p.13 "Uses the entire probability distribution", "Higher entropy → Higher uncertainty", $U(x) = -\sum_y P(y|x)\log P(y|x)$.

**단순화**:
- `p.log()`는 확률이 정확히 0이면 `0 * -inf = nan`이 돼. softmax 출력은 0이 거의 안 나오지만, 실제 구현은 `xlogy`나 작은 `eps`를 써.
- 구현에 따라 margin 점수를 $1 - (P_1 - P_2)$나 $-(P_1 - P_2)$로 바꿔서 "큰 걸 고르기"로 통일하기도 해. 슬라이드 식은 차이 그대로라 **작은 걸** 골라.
- log 밑(e, 2)은 순위를 안 바꿔.

### AL-3. Query-by-Committee — Voter · Consensus · KL

```python
P = torch.stack([m(x_u).softmax(dim=1) for m in committee])   # [C, N, K]: P_θc(y|x), C = len(committee), K = #classes (p.14)
votes = F.one_hot(P.argmax(dim=2), K).sum(dim=0)         # V(y): votes per class [N, K] (p.16)
U_vote = H(votes / C)                                    # voter entropy H(V(y)/C) (p.16)
P_C = P.______(dim=0)                                    # consensus P_C(y) = (1/C) Σ_c P_θc(y|x) (p.17)
U_cons = H(P_C)                                          # consensus entropy H(P_C) (p.17)
U_kl = (P * (P.log() - P_C.log())).sum(dim=2).mean(dim=0)  # (1/C) Σ_c D_KL(P_θc || P_C) (p.18)
```

**Answer**: `mean` (accept: `sum(dim=0) / C`. 핵심은 committee member 축 `dim=0`으로 평균. `sum(dim=0)`만 쓰면 틀려: p.17의 $\frac1C$가 빠져서 $P_C$가 확률 분포가 아니게 돼)

**Process (EN)**: This code measures disagreement in query-by-committee, where C models trained separately each predict class probabilities for the unlabeled samples. Voter entropy counts only each member's predicted label, consensus entropy is the entropy of the averaged probabilities P_C, and the KL score averages how far each member's distribution is from P_C; the samples with the largest disagreement are selected for labeling. The blank is `mean`, which averages the C members' distributions into the committee consensus P_C.

**풀이**: 모델 하나의 확신(AL-2) 대신, **모델 여러 개가 얼마나 엇갈리나**를 봐 (p.14). 다 같은 답이면 쉬운 sample, 갈리면 label 달 가치가 있는 sample이야.

- **세 점수가 쓰는 정보가 달라** (p.19 표):
  - Voter Entropy: 각 모델의 **최종 label만** (`argmax` → 표 세기). "How many people chose which class?"
  - Consensus Entropy: **확률 분포 전체**를 평균한 $P_C$의 entropy. "How much uncertainty is there on average?"
  - KL Divergence: **분포 사이 거리**. 각 모델이 평균 의견에서 얼마나 먼가. "How much does each model differ from the average opinion?"
- **p.14 그림 숫자로**: 5명 중 cat 3, dog 2 → vote 분포 [3/5, 2/5] → voter entropy = 0.67 (최대 log 2 ≈ 0.69에 가까워).
- **voter는 확신 차이를 못 봐.** 설명용: 세 모델이 cat 0.99 / 0.55 / 0.75로 전부 cat을 찍으면 voter entropy = 0이야. KL은 0.11로 잡아 (직접 확인).
- **KL 방향**: $D_{KL}(P_{\theta_c} \| P_C)$, member가 앞, 평균이 뒤야. 그걸 $C$명에 대해 평균해.
- **누가 update돼?** 여기선 아무것도. committee는 이미 따로 학습돼 있고, 고른 sample이 label 받은 뒤 다시 학습돼.
- **다른 빈칸 후보**: `argmax`(voter는 label만), `one_hot`, `C`(표를 비율로), `P_C.log()`(KL의 뒤쪽), `dim=0`(member 축).

> 보충 (슬라이드 밖 유도, 시험 범위 아님): KL 점수를 풀면 $\frac1C\sum_c D_{KL}(P_{\theta_c}\|P_C) = H(P_C) - \frac1C\sum_c H(P_{\theta_c})$야. 즉 "consensus entropy − member entropy의 평균"이고, AL-4 BALD와 **같은 꼴**이야 (committee member를 MC Dropout sample로 바꾸면 BALD). random committee로 직접 돌려서 같은 값인 걸 확인했어. L09에서 본 JS divergence를 여러 분포로 넓힌 것이기도 해.

**근거**: p.14 "Instead of relying on a single model, measure uncertainty by disagreement among multiple models.", "Train multiple models (committee)", "Each model predicts independently", "Select samples with the largest disagreement", 그림 "Votes on each class … Vote distribution [3/5, 2/5]". p.15 "Voter Entropy • Consensus Entropy • KL Divergence". p.16 "Count committee votes.", $U(x) = H\big(\frac{V(y)}{C}\big)$, "Only considers the predicted label of each model", "High vote diversity → High uncertainty", $V(y)$ "Number of committee members voting for class y". p.17 "Average prediction probabilities.", $U(x) = H(P_C)$, $P_C(y) = \frac1C\sum_{c=1}^C P_{\theta_c}(y|\mathbf x)$, "Uses the full probability distribution", "Measures uncertainty of the committee consensus". p.18 $U(x) = \frac1C\sum_{c=1}^C D_{KL}(P_{\theta_c}\|P_C)$, "Measures disagreement between each model and the committee average", "Larger KL → Larger disagreement". p.19 표.

**단순화**: committee를 어떻게 만드는지(다른 초기값, 다른 data subset 등)는 슬라이드에 없어서 `committee`는 이미 학습된 모델 목록으로 뒀어. voter entropy의 `votes / C`엔 0이 생기니까 `H`는 `xlogy`로 0·log0 = 0을 처리해. KL 줄의 `P.log()`도 확률이 0이면 `eps`가 필요해.

### AL-4. MC Dropout + BALD — DBAL acquisition

```python
model.______()                                           # dropout stays ON at inference (p.27)
with torch.no_grad():
    P = torch.stack([model(x_u).softmax(dim=1) for _ in range(T)])  # T stochastic passes, different masks: [T, N, K] (p.28)
p_bar = P.mean(dim=0)                                    # mean prediction p̄(y|x) (p.29)
bald = H(p_bar) - H(P).mean(dim=0)                       # entropy of mean - mean entropy (p.29)
pick = bald.topk(b).indices                              # highest epistemic uncertainty -> query labels (p.28)
```

**Answer**: `train` (accept: dropout layer만 켜기, `for m in model.modules(): if isinstance(m, nn.Dropout): m.train()`)

**Process (EN)**: This code implements the acquisition step of DBAL: MC Dropout keeps dropout active at inference, so T stochastic forward passes of one network act like T sampled models. BALD is the entropy of the mean prediction minus the mean entropy of the individual predictions; it is near zero when every pass is equally unsure (aleatoric noise) and large when the passes are individually confident but disagree (epistemic uncertainty), and the top-b samples are queried and the model is retrained. The blank is `train`, because in eval mode dropout is off, all T passes give the same output, and BALD becomes zero.

**풀이**: 두 단계야.

1. **MC Dropout = 싼 ensemble.** 모델을 여러 개 학습하는 대신 test 때도 dropout을 켜. 매번 다른 neuron이 꺼지니까 "Different dropout masks ≈ Different models"(p.27)야. 그래서 AL-3 committee의 `P`와 같은 `[T, N, K]`가 network 하나로 나와.
2. **BALD = 평균의 entropy − entropy의 평균** (p.29). 첫 항은 "평균 의견이 얼마나 불확실한가", 둘째 항은 "모델 하나하나가 평균적으로 얼마나 불확실한가"야.

| | 각 모델 | 평균 예측 | $H(\bar p)$ | 평균 $H(p_t)$ | BALD |
|---|---|---|---|---|---|
| Case 1 aleatoric (p.30) | 다 50:50 | 50:50 | High | High | ≈ 0 |
| Case 2 epistemic (p.31) | 각자 확신, 서로 다름 | 50:50 근처 | High | Low | Large |

- **설명용 숫자 (직접 계산)**: Case 2를 모델 두 개 [0.95, 0.05], [0.05, 0.95]로 두면 $H(\bar p) = \log 2 ≈ 0.693$, 각 모델 entropy ≈ 0.199라서 BALD ≈ 0.495야. Case 1(전부 ≈ 50:50)은 BALD ≈ 0이야.
- **첫 항만 쓰면 왜 안 돼?** $H(\bar p)$는 두 case 모두 High라서 구분을 못 해. 둘째 항을 빼야 **데이터 자체의 noise(aleatoric) 몫이 빠지고** 모델이 몰라서 생긴 몫(epistemic)만 남아. Active learning이 노리는 게 이거야 ("Active Learning mainly targets Epistemic Uncertainty", p.25).
- **빼는 순서**: $H(\bar p) - \text{mean}\,H(p_t)$야. entropy는 concave라서 이 값은 항상 0 이상이야 (Jensen). 순서를 뒤집으면 0 이하가 돼서 고르는 순서가 엉망이 돼.
- **`eval()`이면?** dropout이 꺼져서 T번 다 같은 출력이 나와. 그러면 모든 sample의 BALD = 0이야 (직접 확인). 일반 inference는 `eval()`이 맞지만 MC Dropout은 일부러 켜 둬.
- **누가 update돼?** 이 코드에선 아무것도 (`no_grad`). DBAL pipeline(p.28)에선 고른 sample을 label 받아 "Query labels and retrain"해. AL-1 loop의 `U` 자리에 이 코드를 넣으면 돼 (3 round 이어서 돌려 봤어).
- **다른 빈칸 후보**: `mean(dim=0)`(T 축 평균, 위치가 두 군데야: 평균의 entropy / entropy의 평균), `-`(빼기), `T`, `no_grad`.

> 보충 (시험 범위 아님): p.27 끝 문장은 epistemic 추정으로 "the variance of their predictions"를 말하고, DBAL(p.28–29)은 BALD를 써. 같은 T개 예측에서 뽑는 서로 다른 점수야. p.32 그래프 범례의 Max Entropy는 논문(Gal et al., ICML 2017)에서 MC Dropout 평균 예측의 entropy, 즉 BALD의 **첫 항만** 쓴 점수야.

**근거**: p.25 "Aleatoric Uncertainty: Uncertainty caused by data noise", "Cannot be reduced by collecting more data", "Epistemic Uncertainty: Uncertainty caused by limited model knowledge", "Can be reduced with more labeled data", "Active Learning mainly targets Epistemic Uncertainty." p.27 "Instead of training multiple networks, apply dropout during inference.", "Different dropout masks ≈ Different models", "MC Dropout performs multiple stochastic forward passes with different dropout masks, approximating an ensemble of neural networks." p.28 "Pipeline • Train a classifier with dropout • Perform multiple stochastic forward passes • Estimate predictive uncertainty (BALD) • Select the most informative unlabeled samples • Query labels and retrain". p.29 "BALD measures the mutual information between the label y of sample x and the model parameters θ.", $\text{BALD}(x) = \mathcal H[p(y|x,\mathcal D)] - \mathbb E_{p(\theta|\mathcal D)}[\mathcal H[p(y|x,\theta)]]$, "BALD = Entropy of mean prediction − Mean entropy of predictions", $\text{BALD}(x) \approx \mathcal H[\bar p(y|x)] - \frac1T\sum_{t=1}^T \mathcal H[p_t(y|x)]$. p.30 "BALD(x) ≈ High − High ≈ 0 (Small)". p.31 "BALD(x) ≈ High − Low = Large".

**단순화**:
- 슬라이드 코드가 아니라 p.27–29 문장과 식을 옮긴 거야.
- `model.train()`은 BatchNorm까지 학습 모드로 바꿔서 batch 통계를 쓰고 running stat을 갱신해. 실제 구현은 dropout layer만 켜.
- 논문: MC Dropout = Gal & Ghahramani, ICML 2016 "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning" (p.27 cite). DBAL = Gal, Islam & Ghahramani, ICML 2017 "Deep Bayesian Active Learning with Image Data" (p.28 cite). BALD(**B**ayesian **A**ctive **L**earning by **D**isagreement)라는 이름은 Houlsby et al. 2011 "Bayesian Active Learning for Classification and Preference Learning"(arXiv)에서 왔어. 슬라이드엔 이 cite가 없어서 웹으로 확인했어.

---

## L10 2순위: 효율적인 ensemble 근사 (p.33–35)

> **왜 여기 있어**: naive ensemble(모델 N개를 따로 학습)이 uncertainty는 가장 믿을 만하지만 비싸 (p.33). p.34는 더 싼 대안 셋을 보여 줘. 그중 코드로 차이가 드러나는 둘을 카드로 만들었어. 셋째 DEE(Diversity Encouraging Ensemble: 공유 backbone에서 여러 모델을 초기화하고 dropout으로 다양성을 줘)는 비교 표에만 넣었어.

### AL-5. Snapshot Ensemble — one run, many checkpoints

```python
snapshots = []
for it in range(cycles * iters_per_cycle):                       # ONE training run (p.34)
    t = it % iters_per_cycle                                     # position inside the current cycle
    lr = lr0 / 2 * (math.cos(math.pi * t / iters_per_cycle) + 1) # cyclic learning rate: high -> low, then restart (p.34)
    for g in opt.param_groups: g['lr'] = lr
    train_step(model, opt)
    if t == ______:                                      # end of a cycle: lr is lowest, near a local minimum
        snapshots.append(copy.deepcopy(model))           # save a checkpoint = one ensemble member (p.34)
```

**Answer**: `iters_per_cycle - 1` (cycle의 마지막 iteration. 같은 뜻이면 돼. `iters_per_cycle` = cycle 하나의 iteration 수, `cycles` = cycle 수 = snapshot 수야)

**Process (EN)**: This code builds a snapshot ensemble from a single training run. The learning rate follows a cycle that decays to almost zero and then restarts high, and at the end of each cycle, where the model has settled near a local minimum, a copy of the model is saved; the saved snapshots then act as ensemble members whose disagreement scores the unlabeled samples. The blank is `iters_per_cycle - 1`, the last iteration of a cycle, where the learning rate is lowest.

**풀이**: 학습을 한 번만 하는데 모델 여러 개를 얻는 방법이야. lr이 거의 0이 되면 모델이 local minimum 근처에 자리를 잡아. 그때 저장하고, lr을 다시 크게 올려서 다른 minimum으로 튕겨 나가게 해. "Different local minima act as an implicit ensemble"(p.34)이야.

- **이어 돌린 결과**: `lr0 = 0.2`, `iters_per_cycle = 20`, `cycles = 3`이면 저장 시점 lr ≈ 0.0012로 cycle 최소이고, 바로 다음 iteration에 lr이 0.2로 다시 올라가. snapshot 3개는 서로 다른 weight야.
- **`deepcopy`가 왜 필요해?** `model.state_dict()`를 그냥 append하면 같은 tensor를 가리키는 참조라서, 끝나고 보면 전부 마지막 weight와 같아져 (직접 확인). 시험 빈칸 후보는 아니지만 구현 함정이야.
- **naive ensemble과 차이**: naive는 N개를 처음부터 따로 학습해서 학습 비용이 N배야. snapshot은 학습 한 번이야. 대신 naive ensemble보다 덜 정확해 ("Accuracy: Naïve Ensemble > Efficient Approximations", p.35).

> 보충 (슬라이드 밖, 시험 범위 아님): 한 학습 궤적에서 나온 snapshot끼리는 덜 달라서 uncertainty 품질도 떨어지는 경향이야.
> 보충 (슬라이드 밖, 시험 범위 아님): 고를 때는 저장한 snapshot을 다 돌려야 해서, 이 단계의 비용은 naive ensemble과 같아. p.35의 "Efficiency: Efficient Approximations > Naïve Ensemble"은 주로 **학습** 비용 얘기야.
- **다른 빈칸 후보**: `cos`(cyclic 모양), `%`(cycle 안 위치), `deepcopy`.

**근거**: p.33 "Naïve ensembles provide the most reliable uncertainty estimates.", "However, training many independent networks is computationally expensive." p.34 "Snapshot Ensemble • Save multiple checkpoints from one training run using a cyclic learning rate. • Different local minima act as an implicit ensemble.", 그림 "2. Snapshot Ensemble: One training run with cyclic LR. Save multiple checkpoints.", "One model, multiple snapshots (different local minima)", "Ensemble Prediction (average / vote)". p.35 Takeaway.

**단순화**: cosine 모양의 cyclic lr 식은 원 논문(Huang et al., ICLR 2017 "Snapshot Ensembles: Train 1, get M for free") 방식이고 슬라이드엔 "cyclic learning rate"까지만 있어. 슬라이드엔 cite가 없어서 웹으로 확인했어. 논문의 M은 snapshot 수라서, 헷갈리지 않게 cycle 길이는 `iters_per_cycle`로 썼어. `train_step`은 helper야.

### AL-6. Multi-head / Split-head — shared backbone, many heads

```python
feat = backbone(x_u)                                     # share one feature extractor: one pass (p.34)
P = torch.stack([h(______).softmax(dim=1) for h in heads])  # M heads = lightweight ensemble members: [M, N, K] (p.34)
p_bar = P.mean(dim=0)                                    # ensemble prediction (average) (p.34 figure)
U = H(p_bar) - H(P).mean(dim=0)                          # disagreement among heads (same form as AL-3 KL / AL-4 BALD)
pick = U.topk(b).indices                                 # most disagreed samples -> query labels
```

**Answer**: `feat` (공유 feature. `backbone(x_u)`를 다시 쓰면 값은 같지만 backbone을 M번 돌려서 이 방법의 요점이 사라져)

**Process (EN)**: This code uses a multi-head network as a lightweight ensemble: one shared feature extractor computes the features once, and M prediction heads each output class probabilities from these same features. The heads' predictions are averaged into the ensemble prediction, and their disagreement is used as the acquisition score for choosing samples to label. The blank is `feat`, the shared features, so the expensive backbone runs only once per sample.

**풀이**: 무거운 부분(feature extractor)은 하나만 두고, 가벼운 head만 여러 개 둬. head = ensemble member야 ("Use multiple prediction heads as lightweight ensemble members", p.34).

> 보충 (학습 방법은 슬라이드 밖, 시험 범위 아님): 흔한 구현은 각 head가 labeled data로 자기 CE loss를 받고, backbone은 그 합을 받아 (직접 돌려서 gradient가 다 가는 것 확인). head마다 초기값이 달라서 예측이 조금씩 갈려.
- **비용**: inference 때 backbone은 **한 번**만 돌아 (hook으로 호출 횟수 확인). naive ensemble은 network M개, MC Dropout은 network 하나를 T번 돌려.
- **약점**: naive ensemble보다 덜 정확해 (p.35 "Accuracy: Naïve Ensemble > Efficient Approximations").

> 보충 (슬라이드 밖, 시험 범위 아님): backbone을 공유하니까 member끼리 많이 닮아서, disagreement가 naive ensemble보다 작게 나오기 쉬워.
- **다른 빈칸 후보**: `mean(dim=0)`(head 축 평균), `heads`, `backbone`.

> 보충 (슬라이드 밖, 시험 범위 아님): RL의 Bootstrapped DQN(Osband et al., NeurIPS 2016)이 똑같은 모양이야. torso(공유 feature) 하나에 Q head K개를 달고, head끼리 갈리는 정도를 exploration에 써.

**근거**: p.34 "Multi-head / Split-head Network • Share one feature extractor. • Use multiple prediction heads as lightweight ensemble members.", 그림 "4. Multi-head / Split-head: Share one feature extractor. Use multiple heads as ensemble members.", "Shared Feature Extractor (Backbone) → Head 1 … Head N → Ensemble Prediction (average / vote)".

**단순화**: 점수 식은 슬라이드에 없어. AL-3 KL 평균 / AL-4 BALD와 같은 꼴(평균의 entropy − entropy의 평균)을 붙였어. 슬라이드엔 multi-head의 cite가 없어.

---

## L10 방법 간 비교

### 무엇을 보고 고르나

| 카드 | 점수 | 보는 정보 | 고르는 쪽 | 모델 수 |
|---|---|---|---|---|
| AL-2 LC (p.11) | $1 - P(\hat y\|x)$ | top-1 확률 | 큰 값 | 1 |
| AL-2 Margin (p.12) | $P(\hat y_1\|x) - P(\hat y_2\|x)$ | top-2 확률 | **작은 값** | 1 |
| AL-2 Entropy (p.13) | $-\sum_y P\log P$ | 분포 전체 | 큰 값 | 1 |
| AL-3 Voter (p.16) | $H(V(y)/C)$ | 각 모델의 label만 | 큰 값 | C |
| AL-3 Consensus (p.17) | $H(P_C)$ | 평균 분포 | 큰 값 | C |
| AL-3 KL (p.18) | $\frac1C\sum_c D_{KL}(P_{\theta_c}\|P_C)$ | 분포 사이 거리 | 큰 값 | C |
| AL-4 BALD (p.29) | $H(\bar p) - \frac1T\sum_t H(p_t)$ | 평균 분포 + 각 분포 | 큰 값 | 1 network × T pass |

### Consensus entropy vs BALD: aleatoric을 걸러 내나

| | Case 1 aleatoric (p.30) | Case 2 epistemic (p.31) |
|---|---|---|
| 설명용 예측 | [0.50, 0.50], [0.52, 0.48], [0.49, 0.51] | [0.9, 0.1], [0.1, 0.9], [0.95, 0.05] |
| $H(\bar p)$ (= consensus entropy 꼴) | 0.693 | 0.647 |
| BALD | 0.0003 | 0.365 |
| label 달 가치 | 낮아 (data noise라 label을 줘도 안 줄어) | 높아 (모델이 몰라서 갈림) |

$H(\bar p)$만 보면 둘 다 높아서 구분이 안 돼. BALD는 둘째 항(각 모델의 entropy 평균)을 빼서 Case 1을 0 근처로 내려.

### ensemble을 어떻게 만드나: 비용 vs 품질 (p.26, 33–35)

| 방법 | 학습 | 고를 때 forward | member가 다른 이유 |
|---|---|---|---|
| Naive ensemble / committee (p.26, 33) | network N개 따로 | N개 | 다른 초기값·data (AdaBoost, Bootstrapping, Random forests가 예시, p.26) |
| MC Dropout (AL-4, p.27) | network 1개 (dropout 포함) | 1개 × T번 | dropout mask |
| Snapshot (AL-5, p.34) | 학습 한 번 (cyclic lr) | snapshot M개 | 서로 다른 local minimum |
| DEE (p.34) | pretrained backbone에서 N개 fine-tune | N개 | 공유 초기값 + dropout |
| Multi-head (AL-6, p.34) | backbone 1 + head M개 | backbone 1번 + head M개 | head 초기값 |

p.35 Takeaway: "Accuracy: Naïve Ensemble > Efficient Approximations", "Efficiency: Efficient Approximations > Naïve Ensemble", "MC Dropout remains one of the best trade-offs between uncertainty quality and computational cost."

### target은 어디서 오나

| 카드 | 학습 target | update되는 것 |
|---|---|---|
| AL-1 loop | 사람이 단 label (고른 b개만 새로) | round마다 `model` 재학습 |
| AL-2 / AL-3 / AL-4 점수 | 없음 (고르기만) | 없음 |
| AL-5 Snapshot | labeled data의 label | 한 모델이 계속 학습, cycle 끝마다 복사만 |
| AL-6 Multi-head | labeled data의 label (head마다 같은 label, 슬라이드 밖 구현) | backbone + 모든 head |

L07의 pseudo label과 다른 점: L10에서 새 label은 **모델이 만들지 않아.** 모델은 **어느 sample에** label을 달지 고르기만 하고, label 값은 사람이 줘.

---

## L10 함정 Top 8

1. **Margin만 작은 쪽을 골라.** LC·Entropy는 점수가 클수록 불확실하고, margin은 "Small margin → High uncertainty"(p.12)야.
2. **LC = top-1만, Margin = top-2, Entropy = 분포 전체** (p.11–13). "LC uses the entire distribution"은 틀려.
3. **Voter = label만, Consensus = 확률 분포 전체, KL = 분포 사이 거리** (p.19). voter는 모델이 같은 label을 찍으면 확신 차이를 못 봐.
4. **KL은 각 member와 committee 평균 사이야.** $D_{KL}(P_{\theta_c}\|P_C)$를 C명에 대해 평균해 (p.18). member끼리 짝지어 비교하는 게 아니야.
5. **MC Dropout은 inference 때 dropout을 켜 둬** (p.27). `eval()`로 끄면 T번 예측이 같아서 BALD = 0이야.
6. **BALD = 평균의 entropy − entropy의 평균** (p.29). 순서가 거꾸로면 0 이하가 돼. 정의는 label y와 parameter θ 사이의 mutual information이야.
7. **Aleatoric은 data를 더 모아도 안 줄고, epistemic은 줄어** (p.25). Active learning은 **epistemic**을 노려. Case 1(aleatoric)은 BALD ≈ 0, Case 2(epistemic)는 BALD가 커 (p.30–31).
8. **Naive ensemble이 uncertainty를 가장 믿을 만하게 주지만 학습이 비싸** (p.33). Snapshot은 학습 **한 번**, Multi-head는 **feature extractor 공유**야. MC Dropout은 품질과 비용 사이 trade-off가 **가장 좋은 쪽에 드는** 방법이야 (p.35 "one of the best trade-offs", 유일한 1등이라는 말은 아니야).

---

## L11 Active Learning II — 한눈에 보기

> **L11 스캔 결과**: 33p 전수 스캔에서 **Algorithm·코드 박스 0개**야. 준-알고리즘은 p.7 "The process of Bayes-by-backprop can be summarized as:" 6단계 번호 목록 하나고, VAAL ①–④(p.17–20)와 MAL Step 1·2(p.28)는 단계 설명이야. 수식은 전부 그림이라 글자로는 안 잡혀. 수식이 있는 쪽: p.5 ($w\sim q(w|\theta),\ \theta=(\mu,\sigma)$), p.6 (KL 유도), p.7 ($w=\mu+\log(1+\exp\rho)\circ\epsilon$, $f(\mathbf w,\theta)$), p.12 (MSE loss), p.13 (ranking loss), p.17 ($\mathcal L_{VAE}$), p.18 ($\mathcal L_D$), p.28 ($\mathcal L_{CE}$, $\mathcal L_{Ent}$, minimax update).
> **고른 기준**: 1순위는 슬라이드 파트마다 대표 하나야. parameter space의 uncertainty(AL-7 BBB 학습), loss prediction(AL-9 ranking loss), adversarial setup(AL-11 VAAL), MAL(AL-12 minimax). 2순위는 같은 방법의 **고르는 단계**야 (AL-8 · AL-10 · AL-13). L10 카드가 "점수 계산 → top-b"였다면, L11은 **점수를 내는 부품 자체를 학습하는** 코드가 1순위야.
> **검증**: 이 PC에선 torch가 못 떠 (`torch_python.dll`이 Windows Application Control 정책 WinError 4551로 차단돼). 그래서 **카드 코드는 PyTorch 문법 그대로 두고**, 각 카드의 계산을 numpy로 똑같이 옮겨서 dummy data로 돌렸어. gradient 방향은 **finite difference**로 확인했어 (예: MAL에서 $\theta_C$를 $+\alpha\nabla$로 옮기면 entropy가 오르고, $\theta_F$를 $-\alpha\nabla$로 옮기면 내려가). assert 전부 통과 (`test_cards.py`, 검수 반영 후 재실행: 31개). **torch 문법 자체는 실행 안 했어.** `detach`·`no_grad`·`torch.where` 같은 torch API의 뜻은 주석으로만 확인했어.
> **이어 돌린 것**: AL-7은 $(\mu,\rho)$를 150 step 이어서 update해서 $f$가 줄어드는지 봤어. AL-9는 true loss가 매 step 0.97배로 **줄어드는** 상황에서 200 step 학습해서, ranking loss만으로 sample 순서를 배우는지 봤어. AL-12는 Step 1(CE) 20 step 뒤 Step 2(minimax)를 15 round 이어 돌렸어.

**L11 용어 먼저**

- **Bayes by Backprop (BBB)**: weight 하나하나를 숫자 하나가 아니라 **분포**(평균 $\mu$, 표준편차 $\sigma$)로 배우는 방법이야 (p.4–5). 학습은 그냥 backprop인데, 매번 weight를 분포에서 뽑아서 써.
- **reparameterization trick**: "분포에서 뽑기"를 $w = \mu + \sigma\circ\epsilon$으로 바꿔 쓰는 거야 ($\epsilon$은 표준 정규분포에서 뽑은 noise, $\circ$는 원소별 곱). 무작위성이 $\epsilon$에만 있어서 $\mu$, $\sigma$로 gradient가 흘러 (p.6–7).
- **softplus**: $\log(1+\exp\rho)$야. 어떤 실수 $\rho$를 넣어도 양수가 나와. 슬라이드는 이름 없이 식과 "To ensure non-negativity"로만 적었어 (p.7).
- **loss prediction module**: target model 옆에 붙인 작은 network야. backbone 중간 feature를 받아 "이 sample의 loss가 얼마일지"를 숫자 하나로 예측해 (p.11).
- **discriminator $D$**: feature가 labeled set에서 왔는지 unlabeled pool에서 왔는지 맞히는 분류기야 (VAAL p.18, MAL p.26). 출력 $D(z)$ = "labeled일 확률"로 읽어.
- **minimax**: 한쪽은 같은 값을 **줄이고** 다른 쪽은 **키우는** 게임이야. MAL에선 feature encoder F가 entropy를 줄이고, classifier C가 키워 (p.28–29).

| 카드 | 방법 (p.N) | 우선순위 | 꼭 기억할 핵심 줄 | 빈칸 | core idea 한 줄 |
|---|---|---|---|---|---|
| AL-7 | Bayes by Backprop 학습 (p.4–7) | **1** | `sigma = torch.log(1 + torch.exp(rho))`, `w = mu + sigma * eps` | `exp` | weight를 분포로 두고, 뽑은 weight로 $f = \log q - \log p(w)p(\mathcal D|w)$를 줄여 $\mu,\rho$를 배워 |
| AL-8 | BBB inference (p.8–9) | 2 | `mu + sigma * torch.randn_like(mu)` (pass마다 새로) | `randn_like` | weight를 T번 새로 뽑아 T번 돌리고, 예측이 흔들리는 정도로 epistemic uncertainty를 재 |
| AL-9 | Loss prediction ranking loss (p.12–13) | **1** | `torch.clamp(-sign * (hi - hj) + eps, min=0)` | `eps` | loss 값을 맞히지 말고, 두 sample 중 **어느 쪽 loss가 더 큰지**만 맞혀 |
| AL-10 | Learning Loss query (p.10–11, 14) | 2 | `l_hat = loss_net(feats)` → `topk(K)` | `feats` | label 없이 예측 loss가 가장 큰 K개를 사람에게 보내 |
| AL-11 | VAAL discriminator + selection (p.16–20) | **1** | `bce(d_u, torch.zeros_like(d_u))`, `topk(b, largest=False)` | `zeros_like` | D가 labeled(1)/unlabeled(0)를 가르고, D가 "unlabeled 같다"고 본 sample을 골라 |
| AL-12 | MAL minimax step (p.28–29) | **1** | `w -= a1 * g` (F) / `w += a2 * g` (C) | `+=` | 같은 entropy를 F는 줄이고 C는 키워 |
| AL-13 | MAL selection (p.27, 30) | 2 | `largest=False` (D score 작은 쪽) / `topk(b)` (entropy 큰 쪽). 2단계 결합·`2 * b` 후보는 assumption, not on slides | `False` | D score가 0에 가깝고(낯섦) entropy가 높은(불확실) sample을 같이 골라 |

모든 카드에서 쓰는 helper야 (빈칸 아님). entropy는 L10과 같아:

```python
import torch, torch.nn.functional as F
H = lambda q: -torch.special.xlogy(q, q).sum(dim=-1)   # Shannon entropy over the last dim, 0·log0 = 0
bce = F.binary_cross_entropy                            # AL-11: D outputs a probability (sigmoid)
from torch.distributions import Normal                 # AL-7
```

---

## L11 1순위: 계열 대표 방법

### AL-7. Bayes by Backprop — sample weights with the reparameterization trick, minimize f(w, θ)

```python
eps = torch.randn_like(mu)                                # 1. sample ε ~ N(0, I) (p.7)
sigma = torch.log(1 + torch.______(rho))                  # σ = log(1 + exp(ρ)): "To ensure non-negativity" (p.7)
w = mu + sigma * eps                                      # 2. w = μ + log(1 + exp(ρ)) ∘ ε (p.7)
log_q = Normal(mu, sigma).log_prob(w).sum()               # log q(w|θ), 3. θ = (μ, ρ) (p.7)
log_prior = Normal(0., 1.).log_prob(w).sum()              # log p(w): prior (p.6)  # slide 밖: N(0,1) prior 모양
log_lik = -F.cross_entropy(x @ w, y, reduction='sum')     # log p(D|w): likelihood (p.6)
f = log_q - (log_prior + log_lik)                         # 4. f(w, θ) = log q(w|θ) − log p(w)p(D|w) (p.7)
opt.zero_grad(); f.backward(); opt.step()                 # 5. gradient of f w.r.t. μ and ρ, then update θ (p.7)
```

**Answer**: `exp` (accept: 줄 전체를 `sigma = F.softplus(rho)`로 써도 같아. `rho`를 그대로 σ로 쓰면 틀려: 음수가 될 수 있어. `torch.exp(rho)`만 쓰는 것도 양수는 되지만 슬라이드 식은 $\log(1+\exp\rho)$야)

**Process (EN)**: This code is one training step of Bayes by Backprop, which learns a distribution over each weight instead of a single value. It samples noise ε, builds the weight as w = μ + σ∘ε with σ = log(1 + exp(ρ)) so the standard deviation is always non-negative, and computes f = log q(w|θ) − log p(w)p(D|w), a one-sample estimate, up to the constant log p(D), of the KL between q(w|θ) and the true posterior (it has the same gradient); the gradient of f updates the variational parameters θ = (μ, ρ). The blank is `exp`, which makes σ = log(1 + exp(ρ)) positive for any real ρ.

**풀이**: 보통 network는 weight가 숫자 하나야. BBB는 weight마다 **정규분포 하나**를 둬. 그래서 배우는 건 weight가 아니라 $\theta=(\mu,\rho)$야 ("Bayesian NNs can be viewed as learning the mean and variance of the weights", p.5).

1. **무엇을 줄이나**: 진짜로 원하는 건 data를 본 뒤의 weight 분포, posterior $p(w|\mathcal D)$야. 이건 직접 못 구해. 그래서 다루기 쉬운 $q(w|\theta)$를 posterior에 가깝게 만들어: $\mathcal L(\theta)=\mathrm{KL}[q(w|\theta)\,\|\,p(w|\mathcal D)]$ (p.6). 이게 variational inference야.
2. **식을 풀면**: $\mathrm{KL}[q\|p(w)] - \mathbb E_q[\log p(\mathcal D|w)]$ (p.6). 앞 항 = "prior에서 너무 멀어지지 마", 뒤 항 = "data를 잘 설명해" (cross-entropy를 줄이는 것과 같아).
3. **기댓값은 뽑아서 근사**: weight를 한 번 뽑고 그 값으로 $f = \log q(w|\theta) - \log p(w)p(\mathcal D|w)$를 계산해 (p.6 마지막 줄 "≈", p.7 4단계). 이 $f$의 평균이 위 KL 식이야 (evidence $p(\mathcal D)$는 상수라 빠져).
4. **왜 reparameterization?** `Normal(mu, sigma).sample()`로 뽑으면 $w$가 그냥 숫자가 돼서 $\mu$, $\rho$로 gradient가 안 가 (numpy 미러에서 $\epsilon$을 고정하면 $f$가 $\mu$, $\rho$ 둘 다에 대해 미분되는 것 확인). $w=\mu+\sigma\circ\epsilon$으로 쓰면 무작위성은 $\epsilon$에만 있고, $w$는 $\mu,\rho$의 평범한 함수야. p.6 "Sample weights during optimization (reparameterization trick)".

- **softplus 숫자 (직접 계산)**: $\rho=-3 \to \sigma=0.049$, $\rho=0 \to 0.693$, $\rho=3 \to 3.049$. $\rho$는 아무 실수나 돼도 $\sigma$는 늘 양수야. 그래서 optimizer가 $\rho$를 제약 없이 움직여도 돼.
- **표기 함정**: p.5는 $\theta=(\mu,\sigma)$, p.7은 $\theta=(\mu,\rho)$야. 학습하는 변수는 $\rho$고, $\sigma$는 $\rho$에서 계산돼. 뜻은 같아.
- **target은 어디서 와?** `y`, 즉 labeled data의 label이야. 이 카드는 active learning의 "고르기"가 아니라 **uncertainty를 낼 모델을 학습하는** 단계야.
- **누가 update돼?** $\mu$와 $\rho$ (p.7 5단계 "w.r.t. to μ and ρ"). weight $w$ 자체는 매 step 새로 뽑히고 버려져.
- **이어 돌린 결과**: 설명용 toy(점 64개, 입력 5차원, class 3개)로 150 step 돌리면 $f$ 평균이 81.4 → 61.1로 줄었어.
- **다른 빈칸 후보**: `eps`(w = mu + sigma * ___), `randn_like`, `log_prior`(KL의 prior 쪽), `-`(f의 빼기), `rho`.

> 보충 (RL 연결, 시험 범위 아님): SAC의 `dist.rsample()`이 같은 trick이야. action을 $\mu+\sigma\epsilon$으로 뽑아서 policy parameter로 gradient를 보내. std를 양수로 만들 때 `softplus`나 `exp(log_std)`를 쓰는 것도 같아.

**근거**: p.5 "Measures weight uncertainty in neural networks directly.", "Learn a distribution over network weights, instead of a single deterministic weight.", "Approximate the Bayesian posterior using variational inference.", $w\sim q(w|\theta),\ \theta=(\mu,\sigma)$. p.6 "Learn the weight distribution by minimizing", "Sample weights during optimization (reparameterization trick).", $\mathcal L(\theta)=\mathrm{KL}[q(\mathbf w|\theta)\|p(\mathbf w|\mathcal D)] = \int q\log\frac{q}{p(\mathbf w)p(\mathcal D|\mathbf w)}d\mathbf w = \mathrm{KL}[q\|p(w)] - \mathbb E_{q}[\log p(\mathcal D|\mathbf w)] \approx \log q(\mathbf w|\theta) - \log p(\mathbf w)p(\mathcal D|\mathbf w)$, "true posterior", "monte carlo sampling; q(w|θ) & p(w) are close.", $p(w)$ Prior / $p(D|w)$ Likelihood / $p(w|D)$ Posterior / $p(D)$ Evidence. p.7 1–6단계, "To ensure non-negativity".

**단순화**:
- 슬라이드 코드가 아니라 p.7 6단계를 옮긴 거야. layer는 linear 하나(`x @ w`)로 줄였어.
- **prior 모양은 슬라이드에 없어.** 카드는 $\mathcal N(0,1)$로 뒀어. 원 논문(Blundell et al., ICML 2015)은 Gaussian 두 개를 섞은 scale mixture prior를 써 (시험 범위 아님).
- p.6 두 번째 줄 분모 $p(\mathbf w)p(\mathcal D|\mathbf w)$는 원래 $p(\mathbf w|\mathcal D)=p(\mathbf w)p(\mathcal D|\mathbf w)/p(\mathcal D)$에서 상수 $p(\mathcal D)$를 뺀 거야. 그래서 첫 줄과 "=" 대신 상수만큼 차이 나 ← 슬라이드는 "="로 적었어.
- p.6 "q(w|θ) & p(w) are close."는 뜻이 애매해 ← 슬라이드 원문 그대로 둬. 카드에선 "한 번 뽑은 $w$로 기댓값을 근사한다(monte carlo sampling)"로만 읽었어.
- 실제 구현은 data를 mini-batch로 나눠서 KL 항을 batch 수로 나눠 (슬라이드 밖).

### AL-9. Loss prediction — pair ranking loss instead of MSE

```python
l = F.cross_entropy(model(x), y, reduction='none').detach()   # true target loss l(x) per sample  # slide 밖: detach
l_hat = loss_net(feats).squeeze(1)                             # predicted loss l̂(x) from intermediate features (p.11)
li, lj = l[0::2], l[1::2]; hi, hj = l_hat[0::2], l_hat[1::2]   # pairs (x_i, x_j)  # slide 밖: batch를 둘씩 묶기
sign = torch.where(li > lj, 1.0, -1.0)                         # 1(l_i, l_j) = +1 if l_i > l_j, −1 otherwise (p.13)
L_loss = torch.clamp(-sign * (hi - hj) + ______, min=0).mean() # max(0, −1(l_i, l_j)·(l̂_i − l̂_j) + ε) (p.13)
```

**Answer**: `eps` (accept: `margin`, `xi`, 양의 상수 ε. 핵심은 "margin". `0`을 넣으면 순서만 맞으면 차이가 아무리 작아도 loss가 0이 돼)

**Process (EN)**: This code trains the loss prediction module of Learning Loss for Active Learning. The true losses l of a labeled mini-batch are the targets, the module predicts l̂ from the backbone's intermediate features, and samples are compared in pairs: the loss is zero only when the sample with the larger true loss also gets a larger predicted loss by at least the margin ε, so the module learns which sample is harder, not the exact loss value. The blank is `eps`, the margin ε in max(0, −1(l_i, l_j)·(l̂_i − l̂_j) + ε).

**풀이**: 예측하고 싶은 건 "이 unlabeled sample을 학습하면 loss가 얼마나 클까"야 (p.10). 문제는 **정답 loss 값 자체가 학습 중에 계속 변한다는** 거야.

1. **왜 MSE가 안 돼?** "The absolute training loss changes during optimization." / "Direct regression with MSE is unstable." (p.12). 처음엔 loss가 3이던 sample이 나중엔 0.03이 돼. MSE $(l-\hat l)^2$로 값을 맞히게 하면, target이 계속 움직이는 걸 쫓아다녀.
2. **그래서 순서만**: "A good learning objective should be independent of the scale changes of the target loss." (p.12) → 두 sample을 짝지어 "어느 쪽 loss가 더 크냐"만 맞혀 (p.13).
3. **식 읽기**: $\mathbb 1(l_i,l_j)$는 정답 순서야 ($l_i>l_j$면 +1). $\hat l_i-\hat l_j$는 예측 차이야. 둘의 곱이 $\epsilon$ 이상이면(순서도 맞고 차이도 충분하면) loss = 0이야. 아니면 모자란 만큼 벌을 받아. SVM의 hinge loss 꼴이야.

- **설명용 숫자 (직접 계산, ε = 1)**: 정답 $l=(3, 1)$.
  - 예측 $(2.5, 0.5)$: 순서 맞고 차이 2 ≥ 1 → loss 0.
  - 예측 $(1.2, 1.0)$: 순서는 맞지만 차이 0.2 < 1 → loss 0.8.
  - 예측 $(0.5, 2.5)$: 순서 틀림 → loss 3.0.
  - 정답을 $(0.03, 0.01)$로 100분의 1로 줄여도, 예측 $(2.5, 0.5)$의 ranking loss는 **그대로 0**이야. 같은 예측의 MSE는 0.25 → 3.17로 크게 변해. 이게 "independent of the scale changes"야.
- **이어 돌린 결과**: true loss가 매 step 0.97배로 줄어드는 toy에서 200 step 학습했더니, 예측 loss 순위와 true 순위의 rank correlation이 1.00이었어. loss 값이 계속 변해도 순서는 배워.
- **target은 어디서 와?** labeled mini-batch에서 target model이 실제로 낸 loss $l$이야. 그래서 이 module 학습엔 label이 필요하고, **고를 때**(AL-10)는 label 없이 $\hat l$만 써.
- **누가 update돼?** loss prediction module. 실제론 target model과 **같이** 학습돼 (슬라이드 밖: 논문은 target loss + λ·loss-prediction loss를 함께 줄여).
- **다른 빈칸 후보**: `li > lj`(부호를 정하는 비교), `-sign`(앞의 −1), `min=0`(max(0, ·)), `feats`(입력은 중간 feature).

> 보충 (RL 연결, 시험 범위 아님): RLHF reward model도 "A가 B보다 낫다"는 **pair 비교**로 학습해 (Bradley–Terry). 사람이 점수의 절대값은 들쭉날쭉하게 줘도 순서는 일관되게 주니까야. 여기서도 같은 이유로 값 대신 순서를 배워.

**근거**: p.10 "Predict the training loss of an unlabeled sample.", "High predicted loss → the sample is likely difficult for the current model.", "Query labels for samples with the highest predicted loss.", "Hard samples are expected to provide larger model improvements." p.11 "Add a lightweight Loss Prediction Network.", "Input: intermediate features from the backbone.", "Output: predicted training loss". p.12 "The absolute training loss changes during optimization.", "Direct regression with MSE is unstable.", "A good learning objective should be independent of the scale changes of the target loss.", MSE loss $=(l-\hat l)^2$. p.13 "Learn the relative difficulty between sample pairs.", "Compare two samples", "Predict which sample has the larger loss.", "Ranking is more stable than predicting the exact loss value.", $\mathcal L_{loss}(\mathbf x_i,\mathbf x_j)=\max(0,-\mathbb 1(l(\mathbf x_i),l(\mathbf x_j))\cdot(\hat l(\mathbf x_i)-\hat l(\mathbf x_j))+\epsilon)$, "Predict which sample is harder, not the exact loss value."

**단순화**:
- pair를 어떻게 만드는지는 슬라이드에 없어. 카드는 mini-batch를 앞뒤 둘씩 묶었어 (원 논문은 batch를 반으로 나눠 짝지어, 시험 범위 아님).
- `l.detach()`: 정답 loss는 **부호를 정하는 데만** 쓰는 고정 target이야. `torch.where(li > lj, ...)`는 비교라서 원래 gradient가 안 흘러. detach는 그걸 분명히 하고 graph를 덜 잡으려는 거야 (슬라이드 밖 구현). target model은 자기 loss(CE)로만 update돼.
- 슬라이드 cite는 "Yoo et al., CVPR 2019"야. 저자는 Donggeun Yoo & In So Kweon 두 명이야.

### AL-11. VAAL — discriminator labeled vs unlabeled, select what D calls "unlabeled"

```python
z_l, z_u = enc(x_l), enc(x_u)                                  # β-VAE encoder q_φ(z|x): one shared latent space (p.17)
d_l, d_u = D(z_l.detach()), D(z_u.detach())                    # D(z) = probability that z comes from the labeled set (p.18)
L_D = bce(d_l, torch.ones_like(d_l)) + bce(d_u, torch.______(d_u))   # −E[log D(z^l)] − E[log(1 − D(z^u))] (p.18)
L_adv = bce(D(z_l), torch.ones_like(d_l)) + bce(D(z_u), torch.ones_like(d_u))  # VAE fools D: −E[log D(z^l)] − E[log D(z^u)] (p.17)
with torch.no_grad(): score = D(enc(x_pool)).squeeze(1)        # selection time; D returns [n, 1] probabilities
pick = score.topk(b, largest=False).indices                    # lowest "labeled" probability = least represented (p.19)
```

**Answer**: `zeros_like` (unlabeled 쪽 정답 = 0. accept: `torch.zeros(len(d_u), 1)`. `ones_like`면 D가 둘을 구분할 이유가 없어져)

**Process (EN)**: This code shows the adversarial part of VAAL. A β-VAE encodes labeled and unlabeled images into one latent space; the discriminator D is trained to output 1 for labeled latents and 0 for unlabeled ones, while the VAE is trained to fool D by making both look labeled. At selection time, the unlabeled samples with the lowest D score, the ones D still recognizes as unlabeled, are the least represented by the labeled set, so they are sent to the oracle. The blank is `zeros_like`, the target label 0 for unlabeled latents in L_D.

**풀이**: VAAL은 질문을 바꿔. "Which sample is most uncertain?" 대신 "Which sample is least represented by the current labeled set?" (p.16). task model의 확률은 아예 안 봐.

1. **① 공통 latent space** (p.17): β-VAE가 labeled · unlabeled를 **같이** 압축해. 비슷한 image는 가까운 z로 가.
2. **② discriminator** (p.18): z를 받아 labeled에서 왔는지 unlabeled에서 왔는지 맞혀. $\mathcal L_D$에서 labeled는 $\log D$, unlabeled는 $\log(1-D)$ 자리야. 즉 정답이 labeled = 1, unlabeled = 0이야.
3. **VAE는 반대로** (p.17 $\mathcal L^{adv}_{VAE}$): 둘 다 $\log D$ 자리야. unlabeled z도 D가 "labeled"라고 착각하게 만들려고 해. GAN의 generator–discriminator와 같은 구도야.
4. **③ 고르기** (p.19): 이 게임을 해도 D가 여전히 "unlabeled"라고 확신하는 sample = labeled set이 덮지 못한 영역이야. "Samples classified as unlabeled are poorly represented." → 그걸 query해.
5. **④** (p.20): label 받아 labeled set에 넣고 task learner를 다시 학습해.

- **방향 함정**: 고르는 건 D score가 **낮은** 쪽이야 (`largest=False`). numpy 미러로 labeled set이 한쪽 영역만 덮게 만들었더니, score 낮은 32개 중 80% 넘게 새 영역에서 나왔어. `largest=True`로 바꾸면 이미 덮인 영역을 골라.
- **uncertainty와 차이**: "Representative samples are selected by distribution coverage, not prediction uncertainty." (p.20), "Does not rely on prediction confidence or calibrated probabilities." (p.22). task learner는 고르기에 안 쓰여. 그래서 그림에서 task learner가 VAE·D와 따로 떨어져 있어.
- **target은 어디서 와?** D의 정답은 "어느 set에서 왔나"라는 **소속**이야. 사람이 단 class label이 아니야. 사람 label은 ④에서 task learner만 써.
- **누가 update돼?** D는 $\mathcal L_D$로, VAE(encoder·decoder)는 $\mathcal L_{VAE}=\lambda_1\mathcal L^{rec}_{VAE}+\lambda_2\mathcal L^{adv}_{VAE}$로 (p.17). task learner는 labeled set의 label로 따로.
- **다른 빈칸 후보**: `False`(낮은 score를 골라), `ones_like`(L_adv에선 unlabeled도 1), `detach`(D step에선 VAE를 안 건드려), `enc`(같은 encoder를 labeled · unlabeled 둘 다에 씀).

> 보충 (RL 연결, 시험 범위 아님): GAIL의 discriminator가 "expert 것이냐 policy 것이냐"를 가르는 것과 같은 모양이야. 또 "지금 data가 덜 덮은 곳으로 가라"는 점에선 RND·count-based exploration의 novelty와 동기가 같아.

**근거**: p.16 "Learn the data distribution instead of the task uncertainty.", "Learn a latent representation using a β-VAE.", "Train a discriminator to distinguish • labeled samples • unlabeled samples.", "Select unlabeled samples that are most different from the labeled set.", "Instead of asking 'Which sample is most uncertain?' VAAL asks 'Which sample is least represented by the current labeled set?'" p.17 "① Learn a shared latent space", "Encode both labeled and unlabeled data using a β-VAE.", "Similar samples are mapped to nearby latent features.", $\mathcal L_{VAE}$ 식. p.18 "② Train a discriminator", "Input: latent feature z", "Predict whether the feature comes from ○ labeled set ○ unlabeled pool", $\mathcal L_D=-\mathbb E[\log D(q_\phi(\mathbf z^l|\mathbf x^l))]-\mathbb E[\log(1-D(q_\phi(\mathbf z^u|\mathbf u)))]$. p.19 "③ Select informative samples", "Samples classified as unlabeled are poorly represented.", "Query these samples for annotation." p.20 "④ Update the labeled set", "Add newly labeled samples.", "Retrain the task learner.", "Representative samples are selected by distribution coverage, not prediction uncertainty." p.22 "Does not rely on prediction confidence or calibrated probabilities."

**단순화**:
- 재구성 항 $\mathcal L^{rec}_{VAE}$ (reconstruction − βKL, labeled · unlabeled 둘 다)는 카드에서 뺐어. 식은 p.17에 있어. ← 이 항은 ELBO 꼴이라 그대로면 **키우는** 값이야. 슬라이드도 원 논문처럼 "loss"라고 적었어.
- D step에서 `detach`, D와 VAE를 번갈아 update하는 순서는 슬라이드 밖 구현이야 (GAN 학습의 일반 방식).
- selection 때 z로 $q_\phi$의 평균을 쓰는 것도 슬라이드 밖이야.
- 슬라이드 cite는 "Sinha et al., ICCV 2019"야. 저자는 Samarth Sinha, Sayna Ebrahimi, Trevor Darrell이야.

### AL-12. MAL — minimax on entropy: F minimizes, C maximizes

```python
f_l = F.normalize(Fenc(x_l), dim=1)                            # Step 1: normalized feature F(x^l)/||F(x^l)|| (p.28)
L_ce = F.cross_entropy(C(f_l) / T, y_l)                        # L_CE with σ((1/T) Wᵀ F(x)/||F(x)||): F and C on labeled data (p.28)
opt_FC.zero_grad(); L_ce.backward(); opt_FC.step()             # Step 1 update: F and C both descend on L_CE (p.28)
logp = (C(F.normalize(Fenc(u), dim=1)) / T).log_softmax(dim=1) # Step 2: log p(y = k | u) on unlabeled data (p.28)  # slide 밖: log_softmax = 안정한 log
L_ent = -(logp.exp() * logp).sum(dim=1).mean()                 # L_Ent = −Σ_k p log p (p.28)
gF = torch.autograd.grad(L_ent, list(Fenc.parameters()), retain_graph=True); gC = torch.autograd.grad(L_ent, list(C.parameters()))
with torch.no_grad():
    for w, g in zip(Fenc.parameters(), gF): w -= a1 * g        # θ_F ← θ_F − α1 ∇L_Ent: F minimizes entropy (p.28–29)
    for w, g in zip(C.parameters(), gC): w ______ a2 * g       # θ_C ← θ_C + α2 ∇L_Ent: C maximizes entropy (p.28–29)
```

**Answer**: `+=` (gradient **ascent**, no_grad 안에서 parameter를 in-place로 바꿔. 빈칸은 연산자 하나라 답은 `+=`뿐이야. 줄 전체를 `w.add_(a2 * g)`로 써도 같아. **`w = w + a2 * g`는 틀려**: loop 변수 이름만 새 tensor로 바뀌고 parameter는 그대로야. `-=`면 C도 entropy를 줄여서 minimax가 아니야)

**Process (EN)**: This code is one MAL training round: in Step 1 the feature encoder F and the classifier C are trained with cross-entropy on labeled data, and in Step 2 they play a minimax game on the entropy of C's predictions for unlabeled data. F takes a gradient descent step to minimize the entropy, learning compact features that pull similar samples together, while C takes a gradient ascent step to maximize it, producing uncertain predictions that reveal informative regions. The blank is `+=`, the gradient ascent update θ_C ← θ_C + α2∇L_Ent.

**풀이**: MAL은 "Extend VAAL by combining representativeness and uncertainty" (p.23)야. 이 카드는 그중 **uncertainty 쪽 학습**, F와 C의 줄다리기야. D는 AL-13에서 나와.

1. **Step 1** (p.28): labeled data로 F와 C를 평범한 CE로 학습해. 특이한 점은 classifier가 **정규화된 feature** $F(\mathbf x)/\|F(\mathbf x)\|$와 $\mathbf W$의 내적을 temperature $T$로 나눈다는 거야 (그림의 "Normalized" 상자). 즉 cosine 유사도 기반 classifier야.
2. **Step 2** (p.28): unlabeled data에서 C의 예측 entropy $\mathcal L_{Ent}$를 계산해. $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$.
   - **F는 entropy를 줄여** ($-\alpha_1\nabla$): "Learn compact and discriminative feature representations.", "Pull similar samples together." (p.29)
   - **C는 entropy를 키워** ($+\alpha_2\nabla$): "Produce uncertain predictions on unlabeled samples.", "Reveal informative regions." (p.29)
3. **왜 이렇게?** C가 일부러 헷갈려하게 만들어도, F가 잘 모아 둔 sample은 여전히 확신이 남아. 그런데도 entropy가 높게 남는 sample은 "정말 애매한" 영역이야. 그걸 고르는 게 AL-13이야.

- **finite difference 확인**: Step 1 뒤 같은 지점에서 F만 $-\alpha_1\nabla$로 옮기면 unlabeled entropy가 내려가고, C만 $+\alpha_2\nabla$로 옮기면 올라가. C를 `-=`로 쓰면 내려가 (틀린 방향). 15 round 이어 돌려도 값이 발산하지 않았어.
- **설명용 entropy 숫자 (class 3개)**: [0.9, 0.05, 0.05] → 0.39, 균등 [1/3, 1/3, 1/3] → 1.10 (최대 $\log 3$). C는 예측을 균등 쪽으로, F는 한쪽으로 몰린 쪽으로 밀어.
- **헷갈리는 짝**: **F = minimize, C = maximize**야. 바꾼 지문 조심. p.25는 C 카드에 "Maximize prediction entropy on unlabeled samples."라고 적었어.
- **target은 어디서 와?** Step 1은 사람 label `y_l`. Step 2는 **label이 없어.** entropy는 예측 분포만으로 계산돼.
- **누가 update돼?** Step 1: F, C 둘 다 descent. Step 2: F는 descent, C는 ascent. 같은 loss를 놓고 방향만 반대야.
- **다른 빈칸 후보**: `-=`(F 쪽), `normalize`(Step 1의 정규화), `/ T`(temperature), `u`(Step 2는 unlabeled), `y_l`.

> 보충 (슬라이드 밖, 시험 범위 아님): 실제 구현은 gradient를 두 번 따로 구하지 않고, F와 C 사이에 **gradient reversal layer**(backward 때 gradient 부호를 뒤집는 층)를 넣어 한 번의 backward로 처리하기도 해. 같은 "F는 entropy를 줄이고 C는 키운다" 구조가 domain adaptation 방법 MME(Saito et al., ICCV 2019)에도 있어. GAN·robust RL의 min–max와 구도가 같아.

**근거**: p.23 "Extend VAAL by combining representativeness and uncertainty.", "Select samples that are both underrepresented and highly uncertain." p.24 "Feature Encoder F • Learn a shared latent space for labeled and unlabeled data. • Reduce the distribution gap between the two domains." p.25 "Classifier C • Maximize prediction entropy on unlabeled samples. • Identify informative (uncertain) samples." p.28 "Step 1. Supervised Training (1) First F and C are trained on labeled samples by a simple cross entropy loss to achieve good classification results,", $\mathcal L_{CE}=-\mathbb E_{(\mathbf x^l,y)\sim\mathcal X}\sum_{k=1}^K\mathbb 1[k=y]\log\big(\sigma(\frac1T\frac{\mathbf W^\top F(\mathbf x^l)}{\|F(\mathbf x^l)\|})\big)$, "Step 2. Minimax Training on Unlabeled Data (2) When training on the unlabeled examples, MAL relies on a minimax game setup", $\mathcal L_{Ent}=-\sum_{k=1}^K p(y=k|\mathbf u)\log p(y=k|\mathbf u)$, $\theta^*_F,\theta^*_C=\min_F\max_C\mathcal L_{Ent}$, $\theta_F\leftarrow\theta_F-\alpha_1\nabla\mathcal L_{Ent}$, $\theta_C\leftarrow\theta_C+\alpha_2\nabla\mathcal L_{Ent}$. p.29 Roles.

**단순화**:
- `opt_FC`는 F와 C의 parameter를 같이 가진 보통 optimizer야 (예: `torch.optim.SGD(list(Fenc.parameters()) + list(C.parameters()), lr=lr)`). Step 1은 평범한 descent라 optimizer로 쓰고, Step 2는 F와 C의 방향이 달라서 손으로 썼어. 이 줄은 반드시 Step 2 forward **전에** 와야 해. Step 2의 in-place update 뒤로 옮기면 autograd가 RuntimeError를 내.
- `C`는 bias 없는 linear($\mathbf W^\top$)로 뒀어. 슬라이드 식엔 $\mathbf W$만 있어.
- Step 1과 Step 2를 한 batch에서 어떤 순서·비율로 도는지, $\alpha_1,\alpha_2$ 값은 슬라이드에 없어.
- D의 학습(labeled vs unlabeled BCE, 그림의 $\mathcal L_{BCE}$)은 이 카드에서 뺐어. AL-11의 $\mathcal L_D$와 같은 모양이야.
- 슬라이드 cite는 "Ebrahimi et al., 2021"이고 학회 표기가 없어 (arXiv 논문).

---

## L11 2순위: 같은 방법의 "고르는" 단계

> **왜 여기 있어**: 1순위 카드는 점수를 낼 부품을 **학습하는** 코드였어. 실제 active learning round에선 그 부품으로 unlabeled pool에 점수를 매기고 top-K를 사람에게 보내. 이 부분은 L10 AL-1 loop의 `U` 자리에 들어가.

### AL-8. Bayes by Backprop inference — sample T weight sets, measure variability

```python
with torch.no_grad():
    sigma = F.softplus(rho)                                    # learned σ = log(1 + exp(ρ)) (p.7)
    P = torch.stack([(x_u @ (mu + sigma * torch.______(mu))).softmax(dim=1)
                     for _ in range(T)])                       # sample T weight sets -> T stochastic passes: [T, N, K] (p.8)
var = P.var(dim=0).sum(dim=1)                                  # prediction variability -> epistemic uncertainty (p.8)
pick = var.topk(b).indices                                     # most uncertain samples -> query labels
```

**Answer**: `randn_like` (pass마다 **새** ε. accept: `torch.randn(mu.shape)`. `zeros_like`나 $\epsilon$을 빼고 `mu`만 쓰면 T번 다 같은 예측이라 variance = 0이야)

**Process (EN)**: This code is the inference step of Bayes by Backprop used for sample selection. For each of T passes it draws a new set of weights w = μ + σ∘ε from the learned distribution and runs a stochastic forward pass, so the T predictions differ more where the model's weights are uncertain; the variability of the predictions measures epistemic uncertainty, and the most uncertain unlabeled samples are queried. The blank is `randn_like`, which draws a fresh ε for every pass; using only the mean weight μ would make all passes identical.

**풀이**: p.8의 세 줄이 그대로 코드야. "Sample multiple weight sets from the learned distribution." → "Perform multiple stochastic forward passes." → "Measure epistemic uncertainty from prediction variability."

- **L10 MC Dropout(AL-4)와 같은 모양이야.** `P`가 `[T, N, K]`로 나오는 것까지 같아. 차이는 **무엇을 뽑나**야 (p.9):

| | MC Dropout (L10 AL-4) | Bayes by Backprop (AL-8) |
|---|---|---|
| 매 pass 뽑는 것 | dropout mask | network weight |
| 베이즈 관점 | Approximate Bayesian inference | Explicit Bayesian neural network |
| 비용 | Simple and efficient | More principled but computationally expensive |
| 실패 함정 | `eval()`이면 T번 같음 | ε을 안 뽑고 `mu`만 쓰면 T번 같음 |

- **확인**: numpy 미러에서 새 ε을 뽑으면 variance > 0, 평균 weight만 쓰면 variance = 0(오차 범위)이었어. 같은 `P`로 BALD를 계산해도 모든 sample에서 0 이상이었어.
- **왜 비싸?** 슬라이드는 "More principled but computationally expensive"(p.9)까지만 말해.

> 보충 (슬라이드 밖, 시험 범위 아님): parameter가 weight마다 $\mu,\rho$ 두 개라 **두 배**고, 학습 때도 매 step weight를 뽑아야 해. MC Dropout은 보통 network에 dropout만 켜면 돼.

- **누가 update돼?** 아무것도 (`no_grad`). 고른 sample이 label 받은 뒤 AL-7로 다시 학습해.
- **다른 빈칸 후보**: `var`(variability), `T`, `softplus`, `dim=0`(T 축).

> 보충 (슬라이드 밖, 시험 범위 아님): 점수로 variance 대신 L10의 BALD($H(\bar p)-\frac1T\sum_t H(p_t)$)를 넣어도 돼. 슬라이드 p.8은 "prediction variability"까지만 말해.

**근거**: p.8 "Inference • Sample multiple weight sets from the learned distribution. • Perform multiple stochastic forward passes. • Measure epistemic uncertainty from prediction variability." p.7 6단계 "Uncertainty is measured by sampling different model weights during inference." p.9 표 + "Bayes by Backprop explicitly models uncertainty in network parameters, leading to more principled uncertainty estimation than MC Dropout."

**단순화**: layer 하나(`x_u @ w`)로 줄였어. 점수를 class별 variance의 합으로 둔 건 카드의 선택이야 (슬라이드엔 점수 식이 없어).

### AL-10. Learning Loss for Active Learning — query top-K by predicted loss

```python
model.eval(); loss_net.eval()                                  # selection: BN/dropout off (no_grad alone does not do this)
with torch.no_grad():                                          # x_u = X[unlabeled], same order as the index tensor
    logits, feats = model(x_u, return_features=True)           # target prediction + intermediate features of the backbone (p.11)
    l_hat = loss_net(______).squeeze(1)                        # loss prediction module: predicted loss, no label needed (p.11)
pick = unlabeled[l_hat.topk(K).indices]                        # human oracles annotate top-K data points (p.14)
labeled = torch.cat([labeled, pick])                           # labeled training set grows (p.14)
unlabeled = unlabeled[~torch.isin(unlabeled, pick)]
```

**Answer**: `feats` (backbone의 **중간 feature**. `x_u`(입력 image)를 넣으면 틀려: p.11 "Input: intermediate features from the backbone")

**Process (EN)**: This code is the selection step of Learning Loss for Active Learning. The target model runs once on the unlabeled pool, and its lightweight loss prediction module takes the backbone's intermediate features and predicts each sample's training loss without any label; the K samples with the highest predicted loss, the ones likely difficult for the current model, are annotated by human oracles and added to the labeled training set. The blank is `feats`, the intermediate features that the loss prediction module uses as input.

**풀이**: p.14 그림 그대로야. Unlabeled pool → model + module → Predicted losses → "Human oracles annotate top-K data points" → Labeled training set.

- **왜 예측 loss가 큰 걸 골라?** "High predicted loss → the sample is likely difficult for the current model." / "Hard samples are expected to provide larger model improvements." (p.10). hedge("likely", "expected")가 있어. 단정으로 바꾸지 마.
- **L10과 차이**: L10의 LC·Margin·Entropy·BALD는 사람이 정한 식(hand-crafted)이야. 여기선 **점수를 내는 함수 자체를 학습해.** L10 p.23 "Can we learn the acquisition function directly using deep neural networks?"에 대한 답 중 하나야. p.15 "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."
- **세 task에서 다 돼**: loss만 예측하니까 task마다 점수 식을 새로 만들 필요가 없어. p.15 그래프가 세 task(CIFAR-10 classification, PASCAL VOC detection, MPII human pose)에서 다 되는 걸 보여줘 (슬라이드가 'task-agnostic'이라고 쓴 건 아님).
- **`eval()` vs `no_grad`**: `no_grad`는 gradient만 꺼. BN·dropout을 끄는 건 `eval()`이야. 고를 땐 점수가 흔들리면 안 되니까 둘 다 써. (L10 AL-4 MC Dropout은 일부러 `train()`으로 dropout을 켰어. 반대 경우야.)
- **비용**: module이 lightweight라 forward 한 번에 점수가 나와. committee나 T번 반복이 없어.
- **누가 update돼?** 이 코드에선 아무것도. 다음 round에 커진 labeled set으로 target model과 module을 같이 다시 학습해 (AL-9).
- **다른 빈칸 후보**: `K`(top-K), `l_hat`(점수), `no_grad`.

**근거**: p.10 "Query labels for samples with the highest predicted loss." p.11 "Add a lightweight Loss Prediction Network.", "Input: intermediate features from the backbone.", "Output: predicted training loss", 그림 "(a) A model with a loss prediction module" (Input → Model → Target prediction / Loss prediction module → Loss prediction). p.14 그림. p.15 "Consistently outperforms random sampling.", "Achieves better performance than entropy-based uncertainty sampling.", "Also surpasses core-set selection across multiple vision tasks.", "Learning to predict loss leads to better sample selection than hand-crafted acquisition functions."

**단순화**: `return_features=True`는 설명용 인터페이스야. module 안 구조(층마다 GAP → FC → ReLU 후 concat, 원 논문)는 슬라이드 밖이라 `loss_net`으로 감쌌어.

### AL-13. MAL selection — D score close to 0 and high entropy

```python
Fenc.eval(); C.eval(); D.eval()                                # no BN/dropout noise in the scores
with torch.no_grad():
    f = F.normalize(Fenc(x_u), dim=1)                          # shared latent features (p.24)
    d = D(f).squeeze(1)                                        # D score (labeled = 1 convention, assumed): near 0 = unfamiliar (p.30)
    ent = H((C(f) / temp).softmax(dim=1))                      # entropy from C (temp = T of p.28): high = not confident yet (p.30)
cand = d.topk(2 * b, largest=______).indices                   # diversity: D score closer to 0 first (p.30)  # slide 밖: 2b 후보
pick = cand[ent[cand].topk(b).indices]                         # uncertainty: highest entropy among them (p.27, 30)
```

**Answer**: `False` (작은 D score부터. accept: `d.argsort()[:2 * b]`. `True`면 이미 본 data와 비슷한 sample을 골라)

**Process (EN)**: This code is MAL's sample selection, which uses both criteria. The discriminator score tells how similar a sample is to previously seen examples, so samples with a score closer to 0 are unfamiliar and underrepresented; the classifier's entropy tells how uncertain the prediction is. The code keeps the samples with the lowest D scores and, among them, queries those with the highest entropy, giving representative and informative samples (this two-stage filter is an assumption, not on slides: the slides only say that MAL uses both a D score close to 0 and a high entropy). The blank is `False`, because a D score closer to 0 is better for selecting unfamiliar data points.

**풀이**: p.27 "Query samples that are • High entropy (uncertain) • Likely unlabeled / underrepresented → Representative + Informative Samples".

- **두 점수의 방향** (p.30):
  - Diversity: D score가 **0에 가까울수록** 골라 ("A score closer to 0 is better to select unfamiliar data points").
  - Uncertainty: entropy가 **높을수록** 골라 ("A higher entropy score indicates that the model cannot make a confident prediction yet").
  - 하나는 작은 쪽, 하나는 큰 쪽이야. L10 Margin(작은 쪽)과 같은 방향 함정이야.
- **VAAL과 차이**: VAAL(AL-11)은 D score 하나만 봐. MAL은 D score + C의 entropy를 같이 봐. p.31 "Combining uncertainty and representativeness is more effective than using either criterion alone."
- **확인**: numpy 미러에서 고른 b개가 전부 D score 하위 2b 안에 있고, 그 후보 중 entropy가 가장 높은 b개인 걸 확인했어.
- **누가 update돼?** 아무것도. label을 받은 뒤 AL-12 Step 1·2를 다시 돌려.
- **다른 빈칸 후보**: `ent`(둘째 기준), `topk(b)`(entropy는 큰 쪽), `D`, `C`.

**근거**: p.26 "Discriminator D • Distinguish labeled from unlabeled features. • Measure sample representativeness." p.27 Sample Selection. p.30 "Sampling strategy in MAL considers both diversity and uncertainty: Diversity: the score of D indicates how similar a sample is to previously seen examples. A score closer to 0 is better to select unfamiliar data points. Uncertainty: use the entropy obtained by C. A higher entropy score indicates that the model cannot make a confident prediction yet." p.31 "MAL consistently achieves the best accuracy across all labeling budgets.", "Largest improvements are observed in the low-label regime (5–10%)."

**단순화**: **두 점수를 어떻게 합치는지는 슬라이드에 없어.** 카드는 "D score로 후보 2b개 → 그중 entropy top-b"인 2단계로 썼어 (`2 * b`는 설명용 숫자). 원 논문의 정확한 결합 방식은 따로 확인 안 했어. 시험엔 "D score near 0 **and** high entropy"까지만 쓰면 돼.

---

## L11 방법 간 비교

### 점수는 어디서 오나

| 카드 | 점수 | 무엇을 학습해서 점수를 내나 | 고르는 쪽 | label 없이 계산? |
|---|---|---|---|---|
| L10 AL-2 Entropy (L10 p.13) | $H(P(y\|x))$ | 없음 (hand-crafted 식) | 큰 값 | ✔ |
| L10 AL-4 MC Dropout + BALD | 평균의 entropy − entropy의 평균 | dropout mask로 흉내 낸 ensemble | 큰 값 | ✔ |
| AL-8 BBB (p.8) | T개 예측의 variability | **weight 분포** $(\mu,\rho)$ | 큰 값 | ✔ |
| AL-10 Learning Loss (p.10, 14) | 예측 loss $\hat l$ | **loss prediction module** | 큰 값 (top-K) | ✔ |
| AL-11 VAAL (p.19) | $D(z)$ = labeled일 확률 | **β-VAE + discriminator** | **작은 값** | ✔ |
| AL-13 MAL (p.30) | $D$ score + C의 entropy | **F · C (minimax) · D** | D는 **작은 값**, entropy는 큰 값 | ✔ |

### p.32 Design Principles로 보면 (매핑은 슬라이드가 아니라 정리)

| 원칙 (p.32) | 질문 | L11 방법 |
|---|---|---|
| Uncertainty | "Which samples is the model least confident about?" | BBB (AL-7–8), MAL의 entropy (AL-12–13) |
| Representativeness | "Which samples best cover the unlabeled distribution?" | VAAL (AL-11), MAL의 D (AL-13) |
| Learning Impact | "Which samples will improve the model the most?" | Learning Loss (AL-9–10) ← p.10 "Hard samples are expected to provide larger model improvements" |

p.32 Takeaway: "Modern active learning combines multiple acquisition criteria rather than relying on a single heuristic."

### target은 어디서 오고, 누가 update되나

| 카드 | 학습 target | gradient 방향 |
|---|---|---|
| AL-7 BBB | labeled data의 label (likelihood) + prior | $\mu,\rho$ descent on $f$ |
| AL-9 Loss prediction | target model이 낸 **실제 loss의 순서** | module descent on ranking loss (target model도 같이 학습) |
| AL-11 VAAL | D: **어느 set에서 왔나** (labeled 1 / unlabeled 0) | D는 $\mathcal L_D$ descent, VAE는 D를 속이는 쪽으로 descent |
| AL-12 MAL | Step 1: label / Step 2: **없음** (entropy) | F descent, **C ascent** |
| AL-8 · 10 · 13 | 없음 (고르기만) | 없음 |

L06–L07 pseudo label과 다른 점은 L10과 같아: 새 class label은 **사람이** 줘. L11 방법들이 학습하는 건 "어느 sample에 label을 달지"를 정하는 **부품**이야.

---

## L11 함정 Top 8

1. **MC Dropout = dropout mask를 뽑아, BBB = network weight를 뽑아** (p.9). MC Dropout은 "Approximate Bayesian inference · Simple and efficient", BBB는 "Explicit Bayesian neural network · More principled but computationally expensive"야. 둘을 바꾼 지문 조심.
2. **$\sigma=\log(1+\exp\rho)$는 "To ensure non-negativity"** (p.7). 학습하는 건 $\rho$야 ($\theta=(\mu,\rho)$, p.7). p.5는 $\theta=(\mu,\sigma)$로 적었어.
3. **BBB의 KL은 $q(w|\theta)$와 true posterior $p(w|\mathcal D)$ 사이야** (p.6). 전개하면 KL[q‖**prior** $p(w)$] − E[log likelihood]가 돼. prior ↔ posterior 바꾸기 조심.
4. **Loss prediction은 loss 값을 맞히지 않아.** "Direct regression with MSE is unstable" 때문에 pair로 "Predict which sample is harder, not the exact loss value" (p.12–13). target loss의 scale이 바뀌어도 ranking loss는 그대로야.
5. **Loss prediction module의 입력은 backbone의 intermediate features야** (p.11). 입력 image가 아니야. 그리고 "lightweight"야.
6. **VAAL은 task uncertainty가 아니라 data distribution을 배워** (p.16). D가 **unlabeled로 분류한** sample(= D score 낮은 쪽)을 골라 (p.19). "Does not rely on prediction confidence or calibrated probabilities" (p.22).
7. **MAL: F는 entropy를 minimize, C는 maximize** (p.29). update는 $\theta_F-\alpha_1\nabla$, $\theta_C+\alpha_2\nabla$ (p.28). 고를 땐 **D score가 0에 가깝고 entropy가 높은** sample (p.30).
8. **hedge는 원문 그대로**: VAAL은 "can be more effective than uncertainty-based sampling, **especially in the early stages**" (p.22), "Particularly effective when the labeling budget is small" (p.21). Loss prediction은 "**likely** difficult", "**expected** to provide larger model improvements" (p.10). MAL의 "Largest improvements … low-label regime (5–10%)" (p.31)는 "작은 budget에서만 좋다"는 뜻이 아니야 ("consistently achieves the best accuracy across all labeling budgets").


---

## L12 Masked Autoencoders — 한눈에 보기

> **L12 스캔 결과**: 43p 전수 스캔에서 **Algorithm·코드 박스 0개, 수식도 0개**야. 슬라이드가 거의 그림·표고, p.32 per-patch normalization도 "minus mean, divide by std"라고 말로만 적혀 있어. 단계 설명은 p.9–12 네 장("Random masking" → "Encode visible patches" → "Add mask tokens" → "Reconstruct")과 p.25–26(encoder-decoder, downstream)이야.
> **고른 기준**: 이 강의는 방법이 **MAE 하나**야. 그래서 1순위는 MAE pipeline을 **단계마다 하나씩** 잘랐어: MAE-1 masking · MAE-2 encoder · MAE-3 decoder · MAE-4 loss · MAE-5 downstream. 2순위 MAE-6은 MAE가 **버린** 설계(encoder에 [M]을 넣는 BERT 방식, p.24, 31)야. 둘을 나란히 보면 "MAE의 encoder는 왜 보이는 patch만 보나"가 코드 한 줄 차이로 보여.
> **근거 표시**: 슬라이드엔 코드도 식도 없어. 카드 줄은 슬라이드 pipeline 문장(p.9–12, 21, 25–26, 28, 31–32)을 옮긴 거야. 슬라이드에 없는 구현은 줄 끝에 `논문 보충`이라고 적었어 (He et al., CVPR 2022 Sec. 3 기준: MSE loss, **masked patch에서만** loss, shuffle → keep → unshuffle로 무작위 masking, 공유되는 학습 mask token 하나, decoder의 positional embedding). class token, positional embedding 모양, 층 수 같은 나머지 구현은 뺐어 (시험 범위 아님).
> **검증**: 이 PC(Linux)에선 torch 2.13이 떠. `exam/_tools/test_cards_L12.py`가 **이 파일에서 MAE 카드 코드 블록을 그대로 뽑아** 빈칸에 정답을 넣고 dummy tensor로 실행해. 단계를 이어 붙인 chain(patchify → MAE-1 → 2 → 3 → 4 → backward → 60 step 학습 → MAE-5)도 돌려. 결과는 맨 아래 "검증 결과"에 적었어.

**L12 용어 먼저**

- **patch / patchify**: 사진을 겹치지 않는 작은 정사각형(예: 16×16 pixel)으로 자르는 거야. patch 하나를 한 줄로 펴면 길이 $p\cdot p\cdot 3$인 vector가 돼. ViT는 patch 하나를 **token** 하나로 써 ("Non-overlapping tokenization", p.21).
- **FLOPs (floating point operations)**: 모델이 한 번 계산하는 데 드는 연산량이야. p.31 표는 MAE(encoder에 [M] 없음)를 1×로 두고, [M]을 encoder에 넣은 쪽을 3.3×로 비교해.
- **token**: Transformer가 다루는 입력 단위야. NLP에선 단어 조각, ViT에선 patch 하나를 linear projection한 vector야. 코드의 `(N, L, D)` = 사진 N장, 사진당 token L개, token 길이 D.
- **positional embedding**: token에 더하는 "위치 정보" vector야. Transformer는 token 순서를 모르니까 "이 token은 왼쪽 위 patch야"를 더해서 알려 줘 (p.21 ViT 그림의 "Patch + Position Embedding").
- **mask token [M]**: 지운 자리에 넣는 **학습되는 vector 하나**야. 지운 자리 전부가 같은 vector를 나눠 써 (논문 보충). 자리끼리는 positional embedding으로만 구분돼.
- **mask ratio**: patch 중 지우는 비율이야. BERT는 15%, MAE는 75% (p.23).
- **ids_shuffle / ids_restore**: patch 순서를 무작위로 섞는 순열과, 그걸 원래대로 되돌리는 역순열이야. `ids_restore = argsort(ids_shuffle)` (구현 용어, 슬라이드 밖).
- **linear probing ("lin") / fine-tuning ("ft")**: pre-train한 encoder를 평가하는 두 방법이야 (p.28). lin = encoder를 **얼리고(frozen)** 위에 linear classifier 하나만 학습해. ft = MAE weight로 시작해서 encoder까지 **전부(end-to-end)** 학습해.

| 카드 | 단계 (p.N) | 우선순위 | 꼭 기억할 핵심 줄 | 빈칸 | core idea 한 줄 |
|---|---|---|---|---|---|
| MAE-1 | Random masking (p.9, 23) | **1** | `len_keep = int(L * (1 - mask_ratio))`, `mask_ratio=0.75` | `0.75` | patch 75%를 무작위로 지우고 25%만 남겨. 지운 patch 자체가 target이 돼 |
| MAE-2 | Encode visible patches (p.10, 25) | **1** | `latent = encoder(x_vis)` | `x_vis` | 큰 encoder는 **보이는 patch만** 봐. mask token은 encoder에 안 들어가 |
| MAE-3 | Add mask tokens → Reconstruct (p.11–12, 25) | **1** | `cat([z, mask_token…])` → `gather(…, ids_restore)` → `+ dec_pos_embed` | `ids_restore` | 작은 decoder가 [M]을 원래 자리에 끼워 넣고 **모든** patch의 pixel을 예측해 |
| MAE-4 | Loss (p.12, 32) | **1** | `(loss * mask).sum() / mask.sum()` | `mask` | target은 원본 pixel(patch마다 정규화), MSE는 **지운 patch에서만** |
| MAE-5 | Downstream: encoder only (p.26, 28) | **1** | `with torch.no_grad(): feat = encoder(x)` (x = 전체 patch) | `no_grad` | decoder는 버리고, 안 가린 **전체** sequence를 encoder에 넣어. lin은 encoder를 얼려 |
| MAE-6 | BERT-style: [M] in the encoder (p.24, 31) | 2 | `torch.where(mask, mask_token, x)` → `encoder(L개 전부)` | `mask_token` | MAE가 버린 설계. FLOPs 3.3×, lin 73.5 → 59.6 (p.31) |

모든 카드에서 쓰는 helper야 (빈칸 아님):

```python
import torch, torch.nn as nn, torch.nn.functional as F

def patchify(imgs, p=16):                    # (N, 3, H, W) -> (N, L, p*p*3); 224px with p = 16 -> L = 14*14 = 196
    N, C, H, W = imgs.shape
    x = imgs.reshape(N, C, H // p, p, W // p, p)
    return torch.einsum('nchpwq->nhwpqc', x).reshape(N, (H // p) * (W // p), p * p * C)
```

**전체 흐름 (카드 순서대로, 코드 없이)**

1. **patchify + embed** (MAE-2 앞 두 줄): 사진 → patch L개 → token L개 + positional embedding.
2. **random masking** (MAE-1): token 75%를 지우고 25%(`x_vis`)만 남겨. 지운 자리는 `mask = 1`, 되돌릴 지도는 `ids_restore`.
3. **encoder** (MAE-2): 큰 ViT encoder가 `x_vis`만 처리해.
4. **decoder** (MAE-3): projection → [M] 붙이기 → `ids_restore`로 원래 순서 → decoder positional embedding → 작은 decoder → 모든 patch의 pixel 예측.
5. **loss** (MAE-4): 원본 patch(per-patch 정규화)와 MSE, **mask = 1인 patch만** 평균 → backward로 encoder · projection · [M] · decoder가 같이 update돼.
6. **pre-training이 끝나면** (MAE-5): decoder · projection · [M]은 버리고, encoder에 **안 가린 전체 patch**를 넣어 feature를 써 (lin 또는 ft).

> target을 만드는 쪽 = **입력 사진 자체** (지운 patch의 원본 pixel). gradient를 받는 쪽 = encoder · projection · mask token · decoder. 사람 label은 MAE-5(downstream)에서 처음 나와.

---

## L12 1순위: 계열 대표 방법 (MAE pipeline 단계별)

### MAE-1. Random masking — shuffle, keep the first 25%, remember how to unshuffle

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

**Answer**: `0.75` (accept: `0.75`–`0.8`, "75%". p.23 "MAE: a high ratio of 75% - 80% is about optima", p.25 "high mask ratio (75%)". **틀림**: `0.15` = BERT의 비율이야, p.23 "BERT: 15% is enough to create a challenging task")

**Process (EN)**: This code implements the first step of MAE, random masking. The image has already been cut into L patch tokens; each image gets a new random permutation, the first 25% of the shuffled patches are kept as visible tokens and the other 75% are removed, and the removed patches later become the reconstruction target, so no human label is needed. The blank is `0.75`, the mask ratio: MAE masks a much higher ratio than BERT's 15% to keep the task challenging for images (p.23: BERT needs only 15%, MAE uses about 75–80%), and the design is very efficient when the encoder runs only on the visible tokens and is coupled with this high mask ratio (p.25).

**풀이**: 사진을 patch 196개로 자른 뒤, 그중 147개를 지우고 49개만 남기는 단계야 (p.9 "Random masking"). 슬라이드 p.13–15 "MAE Reconstruction Example"은 같은 종류의 masking인데 비율이 **80%**야 (p.13 "Masked input: 80%"). 75%는 p.23·25의 숫자야.

1. **왜 75%나?** p.23은 두 줄로 대비해: BERT는 "15% is enough to create a challenging task", MAE는 "a high ratio of 75% - 80% is about optima". (해석) 사진은 옆 patch끼리 많이 비슷해서, 조금만 가리면 옆 patch를 베끼는 것만으로 풀려. 많이 가려야 "이 물체가 뭔지"를 알아야 풀 수 있는 문제가 돼. p.30 그래프에서 lin은 10%일 때 54.6, 75%일 때 73.5(최고)야. ft는 60%가 최고(85.0)고 75%는 84.9야. 그래서 원문이 "**about** optima"야.
2. **argsort 트릭**: 무작위 숫자(noise)를 patch마다 하나씩 뽑고 작은 순서로 줄 세우면, 그 순서가 **무작위 순열**이 돼. 앞쪽 `len_keep`개만 남기면 "무작위로 25% 고르기"가 끝나. 매 step, 사진마다 새로 뽑아서 같은 사진도 매번 다른 문제가 돼.
3. **ids_restore**: 순열의 역순열이야. `ids_restore[i]` = "원래 patch i가 섞인 줄에서 몇 번째에 있나". MAE-3에서 decoder 입력을 원래 순서로 되돌릴 때 써.
4. **mask의 0/1**: **0 = 남김(visible), 1 = 지움(masked)**이야. 섞인 순서로 `[0…0, 1…1]`을 만든 다음 `ids_restore`로 원래 순서로 돌려놔. MAE-4에서 `loss * mask`가 "지운 patch만"이 되는 이유야. 0/1을 거꾸로 읽는 게 코드 함정이야.

- **설명용 숫자 (직접 계산, test에서도 확인)**: patch 4개, noise = [0.7, 0.1, 0.9, 0.3], 25% 남기기(`len_keep = 1`).
  - `ids_shuffle = argsort(noise) = [1, 3, 0, 2]` → 남는 건 patch 1 하나.
  - `ids_restore = argsort([1, 3, 0, 2]) = [2, 0, 3, 1]` (0부터 세서 patch 0은 섞인 줄의 2번 자리, patch 1은 0번 자리 …).
  - 섞인 순서의 mask `[0, 1, 1, 1]`을 `ids_restore`로 모으면 `[1, 0, 1, 1]` → patch 1만 visible. 맞아.
- **target은 어디서 와?** 아직 안 써. 지운 patch 147개의 **원본 pixel**이 MAE-4에서 target이 돼. 사람 label은 없어.
- **누가 update돼?** 없어. masking엔 학습하는 parameter가 없어.
- **다른 빈칸 후보**: `1 - mask_ratio`(남기는 비율), `argsort`(`ids_restore` 줄), `0`(`mask[:, :len_keep] = 0`), `ids_restore`(마지막 `gather`).

> 보충 (RL 연결, 시험 범위 아님): image observation으로 RL을 할 때 encoder에 reconstruction auxiliary loss를 붙여 표현을 배우게 하는 방법들이 있어. 매 step 다른 부분을 가리는 건 "같은 observation에서 매번 다른 문제를 만든다"는 점에서 data augmentation과 비슷한 효과야.

**근거**: p.9 "Random masking". p.23 "BERT: 15% is enough to create a challenging task", "MAE: a high ratio of 75% - 80% is about optima" ← 'optima' 원문 그대로 (optimum 뜻으로 보임). p.25 "Very efficient when coupled with high mask ratio (75%)". p.30 masking ratio 그래프. p.31 "Pre-train sees 25% of the images only".

**단순화**:
- 슬라이드 코드가 아니라 p.9의 단계 이름을 옮긴 거야. shuffle → keep → unshuffle 구현은 논문 공식 코드 방식이야 (논문 보충).
- `device` 인자, class token은 뺐어. 공식 구현은 class token을 따로 붙여 (시험 범위 아님).

### MAE-2. Encode visible patches — the big encoder never sees a mask token

```python
x = patch_embed(patchify(imgs))                      # (N, L, D): each 16x16 patch -> one token by a linear projection (p.21)
x = x + pos_embed                                    # add position BEFORE masking: a visible token still knows where it was (p.21)  # 논문 보충: order
x_vis, mask, ids_restore = random_masking(x, 0.75)   # MAE-1: keep 25% -> (N, L/4, D) (p.9)
latent = encoder(______)                             # large ViT encoder on the visible tokens only (p.10, p.25)
```

**Answer**: `x_vis` (accept: `x_visible`, "the visible tokens only". **틀림**: `x` = 안 가린 전체 L개, 이건 downstream 때 입력이야(MAE-5, p.26). [M]을 끼운 전체 sequence = BERT 방식이야(MAE-6, p.31))

**Process (EN)**: This code implements "Encode visible patches". Each patch is linearly projected to a token and gets its positional embedding, then 75% of the tokens are removed and only the 25% visible tokens go through the large ViT encoder; no mask tokens enter the encoder. The blank is `x_vis`: running the large encoder on only a quarter of the tokens makes pre-training much cheaper (1× vs 3.3× FLOPs with [M] in the encoder, p.31), and the encoder never sees mask tokens that will not exist at evaluation.

**풀이**: p.25의 MAE 첫 줄 "**Large encoder on visible tokens**"가 이 카드야. 기본 encoder는 ViT-Large: "Encoder has 24-blocks, 1024-dimensional" (p.28–29).

1. **patch → token**: `patchify`가 사진을 16×16 patch로 자르고, `patch_embed`(linear layer 하나)가 patch마다 길이 D vector 하나로 바꿔. ViT의 "Linear Projection of Flattened Patches"(p.21 그림)야.
2. **position은 지우기 전에** (논문 보충: p.21은 ViT의 "Patch + Position Embedding"까지만 보여 주고, masking과의 순서는 슬라이드에 없어): 지우고 나면 남은 49개가 원래 몇 번 patch였는지 정보가 없어져. 미리 더해 두면 각 token이 자기 자리를 들고 다녀.
3. **encoder는 49개만**: Transformer의 self-attention 계산은 token 수의 제곱에 비례해 (기초 지식). token이 196 → 49로 1/4이 되면 attention은 약 1/16이야. p.31 표에선 [M]을 encoder에 넣는 쪽이 FLOPs **3.3×**, 안 넣는 MAE가 **1×**야.
4. **왜 [M]을 encoder에 안 넣나**: p.31 "Big domain gap for linear probing". downstream에선 [M]이 하나도 없는 사진이 들어와 (p.26 "full-sequence input"). pre-train 때 encoder가 [M]에 맞춰져 있으면 평가 때 입력 모양이 달라져. 결과: lin 59.6(w/ [M]) vs **73.5**(w/o [M]), ft 84.2 vs **84.9** (p.31).

- **test에서 확인한 것**: 같은 noise로 masking할 때, **지운 patch의 pixel을 아무리 바꿔도 `latent`가 똑같아**. encoder가 지운 patch를 정말 안 본다는 뜻이야. 보이는 patch를 바꾸면 `latent`가 바뀌어.
- **target은 어디서 와?** 아직 없어 (MAE-4).
- **누가 update돼?** `patch_embed`와 `encoder`. MAE-4의 loss에서 gradient가 여기까지 와.
- **다른 빈칸 후보**: `pos_embed`(지우기 **전에** 더하는 것), `0.75`, `patch_embed`.

> 보충 (VLA 연결, 시험 범위 아님): VLA의 ViT vision encoder도 똑같이 patch token을 받아. MAE로 pre-train한 ViT를 로봇 제어의 visual encoder로 쓴 연구도 있어 (예: Masked Visual Pre-training for Motor Control, 2022).

**근거**: p.10 "Encode visible patches" (그림: input → visible patch만 encoder로). p.21 ViT 그림 "Patch + Position Embedding", "Linear Projection of Flattened Patches", "Non-overlapping tokenization", "Easier for masked auto-encoding". p.25 "Large encoder on visible tokens". p.29 "Encoder has 24-blocks, 1024-dimensional". p.31 "Encoder w/[M] is default in BERT", "Big domain gap for linear probing", 표 (encoder w/ [M] 84.2 / 59.6 / 3.3×, encoder w/o [M] 84.9 / 73.5 / 1×).

**단순화**: `encoder`는 Transformer block 묶음 하나로 뒀어. positional embedding의 모양(공식 구현은 고정된 sin-cos)과 class token은 뺐어 (시험 범위 아님).

### MAE-3. Add mask tokens → Reconstruct — a small decoder on all tokens

```python
z = proj(latent)                                                 # projection layer: encoder width (1024) -> decoder width (512) (p.25, 28–29)
N, n_vis, C = z.shape; L = ids_restore.shape[1]
z = torch.cat([z, mask_token.expand(N, L - n_vis, C)], dim=1)   # add ONE shared learnable [M] per removed patch (p.11)  # 논문 보충: shared
z = torch.gather(z, 1, ______.unsqueeze(-1).expand(-1, -1, C))  # unshuffle: every token goes back to its original patch position
z = z + dec_pos_embed                                            # position on ALL tokens: each [M] knows which patch to fill  # 논문 보충
pred = head(decoder(z))                                          # small decoder on all L tokens -> p*p*3 pixels per patch (p.12, 25)
```

**Answer**: `ids_restore` (accept: "the inverse permutation", `torch.argsort(ids_shuffle, dim=1)`. **틀림**: `ids_shuffle` = 섞는 방향이라 순서가 한 번 더 꼬여. `mask` = 0/1 값이라 index가 아니야)

**Process (EN)**: This code implements "Add mask tokens" and "Reconstruct". The encoded visible tokens are projected to the smaller decoder width, one shared learnable mask token is appended for every removed patch, the sequence is unshuffled back to the original patch order with `ids_restore`, and positional embeddings tell each mask token which patch it stands for. The small decoder then predicts the pixels of every patch; the blank `ids_restore` is the inverse permutation saved during random masking.

> 공유되는 mask token 하나, decoder positional embedding은 슬라이드 밖이야 (논문 보충). 슬라이드는 p.11 "Add mask tokens" 그림까지만 보여 줘.

**풀이**: p.11 "Add mask tokens" → p.12 "Reconstruct"야. p.25의 나머지 두 줄 "**Small decoder on all tokens**", "**Projection layer to connect the two**"가 여기 다 있어.

1. **projection layer** (p.25): encoder 출력은 1024-dim, decoder는 512-dim이라 (p.28 "512-dim decoder", p.29) linear layer 하나로 폭을 맞춰.
2. **mask token은 하나뿐**: `mask_token`의 모양은 `(1, 1, C)`야. 지운 자리 147개가 **같은 vector**를 복사해서 써 (논문 보충). 고정값이 아니라 학습되는 parameter라 loss에서 gradient를 받아 (test 확인).
3. **unshuffle**: `cat` 직후 순서는 `[visible 49개(섞인 순서), [M] 147개]`야. `ids_restore`로 모으면 patch 0, 1, 2, … 원래 순서가 돼.
   - MAE-1 예시로 보면: `ids_restore = [2, 0, 3, 1]`, `cat` 결과 = `[v(patch 1), M, M, M]` → 모으면 `[M, v(patch 1), M, M]`. patch 1이 1번 자리로 돌아왔어.
4. **decoder positional embedding**: [M]은 전부 같은 vector라, 위치 정보가 없으면 decoder가 "어느 patch를 채우라는 건지" 몰라. test에서 `dec_pos_embed`를 빼 보면 **지운 자리들의 예측이 전부 똑같이** 나와 (Transformer는 같은 입력 token엔 같은 출력을 내니까). 더하면 자리마다 달라져.
5. **decoder는 작아**: 기본 8 blocks · 512-dim (p.29 표의 회색 칸). token 하나당 계산은 encoder의 10% 미만이야 (논문 보충). 출력 `pred`의 모양은 `(N, L, p·p·3)`: **모든** patch의 pixel이야. 그래도 loss는 지운 patch에서만 걸어 (MAE-4).
6. **pre-training 전용**: "After MAE pre-training, just throw away the decoder" (p.26). projection · [M] · decoder · head는 전부 복원용 도구야.

- **target은 어디서 와?** 이 카드엔 없어. `pred`를 MAE-4에서 원본 pixel과 비교해.
- **누가 update돼?** `proj` · `mask_token` · `decoder` · `head` (그리고 gradient가 이어져서 앞의 encoder도).
- **다른 빈칸 후보**: `mask_token`(p.11 "Add mask tokens"의 그 token), `dec_pos_embed`, `proj`(p.25 projection layer), `L - n_vis`(붙일 [M] 개수).

**근거**: p.11 "Add mask tokens" (그림: 파랑 visible token 사이에 회색 [M]이 원래 자리에 들어감). p.12 "Reconstruct" (decoder → 빨강 출력 → target). p.25 "Small decoder on all tokens", "Projection layer to connect the two". p.26 "After MAE pre-training, just throw away the decoder". p.28 "512-dim decoder". p.29 decoder depth · width 표 (8 blocks · 512-dim가 기본).

**단순화**: `decoder`는 Transformer block 묶음, `head`는 linear 하나(token → patch pixel)야. class token은 뺐어.

### MAE-4. Loss — per-patch normalized pixels, MSE on the masked patches only

```python
target = patchify(imgs)                                 # the ORIGINAL pixels of each patch are the target (p.12 "target")
mean = target.mean(dim=-1, keepdim=True)
var = target.var(dim=-1, keepdim=True)
target = (target - mean) / (var + 1e-6) ** 0.5          # "per-patch -- minus mean, divide by std" (p.32)
loss = ((pred - target) ** 2).mean(dim=-1)              # MSE per patch -> (N, L)  # 논문 보충
loss = (loss * ______).sum() / mask.sum()               # average over the MASKED patches only (mask = 1)  # 논문 보충
```

**Answer**: `mask` (accept: "mask (1 = removed)". **틀림**: `(1 - mask)` = 보이는 patch에서만 loss를 걸어서 입력에 이미 있는 걸 베끼는 문제가 되고, 분모 `mask.sum()`(지운 patch 수)과도 안 맞아서 scale까지 틀어져. 빈칸을 빼고 전체 평균을 내도 MAE 설정이 아니야)

**Process (EN)**: This code computes the MAE loss. The target comes from the input image itself: the original pixels of each patch, normalized per patch by subtracting the patch mean and dividing by its standard deviation (p.32). The mean squared error is computed per patch and averaged only over the masked patches (mask = 1), so the encoder and decoder are trained to predict what they could not see. The blank is `mask`.

**풀이**: 중간고사 범위의 질문 "label이 없으면 target은 어디서 오나?"에 MAE의 답은 **"입력 사진 자체, 그중 가린 부분"**이야.

1. **target = 원본 pixel**: p.12 그림의 오른쪽 "target"이 원본 사진이야. 사람이 단 label은 하나도 없어 (p.4 "Pre-train representations without labels").
2. **per-patch normalization** (p.32 "Pixels with normalization: per-patch -- minus mean, divide by std"): patch 하나 안의 pixel 값들로 평균과 표준편차를 구해서 정규화해. 사진 전체나 dataset 전체 기준이 아니야. 결과는 ft 84.9 → **85.4**, lin 73.5 → **73.9** (p.32). (해석) patch의 평균 밝기·색은 빼고, patch 안의 대비(경계, 무늬)를 맞히는 문제가 돼.
   - **(주의) 기본값의 설정**: p.29–31 · 33 · 36 표의 기본값 84.9 / 73.5는 p.32 표의 회색 칸, 곧 **정규화 없는 pixel** target으로 낸 숫자야. 정규화를 켜면 85.4 / 73.9야 (p.32). 다른 표의 73.5를 이 카드 코드(정규화 O)의 결과로 읽으면 안 돼. 최종 모델이 어느 쪽인지는 슬라이드에 없어.
3. **MSE per patch**: patch마다 pixel 오차 제곱의 평균이야 → `(N, L)`.
4. **지운 patch에서만 평균**: 보이는 patch는 입력에 그대로 있으니 맞히는 게 의미가 없어. 논문은 이걸 "similar to BERT"라고 적었어 (논문 보충). L02 Context Encoder도 loss를 **가린 영역에서만** 계산했어 (L02 p.25).
5. **분모 `mask.sum()`**: 지운 patch 개수로 나눠서 평균을 내.

- **test에서 확인한 것**: 보이는 patch 자리의 `pred`엔 gradient가 **정확히 0**이고, 그 값을 아무리 바꿔도 loss가 안 변해. 지운 자리엔 gradient가 와. 정규화한 target은 patch마다 평균 ≈ 0, 표준편차 ≈ 1이야.
- **target은 어디서 와?** 입력 사진의 지운 patch 원본 pixel (patch마다 정규화).
- **누가 update돼?** 이 loss 하나로 encoder(`patch_embed` 포함) · `proj` · `mask_token` · `decoder` · `head`가 전부 update돼.
- **target을 바꾸면** (p.32): PCA("only low-frequency component is retained") 84.6 / 72.3, dVAE token("from DALLE, expensive to compute") 85.3 / 71.6. 코드에선 `target` 줄만 바뀌어.
- **다른 빈칸 후보**: `mean` / `var`(per-patch 정규화), `-1`(patch 안에서 평균 = 마지막 차원), `mask.sum()`(분모).

**근거**: p.4 "Pre-train representations without labels for downstream tasks". p.12 "Reconstruct" (target 그림). p.32 "Pixels with normalization: per-patch -- minus mean, divide by std", "PCA: only low-frequency component is retained", "dVAE token: from DALLE, expensive to compute", 표 (pixel w/o norm 84.9 / 73.5, w/ norm 85.4 / 73.9, PCA 84.6 / 72.3, dVAE token 85.3 / 71.6).

**단순화**: 슬라이드엔 loss 식이 없어. MSE와 "masked patch에서만"은 논문 보충이야. `1e-6`은 0으로 나누기를 막는 작은 수야 (공식 구현과 같아).

### MAE-5. Downstream — throw away the decoder, encoder on the full sequence

```python
x = patch_embed(patchify(imgs)) + pos_embed     # FULL sequence: all L patches, no masking downstream (p.26)
with torch.______():                            # "lin": the encoder features are frozen (p.28)
    feat = encoder(x).mean(dim=1)               # (N, D) one feature per image; the decoder is not used any more (p.26)
logits = linear(feat)                           # "a single classifier on top of frozen encoder features" (p.28)
loss = F.cross_entropy(logits, y)               # target = human labels of the downstream task (ImageNet-1K, p.28)
loss.backward()                                 # only `linear` gets gradients; "ft" drops no_grad and tunes the encoder too
```

**Answer**: `no_grad` (accept: `no_grad` 하나만. `inference_mode`는 이 코드에서 `feat`가 inference tensor가 돼서 `linear(feat)`의 backward에서 RuntimeError가 나 (test 확인). `encoder.requires_grad_(False)`나 `feat.detach()`도 "frozen" 효과는 같지만 `torch.______()` 빈칸에 들어가지 않는 **다른 구현**이야. **틀림**: `enable_grad` → 그건 "ft"처럼 encoder까지 학습돼)

**Process (EN)**: This code shows how the MAE encoder is used after pre-training. The decoder is thrown away, and the encoder receives the full, unmasked sequence of patch tokens; for linear probing its features are computed under `no_grad` (frozen) and only a single linear classifier is trained with the downstream labels. The blank is `no_grad`; fine-tuning ("ft") instead updates the whole encoder end-to-end, using MAE as the initialization.

**풀이**: p.26 "MAE for Downstream Tasks: **Encoder Only**"야.

1. **decoder는 버려** (p.26 "After MAE pre-training, just throw away the decoder"). decoder는 pixel을 복원하는 데만 쓰는 도구라, 사진의 표현(representation)은 encoder에 남아 있어.
2. **mask 없음** (p.26 "Encoder is used for representations with full-sequence input"): pre-train 땐 25%만 봤지만, 이제 196개 전부를 넣어. MAE encoder는 pre-train 때 [M]을 본 적이 없어서, 안 가린 전체 sequence가 들어오는 평가 입력과 모양 차이가 작아 (MAE-2). p.31의 "Big domain gap for linear probing"은 [M]을 encoder에 넣는 BERT 방식(MAE-6)의 문제야.
3. **lin vs ft** (p.28):
   - "lin": "linear probing, a single classifier on top of **frozen** encoder features" → `no_grad`, `linear`만 학습.
   - "ft": "**end-to-end** tuning with MAE as an initialization" → `no_grad`를 빼고 encoder + classifier를 같이 학습.
4. **두 숫자가 따로 움직여**: decoder depth를 1 → 8 blocks로 늘리면 lin은 65.5 → 73.5로 크게 오르는데, ft는 84.8 → 84.9로 거의 그대로야 (p.29). 그래서 분석 표마다 ft와 lin을 같이 봐. (해석) decoder가 얕으면 encoder 끝 층이 pixel 복원 일까지 떠맡아서, frozen feature로는 분류가 덜 잘 돼. ft는 encoder를 다시 학습하니까 그 차이를 메워.

- **test에서 확인한 것**: `no_grad`면 encoder · `patch_embed`의 gradient가 전부 `None`이고 `linear`만 gradient를 받아. `no_grad`를 빼면(ft) encoder도 gradient를 받아. encoder 입력은 L개 전부야.
- **target은 어디서 와?** 이제 처음으로 **사람 label** `y`(downstream task, 예: ImageNet-1K class)야. pre-training(MAE-1–4)엔 label이 없었어.
- **누가 update돼?** lin: `linear`만. ft: encoder + `linear`.
- **다른 빈칸 후보**: `x`(가리지 않은 전체, `x_vis`가 아님), `mean`(token 평균으로 사진 하나의 feature), `linear`.

> 보충 (Physical AI 연결, 시험 범위 아님): pre-train한 visual encoder를 **얼리고** 그 위 policy만 학습하는 로봇 연구가 많아. linear probing과 같은 모양이야. encoder를 같이 학습하면 ft 쪽이야.

**근거**: p.26 "After MAE pre-training, just throw away the decoder", "Encoder is used for representations with full-sequence input". p.28 "Transfer task: ImageNet-1K classification", "“ft”: end-to-end tuning with MAE as an initialization", "“lin”: linear probing, a single classifier on top of frozen encoder features". p.29 decoder depth 표 (1 block 84.8 / 65.5, 8 blocks 84.9 / 73.5).

**단순화**: token을 평균 내서(`mean(dim=1)`) 사진 하나의 feature로 만들었어. 공식 구현은 class token 등 다른 방법을 써 (시험 범위 아님). optimizer step은 뺐어. 실제로 얼린 encoder를 쓸 땐 `encoder.eval()`로 dropout 같은 train 전용 동작도 꺼 (이 카드에선 뺐어).

---

## L12 2순위: MAE가 버린 설계 (비교용)

### MAE-6. BERT-style — mask tokens IN the encoder

```python
x = patch_embed(patchify(imgs))                                           # (N, L, D)
x_bert = torch.where(mask.bool().unsqueeze(-1), ______.expand_as(x), x)  # BERT-style: removed patches replaced by [M] in the ENCODER input
                                                                          # (an encoder-width [M], shape (1, 1, D): not the decoder-width mask_token of MAE-3)
latent_bert = encoder(x_bert + pos_embed)                                # the encoder runs on ALL L tokens (4x MAE's 25% at ratio 0.75)
```

**Answer**: `mask_token` (accept: "[M]", "the learnable mask token". **틀림**: `x` = 아무것도 안 가린 거야. `torch.zeros_like(x)` = 구멍을 0으로 채우는 Context Encoder 쪽에 가까워(L02 p.25), BERT의 학습되는 [M]이 아니야)

**Process (EN)**: This code is the BERT-style design that MAE does not use: the removed patches are replaced by a learnable mask token inside the encoder input, so the encoder processes all L tokens, as in BERT's encoder-only pre-training (p.24). MAE instead removes the mask tokens from the encoder (MAE-2), which cuts pre-training FLOPs from 3.3× to 1× and raises linear probing from 59.6 to 73.5 (p.31 table); the slide explains this as a big domain gap for linear probing: pre-training sees only 25% of the image while evaluation sees 100%. The blank is `mask_token`.

**풀이**: p.31 "Analysis: Mask Token [M] in Encoder"의 비교 대상이야.

1. **BERT는 encoder-only** (p.24 "BERT: encoder-only pre-training"): `[CLS] my dog is [MASK] …`처럼 [MASK]가 encoder 입력에 들어가. "Encoder w/[M] is default in BERT" (p.31).
2. **MAE는 encoder와 decoder가 비대칭이야** (큰 encoder + 보이는 token만, 작은 decoder + 전체 token: p.25. "asymmetric"이라는 단어는 논문 표현, 논문 보충): [M]은 encoder **뒤**, decoder 입력에서만 붙어 (MAE-3). 코드로는 encoder 입력이 `x_bert`(L개)냐 `x_vis`(L/4개)냐 한 줄 차이야.
3. **결과** (p.31 표): w/ [M] ft 84.2 · lin 59.6 · FLOPs 3.3× / w/o [M] ft **84.9** · lin **73.5** · FLOPs **1×**. 손해가 lin에서 특히 커: "Big domain gap for linear probing", "Pre-train sees 25% of the images only, while evaluation sees 100%".
4. (해석) BERT 방식 encoder는 pre-train 동안 입력의 75%가 [M]이고 진짜 patch는 25%뿐이야. 평가 땐 진짜 patch 100%가 들어와. 입력 모양이 이렇게 다르면 frozen feature(lin)가 특히 손해를 봐.

- **test에서 확인한 것**: `x_bert`의 지운 자리는 전부 `mask_token`, 나머지는 원래 token이야. encoder가 처리하는 token 수는 MAE-2의 4배(16 vs 4)야.
- **target · update**: MAE-4와 같아 (지운 patch의 pixel). 달라지는 건 encoder가 보는 입력뿐이야.
- **다른 빈칸 후보**: `x_bert`(encoder 입력), `mask.bool()`(어느 자리를 바꿀지).

**근거**: p.24 "BERT: encoder-only pre-training" (그림: [CLS] my dog is [MASK] [SEP] he likes [MASK] ##ing [SEP]). p.25 "Large encoder on visible tokens", "Small decoder on all tokens". p.31 "Encoder w/[M] is default in BERT", "Big domain gap for linear probing", "Pre-train sees 25% of the images only, while evaluation sees 100%", 표.

**단순화**: 진짜 BERT는 문장 token을 다루고 15%만 가려. 여기선 MAE의 patch와 75% mask에 BERT식 "[M]을 encoder에 넣기"만 옮겨 와서 비교했어. 공식 MAE ablation도 같은 비교야 (p.31).

---

## L12 방법 간 비교

### 코드로 보면: 무엇이 들어가고, target은 어디서 오나

| | BERT (L02 p.14, L12 p.24) | Context Encoder (L02 p.24–28) | **MAE** (L12) | SimCLR (L04) |
|---|---|---|---|---|
| 입력 | 문장 token, 15%를 [MASK]로 바꿔 **전부** encoder에 | 가운데를 지운(0) 사진 **전체**를 CNN encoder에 | 보이는 patch **25%만** encoder에 (MAE-2) | 같은 사진의 augment view 2개 |
| [M]이 들어가는 곳 | encoder 입력 | (구멍 = 0) | **decoder 입력에서만** (MAE-3) | 없음 |
| target | 가린 단어 | 가린 영역의 pixel | 가린 patch의 pixel, **patch마다 정규화** (MAE-4) | 같은 사진의 다른 view (positive) |
| loss | 가린 위치의 단어 예측 (masked language modeling; loss 식은 슬라이드엔 없음) | L2(가린 영역만) + adversarial | MSE (**가린 patch만**, 논문 보충) | InfoNCE (NT-Xent) |
| 누가 update | encoder | encoder + decoder (+ discriminator) | encoder + projection + [M] + decoder | encoder f + projection head g |
| pre-train 뒤 | encoder를 씀 | encoder를 씀 | **decoder를 버리고** encoder만 (p.26) | g를 버리고 f만 |
| augmentation | — | — | **minimal** (MAE "can work with minimal data augmentation", p.33; none 84.0 / 65.7, crop rand size 84.9 / 73.5) | **crucial** (슬라이드는 "Siamese learning"이라고 써, p.34; SimCLR는 p.6에서 Siamese 계열) |

- MAE는 BERT에서 "가리고 맞히기"를 가져오고(**BERT-like**: Transformer, p.21), 두 가지를 바꿨어(**BERT-unlike**): mask ratio 15% → **75%** (p.23), encoder-only → **큰 encoder + 작은 decoder** (p.24–25 "Large encoder on visible tokens", "Small decoder on all tokens". 논문은 이걸 asymmetric이라고 불러, 논문 보충).
- p.6의 두 갈래로 보면 SimCLR = "Contrastive / Siamese"(두 view를 비교), MAE = "Reconstructive / Auto-Encoding"(encoder-decoder로 원본을 복원)이야. p.6 그림은 입력 쪽을 x̂, 출력 쪽을 x로 적었어 ← 흔한 autoencoder 표기(x → x̂)와 반대. (해석) x̂를 "가린·망가뜨린 입력", x를 "복원할 원본"으로 읽으면 MAE와 맞아.

### 부품 역할 (What is it for?)

| 부품 | What is it for? (EN) | 빼거나 바꾸면 |
|---|---|---|
| high mask ratio (75%) | To keep the reconstruction task challenging for images (BERT needs only 15%; MAE uses 75%, p.23); with an encoder on visible tokens only, a high ratio also makes pre-training very efficient (p.25). | 10–20%면 lin 54.6–58.9, 75%면 73.5 (p.30) |
| encoder on visible tokens only | To save computation and to avoid the train/test gap from mask tokens (p.25, 31). | [M]을 넣으면 FLOPs 3.3×, lin 59.6 (p.31) |
| mask token [M] | A shared learnable placeholder that tells the decoder "a patch is missing here" (p.11). | 지운 자리를 채울 입력이 없어서 decoder가 그 patch를 예측할 수 없어 (해석) |
| decoder positional embedding | To tell each identical mask token which patch it should fill (논문 보충). | 지운 자리 예측이 전부 같아져 (test 확인) |
| projection layer | To connect the large encoder's width to the small decoder's width (p.25). | 폭이 안 맞아서 연결이 안 돼 |
| small decoder | To reconstruct pixels during pre-training only; it is thrown away afterwards (p.25–26). | 얕으면(1 block) lin 65.5, 8 blocks면 73.5. ft는 거의 그대로 (p.29) |
| per-patch normalization | A better reconstruction target: subtract each patch's mean and divide by its std (p.32). | 정규화 없으면 ft 84.9 · lin 73.5, 있으면 85.4 · 73.9 (p.32) |
| `loss * mask` | To train only on what the model could not see (논문 보충). | 보이는 patch까지 넣으면 "입력 베끼기"가 섞여 (해석) |

### target은 어디서 오고, 누가 update되나

| 카드 | 학습 target | gradient를 받는 것 |
|---|---|---|
| MAE-1 masking | (target을 **만드는** 단계: 지운 patch가 target이 됨) | 없음 |
| MAE-2 encoder | — | `patch_embed`, `encoder` |
| MAE-3 decoder | — | `proj`, `mask_token`, `decoder`, `head` |
| MAE-4 loss | **입력 사진의 지운 patch 원본 pixel** (patch마다 정규화) | 위 전부 (loss 하나로) |
| MAE-5 lin / ft | **사람 label** (downstream) | lin: `linear`만 / ft: encoder + `linear` |
| MAE-6 BERT-style | MAE-4와 같음 | MAE-4와 같음 (encoder 입력만 다름) |

L06–L07(pseudo label)·L10–L11(사람이 label)과 다른 점: MAE pre-training의 target은 **모델 예측도, 사람 label도 아니고 입력 data 자체**야. 그래서 label 없는 사진을 얼마든지 쓸 수 있어: "Scalable: use unlimited data to train unlimited-sized models" (p.5).

---

## L12 함정 Top 8

1. **MAE의 encoder엔 mask token이 안 들어가** (p.25 "Large encoder on visible tokens", p.31). [M]은 decoder에서만 붙어. "Encoder w/[M] is default in **BERT**" (p.31)야. 둘을 바꾼 지문 조심.
2. **mask ratio: BERT 15%, MAE 75%** (p.23). "75% - 80% is **about** optima"는 원문 그대로 (hedge 유지). p.30 그래프에서 lin은 75%(73.5)가 최고지만 ft는 60%(85.0)가 최고고 75%는 84.9야. "75%가 ft · lin 둘 다 정확한 최적"이라는 지문은 틀려. 90%에선 ft 83.0 · lin 66.1로 다시 떨어져 (p.30).
3. **큰 쪽이 encoder, 작은 쪽이 decoder** (p.25 "Large encoder on visible tokens", "Small decoder on all tokens"). "visible ↔ all"과 "large ↔ small"을 바꾼 지문 조심.
4. **downstream: decoder를 버리고, encoder엔 안 가린 전체 patch** (p.26 "just throw away the decoder", "full-sequence input"). "downstream에서도 75%를 가린다" → False.
5. **lin = frozen encoder + single classifier, ft = end-to-end with MAE as initialization** (p.28). 정의를 바꾼 지문, "lin도 encoder를 update한다" → False.
6. **정규화는 per-patch** (p.32 "per-patch -- minus mean, divide by std"). 사진 전체·dataset 전체가 아니야. PCA는 "only low-frequency component is retained", dVAE token은 "from DALLE, expensive to compute" (p.32).
7. **코드 함정 (논문 보충)**: `mask`는 **1 = 지움**, loss는 `loss * mask` (지운 patch만). `ids_restore = argsort(ids_shuffle)`은 **역순열**이야 (unshuffle에 씀, `ids_shuffle`이 아님). positional embedding은 encoder 쪽은 **지우기 전에**, decoder 쪽은 **[M]을 끼운 뒤 전부에** 더해.
8. **augmentation: MAE는 "minimal"로 충분, Siamese는 "crucial"** (p.33–34). "MAE uses no augmentation"도, "MAE needs strong color jitter"도 틀려. 기본은 crop(rand size) 84.9 / 73.5이고, color jitter를 더하면 84.3 / 71.9로 오히려 떨어져. augmentation이 아예 없어도(none) 84.0 / 65.7로 동작은 해 (p.33).

---

## L12 검증 결과

`~/miniconda3/envs/acl/bin/python -I exam/_tools/test_cards_L12.py` (torch 2.13, CPU). 카드 코드 블록을 이 파일에서 그대로 뽑아서, 빈칸에 **Answer**를 넣고 실행해.

- **54개 assert 전부 통과** (`ALL PASS: 54 checks`, 검수 반영 후 재실행). 정답은 테스트에 따로 적지 않고 이 파일의 `**Answer**`를 읽어서 맞춰 봐. 설명용 크기: 64×64 사진 4장, patch 16×16 → L = 16, encoder 폭 32, decoder 폭 16. MAE-1의 개수 확인만 L = 196으로 따로 했어.
- **MAE-1**: L = 196에서 49개 남고 147개 지움 · `ids_restore`가 역순열 · `mask = 0`인 자리가 정확히 `x_vis` · ratio 0.15 / 0.75 / 0.9 → 166 / 49 / 19개 · 카드의 손 계산 예시([1, 3, 0, 2] → [2, 0, 3, 1] → mask [1, 0, 1, 1]).
- **MAE-2**: encoder 출력이 L/4개 · **지운 patch의 pixel을 바꿔도 `latent`가 그대로**, 보이는 patch를 바꾸면 바뀜.
- **MAE-3**: unshuffle 뒤 visible token이 원래 patch 자리에 있음 · 지운 자리는 전부 같은 `mask_token` (parameter 하나) · decoder positional embedding을 빼면 지운 자리 예측이 전부 같아지고, 넣으면 자리마다 달라짐.
- **MAE-4**: target이 patch마다 평균 0 · 표준편차 1 · loss = 지운 patch의 per-patch MSE 평균 · **보이는 patch 예측의 gradient = 0**, 지운 patch는 전부 gradient를 받음 · 보이는 patch 예측을 바꿔도 loss 불변.
- **chain**: loss 하나로 `patch_embed` · `encoder` · `proj` · `decoder` · `head` · `mask_token`이 전부 gradient를 받음 · 매 step 새 mask로 60 step 학습하면 loss 평균 1.319 → 0.800 (처음 5 step vs 마지막 5 step).
- **MAE-5**: encoder 입력이 L개 전부 · `no_grad`(lin)면 encoder · `patch_embed` gradient 없음, `linear`만 받음 · `no_grad`를 빼면(ft) encoder도 받음.
- **MAE-6**: `x_bert`의 지운 자리 = `mask_token`, 나머지 = 원래 token · encoder가 처리하는 token 수가 MAE의 4배.
- **틀린 답 · 다른 답을 넣어 보면** (카드의 "틀림 / accept" 설명 확인): MAE-1 `0.15` → 196개 중 166개 남음, `0.8` → 39개 · MAE-2 `x` → encoder가 L개 전부를 처리하고 지운 patch pixel이 `latent`로 새어 들어감 · MAE-3 `ids_shuffle` → visible token이 엉뚱한 자리로 감 · MAE-4 `(1 - mask)` → 보이는 patch 합 ÷ 지운 patch 수 (자리도 scale도 틀림) · MAE-5 `inference_mode` → backward에서 RuntimeError, `enable_grad` → encoder까지 update(= ft) · MAE-6에 MAE-3의 decoder 폭 `mask_token`을 넣으면 모양이 안 맞아 에러.

# 시험 공부 자료 만드는 요령 — 중간고사 경험 정리 (기말에 그대로 쓰기)

> **언제 읽나**: 기말 범위 강의가 끝나 갈 때, 또는 새 세션에서 "기말 준비하자" 할 때 이 파일부터 읽어.
> **한 줄 요약**: 처음 배우는 사람 눈높이로 쓰고, **질문 → 방법 → 차이** 순서로 묶어. 그림은 **설명 문단 바로 옆에 작게** 넣고, 문제는 **실제 시험 형식대로** 만들어.
> **⚠️ 실제 중간고사는 T/F에도 이유 서술, 빈칸은 코드 + 과정 설명이었어 → 7장부터 읽어.**
> 규칙이 `exam/_flow/SPEC.md`·`EASY_SPEC.md`와 겹치면 **이 문서가 우선**이야. 그 둘에선 명령어와 파일 형식만 참고해.

중간고사(2026-10-29) 때 만든 결과물이 기준이야. 직접 열어 보면 감이 빨리 와. 단, 중간 결과물이 이 문서 규칙을 다 지킨 건 아니야 (2.3 참고).

| 결과물 | 무엇 |
|---|---|
| `notes/NN_topic.md` | 강의별 정식 노트. 가장 자세하고, 모든 자료의 근거야 |
| `exam/_parts/NN_*.md`, `pc_*.md` | 강의별 core idea + 문제 pool (T/F·MCQ·빈칸), 코드 계열별 pseudo code pool |
| `exam/core_ideas.md` | `_parts`의 A·B 섹션을 강의 순서로 모은 치트시트 |
| `exam/pseudocode.md` | 슬라이드 Algorithm·코드 박스 전수 정리 + 핵심 줄 |
| `exam/mock_quiz_N.md` | 중간 전 예상 형식(고르기·단어 빈칸)으로 짠 20문제 모의고사 + 답란. 실제 형식은 7장 |
| `exam/flow.html` / `flow.pdf` | 범위 전체를 한 바퀴 도는 학습 페이지 (그림·그래프 포함) / 같은 내용 A4 PDF |
| `exam/midterm_recall.md` | **실제 중간고사 복기 + 기말 전략**: 시험 모양(형식·난이도)·기억난 문제 핵심·출제 패턴·기말 전략 |

---

## 0. 기말 시작할 때

### 0.1 파일 정책 (먼저 정하고 시작)

- **범위부터 확인해.** 기말이 누적(L01–)인지, L08부터인지 공지로 확정해서 `CLAUDE.md`에 날짜와 같이 적어.
- **중간 파일은 덮어쓰지 마.**
  - 노트·pool: `notes/NN_*.md`, `exam/_parts/NN_*.md`를 새 강의 번호로 이어서 추가해.
  - 치트시트·pseudo code: 누적이면 기존 파일에 강의 블록을 추가하고, 아니면 `core_ideas_final.md`·`pseudocode_final.md`를 새로 만들어.
  - 모의고사: `mock_quiz_final_N.md`
  - 학습 페이지:
    - 누적이면 `base.html`에 `<section id="l08">`부터 추가해.
    - 아니면 `exam/_flow/`를 `exam/_flow_final/`로 복사하고, `build.py`·`pdf.py`의 출력 경로(`OUT`)를 `flow_final.html`·`flow_final.pdf`로 바꿔.
    - `--out` 옵션은 이미지가 절대경로로 들어가서 커밋용으로는 못 써.
- **손필기할 PDF는 레이아웃을 확정한 뒤 버전을 붙여 고정해** (예: `flow_final_v1.pdf`).
  - 중간고사 땐 패드로 PDF에 필기하는 중에 그림 배치를 바꾼 새 PDF가 나와서, 필기를 옮길 수 없었어.
  - 필기를 시작한 뒤에 내용이 바뀌면 PDF를 새로 뽑지 말고 **바뀐 페이지 목록**만 알려 줘. 배치가 크게 바뀌는 작업은 시험 뒤로 미뤄.

### 0.2 타임라인

> 일정(L01 p.4): W10 11/5 Weakly-Supervised I · W11 11/12 II · W12 11/19 Active Learning I · W13 11/26 II · W14 12/3 MAE · **W15 12/10 Final Quiz**.
> 마지막 강의가 **D-7**이야 (중간 때도 마지막 강의 10/22가 D-7이었어). 그래서 아래 D-14·D-10 작업은 실제론 **강의마다 그 주에** 하고, 마지막 1주엔 MAE 몫과 통합만 해.
> 중간고사가 끝나면 실제로 나온 유형(빈칸·pseudo code·표 수치 출제 여부)을 바로 `CLAUDE.md`에 적어. 기말 대비의 제일 좋은 근거야.

| 시점 | 할 일 |
|---|---|
| **범위 공지 직후** | 범위·누적 여부·형식(문항 수, 유형) 기록 → 0.1 파일 정책 결정 |
| **매 수업 직후** (그 주 안) | PDF 저장(`lectures/NN_topic.pdf`) → 페이지 렌더 → 청크 초안(`notes/_drafts/`) → 정식 노트 → README 진도 표 ☑. 모르는 용어 목록 적기. 교수님 시험 얘기는 즉시 기록. → 학습 페이지 단원 초안(`<section id="lNN">`, 카드 + 그림 slot 자리)도 이때 |
| **D-14** (실제론 강의마다) | core ideas 치트시트, 용어집, pseudo code 전수 스캔 |
| **D-10** (실제론 강의마다) | 강의별 문제 pool + 독립 검수 → 모의고사 |
| **D-7** | 학습 페이지의 큰 그림·용어집·공통 패턴·pseudo code·마지막 체크를 조립 → 독립 검수 → PDF **확정(버전 고정)** |
| **D-3** | 모의고사 풀기 → 틀린 문제는 해당 카드·노트로 돌아가 보강 |
| **D-1** | 마지막 체크 섹션, 함정 Top N, pseudo code 핵심 줄만 다시 |

### 0.3 단원마다 만드는 세트 (L08부터)

> 2026-11-05 결정. 기말 범위는 강의가 나오면 **그 주에** 아래를 전부 만들어. 중간 양식 그대로고, 분량만 강의 수에 맞춰.
> 기말은 **비누적(L08–L12)으로 확정**됐어 (2026-12-03 공지: "중간 이후부터 오늘까지"). 그래서 `*_final*` 새 파일에 쌓는 지금 방식(0.1의 "아니면" 쪽)이 맞아.

| 순서 | 산출물 | 메모 |
|---|---|---|
| 1 | `lectures/NN_*.pdf`, `lectures/_pages/NN_*/`, `assets/lectureNN/` | PyMuPDF가 없으면 `pdftoppm` + PIL로 렌더·crop |
| 2 | `notes/_drafts/NN_*/chunk_XX.md` | 페이지별 슬라이드 원문 + 설명 |
| 3 | `notes/NN_*.md` | 4.2 |
| 4 | `exam/_parts/NN_*.md` → `exam/core_ideas_final.md` | 4.3 + 7장. 치트시트는 `python3 -I exam/_tools/make_core_final.py`로 재생성 |
| 5 | `exam/pseudocode_final.md` | code card. 카드는 torch가 있는 env에서 돌려 (`~/miniconda3/envs/acl/bin/python -I`) |
| 6 | `exam/_flow_final/` → `exam/flow_final.html` | 각 섹션(`#sum`·`#map`·`#terms`·`#patterns`·`#code`·`#bridge`·`#last`)에 블록 추가 + `<section id="lNN">` |
| 7 | `exam/mock_quiz_final_LNN.md` | 단원 미니 모의고사: T/F 5 + MCQ 3 + code 2. `exam/_tools/make_mock_final.py` 맨 위 상수만 바꿔. 검수가 끝난 뒤에 만들어 |
| 8 | README 진도 표, 그리고 범위가 공지되면 CLAUDE.md | |

**진행 방식**: 슬라이드를 읽는 작성자는 fan-out(강의 맥락을 물려받는 fork가 잘 맞아), 검수자는 맥락 없는 새 Opus. 검수자에게 내 결론이나 brief를 주지 마.

**검수는 여러 명이 나눠서 동시에.** L08 땐 산출물마다 검수자 한 명이 41쪽 전체를 읽어서 한 건에 9–14분, 학습 페이지는 80분이 걸렸고, 너무 오래 걸린다는 피드백을 받았어. 산출물 하나를 페이지 범위나 섹션으로 쪼개서 검수자 여러 명에게 동시에 맡겨. 각자 자기 범위의 슬라이드만 읽게 하고, 범위를 넘는 일관성 확인은 통합할 때 내가 해.

**L08에서 얻은 교훈**
- **pool 검수는 정답을 지운 문제지를 먼저 풀게 해.** 정답을 보고 검수하면 그 답에 끌려가. 스크립트로 `**Answer**` 이후를 잘라서 주면 돼.
- **단계가 이어지는 코드는 여러 단계를 chain해서 돌려.** OICR 카드는 단일 stage 테스트를 통과했는데, 2단계부터 class 번호가 한 칸씩 밀리는 버그가 있었어. 독립 검수자가 찾았어.
- **학습 페이지 `#code`는 code card 검수가 끝난 뒤 그 코드에 맞춰.** 병렬로 만들면 고치기 전 코드가 페이지에 남아.
- **"target은 모델 자신에서 와"는 위험한 요약이야.** WSOD에선 class는 image label이, proposal은 모델 점수가 정해. 이 표현으로 쓰면 image label을 안 쓰는 줄 알게 돼.

**L09에서 얻은 교훈** (2026-11-09, 96p, Opus 12 + Sonnet 27)
- **청크 작성자가 같은 페이지 범위의 노트 섹션까지 쓰게 했어.** 검수 한 번(같은 범위)으로 초안·노트를 같이 보고, 고칠 땐 작성자에게 검수 파일을 돌려줘서 둘 다 고치게 했어. 노트 머리말·시험 대비 정리만 따로 한 명이 모아.
- **검수는 Sonnet을 페이지 범위·파일별로 쪼개서 동시에** 돌렸어. 한 건에 1–4분이라 L08(9–14분)보다 훨씬 빨랐고, HIGH는 0건이었지만 MID(그림 잘못 읽기, 슬라이드에 없는 말)를 꾸준히 잡았어.
- **검수자끼리 말이 엇갈리면 원 논문 문장으로 정해.** SEC의 CRF를 "고정 target(stop-gradient)"으로 쓴 곳과 "gradient가 지나간다"고 쓴 곳이 갈렸는데, 논문 Sec. 3.2가 CRF를 통해 backprop한다고 적고 있었어. 정한 뒤엔 grep으로 노트·pool·카드 전부를 같이 고쳐.
- **슬라이드 cite가 앞 슬라이드에서 복사돼 틀린 경우가 있어** (Hide-and-Seek p.37–38에 SEAM의 "Wang et al. CVPR 2020"). 넓히기 논문은 cite가 아예 없기도 해 (WISH). 웹 확인 + `← slide엔 …` 유지.
- **sub-agent에겐 산출물 경로를 절대경로로** 줘. crop 담당 둘이 manifest를 엉뚱한 폴더에 썼어.
- 학습 페이지는 `<section id="lNN">` 담당과 나머지 블록(`#sum`·`#terms`·`#patterns`·`#bridge`·`#last`·CSS·rail) 담당을 나누고, 나머지는 **anchor가 정확히 한 번 나오는지 assert하는 apply 스크립트**로 받았어. 카드·용어 id는 시작 전에 표로 고정해 두면 둘이 안 엇갈려.

**L10에서 얻은 교훈** (2026-11-19, 36p, Opus 6 + Sonnet 14)
- **분담표를 파일 하나(BRIEF)로 먼저 고정했어.** 들어간 것: 노트 소절·작성자별 페이지 범위, 카드 번호 `10-x-y`, 용어 id 16개, crop 파일 이름, code card id, 산출물 절대경로. 작성자는 전부 이 파일부터 읽었고, 학습 페이지 두 담당의 링크 25개가 하나도 안 어긋났어.
- **작성: 노트 2명(페이지 범위별) + pool·노트 머리말/꼬리 1 + code card 1 + 학습 페이지 2.** 36p면 이 정도로 충분했어. 검수자는 **작성자가 끝나는 순서대로 바로** 붙였어. 다 끝나길 기다리지 않아서 전체가 빨리 돌았어.
- **학습 페이지 CSS(`:is(#lNN)`·`--ch`)와 rail은 section 담당이 직접 넣어.** 그래야 미리보기에서 번호가 붙은 채로 확인돼. 나머지 블록(O-F)과 `#code`(code card 담당)는 apply 스크립트로 받아서, section 담당의 검수 반영이 끝난 뒤 순서대로 적용했어.
- **같은 개념 혼동이 여러 파일에 따로 나와.** "Entropy Sampling(모델 하나)의 entropy = BALD 첫 항"은 틀려. 첫 항은 **T개를 평균한 예측**의 entropy고, Case 2(각자 확신·서로 다름)에서 모델 하나의 entropy는 낮아. 노트 검수자가 처음 잡았고, pool A블록·학습 페이지 카드·viz 캡션에도 같은 문장이 있었어. 이런 건 키워드를 정해 **전 산출물을 grep으로 교차 확인**해.
- **슬라이드의 hedge를 단정으로 바꾸는 실수가 작성자마다 반복됐어.** "one of the best trade-offs"(p.35)는 "best trade-off"가 되고, "often"(p.9)은 빠졌어. T/F 함정 소재이기도 하니 원문 그대로 써.
- 정답 가린 pool 검수는 T/F·MCQ 22/22, 빈칸 10/10 일치(HIGH 0)였어. 다만 미니 모의고사 T/F 후보 5개가 **전부 False**로 뽑혀서 True 하나(Q12)를 섞었어. 후보를 고를 땐 T/F 비율도 봐.
- 학습 페이지에 개념 그래프가 처음 들어갔어: `exam/_flow_final/viz/` (`l10.json` + fragment 2개). 형식은 중간 `exam/_flow/viz/`와 같아.
- **(2026-12-03) 기말 페이지 개념 그림이 6개뿐이라 23개 보강했어 (L08 5 · L09 5 · L10 3 · L11 3 · L12 4 · 공통 3).** 사용자가 "중간 대비 시각자료가 줄었다"고 해서 세어 보니, 중간엔 개념 그래프가 28개였고 L08·L09엔 0개였어.
  - 사용자는 **PDF로 인쇄해서 공부**해 → 인터랙티브 말고 **정적 SVG**(`<script>`·slider 없음, `viz-tag` = 개념 그림/구조 비교/흐름)로 만들어. 흑백 인쇄에서도 색만으로 구분하지 말고 라벨·선 모양(점선 패턴·빗금)을 같이 써.
  - 방식: 단원별 Opus 작성 6 → 작성자는 fragment + plan(`anchor` 문자열 뒤에 slot 삽입)만 내고 → 통합 스크립트로 base.html·`viz/*.json`에 반영 → 단원별 Sonnet 독립 검수 6 (숫자 직접 검산) → 원래 작성자가 수정. HIGH 0, 주로 슬라이드 밖 해석 표시·캡션 길이·인쇄 대비였어.
- **첫 판이 얇았어 → 보강했어 (Opus 4 + Sonnet 4).** 사용자가 "이전 양식이랑 중간고사 후기 고려했지?"라고 물어서 재 보니 둘 다 모자랐어.
  - 카드당 글자 수는 L10 1,375였어. L09는 2,192, 중간 페이지는 1,430–2,080이야.
  - `문제` 라벨이 10/20 카드, `어떻게`가 15/20 카드에 없었어.
  - `midterm_recall.md` 5장(영어 3문장 요약 · 정의↔함정 · What is it for? · pipeline)은 작성자에게 직접 읽히지 않아서 페이지에 빠졌어.
  - **다음부터 작성자 brief에 꼭 넣어**: `midterm_recall.md` 4–5장 읽기, L09 카드 깊이 숫자(카드당 글자 수·라벨 수), 그리고 끝나면 내가 같은 숫자로 다시 재 보기.
- **카드마다 "영어로 설명하기" 박스(`details.enx`)를 붙였어** (L10부터). 접어 둔 박스라 먼저 직접 써 보고 열어서 맞춰 봐.
  - 들어간 것: Summary 3문장(문제 → 핵심 → 차이), 슬라이드 정의 원문 ↔ 한 군데만 뒤집은 함정(False + Corrected), What is it for?, 방법이면 pipeline + "Score / Labels / Retrained" 줄.
  - 단원 끝 셀프 체크 앞엔 "영어로 써 보기" 블록(`.enw`)을 붙였어: pipeline 3개, 답안 템플릿 3종, 질문 6개.
  - CSS는 `#how` 범례에도 있고, PDF에선 `pdf.py`가 `<details>`를 펼쳐 줘.
  - L08·L09엔 아직 없어.
- 카드 교체는 `<!--card:ID-->` 조각 파일 + 균형 `<div>` 매칭 스크립트로 했어. slot 주석이 그대로인지 assert하니 여러 명이 카드를 나눠 고쳐도 안 꼬였어.

**L11에서 얻은 교훈** (2026-11-26, 33p, Opus 8 + Sonnet 18)
- **BRIEF에 깊이 기준을 처음부터 넣으니 첫 판에서 끝났어.** 들어간 것: `midterm_recall.md` 4–5장 필독, 카드당 글자 수, 라벨 6개, `enx`·`.enw`. 그래서 L10 같은 보강 라운드가 없었어. 카드 평균 2,137자(enx 제외)에 15/15 카드가 라벨 6개 + enx를 다 갖췄어.
  - 같은 방식으로 재면 L09·L10은 1,598·1,609자야. 위 L10 교훈의 "L09 2,192"는 재는 방법이 달랐던 숫자니 비교할 땐 같은 스크립트로 다시 재.
- 담당: 노트 2(페이지 범위) · pool + 노트 머리말/꼬리 1 · code card 1 · crop/viz 1 · section 1 · 나머지 블록 1 · `#code` 1. 검수는 Sonnet을 산출물·범위별로 18건 붙였어. 결과는 HIGH 0, MID 약 30. 정답 가린 pool 풀이는 C 24/24, D 10/10이었어.
- **그림 속 수식은 400dpi로 확대해서 BRIEF에 박아.** p.17 `L^rec_VAE`를 한 작성자가 `trd`로 읽었고, 그게 용어집·요약·code card 세 군데로 퍼졌어. 검수자 둘이 잡았고 내가 확대해서 확정한 뒤 grep으로 전부 고쳤어.
- **글자가 안 읽히는 crop은 폭을 키우지 말고 쪼개** (상한 520px). 식만 떼어 낸 띠(63–66px)도 원래 크기보다 잘 읽혀. slot은 `l11-in02b`처럼 `b`를 붙여 늘렸어.
- **이 Windows PC 환경**
  - torch DLL이 Application Control 정책(WinError 4551)에 막혀서 code card는 **numpy 미러 + finite difference**로만 검증했어 (`exam/_tools/test_cards_L11.py`). 카드 머리말에도 "torch 문법은 미실행"이라고 적었어.
  - `shot.py`·`pdf.py`는 `google-chrome`을 하드코딩해서 실패했어. 지금은 Windows Chrome 경로를 자동으로 찾아.
  - **PDF는 Linux·Windows 둘 다에서 뽑을 수 있어** (Chrome만 있으면 돼). 차이는 코드·수식 글꼴뿐이야 (Windows: Consolas·Cambria Math, Linux: DejaVu).
  - **PDF 글자 크기는 `zoom` 값 말고 실제 pt로 확인해** (`mutool draw -F stext`). 페이지 폭보다 넓은 요소(줄바꿈 안 되는 긴 영어 줄 등)가 하나라도 있으면 Chrome이 문서 전체를 자동 축소해. v1 PDF는 `zoom 0.88`이었지만 실제론 ~0.71(본문 8.6pt)로 찍혔어. v2에서 0.82로 맞췄다가 본문이 9.8pt로 커져서, 본문을 줄였는데도 183쪽이 나왔어. 0.72로 고치니 149쪽 (2026-12-07).
  - headless Chrome 최소 창 폭 때문에 390px 스크린샷은 오른쪽이 잘려. 폰 폭 확인은 다른 방법이 필요해.
- 슬라이드 해석 함정 두 개는 노트에 `←`로 남겼어.
  - p.17 `L^rec`는 ELBO 꼴(키우는 값)인데 "loss"로 적혀 있어.
  - p.30은 D 점수를 "Diversity"라고 부르고, p.23·26은 "representativeness"라고 불러.

**L12에서 얻은 교훈** (2026-12-03, 43p, 마지막 강의, Opus 8 + Sonnet 19)
- **시작 전에 pull부터 해.** 다른 PC에서 정리한 L11이 리모트에만 있어서, 새 PDF를 11번으로 붙였다가 12번으로 고쳤어. 번호를 정하기 전에 `git pull`로 `lectures/`·`notes/`를 확인해.
- **BRIEF의 "고정 사실"도 그림을 확대해서 확인해.** 숫자는 300dpi로 확인했는데, p.6 도식 방향(x̂ → encoder → decoder → x)은 내가 거꾸로 적었어. 노트 작성자가 잡아서 BRIEF를 고치고 관련 작성자 다섯에게 SendMessage로 알렸어.
- **작성 중에 나온 정정은 BRIEF 끝 "10. 작성 중 정정·합의" 절에 모아 두고 남은 작성자 전원에게 알려.** p.41 cite(슬라이드 arXiv 2202.04639는 다른 논문 번호, 실제는 2210.07224), p.25–26 cite 복사, 기본값 칸이 전부 같은 모델이라는 점, p.31 해석 등이었어. 작성자 둘이 서로 모르고 같은 cite 오류를 찾아서 바로 확정할 수 있었어.
- **영어 박스 함정 문장이 두 군데씩 바뀌는 실수가 작성자마다 반복됐어** (pool 4개, 카드 5개). 검수자 brief에 "함정 문장이 정확히 한 군데만 틀리게 바뀌었나"를 넣으니 매번 잡혔어. 작성자 brief에도 넣어.
- **깊이는 끝나자마자 같은 스크립트로 재.** 파트 1–3 첫 판이 평균 1,942자(핵심 카드 넷은 1,600–1,900)여서 검수 반영과 같이 보강시켰어 → 최종 21장 평균 2,243자, 21/21 라벨 6개 + enx. 재는 스크립트는 `measure.py` (태그 제거, `details.enx` 제외). 같은 스크립트로 L11은 2,163자야.
- **표·그래프 crop이 카드 폭에서 안 읽히면 같은 slot에 그림 두 장**을 넣어도 돼. `build.py`가 같은 slot의 그림을 순서대로 쌓아 줘서 `b` slot을 따로 안 만들었어.
- 검수 19건 모두 HIGH 0, MID 합계 약 70. 정답 가린 pool 풀이는 C 23/23, D 11/11. code card는 torch env(`acl`)에서 54개 check (틀린 답을 넣으면 의미가 달라지는지까지).
- 슬라이드 p.43 "Next Week: masked video and audio"는 L01 일정표상 W16 VideoMAE+라 기말 뒤야. 노트·페이지엔 "기말 범위 밖으로 보여"로 hedge했어.

**전범위 모의고사에서 얻은 교훈** (2026-12-03, L08–L12, Opus 작성 5 + 단원 검수 5 + 난이도 검수 1 + 교체 문항 재검수 1)
- **사용자 요청: 실전은 중간 수준으로, 그 전에 쉬운 연습판부터.** 중간 실제 시험이 우리 모의고사보다 어렵게 느껴졌는데, 처음부터 어려운 판만 풀면 가혹하다고 했어. 그래서 형식은 같고(20 = T/F 10 + MCQ 5 + 코드 5) 난이도만 다른 두 판을 만들었어: `exam/mock_quiz_final_practice.md` → `exam/mock_quiz_final_real.md`.
  - **연습판**: 사실 하나짜리 T/F·식별 MCQ, 코드엔 word bank 3개 + 영어 설명 문장 틀, 문항마다 접힌 한국어 힌트.
  - **실전판**: TF1 = 정의 / label은 누가 만드나, TF2 = 2–3단계 과정 설명(F면 한 단계만 틀림), MCQ = "What is X for?"(보기 4개 다 그럴듯), 코드 = 힌트 없이 빈칸 + 과정 설명.
- **원본은 `exam/_mock_final/`**: 단원별 `parts/LNN.md`(연습 4 + 실전 4, 정답·채점 키워드 포함)와 `parts/test_LNN.py`(코드 문항을 md에서 읽어 torch로 실행), `assemble.py`가 두 판을 조립해. 문항을 고칠 땐 parts를 고치고 다시 조립해.
- **BRIEF에 T/F 정답과 MCQ 정답 글자를 단원별로 고정**해 두니 전체 비율(연습 T5:F5, 실전 T4:F6, MCQ 글자 분산)이 첫 판에서 맞았어. 형식은 `mocklib.check`로 검사해.
- **단원 검수만으로는 "지엽적"을 못 잡아.** 단원 검수 5건은 정답 가린 풀이 40/40 일치, HIGH 0이었어. 그런데 전체를 보는 난이도 검수자가 실전 MCQ 5개 중 3개가 1장짜리 방법·부품 세부(PCL cluster, softplus, projection layer)라 중간("InfoNCE 목적", "SimCLR g 역할")보다 지엽적이라고 잡았어. 작성자가 "미니 모의고사와 겹치지 않게"를 지키려다 뒤쪽 작은 방법으로 밀려난 거야. → 실전 MCQ는 **단원 core idea 목록**(L08 co-occurrence/ill-posed, L11 reparameterization, L12 asymmetric 설계 등)에서 고르라고 brief에 적어. 미니와의 겹침은 해설에 표시만 하면 돼 (중간에서도 같은 방법이 T/F와 코드로 두 번 나왔어).
- **모범 답안은 템플릿 첫 단어(`True.` / `False.`)로 시작**하게 통일해. 작성자마다 달랐어.
- **문항을 만들면서 기존 자료 오류 셋을 찾았어** (슬라이드를 다시 보고 코드를 실제로 돌려서):
  - L09 p.37 Hide-and-Seek의 `S`는 **patch 한 변의 길이**야 (300dpi로 재 보니 화살표가 칸 하나 폭). pool·WS-16 카드가 "S×S grid"(개수)로 쓰고 있었어 → 코드도 `torch.rand(B, 1, H // S, W // S)`로 고쳤어.
  - AL-12(MAL) 카드가 Step 1 `L_ce`를 계산만 하고 update를 안 했어. numpy 미러 테스트가 Step 1을 따로 학습시켜서 못 잡았어 → `opt_FC` 한 줄 추가 (`L_ce` 바로 뒤여야 해. Step 2 in-place update 뒤에 두면 autograd RuntimeError).
  - L12 pool F10이 `with torch.______():` 빈칸에 `encoder.requires_grad_(False)`를 정답으로 받고 있었어 → `no_grad`만.

---

## 1. 먼저 정하는 것: 독자와 시험

- **독자 = 나.** 주 분야는 RL · flow matching · simulation · VLA(action head 쪽)고, representation learning은 처음이야.
  - 막히는 지점은 "다들 알지?" 하고 지나가는 기본 용어야 (embedding, projection head, collapse, stop-gradient, teacher/student, pseudo label …).
  - 수업은 영어 논문 세미나 연속이라 키워드만 잡고 넘어간 부분이 많아.
- **시험 = 교수님 공지 그대로.**
  - 기말 형식(문항 수·유형·범위·누적 여부)은 새로 확인해서 적어.
  - 기말은 **2026-12-03 교수님이 "중간이랑 유형이 비슷할 거다"라고 확인**했어 → **중간 실제 형식(7장)** 기준: 영어 20문제 = T/F 10 (이유 서술, F면 뭐가 틀렸는지까지) + MCQ 5 + 코드 빈칸·과정 설명 5. 개념은 basic이고, 쓰는 양이 많아.
  - 수업 중 교수님이 시험 얘기를 하면 **들은 날 바로** `CLAUDE.md`·`README.md`에 날짜와 함께 적어. 중간고사 땐 빈칸·pseudo code 공지를 마지막 수업에서야 들었어.
- 이 두 가지가 아래 모든 결정의 기준이야.
  - 무엇을 풀어 쓸지는 **내가 모르는 용어**가 정해.
  - 무엇을 남길지는 **시험 형식**이 정해.

---

## 2. 서술·설명 요령

### 2.1 톤

- **한국어 반말, 짧은 문장, 한 문장에 한 생각.** 문단이 4–5줄을 넘으면 쪼개거나 목록으로 나눠. 이모지는 안 써.
- **기술 용어·방법 이름은 영어 그대로.** 시험이 영어라서 지문에서 그 단어를 바로 알아봐야 해. 한국어 풀이는 처음 나올 때만 괄호로 붙여.
- **본문은 한국어로 풀어 써. 영어는 단어(용어·방법 이름·기호)까지만.** 슬라이드 문장을 이어 붙인 인용 사슬은 설명이 아니라 복붙이야.
- **슬라이드 정의 원문은 카드당 최대 1문장**만, 카드 끝 회색 `원문` 줄(`<p class="src-q">`)로 따로 둬. T/F 지문은 대개 그 문장을 살짝 비틀어서 나와.
  - 예: `원문 "Label the samples that the current model is least confident about." (p.9)`
- **영어 문장 연습은 '마지막 체크' 섹션과 접힌 박스(영어로 설명하기·영어로 써 보기)에만** 둬. 본문에 펼쳐 두지 마.
- ⚠️ **기말 v1의 실패 (2026-12-07)**: 예전 규칙 "슬라이드 정의는 영어 원문으로 인용해"를 작성자들이 과하게 적용했어. 그래서 `flow_final.html`의 문제·핵심 칸이 영어 인용 사슬이 됐어 (문제·핵심 문단 170개 중 74개, 본문 글은 슬라이드의 약 9.5배). 시험 D-3에 사용자가 "고봉밥"이라 못 읽겠다고 해서, Opus 작성 35명 + 독립 검수 15명으로 `flow_final_v2.html`을 다시 만들었어 (본문 50–58%로 축소, 작업 폴더 `exam/_flow_final/work_v2/`, 지시문 `BRIEF.md` · `REVIEW.md`). 작성자 brief에 "영어 문장 금지, 원문 줄 1개"를 **명시**하고, 분량 목표(원래의 40–55%)도 숫자로 줘.

### 2.2 용어는 처음 나오는 자리에서 푼다

- 처음 보는 단어는 **바로 옆 괄호나 짧은 문장**으로 풀어.
  - 예: `augmentation(같은 사진을 자르거나 색을 바꿔서 만든 변형본)`
- 용어집 링크만 달고 설명을 생략하면 안 돼.
- 다른 강의에서 이미 설명한 용어도 강의마다 한 번은 짧게 다시 상기시켜. 중간부터 읽을 수 있으니까.
- **본문 괄호 약어 풀이는 페이지에서 처음 나올 때 한 번만** 해.
  - 형식: `KL(Kullback–Leibler)`, `TD(Temporal Difference)`
  - 약자 글자는 굵게: **B**ootstrap **Y**our **O**wn **L**atent
- **카드에는 카드마다** 약자 풀이와 출판 논문 제목을 이름 밑에 작게 달아.
- **확인 안 된 풀이는 지어내지 마.**
  - 예: X-CLR은 논문 문장("called X-Sample Contrastive (X-CLR)")대로 "X-Sample Contrastive의 줄임"까지만 적었어. CLR을 글자별로 풀지 않았어.
  - 예: InfoNCE의 "Info"는 논문이 뜻을 정의하지 않았다고 적었어.
- 카드의 논문은 **슬라이드가 cite한 논문** 기준이야 (예: SimCLRv2 카드 → "Big Self-Supervised Models are Strong Semi-Supervised Learners"). 제목은 학회판 표기로.
- 괄호 풀이는 `code`·수식·퀴즈 문제 문장·카드 이름 안에는 넣지 마. 같은 논문 카드가 두 번 나오면 메인 카드 하나에만 달아.

### 2.3 방법(논문) 하나는 같은 틀로 쓴다

라벨 순서를 정해 두고, 방법마다 필요한 것만 골라 써.

| 라벨 | 내용 |
|---|---|
| **한 줄** | 이 방법이 하는 일을 일상어로 |
| **문제** | 이전 방법의 어떤 불편함 때문에 나왔나 |
| **핵심** | 아이디어를 쉬운 말로 |
| **어떻게** | 단계가 있으면 1, 2, 3 번호 목록으로 (Algorithm 순서를 따라) |
| **왜 돼?** | 직관 |
| **차이** | 이전/짝꿍 방법과 다른 점. 시험의 "A vs B"가 여기서 나와 |
| **예시로 보면** | 작은 숫자 toy 예시 (선택) |

- 교수님이 말한 "basic concept & core idea"는 결국 **한 줄 · 문제 · 핵심 · 차이** 네 칸이야.
  - `core_ideas.md`(Problem / Core idea / vs. previous / 한 줄)에선 모든 방법에 빠짐없이 채워.
  - 학습 페이지 카드도 가능하면 네 라벨을 두고, 최소한 `한 줄`과 `차이`는 꼭 둬. 중간 페이지는 카드 63개 중 네 라벨이 다 있는 게 4개뿐이었어 (예: FixMatch 카드엔 `한 줄`·`차이`가 없음).
  - 공통 비교표가 있어도 카드의 `차이`는 한 줄이라도 써.

**Before → After** (L04 Debiased Contrastive):

```
before: random으로 뽑은 negative에 같은 class(false negative)가 섞여 성능이 크게 떨어져.

after:  한 줄  "negative라고 뽑았는데 사실 같은 종류"인 샘플 때문에 생기는 손해를 label 없이 보정하는 방법.
        문제  contrastive learning은 label이 없으니까 negative(멀어져야 할 샘플)를 batch에서 그냥 아무거나 뽑아.
              anchor가 강아지 사진이면 negative 중에도 강아지 사진이 섞일 수 있어. 이게 false negative야. (p.7–8)
        핵심  어느 게 false negative인지는 몰라. 대신 "아무거나 뽑으면 η⁺ 비율로 같은 class가 섞인다"는 사실로
              섞인 분포에서 positive 몫을 빼서 진짜 negative 분포를 추정해: p⁻ = (p − η⁺p⁺) / η⁻
              + 기호마다 한 줄씩 풀이
```

### 2.4 수식

- **수식은 지우지 마.** 시험에 그대로 나와.
- **기호 하나하나를 말로 풀어.** 무엇을 키우고 무엇을 줄이는지, 값이 커지거나 작아지면 어떻게 되는지까지.
  - 예: SimCLR $\ell(i,j)$
    - 분자 = anchor와 positive의 유사도라서 클수록 loss가 줄어.
    - 분모 = 자기 자신만 뺀 2N−1개 후보야.
    - τ가 작을수록 가까운(hard) negative에 더 반응해.
    - 결국 "2N−1개 중 진짜 짝 맞히기" 분류의 cross-entropy야.
- **유도는 한 줄씩.** 슬라이드에 없는 유도는 "notes 보충, 슬라이드엔 결과 식만"이라고 표시해.
- 표기 혼동이 시험 함정이 돼. 같은 글자가 다른 뜻이면 그 자리에서 짚어.
  - 예: τ = temperature / EMA 계수 / threshold

### 2.5 예시와 비유

- **작은 숫자 toy 예시**를 써.
  - 예: "사진 4장(N = 4) → view 8개 → anchor 하나에 positive 1, negative 6, softmax 후보 7"
  - 예시 숫자는 "설명용"이라고 밝혀. **슬라이드 실험 수치처럼 보이면 안 돼.**
- **RL 비유**는 내가 아는 개념이라 제일 빨리 꽂혀. 비유가 오해를 부르지 않는지는 꼭 따져.
  - 아래 표는 중간 범위 예시야. 기말 범위 짝은 새로 만들어.

| 이 수업 | RL 쪽 짝 |
|---|---|
| EMA teacher / momentum encoder | target network soft update (단, soft update 계수 τ는 작고 BYOL의 τ는 ≈1이라 식에서 방향이 반대야) |
| stop-gradient | semi-gradient TD target (target 쪽으로 gradient 안 흘림) |
| confirmation bias (자기 pseudo label로 오차 누적) | bootstrapping error 누적 |
| DivideMix 두 network가 서로의 분할을 씀 | Double DQN · TD3 twin Q — "다른 estimator로 내 target을 견제"하는 동기만 같아 (TD3는 두 critic의 min을 써서 메커니즘은 달라) |
| FixMatch weak→strong (target은 안정적인 입력에서) | target을 덜 흔들리게 두는 동기 (단, FixMatch엔 EMA teacher가 없어. 같은 network에 weak 입력을 넣어 target을 만들어) |
| FreeMatch 올라가는 threshold | curriculum |

- 슬라이드 밖 연결고리(VLA가 vision encoder로 DINOv2·SigLIP를 쓴다는 것, R3M·OpenVLA·π0 같은 모델)는 동기 부여용으로 `>` 보충에 넣고, **"시험 범위 아님"**을 꼭 붙여.
  - 단 슬라이드에 있는 방법 자체(CURL L05 p.20–21, DINOv2 L04 p.55–67)는 **시험 범위**야. 연결 블록에 섞이면 그 줄만 "슬라이드 내용, 시험 범위"라고 따로 표시해.

### 2.6 정확성 (쉽게 쓰다 틀리면 최악)

- **근거 순서**: 슬라이드 원문(`pdftotext -f N -l N -layout lectures/NN_*.pdf -`) → `notes/` → 웹(arXiv, CVF, OpenReview).
  - 웹 검색엔 **논문 이름·약어만** 넣어. 강의 PDF 내용은 붙여 넣지 마.
- 슬라이드에 없는 **새 사실(수치, 논문 디테일)은 추가하지 마.** 기초 ML 정의(softmax가 뭔지 등)와 비유는 괜찮아.
- **과잉 일반화 주의.** 대표 사례가 "teacher는 학습 안 한다"야. 틀렸어.
  - BYOL·DINO·Mean Teacher의 teacher(MoCo key encoder도)는 gradient는 안 받지만 EMA로 계속 갱신돼.
  - 그렇다고 "teacher = EMA"로 뒤집어도 틀려. Meta Pseudo Labels의 teacher는 student 성능으로 학습되고(L07 p.24–25), Noisy Student의 teacher는 앞 단계에서 학습한 모델이야(L07 p.17).
- **함정 짝은 쓸 때마다 다시 확인해.** 아래는 중간 범위 예시고, 기말 범위 짝은 새로 모아.
  - student ↔ teacher
  - prediction EMA ↔ weight EMA
  - MSE ↔ KL ↔ CE
  - τ의 세 의미
  - centering은 teacher 쪽만, stop-gradient가 붙는 쪽
  - hard ↔ super-hard
  - Π-model ↔ Temporal Ensembling ↔ Mean Teacher
- **슬라이드 오타·의심**은 원문을 유지하고 옆에 `← ` 플래그를 달아.
  - 중간고사 땐 슬라이드 cite의 학회·연도가 실제와 다른 경우가 여럿 있었어 (예: FixMatch는 실제 NeurIPS 2020, DivideMix는 실제 ICLR 2020).
  - 웹으로 확인해서 실제 학회를 적되, 슬라이드 표기는 `← slide엔 …`으로 남겨. 시험 지문은 슬라이드 표기를 따를 수 있어.

---

## 3. 정리 구조 (어떻게 묶나)

### 3.1 범위 전체를 꿰는 질문 하나

- 중간고사 범위(L01–L07)는 **"학습 target은 어디서 오나?"** 한 질문으로 꿰었어.
  - L02: data를 망가뜨려서 → L03–L05: 같은 사진의 다른 view에서 → L06: 흔든 입력의 예측에서 → L07: 모델 자신의 pseudo label에서
- 맨 앞 "큰 그림"에 이 질문의 답 목록 표와 강의별 한 줄 요약을 둬.
- 기말도 **범위를 꿸 질문 하나를 먼저 정하고** 시작해. 강의끼리 연결이 보이면 외울 양이 줄어.

### 3.2 위계: 단원 → 파트 → 카드

| 층 | 무엇 | 모양 |
|---|---|---|
| **단원** | 강의 하나 | 큰 번호(L04) + 제목 + **질문 한 줄**(이 강의가 던지는 질문) + 도입 2문단 |
| **파트** | 슬라이드 목차(보통 p.2–3)의 큰 덩어리 | 파란 네모 `단원-파트` 배지(4-3) + 굵은 제목 + 밑줄 (번호는 CSS가 자동으로 붙여, 손으로 쓰지 마) |
| **카드** | 논문·방법·개념 하나 | `단원-파트-번호` 배지(4-3-2) + 이름 + 저자·학회·`p.N` + 약어 풀이 + 논문 제목 |

- **파트는 슬라이드 목차를 따라.** 목차 밖에 붙은 세미나 논문들(보통 강의 끝)은 "넓히기: …" 파트로 따로 묶어.
- **파트 제목과 카드 이름이 한눈에 구분돼야 해.** 처음엔 글자 크기만 조금 달라서 헷갈렸어 → 번호 배지 + 밑줄로 고쳤어.
- **번호엔 처음부터 단원 번호를 넣어** (`4-3`, `4-3-2`). 파트·카드 번호만 있으면(`3-2`) 논문을 찾아 여러 단원을 오갈 때 어느 단원인지 구분이 안 돼. 요약·채점 메모에서 카드를 가리킬 때도 이 번호 하나로 끝나.
- **첫 파트 제목보다 카드가 먼저 나오면 안 돼.** 모든 카드는 어떤 파트에 속해야 해.
- 파트 하나에 카드가 6–7개를 넘으면 쪼개.
- **계보(진화 순서)**는 카드 대신 timeline 목록으로 써.
  - 예: Contrastive loss → Triplet → Lifted → N-pair → NCE → InfoNCE
- **여러 방법 비교는 표 하나로** 해. 행 = 비교 축, 열 = 방법.
  - 예: SimCLR/BYOL/Barlow Twins/DINO × negative 유무, 두 branch, loss, collapse 방지, 한 줄

### 3.3 단원 끝에 늘 같은 블록 (이 순서)

1. **RL로 번역**: 2.5의 비유를 그 강의 내용으로.
2. **시험 함정**: 그 강의에서 헷갈리는 짝·문장 목록.
3. **다음으로**: 다음 강의가 왜 필요한지 한 줄. 강의 사이 다리야. 마지막 강의에선 생략해.
4. **셀프 체크 3문제**: 영어 T/F · MCQ · 빈칸 각 1개, 접어 둔 정답 + 근거 `p.N` (중간 L02·L07은 MCQ가 빠졌어).
5. **다 봤음** 체크박스

### 3.4 페이지 앞뒤

- **앞**:
  - 읽는 법: 박스 종류, 번호 뜻, `p.N` 뜻, 학회 약어
  - 큰 그림
  - 용어 먼저: 기초 · 모델 부품 · 학습·평가 그룹에, 범위의 방법 계열별 그룹을 더해 (중간 예: Contrastive · Teacher–student · Semi-supervised).
    - 용어 항목 = 뜻 → 예 → 왜 필요한지 + RL 짝 한 줄. 이름 옆에 슬라이드 `Lxx p.N`을 달아.
    - 각 용어에 `t-<영어-slug>` id를 달아. 여러 명이 쓸 땐 용어집 담당이 id 목록을 먼저 확정하고, 나머지는 그 id로만 링크해.
- **뒤**:
  - 공통 패턴: EMA·stop-gradient·loss를 "누가 뭘 쓰나" 표로
  - pseudo code 모음
  - Physical AI 연결 (시험 범위 아님)
  - 마지막 체크 (D-1)

---

## 4. 양식 (파일·표기 규칙)

### 4.1 공통 표기

- 페이지는 **PDF 페이지 번호** `p.N`으로 써. 다른 강의를 가리키면 `L04 p.25`.
- 핵심은 `**굵게**`, 부연은 `← `, 슬라이드 밖 보충은 `>` 인용 블록.
- 수식: md에선 LaTeX(`$…$`, `$$…$$`), 학습 페이지에선 `<span class="math">` + `<sub>`/`<sup>` (MathJax 없음).
- 용어는 슬라이드 원문 영어를 살려. 정의 원문 문장은 카드당 1개까지만 (2.1 참고).

### 4.2 노트 `notes/NN_topic.md`

- 파일 이름 번호는 PDF 번호와 같게 해.
- **맨 위**:
  - `>` 한 줄 요약
  - 출처 (교수, PDF 페이지 수). 원 논문 학회 목록을 `> 보충: 원 논문 — …`으로 붙이면 좋아 (노트 05–07 방식).
  - **"이 강의의 큰 그림"** ASCII 흐름도 (슬라이드 목차 → 방법들 → 다음)
  - **핵심 질문** 목록
- **본문 섹션 번호 = 슬라이드 목차.**
  - 섹션 제목: `### 3.2 BYOL: Bootstrap Your Own Latent (p.30–34) — Grill et al., NeurIPS 2020`
  - 순서: 개념 → 정의/수식 → 직관 → 예시/실험 → 비교. 슬라이드를 그대로 옮기지 말고 재구성해.
- **끝**: 본문 마지막 섹션에 방법 비교 표 → `## 시험 대비 핵심 정리` (꼭 외울 수식 / 꼭 외울 정의 / 비교 포인트 / 예상 질문 + 모범답안 방향 / 필요하면 숫자 체크리스트)
- 그림은 `assets/lectureNN/`에 넣고 `<img src="../assets/lectureNN/…" width="600">`으로 써.

### 4.3 core idea · 문제 pool `exam/_parts/NN_*.md`

**섹션 네 개**: A. Core ideas / B. Must-know definitions & distinctions / C. Question pool (T/F·MCQ, `### Q1 [T/F]`) / D. Fill-in-the-blank pool (`### F1 [Blank]`)

- `core_ideas.md`는 각 파일의 A·B만 강의 순서로 모은 거야.
- A·B 본문은 영어 문장으로 쓰고, `한 줄`만 한국어로 써. B는 표가 아니라 `- **용어**: 정의` 목록이야.
- 분량은 강의당 C 20개 안팎 + D 10개 안팎 (중간 실적: 강의당 약 21 + 13).
- `pc_*.md`(pseudo code pool)는 강의별이 아니라 코드 계열별로 묶어 (InfoNCE / distill / consistency / pseudo label, 중간 59문항). 섹션은 A. Annotated pseudo code / B. Cross-method comparison / C. Question pool.

**A 블록** (강의 순서, 방법 하나에 블록 하나):

```markdown
### SimCLR (Chen et al., ICML 2020, p.23–29)
- **Problem**: …
- **Core idea**: …
- **vs. previous / key difference**: …
- **Keywords**: …
- 한 줄: (한국어)
```

**C·D 문항**:

```markdown
### Q1 [T/F]
Hard negatives are … but they provide less informative supervision than easy negatives.
**Answer**: False — hard negative는 … **더** informative ("Provide more informative supervision than easy negatives"). (p.6)
```

- 지문은 영어로, 정답 해설은 한국어로 쓰고 **슬라이드 원문 인용 + `p.N`**을 붙여.
- **함정 유형**:
  - 슬라이드 문장을 한 단어만 비틀기
  - 짝 뒤바꾸기 (student↔teacher, MSE↔KL)
  - 방법 이름 ↔ 아이디어 매칭
  - "Which is NOT …"
  - 표 수치는 비중 낮게
- **빈칸**은 철자까지 써야 하는 핵심 단어나 식을 비워. 정답엔 허용 답도 같이 적어.
  - 예: `irrelevant (accept: task-irrelevant, nuisance, redundant)`
- pool은 **작성자와 다른 에이전트가 독립 검수**해. 정답 오류가 제일 치명적이야.

### 4.4 모의고사 `exam/mock_quiz_N.md`

- **회차 구성은 최신 공지의 유형 비율 그대로** 해.
  - 중간 4–5회 예: 20문제 = T/F 6 + MCQ 7 + 빈칸 7, 그중 pseudo code 4
- 문항마다 `[L04]` 출처 태그(pseudo code면 `[L04·PC]`)와 `>` 답란을 달고, 정답은 맨 아래에 모아. (중간 땐 답란을 1회에만 나중에 추가했어. 처음부터 다 달아.)
- 정답 해설 끝에 출처 문항을 달아 (`← pool: 04_Contrastive_Learning_II Q1`).
- pool에서 뽑되 앞 회차와 겹치지 않게 해.
- **기말 전범위 모의고사는 쉬운 연습판 → 중간 수준 실전판 두 단계**로 만들어 (0.3 "전범위 모의고사에서 얻은 교훈"). 원본은 `exam/_mock_final/`.
- 푼 답은 `>` 답란에 적어.
  - 헷갈리면 `False?`처럼 `?`를 붙여. 맞았어도 `?` 붙은 문제는 다시 봐.
  - 틀린 문제는 해당 노트·카드로 돌아가.

### 4.5 pseudo code `exam/pseudocode.md`

- 슬라이드를 **전수 스캔**해서 Algorithm·코드 박스 목록을 확정해 (중간고사는 508p에서 9개).
  - 코드는 가족별로 묶어 (중간: PC1 InfoNCE / PC2 self-distillation / PC3 consistency / PC4 pseudo label).
  - 준-알고리즘(BYOL 단계·DeepCluster process)은 같은 가족 본문에 넣고, 나머지 번호·Step 절차는 부록 표로.
- 맨 앞에 **"한눈에 보기" 표**를 둬: 방법(강의 p.) · 형태 · **꼭 기억할 핵심 줄** · core idea 한 줄.
- 코드마다 표시할 것:
  - core idea가 드러나는 줄: `detach`/`no_grad`, momentum·EMA update, loss 식, `labels`, centering, bias correction …
  - 그 줄의 역할
  - 예상 빈칸 (`k = k.______()`)
- 공통 패턴(EMA · stop-gradient · labels · loss)과 함정 Top N을 따로 모아.

### 4.6 학습 페이지 뼈대 (`exam/_flow/base.html`)

단원 하나는 이 모양이야. 클래스 이름은 그대로 써야 스타일과 자동 번호가 붙어.

```html
<section id="l08">
  <div class="ch-head"><span class="ch-num">L08</span><h2>제목</h2><p class="ch-meta">NNp</p></div>
  <p class="ch-q"><span class="k">질문</span>이 강의가 던지는 질문 한 줄</p>
  <p>도입 문단 …</p>
  <h3>파트 제목 (슬라이드 목차)</h3>
  <div class="methods">
    <div class="m"><div><span class="m-name">BYOL</span><span class="m-src">Grill 2020 · p.30–34</span><small class="m-full"><span class="ab"><b>B</b>ootstrap <b>Y</b>our <b>O</b>wn <b>L</b>atent</span><span class="pt">논문 제목 (NeurIPS 2020)</span></small></div><div class="m-body">
      <p><span class="k">한 줄</span>…</p>
      <p><span class="k">문제</span>…</p>
      <p><span class="k">핵심</span>… <span class="math">ξ ← τξ + (1−τ)θ</span></p>
      <ol><li>어떻게 1</li><li>…</li></ol>
      <!--slot:l08-in01-->          ← 이 자리에 그림이 들어가 (5.2)
      <p><span class="k">차이</span>…</p>
    </div></div>
  </div>
  <div class="note rl"><span class="tag">RL로 번역</span><ul>…</ul></div>
  <div class="note trap"><span class="tag">시험 함정</span><ul>…</ul></div>
  <div class="note next"><span class="tag">다음으로</span><p>…</p></div>
  <div class="quiz"><p class="quiz-h">셀프 체크</p>
    <details class="q"><summary><span class="typ">T/F</span><span class="qs en">English statement.</span></summary><p class="ans"><b>False.</b> 한국어 해설 (p.N).</p></details>
  </div>
  <label class="done"><input type="checkbox" id="done-l08" data-done="l08">다 봤음</label>
</section>
```

- 용어집 항목: `<dt id="t-ema">EMA<small>L04 p.30</small></dt><dd>뜻 … <p><span class="k">예</span>…</p></dd>`
- 본문 약어: `TD<span class="fn">(<b>T</b>emporal <b>D</b>ifference)</span>`
- 직관·예시를 본문과 나누고 싶으면 `<div class="note easy"><span class="tag">예시로 보면</span><p>…</p></div>`를 써. 카드 하나에 많아야 1개야.

---

## 5. 시각자료

### 5.1 무엇을 넣나

- **우선순위**: ① 방법의 구조/파이프라인 figure ② 핵심 개념 도식 ③ 직관을 주는 예시 그림
- 결과표·수치표는 거의 안 넣어 (시험 비중이 낮아). 방법 하나에 0–2장이면 충분해.
- **슬라이드 crop**:
  - 해당 페이지를 `pdftoppm -r 150`으로 렌더하고, 그림 영역만 잘라 (제목줄·페이지 번호·로고는 빼).
  - 자른 뒤엔 **반드시 이미지를 직접 열어** 잘림·흐림을 확인해.
  - 파일 이름은 `assets/lectureNN/pNNN_<slug>.png`. 기존 asset은 덮어쓰지 말고 재사용을 먼저 해. 렌더 중간 파일은 리포 밖(scratchpad)에 둬.

### 5.2 어디에 넣나 — "설명하는 문단이 끝나는 바로 그 자리"

중간고사 땐 처음에 그림을 카드·표·목록 **뒤에 몰아서** 넣었다가, 나중에 그림·그래프 85개(슬라이드 그림 57 + 개념 그래프 28)를 전부 옮겼어. 기말엔 처음부터 이렇게 해.

- 그 그림이 보여 주는 내용을 설명하는 문단이 **끝난 직후**, **그 카드 안**에 넣어.
  - 구조 그림이면 보통 "어떻게" 목록 바로 뒤야. 목록 중간엔 끼우지 마.
- 계보 단계를 그린 그림은 **그 단계 안**에, 용어 그래프는 **그 용어 설명 안**에 넣어.
- **여러 방법을 비교하는 그림·그래프**만 비교 표 바로 뒤에 둬.
- **한 자리에 3개 넘게 쌓지 마.**
  - 같은 내용의 슬라이드 그림과 개념 그래프가 연달아 나오면 다른 문단으로 나눠 (예: Invariance vs Equivariance).
- 본문에 "위 그림", "아래 그래프" 같은 위치 표현은 쓰지 마. 그림을 가리키는 말은 캡션 안에서만 해.

### 5.3 크기 — 보이는 높이 기준

"좀 크다"는 피드백으로 정한 기준이야. 화면에 보이는 높이(= 폭 ÷ 가로세로비)가 **170–300px** 정도가 되게 해.

| 그림 모양 | 가로세로비 | 폭 (px) |
|---|---|---|
| 아주 넓음 | ≥ 2.5 | 440–520 |
| 중간 | 1.6–2.5 | 380–480 |
| 정사각형 근처 | 0.9–1.6 | 260–360 |
| 세로로 긺 | < 0.9 | 200–260 |

- **표가 기준이고, 170–300px는 대략적인 목표야.**
  - 띠 모양(≥ 3.5)은 100–150px, 세로로 긴 그림은 400px 근처까지 나와도 돼.
  - 그럴 땐 핵심 글자가 읽히는지 꼭 확인해. 안 읽히면 crop을 좁히거나 두 장으로 잘라.
- 카드 안은 약 500px까지, 페이지 기본 상한은 520px. 누르면 원본 크기로 확대돼 (lightbox).
- **너무 줄이면 핵심 글자가 안 읽혀.** 중간고사 땐 이 이유로 3장을 다시 키웠어 (Modern setup, FixMatch, consistency vs pseudo label).
- **접기(fold)는 보조 그림에만 써.** 핵심 그림을 접어 두면 놓쳐 (DINO attention 사례).

### 5.4 캡션 — "이 그림에서 뭘 봐야 하나"

- 처음 보는 사람 기준으로 써. 그림 내용을 나열하지 말고 **읽는 법**을 이 순서로 알려 줘.
  1. 읽는 방향 ("아래에서 위로 읽어", "위 줄이 online, 아래 줄이 target")
  2. 색·기호·화살표의 뜻 (`//` = stop-gradient, 점선 = EMA, 빨간 X = 버린 샘플)
  3. 핵심 한 줄 ("loss는 h가 아니라 z에서 걸리고, 끝나면 g는 버려")
  4. 근거 `L04 p.30`
- 보통 1–4문장, 구조 그림은 6문장까지 괜찮아. 길이보다 위 순서가 중요해.
- 슬라이드 그림 속 표기가 헷갈리면 캡션에서 짚어 ("여기서 τ는 temperature가 아니라 EMA 계수야").

### 5.5 개념 그래프 (직접 그린 그림·인터랙티브)

- **언제 그리나**:
  - 슬라이드 그림으로는 안 보이는 **변화**를 보여 줄 때. 예: τ를 바꾸면 softmax가 얼마나 뾰족해지나, momentum 값에 따른 EMA, ramp-up w(t), threshold가 올라가는 모양
  - 여러 방법을 **같은 그림 문법으로 비교**할 때
- **가짜 수치 금지.** 설명용 데이터로 그렸으면 `illustrative` 표시를 하고 캡션에 "개념 그림"이라고 적어.
- **그림 문법을 전 강의에서 통일해.**
  - 데이터: 작은 회색 박스
  - **gradient로 학습되는 network**: 파랑 실선 박스 (`.box-train`)
  - **EMA로만 갱신되는 network**: 회색 점선 박스 + "EMA" 점선 화살표
  - **stop-gradient**: 화살표 위 `//` + `sg`
  - loss: 둥근 박스 안에 이름 (InfoNCE, MSE, CE)
- **색은 의미로 써**: 핵심·학습되는 쪽 = 파랑(`--accent`), loss·주의 = 주황(`--trap`), RL 비유 = 보라(`--rl`), 정답·positive = 초록(`--ok`), 보조 = 회색(`--muted`).
  - 색은 **CSS 변수로만** 써. `fill="#123"`·`red` 같은 리터럴은 금지야. 그래야 라이트/다크가 같이 바뀌어.
- 그래프 조각 형식: JS는 IIFE 하나, CSS는 `#viz-…` 범위 안에서만, id 접두어 통일, 외부 라이브러리 금지. viewBox 폭 560–720, 글자 13px 이상, 파일 15KB 안팎. 자세한 형식은 `exam/_flow/SPEC.md` 3-B.
- 슬라이더는 "값을 바꿔 보면 감이 오는 것"에만 달아. 슬라이더를 안 건드려도 초기 상태 그대로 그림이 다 보여야 해.
- 너무 긴 그래프(1000px 이상)는 폭 상한을 줘.

### 5.6 확인

- 데스크톱(1280px), 폰(390px), 다크 모드 세 가지로 봐.
  - 그림만 보지 말고 **바로 위 문단과 같이** 찍어서 "이 문단이 이 그림을 설명하나"를 확인해.
  - 명령 예:
    1. `python3 -I exam/_flow/build.py --chapter l08`로 미리보기를 만들어.
    2. `python3 -I exam/_flow/shot.py exam/_flow/preview/chapter_l08_dark.html <scratchpad>/l08_dark.png --width 390 --height 20000`으로 찍어.
    3. `console: clean`을 확인하고 PNG를 직접 열어 봐.
- 폰에서 페이지 전체가 옆으로 밀리면 안 돼. 긴 수식이나 넓은 그래프가 주범이야.
- PDF판은 접힌 그림·정답을 전부 펼쳐서 만들어 (`python3 -I exam/_flow/pdf.py`).
  - **그림이 글자를 덮는지 검사**해. Chrome 인쇄 버그로 실제로 한 번 겹쳤어. 카드 본문의 grid 배치를 인쇄 때 block으로 바꿔서 고쳤어 (`pdf.py`).
  - 검사 방법: `pdfplumber`로 페이지마다 이미지 bbox와 단어 bbox가 30% 넘게 겹치는 곳을 찾고, 걸린 페이지는 렌더해서 눈으로 봐.

---

## 6. 중간고사 때 시행착오 → 기말엔 처음부터

| 겪은 문제 | 고친 방법 | 기말엔 |
|---|---|---|
| "아는 사람이 복습하는" 압축 톤이라 못 따라감 | 처음 배우는 사람 눈높이로 전면 재작성 (작성 11 + 검수 9) | **처음부터 쉬운 톤** (2장) |
| claude.ai 페이지엔 그림이 없어서 아쉬움 | 로컬 HTML에 슬라이드 그림 + 개념 그래프 | 처음부터 로컬 HTML |
| 방법·논문 약어가 뭔지 몰라 막힘 | 약어 풀네임 + 카드 밑 논문 제목 | 첫 작성 때 같이 (2.2) |
| 그림이 표·목록 뒤에 몰리고 큼 | 그림·그래프 85개를 설명 문단 옆으로 옮기고 크기 규칙 적용 | 처음부터 5.2–5.3대로 |
| 파트와 카드가 구분 안 됨 | 파트 번호 배지 + 밑줄, 카드 `파트-번호` | 처음부터 3.2대로 |
| 번호(`3-2`)만 보고는 어느 단원인지 모름 | 배지·요약 번호에 단원 번호 추가 (`4-3-2`) | 처음부터 `단원-파트-카드` (3.2) |
| 빈칸·pseudo code 공지를 늦게 들음 | pool·모의고사 새 형식 추가 | 공지는 그날 기록, 형식이 바뀌면 바로 반영 |
| 패드 손필기 중에 PDF 배치가 바뀌어 필기를 못 옮김 | (못 고침) 본문은 거의 같아서 옛 PDF로 계속 공부 | 필기용 PDF는 확정 후 버전 고정 (0.1) |
| PDF에서 그림이 글자를 덮음 | 인쇄용 CSS 수정 + 겹침 검사 (5.6) | PDF 만들 때마다 검사 |
| 슬라이드 학회 표기 오류 | 웹으로 확인해 실제 학회를 적고, 슬라이드 표기는 `← slide엔 …`으로 남김 | 인용 정보는 항상 확인 (2.6) |
| 시험장에서 답안 형식(T/F 이유 서술, 코드 빈칸)을 처음 봄 | 시험 후 복기 (`midterm_recall.md`) | 마지막 수업에서 답안 형식을 직접 묻기 + 영어 쓰기 연습 (7장) |

---

## 7. 중간고사 실제 출제 → 기말 대비 반영

> 2026-10-29 중간고사 복기 기준이야. 시험 모양·출제 패턴·기말 전략 전체는 `exam/midterm_recall.md`에 있어.
> 20문제 중 12개만 기억나서 강의별 비중은 참고만 해. 4.3–4.5와 겹치면 **이 장이 우선**이야.

| 유형 | 예상 | 실제 |
|---|---|---|
| T/F 10 | T/F만 고름 | **T/F + 이유 서술.** F면 무엇이 틀렸는지까지 (고친 문장까지 써 두면 안전) |
| MCQ 5 | 핵심 개념 | 모의퀴즈와 비슷하고 살짝 어려움. "X는 뭘 위해 있나" 유형 |
| 빈칸 5 | 슬라이드 Algorithm 박스의 단어 | **단순화해서 잘라 낸 짧은 코드 조각**, 빈칸은 보통 **1개 = 한 요소**(한 줄 전체 아님) + **그 과정 설명** |

- 20문제 중 15개가 영어로 **써야** 하는 문제였어. "쉽게 낸다"는 **개념 수준**이 basic이라는 뜻이었고, 쓰는 부담은 별개였어. 빈칸 자체는 가볍고 무게는 **설명**에 있어.
- 코드 4개 중 3개는 **슬라이드에 코드가 없는 방법**이었어: Rotation · InfoNCE · FixMatch · Mean Teacher 중 InfoNCE 말고 셋.
  - 계열마다 대표 방법 하나씩이야: pretext · contrastive · pseudo label · consistency.
  - 우리 pseudo code Top 5(MoCo · SimCLR · DivideMix · Π-model · DINO)에서 그대로 나온 건 없어. InfoNCE loss 줄만 겹쳤어.
  - Mean Teacher는 "코드 슬라이드가 없으니 오답 보기로만" 쓰기로 내렸는데, 그게 나왔어.
- 같은 방법이 개념 T/F와 코드로 **두 번** 나왔어 (Rotation, FixMatch). 표 수치·저자·학회는 하나도 없었어.

**맞힌 것 (유지)**
- 슬라이드 정의 문장을 뒤집는 함정: BYOL "without using negative samples", FreeMatch self-adaptive threshold, pretext "no manual annotation". BYOL은 준비 덕에 바로 F를 썼어.
- 범위를 꿰는 질문 "target은 어디서 오나?"(3.1): 기억난 12개 중 절반 넘게 "label·target을 누가 어떻게 만드나"였어.

**기말엔 이렇게 만든다**
- **T/F pool**: `**Answer**` 뒤에 `Why (EN)` 1–2문장을 붙이고, F면 `Corrected (EN)` 문장도 붙여. T에도 이유를 써. 한국어 해설은 그 뒤에.
- **code card**: 계열마다 대표 방법 하나씩, **4–8줄 핵심 조각** + **빈칸 1개(한 요소)** + **Process (EN)** 2–3문장. 길게 외우는 게 아니라 조각을 읽고 설명하는 연습이야.
  - dummy tensor로 돌려 본 코드만 써.
  - 빈칸 후보(한 요소): threshold·temperature `tau`, `no_grad`/`detach`, EMA 계수, label(`k`·`zeros`·`arange`), `argmax`, weak/strong 중 어느 view.
  - 설명 순서: 입력 view → target은 어디서 오나 → loss → 누가 update되나.
  - 슬라이드 코드 박스가 있는지로 고르지 마. 슬라이드의 pipeline 문장(예: Mean Teacher L06 p.24)을 코드로 옮겨.
- **부품 역할 표**: g, predictor, EMA teacher, threshold, τ … 마다 "What is it for?" 영어 1문장 + 빼면 어떻게 되나.
- **pipeline 순서**: 방법마다 영어 3–6단계 + target을 만드는 쪽 / gradient를 받는 쪽. 순서를 뒤집은 T/F도 같이 만들어.
- **모의고사**: 실제 비율대로 T/F 10 + MCQ 5 + code 5 (조각 + 빈칸 1개 + 설명). 답을 **영어로 써서** 채점해. 중간 땐 고르기·단어 빈칸뿐이었고 문장 쓰기는 0이었어.
- **줄일 것**: 표 수치, 저자·학회, 슬라이드 코드 줄 글자 외우기, "어느 방법 코드?" 식별 문제, 학습 페이지 그림 재배치. 그 시간을 쓰기 연습으로 돌려.
- **형식 확인**: 마지막 수업에서 답안 형식(T/F 이유 서술 여부, 빈칸이 코드인지)을 직접 물어. 수업 중 코드가 보이면 그날 기록해.

---

## 부록. 멀티에이전트로 만들 때

- **나누는 단위는 강의(단원)야.**
  - 순서: 작성(fan-out) → **작성자와 다른 에이전트가 독립 검수** → 내가 통합
  - 글쓰기·검수는 Opus, 기계적 배치(그림 자리·크기)와 넓은 조사는 Sonnet이 잘 맞았어.
- **작성자는 원본을 직접 고치지 않아.** 자기 몫의 조각 파일이나 계획(plan) 파일만 써.
  - 통합할 땐 스크립트로 검증해: 추가만 했나, 자리 문자열이 유일한가, 넣으면 안 되는 위치는 아닌가.
  - 동시에 여러 명이 같은 파일을 고치면 꼬여.
- **검수자에게 받을 것**: 심각도, 근거(`p.N`), **바로 반영할 수 있는 수정안**(대체 문장, 자리 문자열, 숫자). 그리고 "취향 차이로 부풀리지 말 것".
- **학습 페이지 조립 방식** (꼭 알고 시작):
  - 본문 원본은 `exam/_flow/base.html` 하나야. `exam/flow.html`은 `python3 -I exam/_flow/build.py`의 빌드 결과라 직접 고치면 다음 빌드 때 덮여. `base_src.html`은 옛 artifact용 사본이라 안 고쳐.
  - 그림·그래프는 본문에 직접 넣지 않아.
    - 넣을 자리에 `<!--slot:l08-in01-->`을 두고, `figs/l08.json`(`slot, src, alt, caption, page, width`, 선택 `fold`)과 `viz/l08.json`(`slot, file`)에 적으면 `build.py`가 채워.
    - 기존 slot id는 바꾸지 마 (`make_slots.py` 재실행 금지).
  - 파트·카드 번호는 CSS counter가 자동으로 붙여. 손으로 쓰지 마. `<section>` 바로 밑 `<h3>`가 파트, `.methods>.m`과 `.steps>li`가 카드야.
  - **새 강의를 넣을 때 손볼 곳 3개**:
    1. `base.html` CSS의 `:is(#l01,…,#l07)` 목록과 `#l08{--ch:"8"}` (단원 번호). 여기에 추가 안 하면 카드 번호·단원 번호가 안 붙어.
    2. 상단 nav(rail) 목차
    3. `build.py`의 `CODE_SLIDES` (pseudo code 슬라이드 목록)
- **도구 위치**:
  - 스킬: `git-pull-push`(커밋·푸시), `md-img-resize`(노트 이미지 폭), `recall-quiz`(노트로 복습 퀴즈. README 진도 표 "복습 퀴즈" 열이 아직 전부 ☐)
  - PDF 페이지 렌더: `lectures/_pages/` (100dpi png + txt, gitignore)
  - `exam/_flow/`: `build.py`(조립), `pdf.py`(PDF), `shot.py`(스크린샷)
  - `exam/_flow/work/{easy,abbr,inline}/`: 쉬운 톤 재작성 / 약어 풀네임 / 그림 배치 도구와 규칙
    - **gitignore라 이 컴퓨터에만 있어.** 기말 전에 `easy.py`·`abbr.py`·`inline.py`와 각 SPEC을 `exam/_flow/tools/`로 옮겨 커밋해 둬.

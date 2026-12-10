# 고급표현학습 (Advanced Representation Learning) — 2026-2학기

한양대 인공지능학과 대학원 **고급표현학습** 강의 정리 · 공부 · 시험 대비 리포.

## 구조

| 폴더 | 내용 |
|---|---|
| `lectures/` | 강의 원본 PDF (외부 공유 금지) |
| `notes/` | 강의별 정식 노트 `NN_topic.md` |
| `notes/_drafts/` | 페이지 청크별 초안 (멀티에이전트 산출물, 검증 완료) |
| `assets/lectureNN/` | 노트용 슬라이드 그림 |
| `exam/` (기말) | **L08부터 단원마다 추가** — **`final_recall.md` (기말 복기, 2026-12-10: 코드 1개 + 서술 3개)**, **`flow_final_v2.html` (학습 페이지 v2, 2026-12-07: 본문을 한국어로 풀어 쓰고 절반으로 줄인 판. 이걸로 공부)**, `flow_final.html` (v1, 영어 인용이 많은 원판, 소스 `_flow_final/`, v2 작업은 `_flow_final/work_v2/` → `python3 -I exam/_flow_final/work_v2/assemble.py`로 재빌드), `flow_final_v1.pdf` (v1 손필기용), `flow_final_v2.pdf` (v2 A4 PDF, 본문 8.6pt로 v1과 같은 글자 크기, 149쪽, `python3 -I exam/_flow_final/pdf_v2.py`), `core_ideas_final.md` (치트시트), `pseudocode_final.md` (code card), `mock_quiz_final_LNN.md` (단원 미니 모의고사), **`mock_quiz_final_practice.md` → `mock_quiz_final_real.md` (L08–L12 전범위 20문제 모의고사: 쉬운 연습판 → 중간 수준 실전판 순서로)**, `_parts/NN_*.md` (pool). 생성 스크립트는 `_tools/` |
| `exam/` (중간) | 시험 대비 — **`midterm_recall.md` (2026-10-29 중간고사 복기 + 기말 전략: 시험 모양·출제 패턴·기말에 할 것)**, **`PLAYBOOK.md` (자료 만드는 요령: 서술·구조·양식·시각자료, 기말 때 여기서 시작)**, **`flow.html` (7강 한 바퀴 학습 페이지: 처음 배우는 사람 눈높이로 용어·수식을 풀어 씀 + 슬라이드 그림 + 개념 그래프·인터랙티브, 브라우저로 열기 / 소스는 `_flow/`, 본문 원본은 `_flow/base.html`)**, **`flow.pdf` (같은 내용 A4 PDF, 접힌 슬라이드 그림·정답 전부 펼침, 목차 북마크 / `python3 -I exam/_flow/pdf.py`로 재생성)**, `core_ideas.md` (01–07 core idea 치트시트), **`pseudocode.md` (pseudo code 9개 총정리)**, `mock_quiz_1~3.md` (T/F·MCQ 20문제), **`mock_quiz_4~5.md` (빈칸·pseudo code 포함 새 형식)**, `_parts/` (강의별 pool: T/F·MCQ 139 + 빈칸 84, `pc_1~4` pseudo code pool 59 — 전부 Opus 독립 검수) |

## 진도 표

| # | 강의 | PDF | 초안 | 정식 노트 | 복습 퀴즈 | 시험 정리 |
|---|---|---|---|---|---|---|
| 01 | Introduction (W1) | 24p | ☑ | ☑ | ☐ | ☑ |
| 02 | Self-Supervised Learning | 80p | ☑ | ☑ | ☐ | ☑ |
| 03 | Contrastive Learning I | 74p | ☑ | ☑ | ☐ | ☑ |
| 04 | Contrastive Learning II | 72p | ☑ | ☑ | ☐ | ☑ |
| 05 | Contrastive Learning III | 76p | ☑ | ☑ | ☐ | ☑ |
| 06 | Semi-Supervised Learning I | 76p | ☑ | ☑ | ☐ | ☑ |
| 07 | Semi-Supervised Learning II | 106p | ☑ | ☑ | ☐ | ☑ |
| 08 | Weakly-Supervised Learning I | 41p | ☑ | ☑ | ☐ | ☑ |
| 09 | Weakly-Supervised Learning II | 96p | ☑ | ☑ | ☐ | ☑ |
| 10 | Active Learning I | 36p | ☑ | ☑ | ☐ | ☑ |
| 11 | Active Learning II | 33p | ☑ | ☑ | ☐ | ☑ |
| 12 | Masked Autoencoders (MAE) — 마지막 강의 | 43p | ☑ | ☑ | ☐ | ☑ |

## 평가 구조

- **영어 수업** (시험도 영어 전제)
- **기말 퀴즈: 2026-12-10 (W15)** — 범위 W10–W14 (Weakly-Supervised I·II, Active Learning I·II, MAE). 범위 강의 다섯 개(L08–L12) 정리 끝 (2026-12-03). MAE 슬라이드 p.43 "Next Week"(masked video·audio)는 L01 일정표상 W16 VideoMAE+라 기말 뒤 내용으로 보여. **형식: 교수님 "중간이랑 유형이 비슷할 거다" (2026-12-03 공지)** → 중간 실제 형식 기준으로 준비. **범위: 중간 이후 ~ 12/3 수업까지 = L08–L12, 비누적** (교수님 공지 2026-12-03) (`exam/midterm_recall.md` 5장)

- **중간고사 퀴즈: 2026-10-29 (목)** — 총 **20문제**, 쉽게 출제. 교수님: *"please study basic concept & core idea of the papers"* → 논문별 핵심 아이디어 위주
- 시험 있음 (상세 TBD — 강의계획서 확인 후 기입)
- **퀴즈**: 영어 출제, 주로 **T/F + 객관식(MCQ)**, 교수님 말로는 **어렵지 않을 것** (2026-10-15 전달받음)
- **추가 공지 (2026-10-22, 시험 전 마지막 수업)**: **빈칸 채우기(fill-in-the-blank)**도 출제, **pseudo code도 공부할 것**. 완전 서술형은 없을 듯
  - 슬라이드 pseudo code 9개: X-CLR (L03 p.67) · SimCLR (L04 p.25) · DINO (L04 p.40) · MoCo (L05 p.12) · CLIP (L05 p.35) · Π-model (L06 p.18) · Temporal Ensembling (L06 p.20) · Label Propagation (L07 p.11) · DivideMix (L07 p.54)

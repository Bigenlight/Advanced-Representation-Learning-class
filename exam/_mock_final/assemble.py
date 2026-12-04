"""Assemble the two full final mocks from parts/LNN.md.

    python3 -I exam/_mock_final/assemble.py            # writes exam/mock_quiz_final_practice.md, exam/mock_quiz_final_real.md
"""
import sys, re
sys.path.insert(0, __import__('os').path.dirname(__file__))
from mocklib import REPO, LECS, parse, check

D = {nn: parse(nn) for nn in LECS}
bad = {nn: check(nn, D[nn]) for nn in LECS}
assert not any(bad.values()), bad

TF_BOX = ['> T/F:', '>', '> Why:', '>', '> Corrected (False일 때):', '']
MC_BOX = ['> Answer:', '>', '> Why:', '']


def mcq_lines(q):
    # put each option on its own rendered line
    return q.replace('\n(', '  \n(')


def hint(h):
    return ['<details><summary>힌트</summary>', '', h, '', '</details>', '']


def build(kind):
    P = kind == 'P'
    o, key, n = [], [], 0
    order = [('TF1', 'T/F'), ('TF2', 'T/F')]
    items = []
    for nn in LECS:
        for s, t in order:
            items.append((nn, f'{kind}-{s}', t))
    items += [(nn, f'{kind}-MCQ', 'MCQ') for nn in LECS]
    items += [(nn, f'{kind}-CODE', 'Code') for nn in LECS]
    for nn, sec, t in items:
        n += 1
        q = D[nn][sec]
        tag = f'`[L{nn}·PC]`' if t == 'Code' else f'`[L{nn}]`'
        o.append(f'### {n}. [{t}] {tag}')
        if t == 'T/F':
            o += [q['Q'], '']
            if P: o += hint(q['HINT'])
            o += TF_BOX
        elif t == 'MCQ':
            o += [mcq_lines(q['Q']), '']
            if P: o += hint(q['HINT'])
            o += MC_BOX
        else:
            o += [q['Q'], '']
            if P:
                o += hint(q['HINT'])
                o += ['> Blank:', '>', '> Explain (문장 틀 완성):', '']
            else:
                o += ['> Blank:', '>', '> Process:', '']
        k = q['KEY'].strip()
        key.append(f'**{n}.** {tag} {k}\n')
    return o, key


HEAD_P = '''# 기말 연습 모의고사 — L08–L12 (워밍업, 쉬운 판)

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
> 출처: 강의마다 Opus 작성자가 슬라이드로 확인해 새로 쓰고, 다른 Opus가 정답을 가린 채 먼저 푼 뒤 대조·검수함. 코드는 torch dummy tensor로 실행 확인 (`exam/_mock_final/parts/test_LNN.py`) ({date}). 그다음 다른 Opus가 두 판 전체의 난이도를 따로 보고 문항 넷을 바꿨어. 페이지 번호는 `lectures/NN_*.pdf` 기준.
'''

HEAD_R = '''# 기말 실전 모의고사 — L08–L12 (중간 수준)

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
> 출처: 강의마다 Opus 작성자가 슬라이드로 확인해 새로 쓰고, 다른 Opus가 정답을 가린 채 먼저 푼 뒤 대조·검수함. 코드는 torch dummy tensor로 실행 확인 (`exam/_mock_final/parts/test_LNN.py`) ({date}). 그다음 다른 Opus가 두 판 전체의 난이도를 따로 보고 문항 넷을 바꿨어. 페이지 번호는 `lectures/NN_*.pdf` 기준.
'''

for kind, head, fn in [('P', HEAD_P, 'mock_quiz_final_practice.md'), ('R', HEAD_R, 'mock_quiz_final_real.md')]:
    body, key = build(kind)
    txt = '\n'.join([head.format(date='2026-12-03'), '---', ''] + body +
                    ['---', '', '<details>', '<summary><b>정답 · 모범 답안 · 채점 키워드</b> (다 쓴 뒤에 열어)</summary>', ''] +
                    key + ['</details>', ''])
    assert '______' in txt
    (REPO / 'exam' / fn).write_text(txt, encoding='utf8')
    print(fn, 'questions', sum(1 for l in body if re.match(r'### \d+\.', l)))

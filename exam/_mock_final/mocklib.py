"""Parse exam/_mock_final/parts/LNN.md — the source of the two full final mocks.

Format per lecture: 8 sections `## P-TF1 … ## P-CODE` (practice) and `## R-TF1 … ## R-CODE` (real),
each with `### Q` (+ `### HINT` for practice) and `### KEY`. Code questions are tested by parts/test_LNN.py.
"""
import pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
LECS = ['08', '09', '10', '11', '12']
SECS = ['P-TF1', 'P-TF2', 'P-MCQ', 'P-CODE', 'R-TF1', 'R-TF2', 'R-MCQ', 'R-CODE']
TITLES = {'08': 'Weakly-Supervised Learning I', '09': 'Weakly-Supervised Learning II',
          '10': 'Active Learning I', '11': 'Active Learning II', '12': 'Masked Autoencoders'}
EXPECT = {  # T/F·MCQ 정답 배정 (T/F 연습 5:5, 실전 T4:F6 / MCQ 글자 분산)
    '08': dict(P=('True', 'False', '(A)'), R=('False', 'True', '(C)')),
    '09': dict(P=('False', 'True', '(C)'), R=('False', 'False', '(D)')),
    '10': dict(P=('True', 'False', '(B)'), R=('True', 'False', '(A)')),
    '11': dict(P=('False', 'True', '(D)'), R=('False', 'True', '(B)')),
    '12': dict(P=('True', 'False', '(C)'), R=('False', 'True', '(C)')),
}


def parse(nn):
    txt = (HERE / 'parts' / f'L{nn}.md').read_text(encoding='utf8')
    # split on '## NAME' only outside code fences
    out, cur, buf, fence = {}, None, [], False
    for line in txt.split('\n'):
        if line.startswith('```'):
            fence = not fence
        m = None if fence else re.match(r'^## ([PR]-(?:TF1|TF2|MCQ|CODE))\s*$', line)
        if m:
            if cur: out[cur] = '\n'.join(buf)
            cur, buf = m.group(1), []
        elif cur:
            buf.append(line)
    if cur: out[cur] = '\n'.join(buf)
    assert list(out) == SECS, f'L{nn}: sections {list(out)}'
    res = {}
    for k, body in out.items():
        parts, sub, b2, fence = {}, None, [], False
        for line in body.split('\n'):
            if line.startswith('```'):
                fence = not fence
            m = None if fence else re.match(r'^### (Q|HINT|KEY)\s*$', line)
            if m:
                if sub: parts[sub] = '\n'.join(b2).strip()
                sub, b2 = m.group(1), []
            elif sub:
                b2.append(line)
        if sub: parts[sub] = '\n'.join(b2).strip()
        want = ['Q', 'HINT', 'KEY'] if k.startswith('P-') else ['Q', 'KEY']
        assert list(parts) == want, f'L{nn} {k}: subsections {list(parts)}'
        res[k] = parts
    return res


def answer_token(key):
    m = re.search(r'^\*\*Answer\*\*:\s*(\S+)', key, re.M)
    assert m, 'no Answer line'
    return m.group(1)


def check(nn, d):
    e = EXPECT[nn]
    got_p = tuple(answer_token(d[s]['KEY']) for s in ('P-TF1', 'P-TF2', 'P-MCQ'))
    got_r = tuple(answer_token(d[s]['KEY']) for s in ('R-TF1', 'R-TF2', 'R-MCQ'))
    probs = []
    if got_p != e['P']: probs.append(f'practice answers {got_p} != {e["P"]}')
    if got_r != e['R']: probs.append(f'real answers {got_r} != {e["R"]}')
    for s in SECS:
        q, k = d[s]['Q'], d[s]['KEY']
        if 'CODE' in s:
            if q.count('______') != 1: probs.append(f'{s}: blank count {q.count("______")}')
            if '```python' not in q: probs.append(f'{s}: no code block')
        if 'MCQ' in s and not all(f'({c})' in q for c in 'ABCD'): probs.append(f'{s}: options')
        if 'TF' in s and answer_token(k) == 'False' and 'Corrected (EN)' not in k: probs.append(f'{s}: no Corrected')
        if '채점 키워드' not in k: probs.append(f'{s}: no 채점 키워드')
        if not re.search(r'p\.\d', k): probs.append(f'{s}: no p.N')
    return probs

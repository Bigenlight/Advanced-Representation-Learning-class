"""Answer-hidden sheet for one lecture (for a blind reviewer): python3 -I exam/_mock_final/blind.py 08 OUT.md"""
import sys
sys.path.insert(0, __import__('os').path.dirname(__file__))
from mocklib import parse, check, TITLES
import pathlib

nn = sys.argv[1]
d = parse(nn)
probs = check(nn, d)
print('format problems:', probs or 'none')
o = [f'# L{nn} {TITLES[nn]} — 정답 가린 문제지', '']
for s, label in [('P-TF1', '연습 T/F 1'), ('P-TF2', '연습 T/F 2'), ('P-MCQ', '연습 MCQ'), ('P-CODE', '연습 코드'),
                 ('R-TF1', '실전 T/F 1'), ('R-TF2', '실전 T/F 2'), ('R-MCQ', '실전 MCQ'), ('R-CODE', '실전 코드')]:
    o += [f'## {s} ({label})', d[s]['Q'], '']
    if 'HINT' in d[s]:
        o += [f'(힌트: {d[s]["HINT"]})', '']
out = pathlib.Path(sys.argv[2]); out.write_text('\n'.join(o), encoding='utf8')
print('wrote', out)

#!/usr/bin/env python3
"""Restore placeholders, stitch chunks into ../base_v2.html, then build exam/flow_final_v2.html.
usage: python3 -I assemble.py [--only CHUNK,...]   (--only: use edited text just for these chunks, original for the rest)"""
import json, pathlib, re, subprocess, sys
W = pathlib.Path(__file__).resolve().parent
F = W.parent
base = (F / 'base.html').read_text(encoding='utf-8')
man = json.load(open(W / 'manifest.json'))
only = None
if '--only' in sys.argv:
    only = set(sys.argv[sys.argv.index('--only') + 1].split(','))
out = []
for m in man:
    n = m['name']
    if not m['edit'] or (only is not None and n not in only):
        out.append(base[m['start']:m['end']]); continue
    e = (W / f'{n}.html').read_text(encoding='utf-8')
    keep = json.load(open(W / f'{n}.keep.json'))
    e = re.sub(r'<!--keep:([^>]+)-->', lambda mm: keep[mm.group(1)], e)
    assert '<!--keep:' not in e
    out.append(e)
html = ''.join(out)

def enw_blocks(h):
    """yield (id, start, end) of each <div class="enw" id=...> block (matched by div depth)."""
    for m in re.finditer(r'<div class="enw" id="([^"]+)">', h):
        depth = 0
        for t in re.finditer(r'<div\b|</div\s*>', h[m.start():]):
            depth += 1 if t.group(0).startswith('<div') else -1
            if depth == 0:
                yield m.group(1), m.start(), m.start() + t.end(); break

ORIG_ENW = {i: base[a:b] for i, a, b in enw_blocks(base)}

def fold_enw(h):
    """Put back the ORIGINAL 영어로 써 보기 block (English practice, kept as-is) and wrap it in a closed <details>."""
    res, pos = [], 0
    for i, a, b in list(enw_blocks(h)):
        res.append(h[pos:a])
        res.append('<details class="slide more enw-fold"><summary>영어로 써 보기 (pipeline · 답안 틀 · 질문) — 쓰기 연습할 때 열어</summary>'
                   + ORIG_ENW[i] + '</details>')
        pos = b
    res.append(h[pos:])
    return ''.join(res)

html = fold_enw(html)
NOTE = ('<p class="local-note"><b>v2 (12/7)</b>: 본문을 한국어로 풀어 쓰고 분량을 절반쯤으로 줄인 판이야. '
        '카드 끝의 회색 <b>원문</b> 줄은 T/F로 비틀어 나올 만한 슬라이드 정의 문장 하나야. '
        '영어 문장 연습은 맨 끝 <a href="#last">마지막 체크</a>에서 해. 접힌 박스(영어 모범답안·연습문제)는 그대로 뒀어.</p>\n      ')
assert html.count('<p class="thesis">') >= 1
html = html.replace('<p class="thesis">', NOTE + '<p class="thesis">', 1)
(F / 'base_v2.html').write_text(html, encoding='utf-8')
print('base_v2.html', len(html), 'chars (orig', len(base), ')')
subprocess.run([sys.executable, '-I', str(F / 'build.py'), '--base', str(F / 'base_v2.html'), '--name', 'flow_final_v2.html'], check=True)

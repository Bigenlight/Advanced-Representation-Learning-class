#!/usr/bin/env python3
"""Check an edited chunk against its original.  usage: python3 -I validate.py CHUNK [CHUNK ...]
Errors (must be 0): placeholder/slot sequence, ids, tag balance, dead links, card count, >1 원문 per card.
Info: visible text before/after, Latin-letter share, leftover English quotes outside 원문 lines."""
import collections, json, pathlib, re, sys
W = pathlib.Path(__file__).resolve().parent
BASE = (W.parent / 'base.html').read_text(encoding='utf-8')
ALL_IDS = set(re.findall(r'\bid="([^"]+)"', BASE))
TAGS = 'div section figure table thead tbody tr td th ul ol li p span b a h2 h3 h4 small em strong sub sup i u mark'.split()

def visible(h):
    h = re.sub(r'<!--[\s\S]*?-->', ' ', h)
    h = re.sub(r'<[^>]+>', ' ', h)
    return re.sub(r'\s+', ' ', h)

def nonws(t): return len(re.sub(r'\s', '', t))

def eng_quotes(h):
    h2 = re.sub(r'<p class="src-q">[\s\S]*?</p>', ' ', h)
    t = visible(h2).replace('&quot;', '"')
    out = []
    for q in re.findall(r'["“]([^"”]{20,})["”]', t):
        lat = len(re.findall(r'[A-Za-z]', q)); han = len(re.findall(r'[가-힣]', q))
        if lat > 15 and lat > 3 * han and len(q.split()) >= 5:
            out.append(q.strip())
    return out

def balance(h):
    c = {}
    for t in TAGS:
        o = len(re.findall(r'<' + t + r'(?=[\s>/])', h)); cl = len(re.findall(r'</' + t + r'\s*>', h))
        c[t] = o - cl
    return c

def check(n):
    o = (W / f'{n}.orig.html').read_text(encoding='utf-8')
    e = (W / f'{n}.html').read_text(encoding='utf-8')
    err = []
    if re.findall(r'<!--keep:[^>]+-->', o) != re.findall(r'<!--keep:[^>]+-->', e):
        err.append('keep placeholder sequence changed (<!--keep:..--> = 접힌 박스·코드 자리, 그대로 둬야 해)')
    if re.findall(r'<!--slot:[^>]+-->', o) != re.findall(r'<!--slot:[^>]+-->', e):
        err.append('slot marker sequence changed (<!--slot:..--> = 그림 자리)')
    io = collections.Counter(re.findall(r'\bid="([^"]+)"', o)); ie = collections.Counter(re.findall(r'\bid="([^"]+)"', e))
    if io != ie:
        err.append(f'ids changed: missing={sorted((io-ie).elements())} added={sorted((ie-io).elements())}')
    bo, be = balance(o), balance(e)
    diff = {t: (bo[t], be[t]) for t in TAGS if bo[t] != be[t]}
    if diff:
        err.append(f'tag open/close balance changed (tag: orig, new): {diff}')
    for bad in ('<details', '<pre', '<svg', '<script', '<style'):
        if bad in e:
            err.append(f'new {bad} found')
    dead = sorted({h for h in re.findall(r'href="#([^"]+)"', e) if h not in ALL_IDS})
    if dead:
        err.append(f'dead links: {dead}')
    cards = re.split(r'(?=<div class="m" id=")', e)
    for c in cards[1:]:
        cid = re.match(r'<div class="m" id="([^"]+)"', c).group(1)
        k = c.count('class="src-q"')
        if k > 1:
            err.append(f'card {cid}: 원문 줄 {k}개 (최대 1개)')
    vo, ve = nonws(visible(o)), nonws(visible(e))
    te = visible(e)
    lat = len(re.findall(r'[A-Za-z]', te)); han = len(re.findall(r'[가-힣]', te))
    q = eng_quotes(e)
    print(f'[{n}] visible {vo} -> {ve} ({ve/max(vo,1):.0%}) | latin share {lat/max(lat+han,1):.0%} | 원문 lines {e.count(chr(34)+"src-q"+chr(34))} | leftover English quotes {len(q)}')
    for x in q[:8]:
        print('    quote:', x[:110])
    for x in err:
        print('  ERROR:', x)
    return not err

ok = all([check(n) for n in sys.argv[1:]])
print('OK' if ok else 'FIX ERRORS ABOVE')
sys.exit(0 if ok else 1)

#!/usr/bin/env python3
"""Replace <details>/<pre>/<svg> blocks in each editable chunk with <!--keep:NAME-k--> placeholders."""
import json, pathlib, re
W = pathlib.Path(__file__).resolve().parent
man = json.load(open(W / 'manifest.json'))
PAT = re.compile(r'<details\b[\s\S]*?</details>|<pre\b[\s\S]*?</pre>|<svg\b[\s\S]*?</svg>')
for m in man:
    if not m['edit']:
        continue
    n = m['name']
    raw = (W / f'{n}.orig.html').read_text(encoding='utf-8') if (W / f'{n}.raw.html').exists() is False else (W / f'{n}.raw.html').read_text(encoding='utf-8')
    (W / f'{n}.raw.html').write_text(raw, encoding='utf-8')
    keep = {}
    def rep(mm):
        k = f'{n}-{len(keep)+1}'
        keep[k] = mm.group(0)
        return f'<!--keep:{k}-->'
    ph = PAT.sub(rep, raw)
    assert '<details' not in ph or True
    (W / f'{n}.orig.html').write_text(ph, encoding='utf-8')
    (W / f'{n}.html').write_text(ph, encoding='utf-8')
    json.dump(keep, open(W / f'{n}.keep.json', 'w'), ensure_ascii=False)
    print(n, len(raw), '->', len(ph), 'keep', len(keep))

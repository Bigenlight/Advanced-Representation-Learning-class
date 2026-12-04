#!/usr/bin/env python3
"""Run the two L09 mock-exam code questions (P-CODE, R-CODE) on dummy tensors.

    ~/miniconda3/envs/acl/bin/python -I <WORK>/parts/test_L09.py

The ```python block of each question is read from L09.md as written, the
single blank `______` is replaced by the answer (or by a wrong option), and
the code is exec'd. Then the properties claimed in the KEY are asserted.
"""
import pathlib, re
import torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
MD = (HERE / 'L09.md').read_text()

N_OK = 0
def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print(f'  ok  {msg}')

def section(name):
    m = re.search(rf'^## {name}\n(.*?)(?=^## |\Z)', MD, re.S | re.M)
    assert m, f'section {name} not found'
    return m.group(1)

def code(name, fill):
    m = re.search(r'```python\n(.*?)```', section(name), re.S)
    assert m, f'{name}: no python block'
    src = m.group(1)
    assert src.count('______') == 1, f'{name}: expected exactly one blank'
    return src.replace('______', fill)

def n_lines(name):
    m = re.search(r'```python\n(.*?)```', section(name), re.S)
    return len([l for l in m.group(1).splitlines() if l.strip()])

# ---------------------------------------------------------------- format
print('format')
names = re.findall(r'^## (\S+)', MD, re.M)
check(names == ['P-TF1', 'P-TF2', 'P-MCQ', 'P-CODE', 'R-TF1', 'R-TF2', 'R-MCQ', 'R-CODE'],
      'eight sections in the fixed order')
for n in names:
    subs = re.findall(r'^### (\S+)', section(n), re.M)
    want = ['Q', 'HINT', 'KEY'] if n.startswith('P-') else ['Q', 'KEY']
    check(subs == want, f'{n}: subsections {want}')
ans = {n: re.search(r'^\*\*Answer\*\*: (\S+)', section(n), re.M).group(1) for n in names}
check([ans[n] for n in ['P-TF1', 'P-TF2', 'R-TF1', 'R-TF2']] == ['False', 'True', 'False', 'False'],
      'T/F answers: P F·T, R F·F')
check(ans['P-MCQ'] == '(C)' and ans['R-MCQ'] == '(D)', 'MCQ answers: P (C), R (D)')
check(ans['P-CODE'] == '`heat`' and ans['R-CODE'] == '`mean`', 'code answers in the md: heat, mean')
for n in ['P-TF1', 'R-TF1', 'R-TF2']:
    check('**Corrected (EN)**' in section(n), f'{n} (False) has Corrected (EN)')
bank = re.findall(r'`([^`]+)`', re.search(r'^Word bank: (.*)$', section('P-CODE'), re.M).group(1))
check(bank == ['heat', '1 - heat', 'torch.rand_like(heat)'], 'P-CODE word bank = answer + 2 wrong options')
check(4 <= n_lines('P-CODE') <= 6, f'P-CODE has {n_lines("P-CODE")} lines (4-6)')
check(4 <= n_lines('R-CODE') <= 8, f'R-CODE has {n_lines("R-CODE")} lines (4-8)')
check('Fill in the blank and explain what this code does.' in section('R-CODE'), 'R-CODE instruction as in the midterm')

# ---------------------------------------------------------------- P-CODE: adversarial erasing
print('P-CODE adversarial erasing loop')
H = W = 12
bg = 0.05
levels = [1.0, 0.6, 0.35, 0.2]          # toy object: head (most discriminative) -> body -> ... -> legs
img = torch.full((3, H, W), bg)
part = {}
for i, v in enumerate(levels):
    m = torch.zeros(H, W, dtype=torch.bool)
    m[2 + 2 * i: 4 + 2 * i, 3:9] = True
    img[:, m] = v
    part[v] = m
obj = torch.stack(list(part.values())).any(0)

def run_ae(fill, seed=0):
    torch.manual_seed(seed)
    seen_x, seen_heat = [], []
    def train_classifier(x, labels):   # dummy: remembers which image it was retrained on
        seen_x.append(x.clone())
        return 'net'
    def cam(net, x, c):                # toy heatmap: brightness scaled to 0..1 (the classifier relies on the brightest part)
        h = x.mean(0)
        h = h / h.max()
        seen_heat.append(h.clone())
        return h
    ns = dict(torch=torch, x=img.clone(), mined=torch.zeros(H, W, dtype=torch.bool), T=3, tau=0.7,
              labels=torch.tensor([1.]), c=0, train_classifier=train_classifier, cam=cam,
              mean_pixel=torch.zeros(3, 1))   # inputs are mean-subtracted, so the mean pixel is 0
    exec(code('P-CODE', fill), ns)
    return ns, seen_x, seen_heat

ns, xs, heats = run_ae('heat')
check(len(xs) == 3, 'the classifier is retrained T = 3 times')
F1 = heats[0] > 0.7
check(torch.equal(F1, part[1.0]), 'step 1 erases exactly the most discriminative part (highest heatmap)')
check(bool((xs[1][:, part[1.0]] == 0).all()), 'step 2 retrains on the image with that part erased (I_2)')
check(torch.equal(heats[1] > 0.7, part[0.6]) and torch.equal(heats[2] > 0.7, part[0.35]),
      'each next step finds a new object part (body, then lower body)')
sizes = [int((x == 0).all(0).sum()) for x in xs] + [int(ns['mined'].sum())]
check(sizes == [0, 12, 24, 36], f'mined region grows step by step: {sizes}')
check(torch.equal(ns['mined'], part[1.0] | part[0.6] | part[0.35]), 'mined = union of the three erased parts')
check(not (ns['mined'] & ~obj).any(), 'nothing outside the object is mined')
check(bool((ns['x'][:, ns['mined']] == 0).all()), 'every mined pixel is erased with the mean pixel')

ns_w, xs_w, heats_w = run_ae('1 - heat')
check(not (ns_w['mined'] & part[1.0]).any(), 'wrong `1 - heat`: the most discriminative part is never erased')
check(bool((ns_w['mined'] & ~obj).any()), 'wrong `1 - heat`: background pixels get mined')
check(torch.equal(ns_w['x'][:, part[1.0]], img[:, part[1.0]]), 'wrong `1 - heat`: the classifier keeps seeing the same head')

ns_r, xs_r, _ = run_ae('torch.rand_like(heat)', seed=0)
F1_r = (xs_r[1] == 0).all(0)
check(not torch.equal(F1_r, part[1.0]), 'wrong `torch.rand_like(heat)`: step 1 does not erase the top region')
check(bool((ns_r['mined'] & ~obj).any()), 'wrong `torch.rand_like(heat)`: background pixels get mined')
ns_r2, _, _ = run_ae('torch.rand_like(heat)', seed=1)
check(not torch.equal(ns_r['mined'], ns_r2['mined']), 'wrong `torch.rand_like(heat)`: the erased region depends on the random seed, not on the heatmap')

# ---------------------------------------------------------------- R-CODE: CAM with GAP
print('R-CODE GAP classifier + CAM')
K, C, Hh, Ww = 4, 3, 8, 8
c = 1
img2 = torch.zeros(3, Hh, Ww)
img2[0, 2:5, 3:6] = 1.0                        # a red square = the object of class c
sq = torch.zeros(Hh, Ww, dtype=torch.bool)
sq[2:5, 3:6] = True

def make_models():
    torch.manual_seed(0)
    backbone = nn.Sequential(nn.Conv2d(3, K, 1), nn.ReLU())
    fc = nn.Linear(K, C)
    with torch.no_grad():
        backbone[0].weight[0].zero_(); backbone[0].weight[0, 0] = 2.0; backbone[0].bias[0] = 0.0  # channel 0 = red detector
        fc.weight[c].zero_(); fc.weight[c, 0] = 1.5                                               # class c uses channel 0
    return backbone, fc

def run_cam(fill):
    backbone, fc = make_models()
    ns = dict(torch=torch, F=F, backbone=backbone, fc=fc, img=img2, labels=torch.tensor([0., 1., 0.]), c=c)
    exec(code('R-CODE', fill), ns)
    return ns, backbone, fc

ns, backbone, fc = run_cam('mean')
feat, logits, cam = ns['feat'], ns['logits'], ns['cam']
check(feat.shape == (K, Hh, Ww) and logits.shape == (C,), 'feat [K, h, w], logits [C]')
check(cam.shape == (Hh, Ww), 'cam is a spatial map [h, w] for one class')
check(abs(float(cam.max()) - 1) < 1e-6 and float(cam.min()) >= 0, 'cam scaled to 0..1')
with torch.no_grad():
    raw = {k: torch.einsum('k,khw->hw', fc.weight[k], feat) for k in range(C)}
check(all(torch.allclose(logits[k], raw[k].mean() + fc.bias[k], atol=1e-5) for k in range(C)),
      'with GAP: every class score = spatial mean of that class map + bias (one map per class)')
check(sq[divmod(int(cam.argmax()), Ww)], 'the CAM peak lies inside the object of class c')
check(float(cam[sq].mean()) > float(cam[~sq].mean()) + 0.5, 'CAM is high on the object, low elsewhere')
check(backbone[0].weight.grad is not None and float(backbone[0].weight.grad.abs().sum()) > 0
      and float(fc.weight.grad.abs().sum()) > 0, 'the image-label loss updates backbone and fc')
check(not cam.requires_grad, 'the CAM itself needs no separate gradient calculation (read out under no_grad)')

for wrong in ['amax', 'sum']:
    ns_w, _, fc_w = run_cam(wrong)
    with torch.no_grad():
        raw_w = torch.einsum('k,khw->hw', fc_w.weight[c], ns_w['feat'])
    check(not torch.allclose(ns_w['logits'][c], raw_w.mean() + fc_w.bias[c], atol=1e-3),
          f'`{wrong}`: class score != CAM mean + bias, so this is not the slide\'s GAP')
ns_s, _, fc_s = run_cam('sum')
with torch.no_grad():
    raw_s = torch.einsum('k,khw->hw', fc_s.weight[c], ns_s['feat'])
check(torch.allclose(ns_s['logits'][c], raw_s.sum() + fc_s.bias[c], atol=1e-4),
      '`sum` is sum pooling: score = CAM sum + bias (h*w times the average), not GAP')

print('checks', N_OK)

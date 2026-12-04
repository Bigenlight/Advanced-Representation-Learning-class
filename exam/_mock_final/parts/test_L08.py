#!/usr/bin/env python3
"""Run the two L08 code questions (P-CODE, R-CODE) of L08.md on dummy tensors.

    ~/miniconda3/envs/acl/bin/python -I test_L08.py

The ```python block of each section is read from L08.md as written, the single
blank `______` is replaced by the Answer (or by a wrong option), and the code is
exec'd. Then the properties claimed in the KEY are asserted.
"""
import math, pathlib, re
import torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
MD = (HERE / 'L08.md').read_text(encoding='utf8')

N_OK = 0
def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print(f'  ok  {msg}')

def section(name):
    m = re.search(rf'^## {name}\s*\n(.*?)(?=^## [PR]-|\Z)', MD, re.S | re.M)
    assert m, f'{name} not found'
    return m.group(1)

def code(name):
    m = re.search(r'```python\n(.*?)```', section(name), re.S)
    assert m, f'{name}: no python block'
    return m.group(1)

def answer(name):
    m = re.search(r'^\*\*Answer\*\*: `([^`]+)`', section(name), re.M)
    assert m, f'{name}: no Answer'
    return m.group(1)


# ================= P-CODE: relaxed max (log-sum-exp), p.22 =================
print('P-CODE  log-sum-exp bag score + hinge')
P = code('P-CODE')
check(P.count('______') == 1, 'P-CODE has exactly one blank')
check(answer('P-CODE') == 'logsumexp', 'P-CODE Answer in the md is `logsumexp`')
check(all(w in section('P-CODE') for w in ['`logsumexp`', '`amax`', '`mean`']), 'word bank = logsumexp / amax / mean')

POS = [3.0, 2.9, -1.0, -2.0]   # two high-scoring proposals, two background-like ones
NEG = [-0.5, -3.0, -4.0]

def run_p(fill, pos=POS, neg=NEG, delta=5.0, A=None):
    fp = torch.tensor(pos)[:, None].requires_grad_()
    fn = torch.tensor(neg)[:, None].requires_grad_()
    ns = dict(torch=torch, F=F, delta=delta, feats_pos=fp, feats_neg=fn,
              A=(lambda f: f * 1.0) if A is None else A)   # identity A -> feats.grad = dLoss/dA(x_b)
    exec(P.replace('______', fill), ns)
    gp = fp.grad.squeeze(1) if fp.grad is not None else None
    gn = fn.grad.squeeze(1) if fn.grad is not None else None
    return ns, gp, gn

ns, gp, gn = run_p('logsumexp')
s = torch.tensor(POS)
v = ns['bag_score'](s)
check(s.max() <= v <= s.max() + math.log(len(POS)), f'bag score {v:.3f} lies in [max, max + log B] (a soft max)')
check(torch.allclose(-gp, torch.softmax(s, 0), atol=1e-6), 'positive-image gradient = softmax of the scores')
check(bool((gp[:2].abs() > 0.4).all()) and bool((gp[2:].abs() < 0.02).all()),
      f'gradient goes to the two high-scoring proposals {gp.abs().tolist()}, ~0 to low ones')
check(int((gp.abs() > 0.1).sum()) == 2, 'more than one proposal gets a real share (hedge your bets)')
check(bool((gp < 0).all()) and bool((gn > 0).all()), 'descent raises positive-image scores, lowers negative-image scores')
check(torch.allclose(gn, torch.softmax(torch.tensor(NEG), 0), atol=1e-6), 'negative image: gradient also spread by softmax')
ns0, gp0, gn0 = run_p('logsumexp', pos=POS, neg=[-3.0, -4.0, -5.0], delta=1.0)
check(ns0['loss'].item() == 0.0 and bool((gp0 == 0).all()) and bool((gn0 == 0).all()),
      'margin met (pos > Δ, neg < −Δ) -> hinge loss 0, no update')
torch.manual_seed(0)
A_lin = nn.Linear(4, 1)
fp = torch.randn(5, 4); fn = torch.randn(3, 4)
nsA = dict(torch=torch, F=F, delta=5.0, feats_pos=fp, feats_neg=fn, A=A_lin)
exec(P.replace('______', 'logsumexp'), nsA)
check(A_lin.weight.grad is not None and A_lin.weight.grad.abs().sum() > 0, 'the loss updates the appearance model A')

print('P-CODE  wrong options from the word bank')
_, gp_a, _ = run_p('amax')
check(int((gp_a != 0).sum()) == 1 and gp_a[0] == -1, f'`amax`: hard max, gradient only to the top proposal {gp_a.tolist()}')
check(not torch.allclose(gp_a, gp), '`amax` gives a different update than `logsumexp`')
_, gp_m, _ = run_p('mean')
check(torch.allclose(gp_m, torch.full((4,), -0.25)), f'`mean`: every proposal, even background ones, gets 1/B {gp_m.tolist()}')
check(abs(float(gp_m[3])) > 10 * abs(float(gp[3])), '`mean` pushes the lowest-scoring proposal >10x harder than `logsumexp`')


# ================= R-CODE: WSDDN two-stream head, p.34, 36 =================
print('R-CODE  WSDDN: two softmaxes -> product -> sum over proposals -> image label')
R = code('R-CODE')
check(R.count('______') == 1, 'R-CODE has exactly one blank')
check(answer('R-CODE') == 'sum', 'R-CODE Answer in the md is `sum`')

def run_r(fill, fc_cls, fc_det, x, labels):
    ns = dict(torch=torch, F=F, fc_cls=fc_cls, fc_det=fc_det, x=x, labels=labels)
    exec(R.replace('______', fill), ns)
    return ns

torch.manual_seed(0)
Rn, D, C = 5, 6, 3
fc_cls, fc_det = nn.Linear(D, C), nn.Linear(D, C)
x = torch.randn(Rn, D)
labels = torch.tensor([1., 0., 1.])
x_feat = x.clone().requires_grad_()          # stands for RoI-pooled features from the pre-trained network
ns = run_r('sum', fc_cls, fc_det, x_feat, labels)
y, s_cls, s_det = ns['y'], ns['s_cls'], ns['s_det']
check(y.shape == (C,), 'image-level scores y: [C] (one per class, no region axis)')
check(torch.allclose(s_cls.sum(1), torch.ones(Rn)), 'classification stream: each region sums to 1 over classes')
check(torch.allclose(s_det.sum(0), torch.ones(C)), 'localization stream: each class sums to 1 over regions (compares regions)')
lo, hi = s_cls.min(0).values, s_cls.max(0).values
check(bool(((y >= lo - 1e-6) & (y <= hi + 1e-6)).all()), 'y[c] = weighted average of s_cls[:, c] (weights s_det[:, c])')
check(bool(((y > 0) & (y < 1)).all()), f'y already in (0, 1) without the clamp {y.tolist()}')
check(labels.shape == (C,), 'target = image-level labels only, shape [C]')
check(fc_cls.weight.grad.abs().sum() > 0 and fc_det.weight.grad.abs().sum() > 0,
      'gradient reaches both streams (end to end)')
check(x_feat.grad is not None and x_feat.grad.abs().sum() > 0, 'gradient also reaches the region features, i.e. the network below')

# weak supervision -> localization: train only with image labels, then read the proposal scores
torch.manual_seed(1)
D2 = C + 1                                   # feature = one-hot of {class 0, 1, 2, background} + noise
def make_image(present):
    feats = torch.zeros(Rn, D2); feats[:, C] = 1.0
    where = torch.randperm(Rn)[:len(present)]
    for c, r in zip(present, where):
        feats[r] = 0.0; feats[r, c] = 1.0
    y_img = torch.zeros(C); y_img[list(present)] = 1.0
    return feats + 0.1 * torch.randn(Rn, D2), y_img, where
fc_cls2, fc_det2 = nn.Linear(D2, C), nn.Linear(D2, C)
opt = torch.optim.Adam(list(fc_cls2.parameters()) + list(fc_det2.parameters()), lr=0.05)
code_r = compile(R.replace('______', 'sum'), 'R-CODE', 'exec')
for step in range(400):
    k = int(torch.randint(1, 3, ()))
    present = torch.randperm(C)[:k].tolist()
    feats, y_img, _ = make_image(present)
    nst = dict(torch=torch, F=F, fc_cls=fc_cls2, fc_det=fc_det2, x=feats, labels=y_img)
    opt.zero_grad(); exec(code_r, nst); opt.step()
hits = 0; trials = 50
for _ in range(trials):
    present = torch.randperm(C)[:2].tolist()
    feats, y_img, where = make_image(present)
    with torch.no_grad():
        nst = dict(torch=torch, F=F, fc_cls=fc_cls2, fc_det=fc_det2, x=feats, labels=y_img)
        exec(R.replace('______', 'sum').replace('loss.backward()', ''), nst)
    hits += all(int(nst['s'][:, c].argmax()) == int(r) for c, r in zip(present, where))
check(hits == trials, f'trained with image labels only, argmax of proposal scores finds each object region ({hits}/{trials})')

print('R-CODE  plausible wrong answers')
torch.manual_seed(2)
fa, fb = nn.Linear(D, C), nn.Linear(D, C)
y_sum = run_r('sum', fa, fb, x, labels)['y'].detach()
y_mean = run_r('mean', fa, fb, x, labels)['y'].detach()
check(torch.allclose(y_mean * Rn, y_sum) and not torch.allclose(y_mean, y_sum), '`mean` = `sum` / R, a different image score')
check(float(y_mean.max()) <= 1 / Rn + 1e-6, f'`mean`: y <= 1/R = {1 / Rn}, a present class can never reach 1')
try:
    run_r('max', nn.Linear(D, C), nn.Linear(D, C), x, labels)
    raised = False
except AttributeError:
    raised = True
check(raised, '`max`: s.max(dim=0) returns (values, indices) -> .clamp fails in this code')

print('checks', N_OK)

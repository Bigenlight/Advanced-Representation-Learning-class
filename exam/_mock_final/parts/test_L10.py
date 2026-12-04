#!/usr/bin/env python3
"""Run the two L10 code questions (P-CODE, R-CODE) of the final mock exam on dummy tensors.

    ~/miniconda3/envs/acl/bin/python -I <WORK>/parts/test_L10.py

The ```python block of each question is read from L10.md as written, the single
blank `______` is replaced by the answer (or by a wrong answer), and the code is exec'd.
"""
import pathlib, re
import torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
MD = (HERE / 'L10.md').read_text()
ANS = {'P-CODE': 'argmax', 'R-CODE': 'max'}
BANK_WRONG = {'P-CODE': ['argmin', 'mean'], 'R-CODE': ['min', 'mean']}   # R-CODE: plausible wrong answers

N_OK = 0
def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print(f'  ok  {msg}')

def section(name):
    m = re.search(rf'^## {name}\n(.*?)(?=^## |\Z)', MD, re.S | re.M)
    assert m, f'{name} section not found'
    return m.group(1)

def code(name, fill=None):
    m = re.search(r'```python\n(.*?)```', section(name), re.S)
    assert m, f'{name}: code block not found'
    c = m.group(1)
    assert c.count('______') == 1, f'{name}: expected exactly one blank'
    return c.replace('______', ANS[name] if fill is None else fill)

H = lambda q: -torch.special.xlogy(q, q).sum(dim=-1)       # same helper as the code cards

# ---------------------------------------------------------------- md format
print('md format')
names = re.findall(r'^## (\S+)', MD, re.M)
check(names == ['P-TF1', 'P-TF2', 'P-MCQ', 'P-CODE', 'R-TF1', 'R-TF2', 'R-MCQ', 'R-CODE'], '8 sections in the fixed order')
want = {'P-TF1': 'True', 'P-TF2': 'False', 'P-MCQ': '(B)', 'R-TF1': 'True', 'R-TF2': 'False', 'R-MCQ': '(A)'}
for n, a in want.items():
    m = re.search(r'^\*\*Answer\*\*: (\S+)', section(n), re.M)
    check(m and m.group(1) == a, f'{n} answer is {a} (brief table)')
for n, a in ANS.items():
    m = re.search(r'^\*\*Answer\*\*: `([^`]+)`', section(n), re.M)
    check(m and m.group(1) == a, f'{n} answer in the md is `{a}`')
bank = re.search(r'^Word bank: (.*)$', section('P-CODE'), re.M).group(1)
check(sorted(re.findall(r'`([^`]+)`', bank)) == sorted([ANS['P-CODE']] + BANK_WRONG['P-CODE']),
      'P-CODE word bank = answer + the 2 wrong options tested below')
for n in ['P-CODE', 'R-CODE']:
    L = code(n).strip('\n').count('\n') + 1
    lo, hi = (4, 6) if n == 'P-CODE' else (4, 8)
    check(lo <= L <= hi, f'{n} has {L} lines ({lo}-{hi})')

# ---------------------------------------------------------------- P-CODE: QBC voter entropy
print('P-CODE  QBC voter entropy (answer `argmax`)')
# designed committee probabilities, C = 5 members, N = 4 samples, K = 3 classes (no ties for argmax / argmin)
probs = torch.tensor([
    # sample 0: 3 vote class 0, 2 vote class 1        sample 1: all vote class 1 (various confidence)
    # sample 2: votes 0,0,1,1,2                        sample 3: all vote class 0
    [[.70, .20, .10], [.05, .80, .15], [.60, .30, .10], [.90, .06, .04]],
    [[.70, .20, .10], [.20, .70, .10], [.50, .20, .30], [.80, .05, .15]],
    [[.70, .20, .10], [.12, .60, .28], [.15, .60, .25], [.85, .10, .05]],
    [[.20, .70, .10], [.30, .65, .05], [.30, .50, .20], [.70, .20, .10]],
    [[.20, .70, .10], [.08, .75, .17], [.20, .30, .50], [.95, .01, .04]],
])                                                            # [C, N, K]
C, N, K = probs.shape

def run_p(fill=None, pr=probs, b=2):
    committee = [(lambda x, c=c: pr[c].log()) for c in range(C)]   # softmax(log p) = p
    ns = dict(torch=torch, F=F, H=H, committee=committee, x_u=torch.zeros(N, 1), C=C, K=K, b=b)
    exec(code('P-CODE', fill), ns)
    return ns

ns = run_p()
check(ns['P'].shape == (C, N, K) and torch.allclose(ns['P'], probs, atol=1e-6), 'P stacks the C members: [C, N, K]')
check(torch.equal(ns['votes'].sum(dim=1), torch.full((N,), C)), 'every member casts exactly one vote per sample (rows sum to C)')
check(ns['votes'].tolist() == [[3, 2, 0], [0, 5, 0], [2, 2, 1], [5, 0, 0]], 'V(y) = vote counts of the predicted labels')
h32 = H(torch.tensor([.6, .4])).item(); h221 = H(torch.tensor([.4, .4, .2])).item()
check(torch.allclose(ns['U'], torch.tensor([h32, 0., h221, 0.])), 'U = H(V(y)/C): 3:2 split -> H(.6,.4), unanimous -> 0')
check(abs(h32 - 0.673) < 1e-3, 'p.14 example [3/5, 2/5] -> voter entropy 0.673 nats')
check(set(ns['pick'].tolist()) == {0, 2}, 'b=2 picks the two most disagreed samples (2 and 0), not the unanimous ones')
# only the predicted label matters: change member confidence without changing argmax
pr2 = probs.clone(); pr2[0, 1] = torch.tensor([.49, .51, .00]); pr2[1, 1] = torch.tensor([.005, .99, .005])
check(torch.allclose(run_p(pr=pr2)['U'], ns['U']), 'confidence 0.51 vs 0.99 for the same class -> same U (labels only)')
# wrong word-bank options
U_min = run_p('argmin')['U']
check(not torch.allclose(U_min, ns['U']) and U_min[0].item() == 0. and U_min[1].item() > 0.6,
      '`argmin`: 3:2 sample 0 gets U = 0 and unanimous sample 1 gets a high U -> different scores')
pk = set(run_p('argmin')['pick'].tolist())
check(pk != {0, 2} and bool(pk & {1, 3}), '`argmin` picks different samples, including one the committee agreed on')
try:
    run_p('mean'); ok = False
except RuntimeError:
    ok = True
check(ok, '`mean` -> float tensor, one_hot raises RuntimeError (needs integer class labels)')

# ---------------------------------------------------------------- R-CODE: AL loop with least confidence
print('R-CODE  active learning loop + least confidence (answer `max`)')

class Oracle:
    """Hidden true labels. Every read is checked: only indices in the current labeled set may be read."""
    def __init__(self, y, ns):
        self.y, self.ns, self.reads = y, ns, []
    def __getitem__(self, idx):
        lab, unl = self.ns['labeled'], self.ns['unlabeled']
        assert torch.isin(idx, lab).all(), 'label read outside the labeled set'
        assert not torch.isin(idx, unl).any(), 'label read for a pool sample'
        self.reads.append(idx.clone())
        return self.y[idx]

def train(xl, yl):
    torch.manual_seed(0)
    lin = nn.Linear(2, 2)
    opt = torch.optim.SGD(lin.parameters(), lr=0.5)
    for _ in range(200):
        opt.zero_grad(); F.cross_entropy(lin(xl), yl).backward(); opt.step()
    return lin

def run_r(fill=None):
    g = torch.Generator().manual_seed(1)
    x = torch.rand(300, 2, generator=g) * 6 - 3                    # toy 2D data
    y_true = (x[:, 0] > 0).long()                                  # decision boundary x0 = 0
    init = torch.cat([torch.nonzero(x[:, 0] < -1.5)[:3, 0], torch.nonzero(x[:, 0] > 1.5)[:3, 0]])
    ns = dict(torch=torch, x=x, B=30, b=10, train=train)
    ns['labeled'] = init.clone()
    ns['unlabeled'] = torch.arange(300)[~torch.isin(torch.arange(300), init)]
    ns['y'] = oracle = Oracle(y_true, ns)
    ns['model'] = train(x[ns['labeled']], oracle[ns['labeled']])  # initial model on the small labeled set
    exec(code('R-CODE', fill), ns)
    return ns, x, init, oracle

ns, x, init, oracle = run_r()
lab, unl = ns['labeled'], ns['unlabeled']
check(len(lab) == len(init) + 30, 'exactly B = 30 new labels over B // b = 3 rounds')
check(not torch.isin(lab, unl).any() and len(lab) + len(unl) == 300, 'labeled and pool are disjoint and cover all data')
check([len(r) for r in oracle.reads] == [6, 16, 26, 36], 'labeled set grows by b = 10 per round (retrain each round)')
check(all(torch.isin(r, lab).all() for r in oracle.reads), 'labels were read only for labeled indices (human annotation)')
check(not ns['p'].requires_grad, 'scoring runs under no_grad (no update while scoring)')
p, U = ns['p'], ns['U']
check(torch.allclose(U, 1 - p.gather(1, p.argmax(1, keepdim=True)).squeeze(1)), 'U = 1 - P(y_hat|x) with y_hat = argmax (p.11)')
new = lab[len(init):]
ax = x[:, 0].abs()
check(ax[new].mean() < 0.5 * ax.mean(), f'picked samples lie near the boundary: mean|x0| {ax[new].mean():.2f} vs data {ax.mean():.2f}')
# compare with a 3-class view: least confidence ignores everything but the top-1 probability
pa, pb = torch.tensor([[.50, .49, .01]]), torch.tensor([[.50, .25, .25]])
check(torch.allclose(1 - pa.max(dim=1).values, 1 - pb.max(dim=1).values), 'LC: (.50,.49,.01) and (.50,.25,.25) tie (top-1 only)')
# wrong answers
ns_w, x_w, init_w, _ = run_r('min')
new_w = ns_w['labeled'][len(init_w):]
check(set(new_w.tolist()) != set(new.tolist()), '`min`: different samples are queried')
check(ax[new_w].mean() > ax.mean(), f'`min` (K = 2: 1 - min = max) queries the most confident samples: mean|x0| {ax[new_w].mean():.2f}')
try:
    run_r('mean'); ok = False
except TypeError:
    ok = True
check(ok, '`mean` -> returns a plain tensor, not (values, indices) -> `1 - .values` raises TypeError')

print('checks', N_OK)

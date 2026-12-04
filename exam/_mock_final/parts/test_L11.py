#!/usr/bin/env python3
"""Run the two L11 mock-exam code questions (P-CODE, R-CODE) in real torch.

    ~/miniconda3/envs/acl/bin/python -I <WORK>/parts/test_L11.py

The ```python block of each section is read from L11.md as written, the single
blank `______` is replaced by the answer (or by a wrong answer), and exec'd on
dummy tensors. Also checks the section layout and the **Answer** lines.
"""
import pathlib, re
import torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
MD = (HERE / 'L11.md').read_text()
ANS = {'P-CODE': 'feats', 'R-CODE': 'zeros_like'}

N_OK = 0
def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print(f'  ok  {msg}')

def section(name):
    m = re.search(rf'^## {re.escape(name)}\n(.*?)(?=^## |\Z)', MD, re.S | re.M)
    assert m, f'section {name} not found'
    return m.group(1)

def code(name, fill=None):
    c = re.search(r'```python\n(.*?)```', section(name), re.S).group(1)
    assert c.count('______') == 1, f'{name}: expected exactly one blank'
    return c.replace('______', ANS[name] if fill is None else fill)

# ---------------- layout + answer lines ----------------
print('layout')
order = re.findall(r'^## (\S+)', MD, re.M)
check(order == ['P-TF1', 'P-TF2', 'P-MCQ', 'P-CODE', 'R-TF1', 'R-TF2', 'R-MCQ', 'R-CODE'], '8 sections in the fixed order')
want = {'P-TF1': 'False', 'P-TF2': 'True', 'P-MCQ': '(D)', 'P-CODE': '`feats`',
        'R-TF1': 'False', 'R-TF2': 'True', 'R-MCQ': '(B)', 'R-CODE': '`zeros_like`'}
for s, a in want.items():
    m = re.search(r'^\*\*Answer\*\*: (\S+)', section(s), re.M)
    check(m and m.group(1) == a, f'{s} **Answer** starts with {a}')
for s in want:
    has_hint = '### HINT' in section(s)
    check(has_hint == s.startswith('P-'), f'{s}: HINT only in practice items')
for s in ['P-TF1', 'R-TF1']:
    check('**Corrected (EN)**' in section(s), f'{s} (False) has a Corrected line')

# ---------------- P-CODE: Learning Loss query ----------------
print('P-CODE  Learning Loss: query top-K by predicted loss')

class Net(nn.Module):                     # target model: backbone -> head, can also return intermediate features
    def __init__(s, d_in, d_feat, n_cls):
        super().__init__()
        s.backbone = nn.Sequential(nn.Linear(d_in, d_feat), nn.ReLU(), nn.Dropout(0.5))
        s.head = nn.Linear(d_feat, n_cls)
    def forward(s, x, return_features=False):
        f = s.backbone(x); out = s.head(f)
        return (out, f) if return_features else out

def p_env(d_in=12, d_feat=8, n_cls=3, seed=0):
    torch.manual_seed(seed)
    model = Net(d_in, d_feat, n_cls)
    loss_net = nn.Sequential(nn.Linear(d_feat, 4), nn.Tanh(), nn.Linear(4, 1))   # lightweight module on d_feat features (tanh: no tied scores)
    X = torch.randn(50, d_in); unlabeled = torch.arange(20, 50)
    return dict(torch=torch, model=model, loss_net=loss_net, x_u=X[unlabeled], unlabeled=unlabeled, K=5)

e = p_env(); exec(code('P-CODE'), e)                   # no `y` in the namespace: selection needs no label
l_hat, pick = e['l_hat'], e['pick']
check(l_hat.shape == (30,), 'one predicted loss per unlabeled sample: l_hat [30]')
check(len(pick) == 5 and bool(torch.isin(pick, e['unlabeled']).all()), 'K = 5 picks, all from the unlabeled index set')
top = e['unlabeled'][torch.argsort(l_hat, descending=True)[:5]]
check(set(pick.tolist()) == set(top.tolist()), 'picks = the K samples with the HIGHEST predicted loss')
chosen = torch.isin(e['unlabeled'], pick)
check(bool(l_hat[chosen].min() >= l_hat[~chosen].max()), 'every picked l_hat >= every non-picked l_hat')
with torch.no_grad():
    ref = e['loss_net'](e['model'].backbone(e['x_u'])).squeeze(1)
check(torch.allclose(l_hat, ref), 'l_hat = loss_net(backbone(x_u)): the module reads intermediate features')
check(not e['model'].training, 'eval(): dropout in the backbone is off, so the score is deterministic')
e2 = p_env(); exec(code('P-CODE'), e2)
check(torch.equal(e2['pick'], pick), 'same model -> same picks (deterministic selection)')
for wrong in ['logits', 'x_u']:
    try:
        exec(code('P-CODE', wrong), p_env()); raised = False
    except RuntimeError:
        raised = True
    check(raised, f'wrong `{wrong}`: does not fit the module built on 8-dim backbone features (RuntimeError)')
# sizes forced equal (8 = d_in = d_feat = n_cls): wrong inputs run, but rank different samples
eq = p_env(8, 8, 8, seed=1); exec(code('P-CODE'), eq)
for wrong in ['logits', 'x_u']:
    ew = p_env(8, 8, 8, seed=1); exec(code('P-CODE', wrong), ew)
    check(set(ew['pick'].tolist()) != set(eq['pick'].tolist()), f'equal sizes: `{wrong}` picks a different top-K')

# ---------------- R-CODE: VAAL discriminator + selection ----------------
print('R-CODE  VAAL: D learns labeled(1) / unlabeled(0), query the lowest D score')

def toy(seed=0):
    g = torch.Generator().manual_seed(seed)
    labeled = torch.randn(64, 2, generator=g) * 0.5                                  # labeled set covers region A only
    pool = torch.cat([torch.randn(200, 2, generator=g) * 0.5,                        # pool: region A (covered) ...
                      torch.randn(40, 2, generator=g) * 0.5 + torch.tensor([4., 4.])])   # ... + region B (not covered)
    is_b = torch.arange(240) >= 200
    return labeled, pool, is_b

def r_env(seed=0):
    torch.manual_seed(seed)
    enc = nn.Linear(2, 2)
    with torch.no_grad():
        enc.weight.copy_(torch.eye(2)); enc.bias.zero_()                             # fixed stand-in for the β-VAE encoder
    D = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())
    return dict(torch=torch, bce=F.binary_cross_entropy, enc=enc, D=D,
                opt_D=torch.optim.Adam(D.parameters(), lr=1e-2), b=40)

def train(fill=None, steps=300, seed=0):
    labeled, pool, is_b = toy(seed)
    env = r_env(seed); g = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        env['x_l'] = labeled[torch.randint(0, 64, (32,), generator=g)]
        env['x_u'] = pool[torch.randint(0, 240, (32,), generator=g)]
        env['x_pool'] = pool
        exec(code('R-CODE', fill), env)
    return env, is_b

# one step: the blank makes L_D exactly the slide's L_D
labeled, pool, is_b = toy()
e1 = r_env(); e1.update(x_l=labeled[:32], x_u=pool[:32], x_pool=pool)
w_enc0 = e1['enc'].weight.clone(); d_par0 = [p.clone() for p in e1['D'].parameters()]
exec(code('R-CODE'), e1)
d_l, d_u = e1['d_l'], e1['d_u']
manual = -d_l.log().mean() - (1 - d_u).log().mean()
check(torch.allclose(e1['L_D'], manual, atol=1e-6), 'L_D = -E[log D(z_l)] - E[log(1 - D(z_u))] (p.18): unlabeled target is 0')
check(e1['enc'].weight.grad is None and torch.equal(e1['enc'].weight, w_enc0), 'z is detached: the encoder gets no gradient here')
check(any(not torch.equal(p, q) for p, q in zip(e1['D'].parameters(), d_par0)), 'only D is updated by this step')
check(e1['score'].shape == (240,) and len(e1['pick']) == 40, 'score [240] for the whole pool, b = 40 picks')

# trained D: what gets picked
e, is_b = train()
score, pick = e['score'], e['pick']
frac_b = is_b[pick].float().mean().item()
print(f'      zeros_like: mean D on region A {score[~is_b].mean():.2f}, on region B {score[is_b].mean():.2f}, picks from B {frac_b:.0%}')
check(score[is_b].mean() < 0.1 < score[~is_b].mean() - 0.3, 'D ~ 0 on the uncovered region B, clearly higher on covered A')
check(frac_b >= 0.9, 'lowest D score (largest=False) -> >= 90% of picks come from the uncovered region B')
check(is_b[score.topk(40).indices].float().mean().item() <= 0.1, 'contrast: the HIGHEST scores are almost all covered region A')
check(bool(score[pick].max() <= score[~torch.isin(torch.arange(240), pick)].min()), 'picks are exactly the b lowest scores')

# wrong answer: ones_like -> both sets get target 1, D cannot tell them apart
ew, _ = train('ones_like')
sw = ew['score']; frac_bw = is_b[ew['pick']].float().mean().item()
print(f'      ones_like:  mean D on region A {sw[~is_b].mean():.2f}, on region B {sw[is_b].mean():.2f}, picks from B {frac_bw:.0%}')
check(bool((sw > 0.9).all()), 'wrong `ones_like`: D says "labeled" (> 0.9) for every pool sample, even the new region')
gap_ok = (score[~is_b].mean() - score[is_b].mean()).item()
gap_w = (sw[~is_b].mean() - sw[is_b].mean()).item()
check(gap_w < 0.05 < gap_ok, f'wrong `ones_like`: A-vs-B score gap collapses ({gap_ok:.2f} -> {gap_w:.2f})')
# torch.zeros(d_u) is not an alternative spelling (zeros takes a size, not a tensor)
try:
    exec(code('R-CODE', 'zeros'), dict(r_env(), x_l=labeled[:32], x_u=pool[:32], x_pool=pool)); ok_zeros = True
except TypeError:
    ok_zeros = False
check(not ok_zeros, '`zeros` (torch.zeros(d_u)) raises TypeError -> only `zeros_like` accepted')

print('checks', N_OK)

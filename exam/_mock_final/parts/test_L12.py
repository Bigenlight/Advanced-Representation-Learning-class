#!/usr/bin/env python3
"""Run the two L12 (MAE) mock-exam code questions (P-CODE, R-CODE) in real torch.

    ~/miniconda3/envs/acl/bin/python -I <WORK>/parts/test_L12.py

The ```python block of each section is read from L12.md as written, the single
blank `______` is replaced by the answer (or by a wrong answer), and exec'd on
dummy tensors. Also checks the section layout, the **Answer** lines and the word bank.
"""
import pathlib, re
import torch, torch.nn as nn, torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
MD = (HERE / 'L12.md').read_text()
ANS = {'P-CODE': 'mean', 'R-CODE': 'x_vis'}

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
want = {'P-TF1': 'True', 'P-TF2': 'False', 'P-MCQ': '(C)', 'P-CODE': '`mean`',
        'R-TF1': 'False', 'R-TF2': 'True', 'R-MCQ': '(C)', 'R-CODE': '`x_vis`'}
for s, a in want.items():
    m = re.search(r'^\*\*Answer\*\*: (\S+)', section(s), re.M)
    check(m and m.group(1) == a, f'{s} **Answer** starts with {a}')
for s in want:
    check(('### HINT' in section(s)) == s.startswith('P-'), f'{s}: HINT only in practice items')
for s in want:
    is_false = want[s] == 'False'
    check(('**Corrected (EN)**' in section(s)) == is_false, f'{s}: Corrected line iff the answer is False')
bank = re.search(r'^Word bank: (.*)$', section('P-CODE'), re.M).group(1)
opts = re.findall(r'`([^`]+)`', bank)
check(len(opts) == 3 and ANS['P-CODE'] in opts, f'P-CODE word bank has 3 options incl. the answer: {opts}')
for s in ['P-CODE', 'R-CODE']:
    n = len(code(s).strip().splitlines())
    lo, hi = (4, 6) if s == 'P-CODE' else (4, 8)
    check(lo <= n <= hi, f'{s}: {n} code lines (allowed {lo}-{hi})')

# ---------------- shared helpers (assumed to exist in the questions) ----------------
def patchify(imgs, p=16):                    # (N, 3, H, W) -> (N, L, p*p*3)
    N, C, H, W = imgs.shape
    x = imgs.reshape(N, C, H // p, p, W // p, p)
    return torch.einsum('nchpwq->nhwpqc', x).reshape(N, (H // p) * (W // p), p * p * C)

def unpatchify(x, p=16, C=3):
    N, L, _ = x.shape
    h = w = int(L ** 0.5)
    x = x.reshape(N, h, w, p, p, C)
    return torch.einsum('nhwpqc->nchpwq', x).reshape(N, C, h * p, w * p)

def random_masking(x, mask_ratio=0.75):      # same as card MAE-1 (shuffle -> keep first -> unshuffle)
    N, L, D = x.shape
    len_keep = int(L * (1 - mask_ratio))
    ids_shuffle = torch.argsort(torch.rand(N, L), dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    x_vis = torch.gather(x, 1, ids_shuffle[:, :len_keep, None].expand(-1, -1, D))
    mask = torch.ones(N, L); mask[:, :len_keep] = 0
    return x_vis, torch.gather(mask, 1, ids_restore), ids_restore

def tblock(d, layers):
    layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

class Decoder(nn.Module):                    # projection -> add [M] -> unshuffle -> + pos -> small decoder -> pixels
    def __init__(self, D, Dd, L, out):
        super().__init__()
        self.proj = nn.Linear(D, Dd)
        self.mask_token = nn.Parameter(torch.randn(1, 1, Dd) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, L, Dd) * 0.5)
        self.blocks = tblock(Dd, 1)
        self.head = nn.Linear(Dd, out)
    def forward(self, latent, ids_restore):
        z = self.proj(latent)
        N, n_vis, C = z.shape; L = ids_restore.shape[1]
        z = torch.cat([z, self.mask_token.expand(N, L - n_vis, C)], dim=1)
        z = torch.gather(z, 1, ids_restore.unsqueeze(-1).expand(-1, -1, C))
        return self.head(self.blocks(z + self.pos))

torch.manual_seed(0)
N, P, D, Dd = 4, 16, 32, 16
imgs = torch.rand(N, 3, 64, 64) * torch.rand(N, 1, 1, 1) * 2 + torch.rand(N, 1, 1, 1)   # 64x64 -> L = 16 patches
L = patchify(imgs).shape[1]

# ---------------- P-CODE: per-patch normalized target ----------------
print('P-CODE  per-patch normalized target (p.32)')
def run_p(fill=None, pred=None):
    pred = torch.randn(N, L, P * P * 3, requires_grad=True) if pred is None else pred
    ns = dict(patchify=patchify, imgs=imgs, pred=pred, torch=torch)
    exec(code('P-CODE', fill), ns)
    return ns, pred
ns, pred = run_p()
t = ns['target']
check(torch.allclose(t.mean(-1), torch.zeros(N, L), atol=1e-5), '`mean`: every patch of the target has mean 0')
check(torch.allclose(t.std(-1), torch.ones(N, L), atol=1e-4), '`mean`: every patch of the target has std 1')
raw = patchify(imgs)
check(raw.mean(-1).std() > 0.1, 'raw patches really have different means (so the normalization does something)')
img_norm = (raw - raw.mean((1, 2), keepdim=True)) / raw.std((1, 2), keepdim=True)
check(not torch.allclose(t, img_norm, atol=1e-3), 'per-patch normalization differs from per-image normalization')
check(not t.requires_grad, '`mean`: target comes only from the image (no gradient path)')
check(ns['loss'].shape == (N, L), 'loss is one squared error per patch: (N, L)')
ns['loss'].sum().backward()
check(pred.grad is not None and pred.grad.abs().sum() > 0, 'the prediction gets gradient from the loss')
ns_s, _ = run_p('std')
check(ns_s['target'].mean(-1).abs().min() > 0.1, 'wrong `std`: (x - std)/std, patch mean NOT removed (mean != 0)')
ns_p, pred_p = run_p('pred')
check(ns_p['target'].requires_grad, 'wrong `pred`: target depends on the model output (gradient flows into it)')
ns_p2, _ = run_p('pred', pred=(pred_p.detach() + 1.0).requires_grad_(True))
check(not torch.allclose(ns_p['target'].detach(), ns_p2['target'].detach()),
      'wrong `pred`: a different prediction gives a different target (not a fixed target)')
ns_m2, _ = run_p(pred=(pred_p.detach() + 1.0).requires_grad_(True))
ns_m1, _ = run_p(pred=pred_p.detach().clone().requires_grad_(True))
check(torch.equal(ns_m1['target'], ns_m2['target']), '`mean`: the target does not change when the prediction changes')

# ---------------- R-CODE: one MAE pre-training step ----------------
print('R-CODE  masking -> encoder(visible) -> decoder -> loss on removed patches')
patch_embed = nn.Linear(P * P * 3, D)
pos_embed = torch.randn(1, L, D) * 0.02
encoder = tblock(D, 2)
decoder = Decoder(D, Dd, L, P * P * 3)

def run_r(fill=None, images=imgs, seed=1):
    torch.manual_seed(seed)
    ns = dict(patchify=patchify, imgs=images, patch_embed=patch_embed, pos_embed=pos_embed,
              random_masking=random_masking, encoder=encoder, decoder=decoder, torch=torch)
    exec(code('R-CODE', fill), ns)
    return ns

r = run_r()
m = r['mask'].bool()
check(int(m.sum()) == N * L * 3 // 4, 'mask removes 75% of the patches (mask = 1 means removed)')
check(r['latent'].shape == (N, L // 4, D), 'encoder output has only L/4 tokens: it saw only the visible 25%')
check(r['pred'].shape == (N, L, P * P * 3), 'decoder predicts pixels for ALL L patches')
check(torch.equal(r['target'], patchify(imgs)) and not r['target'].requires_grad,
      'target = original pixels of the same image (no label, no network output)')
patches = patchify(imgs)
p_masked = patches.clone(); p_masked[m] += 5 * torch.randn_like(p_masked[m])
r_m = run_r(images=unpatchify(p_masked))
check(torch.equal(r_m['mask'], r['mask']) and torch.allclose(r_m['latent'], r['latent'], atol=1e-5),
      'changing the pixels of REMOVED patches leaves latent unchanged (encoder never sees them)')
p_vis = patches.clone(); p_vis[~m] += 5 * torch.randn_like(p_vis[~m])
r_v = run_r(images=unpatchify(p_vis))
check(not torch.allclose(r_v['latent'], r['latent'], atol=1e-3), 'changing VISIBLE patches changes latent')
manual = ((r['pred'] - r['target']) ** 2).mean(-1)[m].mean()
check(torch.allclose(r['loss'], manual), 'loss = mean of per-patch squared error over removed patches only')
for mod in (patch_embed, encoder, decoder): mod.zero_grad()
r['pred'].retain_grad(); r['loss'].backward()
g = r['pred'].grad
check(bool((g[~m] == 0).all()) and bool((g[m].abs().sum(-1) > 0).all()),
      'gradient reaches only the predictions of removed patches (visible: exactly 0)')
for name, mod in [('patch_embed', patch_embed), ('encoder', encoder), ('decoder (proj, blocks, head)', decoder)]:
    check(all(p.grad is not None for p in mod.parameters()) and any(p.grad.abs().sum() > 0 for p in mod.parameters()),
          f'one backward pass updates {name}')
check(decoder.mask_token.grad is not None and decoder.mask_token.grad.abs().sum() > 0, 'the mask token is learned too')

# wrong answers
rx = run_r('x')
check(rx['latent'].shape[1] == L == 4 * r['latent'].shape[1], 'wrong `x`: encoder processes all L tokens (4x the visible ones)')
rx_m = run_r('x', images=unpatchify(p_masked))
check(not torch.allclose(rx_m['latent'], rx['latent'], atol=1e-3), 'wrong `x`: removed-patch pixels leak into latent (copying task)')
try:
    run_r('mask'); broke = False
except (RuntimeError, AssertionError) as e:
    broke = True; print('      (error:', type(e).__name__, str(e).splitlines()[0][:80] + ')')
check(broke, 'wrong `mask`: a 0/1 mask is not a token sequence, the encoder call fails')

print('checks', N_OK)

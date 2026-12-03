#!/usr/bin/env python3
"""Run the L12 (MAE) code cards in exam/pseudocode_final.md on dummy tensors.

    ~/miniconda3/envs/acl/bin/python -I exam/_tools/test_cards_L12.py

Each card's ```python block is read from the md file as written, the single
blank `______` is replaced by the card's Answer, and the code is exec'd.
Then the stages are chained (patchify -> MAE-1 -> 2 -> 3 -> 4 -> backward ->
training -> MAE-5) to check what the cards claim.
"""
import pathlib, re, sys
import torch, torch.nn as nn, torch.nn.functional as F

REPO = pathlib.Path(__file__).resolve().parents[2]
MD = (REPO / 'exam' / 'pseudocode_final.md').read_text()
L12 = MD[MD.index('## L12 Masked Autoencoders'):]
ANS = {'MAE-1': '0.75', 'MAE-2': 'x_vis', 'MAE-3': 'ids_restore',
       'MAE-4': 'mask', 'MAE-5': 'no_grad', 'MAE-6': 'mask_token'}

N_OK = 0
def check(cond, msg):
    global N_OK
    assert cond, msg
    N_OK += 1
    print(f'  ok  {msg}')

def card(cid, fill=None):
    """Card code from the md with the blank filled by the Answer (or by `fill`, to test a wrong/alt answer)."""
    m = re.search(rf'^### {cid}\..*?\n```python\n(.*?)```', L12, re.S | re.M)
    assert m, f'{cid} code block not found'
    code = m.group(1)
    assert code.count('______') == 1, f'{cid}: expected exactly one blank'
    return code.replace('______', ANS[cid] if fill is None else fill)

print('answers in the md')
for cid, a in ANS.items():
    m = re.search(rf'^### {cid}\..*?\*\*Answer\*\*: `([^`]+)`', L12, re.S | re.M)
    check(m and m.group(1) == a, f'{cid} **Answer** in the md is `{a}`')

HELPER = re.search(r'```python\n(import torch, torch\.nn as nn.*?)```', L12, re.S).group(1)

def unpatchify(x, p=16, C=3):
    N, L, _ = x.shape
    h = w = int(L ** 0.5)
    x = x.reshape(N, h, w, p, p, C)
    return torch.einsum('nhwpqc->nchpwq', x).reshape(N, C, h * p, w * p)

def tblock(d, layers):
    layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

torch.manual_seed(0)
base = {}
exec(HELPER, base)
patchify = base['patchify']

# ---------- MAE-1: random masking ----------
print('MAE-1 random masking')
ns1 = dict(base)
exec(card('MAE-1'), ns1)
random_masking = ns1['random_masking']
x = torch.randn(2, 196, 8)
x_vis, mask, ids_restore = random_masking(x)                       # default ratio = the blank (0.75)
check(x_vis.shape == (2, 49, 8), 'L = 196, default ratio -> 49 visible tokens')
check(bool((mask.sum(1) == 147).all()), 'mask has 147 ones (removed) per image')
ids_shuffle = torch.argsort(ids_restore, dim=1)
check(torch.equal(torch.gather(ids_shuffle, 1, ids_restore), torch.arange(196).expand(2, -1)),
      'ids_restore is the inverse permutation of ids_shuffle')
kept = ids_shuffle[:, :49]
check(bool((torch.gather(mask, 1, kept) == 0).all()), 'kept patch ids have mask = 0 (0 = keep)')
check(torch.equal(x_vis, torch.gather(x, 1, kept[..., None].expand(-1, -1, 8))),
      'x_vis rows are exactly the tokens with mask = 0')
_, mask_b, _ = random_masking(x)
check(not torch.equal(mask, mask_b), 'a new random mask every call')
for r, keep in [(0.15, 166), (0.75, 49), (0.9, 19)]:
    check(random_masking(x, r)[0].shape[1] == int(196 * (1 - r)) == keep, f'ratio {r}: {keep} visible = int(L*(1-ratio))')
noise = torch.tensor([[0.7, 0.1, 0.9, 0.3]])                       # hand example in the card
s = torch.argsort(noise, dim=1); r_ = torch.argsort(s, dim=1)
m_ = torch.ones(1, 4); m_[:, :1] = 0; m_ = torch.gather(m_, 1, r_)
check(s.tolist() == [[1, 3, 0, 2]] and r_.tolist() == [[2, 0, 3, 1]] and m_.tolist() == [[1., 0., 1., 1.]],
      'hand example: ids_shuffle [1,3,0,2], ids_restore [2,0,3,1], mask [1,0,1,1]')

# ---------- modules for the chain ----------
N, P, D, Dd, L = 4, 16, 32, 16, 16                                  # 64x64 images, 16x16 patches -> L = 16
yy, xx = torch.meshgrid(torch.linspace(0, 1, 64), torch.linspace(0, 1, 64), indexing='ij')
imgs = torch.stack([torch.stack([torch.sin(6.28 * (k + 1) * xx + c) * torch.cos(3.14 * (c + 1) * yy)
                                 for c in range(3)]) for k in range(N)])          # smooth, predictable toy images
patch_embed = nn.Linear(P * P * 3, D)
pos_embed = torch.randn(1, L, D) * 0.02
encoder = tblock(D, 2)
proj = nn.Linear(D, Dd)
mask_token = nn.Parameter(torch.randn(1, 1, Dd) * 0.02)
dec_pos_embed = torch.randn(1, L, Dd) * 0.5
decoder = tblock(Dd, 1)
head = nn.Linear(Dd, P * P * 3)
mods = dict(patch_embed=patch_embed, encoder=encoder, proj=proj, decoder=decoder, head=head)

def env(**kw):
    e = dict(base); e.update(random_masking=random_masking, imgs=imgs, patch_embed=patch_embed, pos_embed=pos_embed,
                     encoder=encoder, proj=proj, mask_token=mask_token, dec_pos_embed=dec_pos_embed,
                     decoder=decoder, head=head)
    e.update(kw); return e

# ---------- MAE-2: encoder on visible tokens ----------
print('MAE-2 encode visible patches')
torch.manual_seed(1); e2 = env(); exec(card('MAE-2'), e2)
check(e2['latent'].shape == (N, 4, D), 'latent has L/4 = 4 tokens per image (encoder saw only x_vis)')
check(e2['x'].shape[1] == L, 'x (before masking) has all L tokens, pos_embed added before masking')
patches = patchify(imgs); m = e2['mask'].bool()
p_masked = patches.clone(); p_masked[m] += 5 * torch.randn_like(p_masked[m])
torch.manual_seed(1); e2b = env(imgs=unpatchify(p_masked)); exec(card('MAE-2'), e2b)
check(torch.equal(e2b['mask'], e2['mask']) and torch.allclose(e2b['latent'], e2['latent'], atol=1e-6),
      'changing the pixels of MASKED patches leaves latent unchanged')
p_vis = patches.clone(); p_vis[~m] += 5 * torch.randn_like(p_vis[~m])
torch.manual_seed(1); e2c = env(imgs=unpatchify(p_vis)); exec(card('MAE-2'), e2c)
check(not torch.allclose(e2c['latent'], e2['latent'], atol=1e-3), 'changing VISIBLE patches changes latent')

# ---------- MAE-3: mask tokens, unshuffle, decoder ----------
print('MAE-3 add mask tokens -> reconstruct')
e3 = dict(e2); exec(card('MAE-3'), e3)
check(e3['pred'].shape == (N, L, P * P * 3), 'pred has every patch: (N, L, p*p*3)')
e3i = dict(e2, dec_pos_embed=torch.zeros(1, L, Dd), decoder=nn.Identity(), head=nn.Identity())
exec(card('MAE-3'), e3i)
z_unsh, zproj = e3i['pred'], proj(e2['latent'])
ids_sh = torch.argsort(e2['ids_restore'], dim=1)
ok = all(torch.allclose(z_unsh[n, ids_sh[n, j]], zproj[n, j]) for n in range(N) for j in range(4))
check(ok, 'after unshuffle, visible token j sits at its original patch position ids_shuffle[j]')
mm = e2['mask'].bool()
check(torch.allclose(z_unsh[mm], mask_token.detach().reshape(1, -1).expand(int(mm.sum()), -1)),
      'every masked position holds the SAME mask_token vector (one shared parameter)')
check(mask_token.numel() == Dd, 'mask_token is a single (1, 1, C) parameter')
e3n = dict(e2, dec_pos_embed=torch.zeros(1, L, Dd)); exec(card('MAE-3'), e3n)
pm = e3n['pred'][0][mm[0]]
check(torch.allclose(pm, pm[:1].expand_as(pm), atol=1e-5), 'WITHOUT decoder pos embed, all masked predictions are identical')
pm2 = e3['pred'][0][mm[0]]
check(not torch.allclose(pm2, pm2[:1].expand_as(pm2), atol=1e-3), 'WITH decoder pos embed, masked predictions differ by position')

# ---------- MAE-4: loss on masked patches ----------
print('MAE-4 loss')
pred_leaf = e3['pred'].detach().clone().requires_grad_(True)
e4 = env(pred=pred_leaf, mask=e2['mask']); exec(card('MAE-4'), e4)
t = e4['target']
check(torch.allclose(t.mean(-1), torch.zeros(N, L), atol=1e-5) and torch.allclose(t.std(-1), torch.ones(N, L), atol=1e-3),
      'target is normalized per patch: mean 0, std 1 inside every patch')
manual = ((pred_leaf - t) ** 2).mean(-1)[mm].mean()
check(torch.allclose(e4['loss'], manual), 'loss = mean over masked patches of per-patch MSE')
e4['loss'].backward()
g = pred_leaf.grad
check(bool((g[~mm] == 0).all()), 'gradient on VISIBLE-patch predictions is exactly 0')
check(bool((g[mm].abs().sum(-1) > 0).all()), 'every MASKED-patch prediction gets gradient')
pred_alt = pred_leaf.detach().clone(); pred_alt[~mm] += 100.0
e4b = env(pred=pred_alt, mask=e2['mask']); exec(card('MAE-4'), e4b)
check(torch.allclose(e4b['loss'], e4['loss'].detach()), 'changing visible-patch predictions does not change the loss')

# ---------- chain: one full pre-training step + training ----------
print('chain: patchify -> MAE-1 -> 2 -> 3 -> 4 -> backward')
params = [p for mod in mods.values() for p in mod.parameters()] + [mask_token]
def step():
    e = env(); exec(card('MAE-2'), e); exec(card('MAE-3'), e); exec(card('MAE-4'), e)
    return e
for p in params: p.grad = None
e = step(); e['loss'].backward()
for name, mod in mods.items():
    check(any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters()), f'{name} gets gradient from the MAE loss')
check(mask_token.grad is not None and mask_token.grad.abs().sum() > 0, 'mask_token is learned (gets gradient)')
opt = torch.optim.Adam(params, lr=3e-3)
losses = []
torch.manual_seed(2)
for it in range(60):                                               # new random mask every step
    opt.zero_grad(); e = step(); e['loss'].backward(); opt.step(); losses.append(e['loss'].item())
first, last = sum(losses[:5]) / 5, sum(losses[-5:]) / 5
check(last < 0.8 * first, f'60 steps with a new mask each step: loss {first:.3f} -> {last:.3f}')

# ---------- MAE-5: downstream (decoder thrown away) ----------
print('MAE-5 downstream')
linear = nn.Linear(D, 10); y = torch.randint(0, 10, (N,))
for p in params + list(linear.parameters()): p.grad = None
e5 = env(linear=linear, y=y, F=F)
for k in ('proj', 'mask_token', 'dec_pos_embed', 'decoder', 'head', 'random_masking'): e5.pop(k)   # "throw away the decoder"
exec(card('MAE-5'), e5)
check(e5['x'].shape[1] == L, 'encoder input is the FULL sequence (all L patches, no masking)')
check(all(p.grad is None for p in encoder.parameters()) and all(p.grad is None for p in patch_embed.parameters()),
      'lin (no_grad): encoder and patch_embed get no gradient')
check(linear.weight.grad is not None and linear.weight.grad.abs().sum() > 0, 'lin: only the linear classifier gets gradient')
ft_code = card('MAE-5').replace('with torch.no_grad():', 'if True:  # ft: no_grad removed')
for p in params + list(linear.parameters()): p.grad = None
e5f = env(linear=linear, y=y, F=F); exec(ft_code, e5f)
check(any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters()), 'ft (no_grad removed): encoder gets gradient too')

# ---------- MAE-6: BERT-style [M] in the encoder ----------
print('MAE-6 BERT-style')
torch.manual_seed(3); xe = patch_embed(patchify(imgs)) + pos_embed
_, mask6, _ = random_masking(xe, 0.75)
mt_enc = nn.Parameter(torch.randn(1, 1, D))
e6 = env(mask=mask6, mask_token=mt_enc); exec(card('MAE-6'), e6)
b6 = mask6.bool()
check(torch.allclose(e6['x_bert'][b6], mt_enc.detach().reshape(1, -1).expand(int(b6.sum()), -1)), 'x_bert: removed positions are the mask token')
check(torch.equal(e6['x_bert'][~b6], e6['x'][~b6]), 'x_bert: visible positions are unchanged tokens')
check(e6['latent_bert'].shape[1] == L == 4 * e2['latent'].shape[1], 'BERT-style encoder processes L tokens = 4x MAE (ratio 0.75)')

# ---------- wrong / alternative answers: does the card's "틀림 / accept" text hold? ----------
print('wrong and alternative answers')
for fill, keep in [('0.15', 166), ('0.8', 39)]:
    ns = dict(base); exec(card('MAE-1', fill), ns)
    check(ns['random_masking'](torch.randn(1, 196, 8))[0].shape[1] == keep, f'MAE-1 `{fill}` -> {keep} of 196 visible')
torch.manual_seed(1); ew = env(); exec(card('MAE-2', 'x'), ew)
check(ew['latent'].shape[1] == L, 'MAE-2 wrong `x`: encoder processes all L tokens (incl. removed patches)')
torch.manual_seed(1); ew2 = env(imgs=unpatchify(p_masked)); exec(card('MAE-2', 'x'), ew2)
check(not torch.allclose(ew2['latent'], ew['latent'], atol=1e-3), 'MAE-2 wrong `x`: masked pixels now leak into latent')
ew3 = dict(e2, ids_shuffle=torch.argsort(e2['ids_restore'], dim=1),
           dec_pos_embed=torch.zeros(1, L, Dd), decoder=nn.Identity(), head=nn.Identity())
exec(card('MAE-3', 'ids_shuffle'), ew3)
zp = proj(e2['latent'])
bad = all(torch.allclose(ew3['pred'][n, ids_sh[n, j]], zp[n, j]) for n in range(N) for j in range(4))
check(not bad, 'MAE-3 wrong `ids_shuffle`: visible tokens land in the wrong patch positions')
ew4 = env(pred=pred_leaf.detach(), mask=e2['mask']); exec(card('MAE-4', '(1 - mask)'), ew4)
per = ((pred_leaf.detach() - t) ** 2).mean(-1)
check(torch.allclose(ew4['loss'], per[~mm].sum() / mm.sum()) and not torch.allclose(ew4['loss'], e4['loss'].detach()),
      'MAE-4 wrong `(1 - mask)`: visible-patch sum / masked count (wrong patches AND wrong scale)')
try:
    exec(card('MAE-5', 'inference_mode'), env(linear=linear, y=y, F=F)); raised = False
except RuntimeError:
    raised = True
check(raised, 'MAE-5 `inference_mode` raises RuntimeError at backward (so it is NOT accepted)')
for p in params + list(linear.parameters()): p.grad = None
exec(card('MAE-5', 'enable_grad'), env(linear=linear, y=y, F=F))
check(any(p.grad is not None for p in encoder.parameters()), 'MAE-5 wrong `enable_grad`: encoder is updated (= ft)')
try:
    exec(card('MAE-6'), env(mask=mask6)); raised = False         # decoder-width mask_token (Dd) from MAE-3
except RuntimeError:
    raised = True
check(raised, 'MAE-6 needs an encoder-width [M]: the decoder-width mask_token of MAE-3 does not fit')

print(f'\nALL PASS: {N_OK} checks (torch {torch.__version__})')

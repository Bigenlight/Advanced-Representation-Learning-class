"""L11 code card tests (AL-7 .. AL-13) — numpy mirror.

torch는 이 PC에서 못 떠 (torch_python.dll이 Windows Application Control 정책 WinError 4551로 차단).
그래서 각 카드의 계산을 numpy로 똑같이 옮겨 돌리고, gradient 방향은 finite difference로 확인해.
카드의 PyTorch 문법 자체는 실행하지 않았어.

Run: C:/Users/tping/.venvs/acl/Scripts/python -I -X utf8 exam/_tools/test_cards_L11.py
"""
import numpy as np
rng = np.random.default_rng(0)
ok = 0
def check(cond, msg):
    global ok
    assert cond, msg
    ok += 1
    print('PASS', msg)

def softplus(r): return np.log1p(np.exp(r))
def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True); e = np.exp(z); return e / e.sum(axis=axis, keepdims=True)
def H(p, axis=-1):
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(axis=axis)
def normal_logpdf(w, m, s): return -0.5 * np.log(2 * np.pi) - np.log(s) - 0.5 * ((w - m) / s) ** 2
def ce_sum(logits, y):                       # sum of cross-entropy
    lp = logits - logits.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y].sum()
def fd_grad(fn, params, h=1e-5):              # central finite difference for a list of arrays
    gs = []
    for P in params:
        g = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            old = P[i]; P[i] = old + h; fp = fn(); P[i] = old - h; fm = fn(); P[i] = old
            g[i] = (fp - fm) / (2 * h)
        gs.append(g)
    return gs

# ---------------- AL-7  Bayes by Backprop: reparameterized sample + f(w, θ) ----------------
N, D_in, K = 64, 5, 3
x = rng.normal(size=(N, D_in)); y = (x[:, 0] > 0).astype(int) + (x[:, 1] > 1).astype(int)
mu = np.zeros((D_in, K)); rho = np.full((D_in, K), -3.0)
def f_of(eps):                                # card AL-7 lines 1-7 (numpy mirror)
    sigma = np.log(1 + np.exp(rho))           # σ = log(1 + exp(ρ))
    w = mu + sigma * eps                      # w = μ + σ ∘ ε  (ε fixed -> deterministic in μ, ρ)
    log_q = normal_logpdf(w, mu, sigma).sum()
    log_prior = normal_logpdf(w, 0.0, 1.0).sum()
    log_lik = -ce_sum(x @ w, y)
    return log_q - (log_prior + log_lik)      # f(w, θ)
check(bool((softplus(rho) > 0).all()), 'AL-7 sigma = log(1+exp(rho)) > 0 even when rho = -3')
eps0 = rng.normal(size=mu.shape)
gmu, grho = fd_grad(lambda: f_of(eps0), [mu, rho])
check(np.abs(gmu).sum() > 0 and np.abs(grho).sum() > 0,
      'AL-7 with eps fixed, f is differentiable in BOTH mu and rho (reparameterization path)')
fs = []
for step in range(150):                       # plain SGD on (μ, ρ) with fresh ε each step
    eps = rng.normal(size=mu.shape)
    gmu, grho = fd_grad(lambda: f_of(eps), [mu, rho])
    mu -= 0.01 * gmu; rho -= 0.01 * grho; fs.append(f_of(eps))
a, b_ = np.mean(fs[:20]), np.mean(fs[-20:])
check(b_ < a, f'AL-7 f decreases on average ({a:.1f} -> {b_:.1f})')
check(np.allclose(np.log(1 + np.exp(rho)), softplus(rho)), 'AL-7 log(1+exp(rho)) == softplus(rho)')

# ---------------- AL-8  BBB inference: T weight sets -> variability ----------------
x_u = rng.normal(size=(200, D_in)); T, b = 20, 10
sigma = softplus(rho)
P = np.stack([softmax(x_u @ (mu + sigma * rng.normal(size=mu.shape)), 1) for _ in range(T)])
var = P.var(axis=0).sum(axis=1)
bald = H(P.mean(0)) - H(P).mean(0)
pick = np.argsort(-var)[:b]
check(P.shape == (T, 200, K), 'AL-8 P is [T, N, K]')
check(var.max() > 0, 'AL-8 new eps every pass -> non-zero variance')
P_mean = np.stack([softmax(x_u @ mu, 1) for _ in range(T)])
check(P_mean.var(axis=0).max() < 1e-20, 'AL-8 mean weight only (no new eps) -> variance 0')
check(bool((bald >= -1e-9).all()), 'AL-8 BALD >= 0 on BBB samples')
check(len(set(pick.tolist())) == b, 'AL-8 picks b distinct samples')

# ---------------- AL-9  Loss prediction: pair ranking loss ----------------
def ranking_loss(l, l_hat, eps=1.0):         # card AL-9 lines 3-5 (numpy mirror)
    li, lj = l[0::2], l[1::2]; hi, hj = l_hat[0::2], l_hat[1::2]
    sign = np.where(li > lj, 1.0, -1.0)
    return np.clip(-sign * (hi - hj) + eps, 0, None).mean()
l = np.array([3.0, 1.0, 0.5, 2.0])
check(ranking_loss(l, np.array([5.0, 1.0, 0.0, 4.0])) == 0, 'AL-9 right order with gap >= eps -> loss 0')
check(ranking_loss(l, np.array([1.0, 5.0, 4.0, 0.0])) > 0, 'AL-9 wrong order -> loss > 0')
check(ranking_loss(l, np.array([1.5, 1.0, 0.0, 0.5])) > 0, 'AL-9 right order but gap < eps -> still > 0 (margin)')
lh = np.array([2.0, 1.0, 0.3, 0.9])
check(ranking_loss(l, lh) == ranking_loss(l * 0.01, lh), 'AL-9 target loss scaled by 0.01 -> ranking loss identical')
mse_a, mse_b = ((lh - l) ** 2).mean(), ((lh - l * 0.01) ** 2).mean()
check(abs(mse_a - mse_b) > 0.5, f'AL-9 same scaling changes the MSE target a lot ({mse_a:.2f} vs {mse_b:.2f})')
# chained: true losses SHRINK over training (scale x0.97 per step); linear loss predictor on features
feats = rng.normal(size=(256, 4)); true_dir = np.array([1.0, -2.0, 0.5, 0.0])
base = np.exp(feats @ true_dir * 0.5)          # "difficulty" of each sample (fixed order)
wv = np.zeros(4)
for t in range(200):
    idx = rng.integers(0, 256, 32); l_true = base[idx] * 0.97 ** t   # absolute loss keeps changing
    g, = fd_grad(lambda: ranking_loss(l_true, feats[idx] @ wv), [wv])
    wv -= 0.1 * g
rt = np.argsort(np.argsort(base)); rp = np.argsort(np.argsort(feats @ wv))
spearman = np.corrcoef(rt, rp)[0, 1]
check(spearman > 0.8, f'AL-9 chained: while the loss scale shrinks 0.97^t, ranking still learns the order (rho={spearman:.2f})')

# ---------------- AL-10 Learning loss: query top-K by predicted loss ----------------
unlabeled = np.arange(100, 356); labeled = np.arange(0, 100); Kq = 16
l_hat = feats @ wv                              # loss_net(feats): uses features, no label
pick = unlabeled[np.argsort(-l_hat)[:Kq]]
labeled = np.concatenate([labeled, pick]); unlabeled = unlabeled[~np.isin(unlabeled, pick)]
check(len(labeled) == 116 and len(unlabeled) == 240 and not np.isin(unlabeled, labeled).any(),
      'AL-10 top-K moves exactly K samples from pool to labeled set')
check(bool((l_hat[pick - 100] >= np.median(l_hat)).all()), 'AL-10 picked samples have predicted loss above median')

# ---------------- AL-11 VAAL: discriminator / adversarial / selection ----------------
We = rng.normal(size=(4, 2))                    # encoder stand-in (mean of q_φ(z|x))
shift = np.array([2.0, 0, 0, 0])
x_l = rng.normal(size=(64, 4)) + shift
x_u = np.concatenate([rng.normal(size=(64, 4)) + shift, rng.normal(size=(64, 4)) - shift])
sig = lambda z: 1 / (1 + np.exp(-z))
def bce(p, t): p = np.clip(p, 1e-7, 1 - 1e-7); return -(t * np.log(p) + (1 - t) * np.log(1 - p)).mean()
wd = np.zeros(3)                                # D(z) = sigmoid([z,1]·wd) = P(labeled | z)
Dz = lambda z: sig(np.c_[z, np.ones(len(z))] @ wd)
for it in range(500):                           # D step: labeled -> 1, unlabeled -> 0
    zl, zu = x_l @ We, x_u @ We
    L_D = lambda: bce(Dz(zl), np.ones(64)) + bce(Dz(zu), np.zeros(128))
    g, = fd_grad(L_D, [wd]); wd -= 0.5 * g
L_adv = lambda: bce(Dz(x_l @ We), np.ones(64)) + bce(Dz(x_u @ We), np.ones(128))   # VAE wants D to say 'labeled'
gE, = fd_grad(L_adv, [We])
check(np.abs(gE).sum() > 0, 'AL-11 L_adv gives the encoder a gradient (VAE tries to fool D)')
We2 = We - 0.1 * gE
check(L_adv() > (lambda: bce(Dz(x_l @ We2), np.ones(64)) + bce(Dz(x_u @ We2), np.ones(128)))(),
      'AL-11 encoder descent on L_adv makes unlabeled latents look more "labeled" to D')
score = Dz(x_u @ We)
pick = np.argsort(score)[:32]                   # largest=False: lowest P(labeled)
check((pick >= 64).mean() > 0.8, 'AL-11 lowest D score picks mostly the new (unrepresented) region')
check((np.argsort(-score)[:32] < 64).mean() > 0.8, 'AL-11 largest=True would pick the already-covered region')

# ---------------- AL-12 MAL minimax step ----------------
WF = rng.normal(size=(4, 8)) * 0.5; WC = rng.normal(size=(8, 3)); Tt = 0.5
x_lab = rng.normal(size=(32, 4)); y_lab = rng.integers(0, 3, 32); u = rng.normal(size=(64, 4))
def l2n(z): return z / np.linalg.norm(z, axis=1, keepdims=True)
def log_softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True); return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))
def ent(WF_, WC_):                            # card AL-12: logp = log_softmax(...); L_ent = -(exp(logp) * logp).sum.mean
    logp = log_softmax(l2n(u @ WF_) @ WC_ / Tt, 1); return -(np.exp(logp) * logp).sum(1).mean()
L_ce = lambda: ce_sum(l2n(x_lab @ WF) @ WC / Tt, y_lab) / 32       # Step 1: σ((1/T) Wᵀ F(x)/||F(x)||)
for _ in range(20):
    gF, gC = fd_grad(L_ce, [WF, WC]); WF -= 0.1 * gF; WC -= 0.1 * gC
e0 = ent(WF, WC)
gF, gC = fd_grad(lambda: ent(WF, WC), [WF, WC])
a1 = a2 = 0.05
check(ent(WF - a1 * gF, WC) < e0, 'AL-12 θ_F −= α1∇L_Ent lowers entropy: F minimizes')
check(ent(WF, WC + a2 * gC) > e0, 'AL-12 θ_C += α2∇L_Ent raises entropy: C maximizes')
check(ent(WF, WC - a2 * gC) < e0, 'AL-12 writing -= for C lowers entropy (wrong direction)')
WFc, WCc = WF.copy(), WC.copy()
for r in range(15):
    gF, gC = fd_grad(lambda: ent(WFc, WCc), [WFc, WCc])
    WFc -= a1 * gF; WCc += a2 * gC
check(np.isfinite(ent(WFc, WCc)), 'AL-12 15 chained minimax rounds stay finite')

# ---------------- AL-13 MAL selection: D score near 0 + high entropy ----------------
b = 8; x_pool = rng.normal(size=(100, 4)); wdm = rng.normal(size=8)
f = l2n(x_pool @ WF); d = sig(f @ wdm); e = H(softmax(f @ WC / Tt, 1))
cand = np.argsort(d)[:2 * b]                     # topk(2b, largest=False)
pick = cand[np.argsort(-e[cand])[:b]]
check(len(pick) == b and np.isin(pick, cand).all(), 'AL-13 picks b samples inside the low-D candidates')
check(d[pick].max() <= np.sort(d)[2 * b - 1], 'AL-13 every pick has D score among the 2b lowest')
rest = cand[~np.isin(cand, pick)]
check(e[pick].min() >= e[rest].max(), 'AL-13 picks are the highest-entropy candidates')

z_big = np.array([[0.0, 800.0, -800.0]])
with np.errstate(all='ignore'):
    e_ = np.exp(z_big - z_big.max()); p_naive = e_ / e_.sum(); naive = -(p_naive * np.log(p_naive)).sum()
lp = log_softmax(z_big, 1); stable = -(np.exp(lp) * lp).sum()
check(np.isnan(naive) and np.isfinite(stable), 'AL-12 p*log(p) gives nan when a prob underflows to 0; log_softmax form stays finite')
params = [np.zeros(2)]
for w in params: w = w + 1.0
check(params[0].sum() == 0, 'AL-12 rebinding w = w + a2*g leaves the parameter unchanged')
for w in params: w += 1.0
check(params[0].sum() == 2, 'AL-12 in-place += updates the parameter')
print(f'\nALL {ok} CHECKS PASSED')

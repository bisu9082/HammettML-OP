"""G3-2b: does the symbolic term carry chemistry? Shuffle sigma and re-measure
the ablation under the unified definition, for all three cells. Original target."""

exec(open("g31c.py").read().split("out = {}")[0])
import numpy as np, json


def casc_abl(sg, nseed=2):
    P1 = np.mean(
        [cascade_w2(Y, M, B, B, 0.01, 0.01, sg, seed=s) for s in range(nseed)], axis=0
    )
    P0 = np.mean(
        [cascade_w2(Y, M, B, B, 0.00, 0.00, sg, seed=s) for s in range(nseed)], axis=0
    )
    return float(np.median(np.abs(P1 - P0)[common]))


def cascade_w2(Yu, Mu, binit, blit, gam, wpen, sg, ep=200, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(np.nan_to_num(Yu.values), dtype=torch.float32)
    mt = torch.tensor(Mu, dtype=torch.float32)
    st = torch.tensor(sg, dtype=torch.float32)
    mdl = CascadeNet(X.shape[1], beta_init=binit)
    pr = [p for n, p in mdl.named_parameters() if n not in ("beta", "alpha")]
    opt = torch.optim.AdamW(
        [{"params": pr, "lr": 1e-3}, {"params": [mdl.beta, mdl.alpha], "lr": 5e-3}],
        weight_decay=1e-4,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
    blt = torch.tensor(list(blit))
    for _ in range(ep):
        mdl.train()
        opt.zero_grad()
        yp = mdl(Xt)
        L = mse(yp, yt, mt)
        if wpen > 0:
            L = L + wpen * bron(yp, st, mdl.alpha, mdl.beta, mt)
        if gam > 0:
            L = L + gam * ((mdl.beta - blt) ** 2).mean()
        L.backward()
        opt.step()
        sch.step()
    mdl.eval()
    with torch.no_grad():
        return mdl(Xt).numpy()[:, KI]


B = (-0.5, 2.5, -0.5)
rng = np.random.default_rng(0)
res = {}


def shuf(a, ok):
    b = a.copy()
    v = b[ok].copy()
    rng.shuffle(v)
    b[ok] = v
    return b


real = casc_abl(sig)
sh = [casc_abl(shuf(sig, sig_ok)) for _ in range(4)]
res["cascade|penalty"] = dict(
    real=real,
    shuffled_mean=float(np.mean(sh)),
    shuffled_sd=float(np.std(sh, ddof=1)),
    shuffled=sh,
)
print(
    "cascade  + penalty : real %.4f | shuffled %.4f +- %.4f  (ratio %.2f)"
    % (real, np.mean(sh), np.std(sh, ddof=1), np.mean(sh) / real),
    flush=True,
)

# linear cells, same unified ablation
exec(open("g31.py").read().split("TARG = {")[0])
for cp, nm in (("pen", "linear   + penalty"), ("add", "linear   + additive")):
    r0 = cell(y_orig, s_, cp, nseed=3)["abl_symbolic"]
    sh2 = []
    for _ in range(10):
        ss = s_.copy()
        rng.shuffle(ss)
        sh2.append(cell(y_orig, ss, cp, nseed=2)["abl_symbolic"])
    res["linear|" + cp] = dict(
        real=float(r0),
        shuffled_mean=float(np.mean(sh2)),
        shuffled_sd=float(np.std(sh2, ddof=1)),
    )
    print(
        "%s: real %.4f | shuffled %.4f +- %.4f  (ratio %.2f)"
        % (nm, r0, np.mean(sh2), np.std(sh2, ddof=1), np.mean(sh2) / r0),
        flush=True,
    )
json.dump(res, open("g32b.json", "w"), indent=1)
print("\nsaved g32b.json")

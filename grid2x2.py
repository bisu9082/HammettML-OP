"""2x2: {cascade, linear} x {original target, recompiled target}, three diagnostics each."""

import numpy as np, pandas as pd, torch, torch.nn as nn, json, csv, math, warnings, sys

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
from pathlib import Path
from scipy.optimize import minimize

OUT = Path("pkg/run/ml/results")
TAU = 0.328
KI = 1
X = np.vstack(
    [np.load(OUT / "X_train_reduced.npy"), np.load(OUT / "X_test_reduced.npy")]
)
M = np.vstack([np.load(OUT / "mask_train.npy"), np.load(OUT / "mask_test.npy")])
Y = pd.concat(
    [pd.read_csv(OUT / "y_train.csv"), pd.read_csv(OUT / "y_test.csv")],
    ignore_index=True,
)
meta = pd.concat(
    [pd.read_csv(OUT / "meta_train.csv"), pd.read_csv(OUT / "meta_test.csv")],
    ignore_index=True,
)
names = [str(n).strip() for n in meta["name"]]
sig = meta["sigma_combined"].fillna(0.0).values.astype(float)
sig_ok = (~meta["sigma_combined"].isna()).values
R = 8.314
EA = 65.4e3
F = lambda s: float(s) if s not in ("", None) else None


def toT(k, T1, T2):
    return k * math.exp(-EA / R * (1 / (T2 + 273.15) - 1 / (T1 + 273.15)))


best = {}
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk) or ph != 7.0 or not (18 <= T <= 26):
        continue
    p = 0 if r["source"] == "PPDB" else 1
    n = r["name"].strip()
    if n not in best or p < best[n][0]:
        best[n] = (p, math.log10(toT(10**lk, T, 25.0)))
Yre = Y.copy()
Mre = M.copy()
col = Y.columns[KI]
yv = np.full(len(names), np.nan)
mv = np.zeros(len(names))
for i, n in enumerate(names):
    if n in best:
        yv[i] = best[n][1]
        mv[i] = 1.0
Yre[col] = yv
Mre[:, KI] = mv
print(
    "original target: %d compounds | recompiled: %d"
    % (int(M[:, KI].sum()), int(mv.sum())),
    flush=True,
)


class CascadeNet(nn.Module):
    def __init__(s, n, hidden=64, dropout=0.3, beta_init=(-0.5, 2.5, -0.5)):
        super().__init__()
        s.encoder = nn.Sequential(
            nn.Linear(n, 128),
            nn.GELU(),
            nn.BatchNorm1d(128),
            nn.Dropout(dropout),
            nn.Linear(128, hidden),
            nn.GELU(),
        )
        s.head_kox = nn.Sequential(nn.Linear(hidden, 16), nn.GELU(), nn.Linear(16, 1))
        s.head_khyd = nn.Sequential(
            nn.Linear(hidden + 1, 16), nn.GELU(), nn.Linear(16, 1)
        )
        s.head_ld50 = nn.Sequential(
            nn.Linear(hidden + 1, 16), nn.GELU(), nn.Linear(16, 1)
        )
        s.beta = nn.Parameter(torch.tensor(list(beta_init)))
        s.alpha = nn.Parameter(torch.zeros(3))

    def forward(s, x):
        z = s.encoder(x)
        yk = s.head_kox(z)
        yh = s.head_khyd(torch.cat([z, yk.detach()], 1))
        yl = s.head_ld50(torch.cat([z, yh.detach()], 1))
        return torch.cat([yl, yh, yk], 1)


def mse(yp, yt, m):
    d = ((yp - yt) ** 2) * m
    return (d.sum(0) / m.sum(0).clamp_min(1.0)).mean()


def bron(yp, sg, a, b, m):
    t = a.unsqueeze(0) + b.unsqueeze(0) * sg.unsqueeze(1)
    d = ((yp - t) ** 2) * m
    return (d.sum(0) / m.sum(0).clamp_min(1.0)).mean()


def cascade(Yu, Mu, binit, blit, gam, ep=200, seed=0, fix_beta=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(np.nan_to_num(Yu.values), dtype=torch.float32)
    mt = torch.tensor(Mu, dtype=torch.float32)
    st = torch.tensor(sig, dtype=torch.float32)
    hm = torch.ones_like(mt)
    mdl = CascadeNet(X.shape[1], beta_init=binit)
    if fix_beta is not None:
        with torch.no_grad():
            mdl.beta[KI] = fix_beta
        mdl.beta.requires_grad_(False)
    pb = [p for p in ([mdl.beta] if fix_beta is None else [])] + [mdl.alpha]
    pr = [p for n, p in mdl.named_parameters() if n not in ("beta", "alpha")]
    opt = torch.optim.AdamW(
        [{"params": pr, "lr": 1e-3}, {"params": pb, "lr": 5e-3}], weight_decay=1e-4
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
    blt = torch.tensor(list(blit))
    for _ in range(ep):
        mdl.train()
        opt.zero_grad()
        yp = mdl(Xt)
        L = mse(yp, yt, mt) + 0.01 * bron(yp, st, mdl.alpha, mdl.beta, mt * hm)
        if gam > 0:
            L = L + gam * ((mdl.beta - blt) ** 2).mean()
        L.backward()
        opt.step()
        sch.step()
    mdl.eval()
    with torch.no_grad():
        yp = mdl(Xt)
        P = yp.numpy()[:, KI]
        fit = float(mse(yp, yt, mt))
    return float(mdl.beta.detach().numpy()[KI]), P, fit


def lin_setup(Yu, Mu):
    import csv as _c

    g = {r["name"]: r for r in _c.DictReader(open("gfn2_descriptors_73.csv"))}
    K = ["fplus_P", "q_P", "E_LUMO_eV", "omega_eV", "gap_eV"]
    idx = [i for i, n in enumerate(names) if Mu[i, KI] > 0 and sig_ok[i] and n in g]
    Xi = np.array([[float(g[names[i]][k]) for k in K] for i in idx])
    Xi = (Xi - Xi.mean(0)) / Xi.std(0, ddof=1)
    return Xi, sig[idx], np.nan_to_num(Yu.values[idx, KI]), idx


def linear(
    Xi, s, y, beta=None, b0=1.40, anchor=True, blit=1.40, gam=0.01, lam=0.1, seed=0
):
    def loss(p):
        w, b = p[:5], p[5]
        be = p[6] if beta is None else beta
        L = ((Xi @ w + b + be * s - y) ** 2).mean() + lam * (w**2).sum()
        return L + (gam * (be - blit) ** 2 if (anchor and beta is None) else 0)

    rs = np.random.default_rng(seed)
    p0 = np.concatenate(
        [rs.normal(0, 0.3, 5), [y.mean()]] + ([[b0]] if beta is None else [])
    )
    r = minimize(loss, p0, method="L-BFGS-B", options=dict(maxiter=4000))
    w, b = r.x[:5], r.x[5]
    be = r.x[6] if beta is None else beta
    return (be, Xi @ w + b + be * s, float(((Xi @ w + b + be * s - y) ** 2).mean()))


SWEEP = [-1.0, 0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
GRID = np.linspace(-1, 4, 11)
res = {}
for tag, (Yu, Mu) in {
    "original target": (Y, M),
    "recompiled target": (Yre, Mre),
}.items():
    # ---- cascade
    bs = [
        np.mean(
            [
                cascade(Yu, Mu, (-0.5, b, -0.5), (-0.5, b, -0.5), 0.01, seed=s)[0]
                for s in range(2)
            ]
        )
        for b in SWEEP
    ]
    A = np.vstack([SWEEP, np.ones(len(SWEEP))]).T
    co, *_ = np.linalg.lstsq(A, np.array(bs), rcond=None)
    yh = A @ co
    r2 = 1 - ((np.array(bs) - yh) ** 2).sum() / max(
        ((np.array(bs) - np.mean(bs)) ** 2).sum(), 1e-15
    )
    L = [
        min(
            cascade(
                Yu,
                Mu,
                (-0.5, 2.5, -0.5),
                (-0.5, 2.5, -0.5),
                0.0,
                seed=s,
                fix_beta=float(b),
            )[2]
            for s in range(2)
        )
        for b in GRID
    ]
    L = np.array(L)
    prof = 100 * (L.max() / L.min() - 1)
    PA = np.mean(
        [
            cascade(Yu, Mu, (-0.5, 2.5, -0.5), (-0.5, 2.5, -0.5), 0.01, seed=s)[1]
            for s in range(3)
        ],
        axis=0,
    )
    PB = np.mean(
        [
            cascade(Yu, Mu, (-0.5, 2.5, -0.5), (-0.5, 2.5, -0.5), 0.00, seed=s)[1]
            for s in range(3)
        ],
        axis=0,
    )
    sel = Mu[:, KI] > 0
    abl = float(np.median(np.abs(PA - PB)[sel]))
    res[("cascade", tag)] = dict(
        slope=float(co[0]),
        r2=float(r2),
        beta_mean=float(np.mean(bs)),
        profile_pct=float(prof),
        ablation=abl,
        n=int(sel.sum()),
        sweep_x=SWEEP,
        sweep_y=[float(v) for v in bs],
        grid=[float(v) for v in GRID],
        loss=[float(v) for v in L],
    )
    print(
        "cascade / %-18s slope %+.3f (r2 %.3f) | profile %7.2f%% | ablation %.4f log = %.3f tau | n=%d"
        % (tag, co[0], r2, prof, abl, abl / TAU, sel.sum()),
        flush=True,
    )
    # ---- linear
    Xi, s_, y_, idx = lin_setup(Yu, Mu)
    bs2 = [linear(Xi, s_, y_, b0=b, anchor=True)[0] for b in SWEEP]
    co2, *_ = np.linalg.lstsq(A, np.array(bs2), rcond=None)
    yh2 = A @ co2
    r22 = 1 - ((np.array(bs2) - yh2) ** 2).sum() / max(
        ((np.array(bs2) - np.mean(bs2)) ** 2).sum(), 1e-15
    )
    L2 = np.array(
        [
            min(linear(Xi, s_, y_, beta=float(b), seed=sd)[2] for sd in range(3))
            for b in GRID
        ]
    )
    prof2 = 100 * (L2.max() / L2.min() - 1)
    _, p1, _ = linear(Xi, s_, y_, anchor=True)

    # ablation: drop the symbolic term entirely
    def nosym(seed=0):
        def loss(p):
            w, b = p[:5], p[5]
            return ((Xi @ w + b - y_) ** 2).mean() + 0.1 * (w**2).sum()

        rs = np.random.default_rng(seed)
        r = minimize(
            loss,
            np.concatenate([rs.normal(0, 0.3, 5), [y_.mean()]]),
            method="L-BFGS-B",
            options=dict(maxiter=4000),
        )
        return Xi @ r.x[:5] + r.x[5]

    p0 = nosym()
    abl2 = float(np.median(np.abs(p1 - p0)))
    res[("linear", tag)] = dict(
        slope=float(co2[0]),
        r2=float(r22),
        beta_mean=float(np.mean(bs2)),
        profile_pct=float(prof2),
        ablation=abl2,
        n=len(y_),
        sweep_x=SWEEP,
        sweep_y=[float(v) for v in bs2],
        grid=[float(v) for v in GRID],
        loss=[float(v) for v in L2],
    )
    print(
        "linear  / %-18s slope %+.3f (r2 %.3f) | profile %7.2f%% | ablation %.4f log = %.3f tau | n=%d"
        % (tag, co2[0], r22, prof2, abl2, abl2 / TAU, len(y_)),
        flush=True,
    )
json.dump(
    {f"{a}|{b}": v for (a, b), v in res.items()}, open("grid2x2.json", "w"), indent=1
)
print("\nsaved grid2x2.json")

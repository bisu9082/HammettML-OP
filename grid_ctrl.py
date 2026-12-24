"""Control: hold the compound set fixed at the 28 common to all cells."""

import numpy as np, pandas as pd, csv, math, json
from pathlib import Path
from scipy.optimize import minimize

OUT = Path("pkg/run/ml/results")
TAU = 0.328
KI = 1
Y = pd.concat(
    [pd.read_csv(OUT / "y_train.csv"), pd.read_csv(OUT / "y_test.csv")],
    ignore_index=True,
)
M = np.vstack([np.load(OUT / "mask_train.npy"), np.load(OUT / "mask_test.npy")])
meta = pd.concat(
    [pd.read_csv(OUT / "meta_train.csv"), pd.read_csv(OUT / "meta_test.csv")],
    ignore_index=True,
)
names = [str(n).strip() for n in meta["name"]]
sig = meta["sigma_combined"].values.astype(float)
sig_ok = ~np.isnan(sig)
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
g = {r["name"]: r for r in csv.DictReader(open("gfn2_descriptors_73.csv"))}
K = ["fplus_P", "q_P", "E_LUMO_eV", "omega_eV", "gap_eV"]
common = [
    i
    for i, n in enumerate(names)
    if sig_ok[i] and n in best and M[i, KI] > 0 and n in g
]
print("compounds common to both targets, with sigma and descriptors: %d" % len(common))
Xi = np.array([[float(g[names[i]][k]) for k in K] for i in common])
Xi = (Xi - Xi.mean(0)) / Xi.std(0, ddof=1)
s_ = sig[common]
y_orig = Y.values[common, KI].astype(float)
y_re = np.array([best[names[i]][1] for i in common])
print(
    "target correlation (orig vs recompiled) on these %d: r = %.3f"
    % (len(common), float(np.corrcoef(y_orig, y_re)[0, 1]))
)
print("median |orig - recompiled| = %.3f log" % float(np.median(np.abs(y_orig - y_re))))
SWEEP = [-1.0, 0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
GRID = np.linspace(-1, 4, 11)
A = np.vstack([SWEEP, np.ones(len(SWEEP))]).T


def lin(y, beta=None, b0=1.40, anchor=True, seed=0):
    def loss(p):
        w, b = p[:5], p[5]
        be = p[6] if beta is None else beta
        L = ((Xi @ w + b + be * s_ - y) ** 2).mean() + 0.1 * (w**2).sum()
        return L + (0.01 * (be - 1.40) ** 2 if (anchor and beta is None) else 0)

    rs = np.random.default_rng(seed)
    p0 = np.concatenate(
        [rs.normal(0, 0.3, 5), [y.mean()]] + ([[b0]] if beta is None else [])
    )
    r = minimize(loss, p0, method="L-BFGS-B", options=dict(maxiter=4000))
    w, b = r.x[:5], r.x[5]
    be = r.x[6] if beta is None else beta
    return be, Xi @ w + b + be * s_, float(((Xi @ w + b + be * s_ - y) ** 2).mean())


def nosym(y, seed=0):
    def loss(p):
        return ((Xi @ p[:5] + p[5] - y) ** 2).mean() + 0.1 * (p[:5] ** 2).sum()

    rs = np.random.default_rng(seed)
    r = minimize(
        loss,
        np.concatenate([rs.normal(0, 0.3, 5), [y.mean()]]),
        method="L-BFGS-B",
        options=dict(maxiter=4000),
    )
    return Xi @ r.x[:5] + r.x[5]


out = {}
for lab, y in (("original target", y_orig), ("recompiled target", y_re)):
    bs = [lin(y, b0=b)[0] for b in SWEEP]
    co, *_ = np.linalg.lstsq(A, np.array(bs), rcond=None)
    L = np.array(
        [min(lin(y, beta=float(b), seed=sd)[2] for sd in range(3)) for b in GRID]
    )
    bhat, p1, _ = lin(y)
    p0 = nosym(y)
    abl = float(np.median(np.abs(p1 - p0)))
    out[lab] = dict(
        slope=float(co[0]),
        beta=float(bhat),
        profile_pct=float(100 * (L.max() / L.min() - 1)),
        ablation=abl,
        n=len(y),
    )
    print(
        "linear / %-18s n=%d  slope %+.3f  beta_hat %.3f  profile %6.1f%%  ablation %.4f log = %.3f tau"
        % (lab, len(y), co[0], bhat, 100 * (L.max() / L.min() - 1), abl, abl / TAU)
    )
json.dump(out, open("grid_ctrl.json", "w"), indent=1)

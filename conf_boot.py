import json, csv, math, numpy as np
from sklearn.linear_model import Ridge

R = 8.314
EA = 65.4e3
ALPHA = 0.1
F = lambda s: float(s) if s not in ("", None) else None


def toT(k, T1, T2):
    return k * math.exp(-EA / R * (1 / (T2 + 273.15) - 1 / (T1 + 273.15)))


KEYS = ["fplus_P", "q_P", "E_LUMO_eV", "omega_eV", "gap_eV"]
cs = json.load(open("conf_sens.json"))
base = {
    r["name"]: {k: float(r[k]) for k in KEYS}
    for r in csv.DictReader(open("gfn2_descriptors_73.csv"))
}
mean = {
    n: {k: float(np.mean([c[k] for c in v])) for k in KEYS}
    for n, v in cs.items()
    if "error" not in v[0]
}
best = {}
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk) or ph != 7.0 or not (18 <= T <= 26):
        continue
    p = 0 if r["source"] == "PPDB" else 1
    if r["name"] not in best or p < best[r["name"]][0]:
        best[r["name"]] = (p, math.log10(toT(10**lk, T, 25.0)))
names = [n for n in best if n in base and n in mean]
y = np.array([best[n][1] for n in names])
n = len(y)
print("n =", n, "| ridge alpha =", ALPHA)


def loopred(tab):
    X = np.array([[tab[m][k] for k in KEYS] for m in names])
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    return np.array(
        [
            Ridge(alpha=ALPHA)
            .fit(np.delete(X, i, 0), np.delete(y, i))
            .predict(X[i : i + 1])[0]
            for i in range(n)
        ]
    )


pa, pb = loopred(base), loopred(mean)


def r2(p, idx):
    yy = y[idx]
    return 1 - ((p[idx] - yy) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()


full = np.arange(n)
Ra, Rb = r2(pa, full), r2(pb, full)
print(
    "LOO R2  MMFF-lowest %.3f | conformer-mean %.3f | delta %+.3f" % (Ra, Rb, Rb - Ra)
)
rs = np.random.default_rng(0)
d = []
for _ in range(10000):
    idx = rs.integers(0, n, n)
    if len(set(idx.tolist())) < 4:
        continue
    try:
        d.append(r2(pb, idx) - r2(pa, idx))
    except Exception:
        pass
d = np.array(d)
lo, hi = np.percentile(d, [2.5, 97.5])
print("paired bootstrap (10000 resamples of compounds):")
print(
    "  delta LOO R2 = %+.3f  95%% CI [%+.3f, %+.3f]  | contains zero: %s"
    % (d.mean(), lo, hi, lo < 0 < hi)
)
print("  P(delta > 0) = %.3f" % float((d > 0).mean()))
mean_rmse = float(np.sqrt(((y - y.mean()) ** 2).mean()))
print(
    "\nRMSE  MMFF %.3f | conf-mean %.3f | mean-only predictor %.3f"
    % (
        float(np.sqrt(((pa - y) ** 2).mean())),
        float(np.sqrt(((pb - y) ** 2).mean())),
        mean_rmse,
    )
)
json.dump(
    dict(
        n=n,
        alpha=ALPHA,
        loo_r2_mmff=Ra,
        loo_r2_confmean=Rb,
        delta=Rb - Ra,
        ci=[float(lo), float(hi)],
        p_gt0=float((d > 0).mean()),
        mean_rmse=mean_rmse,
    ),
    open("conf_boot.json", "w"),
    indent=1,
)

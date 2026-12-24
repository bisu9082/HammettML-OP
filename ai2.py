import csv, math, json, numpy as np, pymc as pm, arviz as az
from collections import defaultdict

F = lambda s: float(s) if s not in ("", None) else None
R = 8.314
EA = 65.4e3


def toT(k, T1, T2):
    return k * math.exp(-EA / R * (1 / (T2 + 273.15) - 1 / (T1 + 273.15)))


obs = []
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk) or ph != 7.0:
        continue
    s = "PPDB" if r["source"] == "PPDB" else ("ARS" if "ARS" in r["source"] else None)
    if s is None:
        continue
    obs.append((r["name"], s, math.log10(toT(10**lk, T, 25.0))))
names = sorted({n for n, _, _ in obs})
srcs = ["ARS", "PPDB"]
ci = {n: i for i, n in enumerate(names)}
si = {s: i for i, s in enumerate(srcs)}
I = np.array([ci[n] for n, _, _ in obs])
S = np.array([si[s] for _, s, _ in obs])
Y = np.array([v for _, _, v in obs])
print("관측 %d, 화합물 %d, 출처 %d" % (len(Y), len(names), len(srcs)), flush=True)
PRIORS = {"기준": (2.0, 1.0, 0.5), "넓게": (5.0, 2.0, 1.0), "좁게": (1.0, 0.5, 0.25)}
res = {}
for lab, (smu, sd, stau) in PRIORS.items():
    with pm.Model() as m:
        sigma_mu = pm.HalfNormal("sigma_mu", smu)
        mu_raw = pm.Normal("mu_raw", 0.0, 1.0, shape=len(names))
        mu = pm.Deterministic("mu", mu_raw * sigma_mu)
        d = pm.Normal("d", 0.0, sd)  # delta_PPDB - delta_ARS
        delta = pm.Deterministic("delta", pm.math.stack([-d / 2, d / 2]))
        tau = pm.HalfNormal("tau", stau, shape=len(srcs))
        pm.Normal("y", mu=mu[I] + delta[S], sigma=tau[S], observed=Y)
        idata = pm.sample(
            2000,
            tune=2000,
            chains=4,
            target_accept=0.97,
            progressbar=False,
            random_seed=7,
        )
    su = az.summary(idata, var_names=["d", "tau", "sigma_mu"], ci_prob=0.95)
    lo, hi = [c for c in su.columns if c.endswith("%") or "lower" in c or "upper" in c][
        :2
    ]
    res[lab] = {
        k: [
            float(su.loc[k, "mean"]),
            float(su.loc[k, lo]),
            float(su.loc[k, hi]),
            float(su.loc[k, "r_hat"]),
        ]
        for k in su.index
    }
    print("\n=== 사전분포: %s ===" % lab, flush=True)
    print(su.to_string())
json.dump(res, open("ai2_hier.json", "w"), indent=1)
print("\n=== 요약: 출처 편향 d = delta_PPDB - delta_ARS ===")
for lab, v in res.items():
    d = v["d"]
    print("  %-5s d = %+.3f  [%.3f, %.3f]  r_hat=%.3f" % (lab, d[0], d[1], d[2], d[3]))
print("=== 출처별 측정오차 tau (log units) ===")
for lab, v in res.items():
    a, b = v["tau[0]"], v["tau[1]"]
    print(
        "  %-5s ARS %.3f [%.3f, %.3f]   PPDB %.3f [%.3f, %.3f]"
        % (lab, a[0], a[1], a[2], b[0], b[1], b[2])
    )

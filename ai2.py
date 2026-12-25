import csv, math, json, numpy as np, pymc as pm, arviz as az, warnings

warnings.filterwarnings("ignore")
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
rep = sum(1 for n in names if sum(1 for a, _, _ in obs if a == n) > 1)
print("관측 %d · 화합물 %d · 복수 레코드 보유 %d종" % (len(Y), len(names), rep))


def run(two_tau, smu, sd, stau, seed=7):
    with pm.Model():
        sigma_mu = pm.HalfNormal("sigma_mu", smu)
        mu = pm.Deterministic(
            "mu", pm.Normal("mu_raw", 0, 1, shape=len(names)) * sigma_mu
        )
        d = pm.Normal("d", 0.0, sd)
        delta = pm.math.stack([-d / 2, d / 2])
        if two_tau:
            tau = pm.HalfNormal("tau", stau, shape=2)
            sig = tau[S]
        else:
            tau = pm.HalfNormal("tau", stau)
            sig = tau
        pm.Normal("y", mu=mu[I] + delta[S], sigma=sig, observed=Y)
        idata = pm.sample(
            3000,
            tune=3000,
            chains=4,
            target_accept=0.97,
            progressbar=False,
            random_seed=seed,
        )
    nd = int(idata.sample_stats.diverging.sum())
    su = az.summary(idata, var_names=["d", "tau", "sigma_mu"], ci_prob=0.95)
    return su, nd


print("\n[A] 출처별 tau 2개 (식별성 점검)")
su, nd = run(True, 2.0, 1.0, 0.5)
print(su.to_string())
print("  발산 %d건" % nd)
print("\n[B] 공통 tau 1개 — 사전분포 민감도")
out = {}
for lab, (smu, sd, stau) in {
    "기준": (2.0, 1.0, 0.5),
    "넓게": (5.0, 2.0, 1.0),
    "좁게": (1.0, 0.5, 0.25),
}.items():
    su, nd = run(False, smu, sd, stau)
    out[lab] = {
        k: [
            float(su.loc[k, "mean"]),
            float(su.loc[k, "eti95_lb"]),
            float(su.loc[k, "eti95_ub"]),
            float(su.loc[k, "r_hat"]),
            int(nd),
        ]
        for k in su.index
    }
    print(
        "  %-5s d=%+.3f [%.3f,%.3f]  tau=%.3f [%.3f,%.3f]  r_hat=%.3f  발산 %d"
        % (
            lab,
            su.loc["d", "mean"],
            su.loc["d", "eti95_lb"],
            su.loc["d", "eti95_ub"],
            su.loc["tau", "mean"],
            su.loc["tau", "eti95_lb"],
            su.loc["tau", "eti95_ub"],
            su.loc["tau", "r_hat"],
            nd,
        )
    )
json.dump(out, open("ai2_hier.json", "w"), indent=1)

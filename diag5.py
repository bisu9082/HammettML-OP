import csv, math, json, numpy as np
from collections import defaultdict
from scipy.optimize import nnls

F = lambda s: float(s) if s not in ("", None) else None
R = 8.314
EA = 65.4e3


def pKw(T):
    return float(
        np.interp(
            T,
            [0, 10, 20, 25, 30, 40, 50],
            [14.943, 14.535, 14.163, 13.995, 13.836, 13.535, 13.262],
        )
    )


def toT(k, T1, T2):
    return k * math.exp(-EA / R * (1 / (T2 + 273.15) - 1 / (T1 + 273.15)))


rec = defaultdict(list)
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk):
        continue
    rec[r["name"]].append((ph, T, 10**lk))
res = {}
for n, v in rec.items():
    phs = {p for p, _, _ in v}
    if len(phs) < 3:
        continue
    A = [[10 ** (-p), 1.0, 10 ** (p - pKw(25.0))] for p, T, k in v]
    b = [toT(k, T, 25.0) for p, T, k in v]
    sol, rn = nnls(np.array(A), np.array(b))
    pred = np.array(A) @ sol
    obs = np.array(b)
    rel = float(np.max(np.abs(np.log10(np.maximum(pred, 1e-30)) - np.log10(obs))))
    res[n] = dict(
        k_A=sol[0],
        k_N=sol[1],
        k_B=sol[2],
        n_pH=len(phs),
        boundary=[bool(sol[i] <= 1e-12) for i in range(3)],
        max_logres=round(rel, 3),
    )
json.dump(res, open("kB_fits.json", "w"), indent=1)
nb = sum(1 for v in res.values() if v["boundary"][2])
print("3항 적합 %d종" % len(res))
print(
    "k_B 가 0 경계: %d종  |  k_A 가 0 경계: %d종  |  k_N 가 0 경계: %d종"
    % (
        nb,
        sum(1 for v in res.values() if v["boundary"][0]),
        sum(1 for v in res.values() if v["boundary"][1]),
    )
)
print("\n경계 접촉 또는 잔차 큰 화합물:")
for n, v in sorted(res.items(), key=lambda x: -x[1]["max_logres"]):
    if any(v["boundary"]) or v["max_logres"] > 0.3:
        print(
            "  %-24s n_pH=%d  k_A=%.2e k_N=%.2e k_B=%.2e  경계%s  최대잔차 %.3f"
            % (
                n,
                v["n_pH"],
                v["k_A"],
                v["k_N"],
                v["k_B"],
                "".join("ANB"[i] for i in range(3) if v["boundary"][i]) or "-",
                v["max_logres"],
            )
        )

import csv, math, json, numpy as np
from collections import defaultdict
from scipy.optimize import least_squares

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
old = json.load(open("kB_fits.json"))
LO, HI = -20.0, 12.0
out = {}
for n, v in sorted(rec.items()):
    if len({p for p, _, _ in v}) < 3:
        continue
    H = np.array([10 ** (-p) for p, _, _ in v])
    OH = np.array([10 ** (p - pKw(25.0)) for p, _, _ in v])
    y = np.array([math.log10(toT(k, T, 25.0)) for _, T, k in v])

    def resid(q):
        k = 10 ** q[0] * H + 10 ** q[1] + 10 ** q[2] * OH
        return np.log10(np.maximum(k, 1e-300)) - y

    best = None
    for s in range(14):
        rs = np.random.default_rng(s)
        q0 = np.array([rs.uniform(-6, 4), rs.uniform(-6, 1), rs.uniform(0, 7)])
        try:
            r = least_squares(resid, q0, bounds=([LO] * 3, [HI] * 3), max_nfev=6000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    res = np.abs(resid(q))
    act = [bool(q[i] > LO + 1.0) for i in range(3)]  # 하한에 붙지 않은 항 = 활성
    out[n] = dict(
        kA=10 ** q[0],
        kN=10 ** q[1],
        kB=10 ** q[2],
        active=act,
        max_logres=round(float(res.max()), 3),
        rms=round(float(np.sqrt((res**2).mean())), 3),
        n_pH=len({p for p, _, _ in v}),
        dyn=round(float(y.max() - y.min()), 3),
    )
json.dump(out, open("kB_fits_log.json", "w"), indent=1, default=float)
print(
    "%-24s %5s %11s %11s %11s %6s %6s %12s %7s"
    % (
        "화합물",
        "range",
        "k_A",
        "k_N",
        "k_B(log)",
        "maxres",
        "rms",
        "k_B(linear)",
        "Δlog",
    )
)
d = []
for n, f in out.items():
    o = old.get(n, {})
    kbl = o.get("k_B")
    dd = math.log10(f["kB"] / kbl) if kbl and kbl > 0 and f["kB"] > 0 else float("nan")
    if dd == dd:
        d.append(dd)
    print(
        "%-24s %5.2f %11.3e %11.3e %11.3e %6.3f %6.3f %12.3e %7s"
        % (
            n,
            f["dyn"],
            f["kA"],
            f["kN"],
            f["kB"],
            f["max_logres"],
            f["rms"],
            kbl or float("nan"),
            ("%.2f" % dd if dd == dd else "-"),
        )
    )
print(
    "\n항 활성 수: k_A %d / k_N %d / k_B %d  (총 %d종)"
    % (
        sum(f["active"][0] for f in out.values()),
        sum(f["active"][1] for f in out.values()),
        sum(f["active"][2] for f in out.values()),
        len(out),
    )
)
print(
    "최대잔차 > 0.3 log: %d종" % sum(1 for f in out.values() if f["max_logres"] > 0.3)
)
print(
    "k_B 로그적합 대 선형적합: 중앙 Δ=%.3f, |Δ|>0.5 인 화합물 %d종"
    % (float(np.median(d)), sum(1 for x in d if abs(x) > 0.5))
)

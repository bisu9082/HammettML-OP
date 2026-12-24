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


rec = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk):
        continue
    rec[r["source"]][r["name"]].append((ph, T, 10**lk))


def fit(v):
    H = np.array([10 ** (-p) for p, _, _ in v])
    OH = np.array([10 ** (p - pKw(25.0)) for p, _, _ in v])
    y = np.array([math.log10(toT(k, T, 25.0)) for _, T, k in v])

    def resid(q):
        return (
            np.log10(np.maximum(10 ** q[0] * H + 10 ** q[1] + 10 ** q[2] * OH, 1e-300))
            - y
        )

    best = None
    for s in range(12):
        rs = np.random.default_rng(s)
        q0 = np.array([rs.uniform(-6, 4), rs.uniform(-6, 1), rs.uniform(0, 7)])
        try:
            r = least_squares(resid, q0, bounds=([-20] * 3, [12] * 3), max_nfev=5000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return float(np.abs(resid(best.x)).max()), float(y.max() - y.min())


out = {}
for src in rec:
    vals = []
    for n, v in rec[src].items():
        if len({p for p, _, _ in v}) < 3:
            continue
        if len(v) != len({p for p, _, _ in v}):
            continue  # 같은 출처 안 중복 제외
        mr, dyn = fit(v)
        vals.append((n, mr, dyn))
    out[src] = vals
    print("=== %s : %d종 ===" % (src, len(vals)))
    for n, mr, dyn in sorted(vals, key=lambda x: -x[1]):
        print("   %-24s maxres %.3f  range %.2f" % (n, mr, dyn))
    if vals:
        v = np.array([x[1] for x in vals])
        rng = np.random.default_rng(3)
        bs = [
            np.quantile(rng.choice(v, len(v), replace=True), 0.90) for _ in range(20000)
        ]
        print(
            "   -> 최대 %.3f | 90분위 %.3f  95%%CI [%.3f, %.3f]"
            % (v.max(), np.quantile(v, 0.90), *np.percentile(bs, [2.5, 97.5]))
        )
json.dump(
    {k: [[a, b, c] for a, b, c in v] for k, v in out.items()},
    open("floor_by_source.json", "w"),
    indent=1,
)

import csv, math, json, numpy as np
from collections import defaultdict, Counter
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


src = defaultdict(lambda: defaultdict(list))
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk):
        continue
    src[r["source"]][r["name"]].append((ph, T, 10**lk))
master = [
    r["name"].strip()
    for r in csv.DictReader(
        open("pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv")
    )
]


def fit(v):
    H = np.array([10 ** (-p) for p, _, _ in v])
    OH = np.array([10 ** (p - pKw(25.0)) for p, _, _ in v])
    y = np.array([math.log10(toT(k, T, 25.0)) for _, T, k in v])

    def rs(q):
        return (
            np.log10(np.maximum(10 ** q[0] * H + 10 ** q[1] + 10 ** q[2] * OH, 1e-300))
            - y
        )

    best = None
    for s in range(16):
        g = np.random.default_rng(s)
        r = least_squares(
            rs,
            [g.uniform(-6, 4), g.uniform(-6, 1), g.uniform(0, 7)],
            bounds=([-20] * 3, [12] * 3),
            max_nfev=6000,
        )
        if best is None or r.cost < best.cost:
            best = r
    q = best.x
    kA, kN, kB = 10 ** q[0], 10 ** q[1], 10 ** q[2]
    cA, cN, cB = kA * H, np.full_like(H, kN), kB * OH
    tot = cA + cN + cB
    act = int(sum(1 for c in (cA, cN, cB) if np.max(c / tot) >= 0.01))
    return (
        float(np.abs(rs(q)).max()),
        float(y.max() - y.min()),
        len(y),
        act,
        [float(10 ** q[i]) for i in range(3)],
    )


rows = []
stat = Counter()
kb = {}
for n in master:
    cands = []
    for s in src:
        v = src[s][n]
        if len({p for p, _, _ in v}) >= 3 and len(v) == len({p for p, _, _ in v}):
            cands.append((s, v))
    if not cands:
        anyrec = any(src[s][n] for s in src)
        st = "insufficient pH points" if anyrec else "no record"
        rows.append([n, st, "", "", "", ""])
        stat[st] += 1
        continue
    best = None
    for s, v in cands:
        res, dyn, npt, act, ks = fit(v)
        dof = npt - act
        if dof < 1:
            st = "insufficient degrees of freedom"
        elif dyn < 0.30:
            st = "insufficient dynamic range"
        elif res < 0.20:
            st = "rate law supported"
        elif res < 0.50:
            st = "marginal"
        else:
            st = "rate law not supported"
        rank = {
            "rate law not supported": 0,
            "marginal": 1,
            "insufficient dynamic range": 2,
            "insufficient degrees of freedom": 3,
            "rate law supported": 4,
        }[st]
        if best is None or rank < best[0]:
            best = (rank, s, res, dyn, npt, dof, st, ks)
    _, s, res, dyn, npt, dof, st, ks = best
    rows.append([n, st, s, "%.3f" % res, "%.2f" % dyn, "%d/%d" % (dof, npt)])
    stat[st] += 1
    kb[n] = dict(
        status=st,
        source=s,
        max_logres=res,
        dyn=dyn,
        n=npt,
        dof=dof,
        kA=ks[0],
        kN=ks[1],
        kB=ks[2],
    )
with open("ph_canonical.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["compound", "status", "source", "max_logres", "log_range", "dof_over_n"]
    )
    w.writerows(rows)
print("=== canonical pH-axis classification (73 compounds) ===")
for k, v in stat.most_common():
    print("  %-34s %d" % (k, v))
json.dump(kb, open("canon_fits.json", "w"), indent=1)
print("  total: %d" % sum(stat.values()))
print("  fits with a converged k_B: %d" % len(kb))

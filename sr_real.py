import csv, math, json, re, numpy as np
from collections import defaultdict
from pysr import PySRRegressor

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
fits = json.load(open("kB_fits.json"))
targets = [n for n in rec if len({p for p, _, _ in rec[n]}) >= 3]
print("대상 %d종" % len(targets), flush=True)


def run(X, y, seed):
    m = PySRRegressor(
        binary_operators=["+", "*"],
        unary_operators=[],
        niterations=80,
        maxsize=14,
        populations=15,
        population_size=33,
        elementwise_loss="loss(pred,target) = (log(abs(pred)+1e-30) - log(abs(target)+1e-30))^2",
        deterministic=True,
        parallelism="serial",
        random_state=seed,
        progress=False,
        verbosity=0,
        temp_equation_file=True,
    )
    m.fit(X, y, variable_names=["H", "OH"])
    return m.equations_[["complexity", "loss", "score", "equation"]]


def nums(eq):
    return [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE]-?\d+)?", eq)]


out = []
for i, n in enumerate(sorted(targets)):
    v = rec[n]
    H = np.array([10 ** (-p) for p, _, _ in v])
    OH = np.array([10 ** (p - pKw(25.0)) for p, _, _ in v])
    y = np.array([toT(k, T, 25.0) for _, T, k in v])
    dyn = float(np.log10(y.max() / y.min()))
    try:
        df = run(np.column_stack([H, OH]), y, 0)
        sel = df.loc[df["score"].idxmax()]
        eq = str(sel["equation"])
        ok = all(c >= 0 for c in nums(eq))
    except Exception as e:
        eq = "ERROR: " + str(e)[:60]
        sel = {"complexity": -1, "loss": float("nan")}
        ok = False
    f = fits.get(n, {})
    out.append(
        dict(
            name=n,
            n_pH=len({p for p, _, _ in v}),
            dyn=round(dyn, 3),
            c=int(sel["complexity"]),
            loss=float(sel["loss"]),
            eq=eq,
            physical=bool(ok),
            kB_nnls=f.get("k_B"),
            kN_nnls=f.get("k_N"),
            res_nnls=f.get("max_logres"),
        )
    )
    print(
        "[%2d/%d] %-24s range %.2f  c=%s  phys=%s  %s"
        % (i + 1, len(targets), n, dyn, sel["complexity"], ok, eq),
        flush=True,
    )
json.dump(out, open("sr_real.json", "w"), indent=1, default=float)
print(
    "\n물리적으로 타당한 해: %d/%d" % (sum(1 for o in out if o["physical"]), len(out))
)

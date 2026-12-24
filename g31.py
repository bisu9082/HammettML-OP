"""G3-1: isolate the coupling. Same linear architecture, same 28 rows, same lambda,
same optimiser, same anchor. Only the coupling form differs.
Also: ablation under BOTH definitions, and a sigma-shuffle control (G3-2)."""

exec(open("grid_ctrl.py").read().split("SWEEP = ")[0])
import numpy as np, json
from scipy.optimize import minimize

SWEEP = [-1.0, 0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
GRID = np.linspace(-1, 4, 11)
A = np.vstack([SWEEP, np.ones(len(SWEEP))]).T
LAM, WPEN, GAM, BLIT = 0.1, 0.01, 0.01, 1.40


def fit(y, s, coupling, beta=None, b0=BLIT, anchor=True, symbolic=True, seed=0):
    """coupling: 'add' = beta*sigma inside the predictor; 'pen' = penalty on predictions."""
    nf = 5 + 1 + (1 if coupling == "pen" else 0) + (1 if beta is None else 0)

    def unpack(p):
        w, b = p[:5], p[5]
        i = 6
        al = p[i] if coupling == "pen" else None
        if coupling == "pen":
            i += 1
        be = p[i] if beta is None else beta
        return w, b, al, be

    def loss(p):
        w, b, al, be = unpack(p)
        if coupling == "add":
            yh = Xi @ w + b + (be * s if symbolic else 0.0)
            L = ((yh - y) ** 2).mean() + LAM * (w**2).sum()
        else:
            yh = Xi @ w + b
            L = ((yh - y) ** 2).mean() + LAM * (w**2).sum()
            if symbolic:
                L = L + WPEN * ((yh - (al + be * s)) ** 2).mean()
        if anchor and beta is None and symbolic:
            L = L + GAM * (be - BLIT) ** 2
        return L

    rs = np.random.default_rng(seed)
    p0 = list(rs.normal(0, 0.3, 5)) + [float(y.mean())]
    if coupling == "pen":
        p0 += [float(y.mean())]
    if beta is None:
        p0 += [b0]
    r = minimize(loss, np.array(p0), method="L-BFGS-B", options=dict(maxiter=6000))
    w, b, al, be = unpack(r.x)
    yh = Xi @ w + b + (be * s if (coupling == "add" and symbolic) else 0.0)
    return float(be), yh, float(((yh - y) ** 2).mean())


def cell(y, s, coupling, nseed=3):
    bs = [
        np.mean([fit(y, s, coupling, b0=b, seed=sd)[0] for sd in range(nseed)])
        for b in SWEEP
    ]
    co, *_ = np.linalg.lstsq(A, np.array(bs), rcond=None)
    yh = A @ co
    r2 = 1 - ((np.array(bs) - yh) ** 2).sum() / max(
        ((np.array(bs) - np.mean(bs)) ** 2).sum(), 1e-15
    )
    L = np.array(
        [
            min(fit(y, s, coupling, beta=float(b), seed=sd)[2] for sd in range(nseed))
            for b in GRID
        ]
    )
    prof = 100 * (L.max() / L.min() - 1)
    P_full = np.mean([fit(y, s, coupling, seed=sd)[1] for sd in range(nseed)], axis=0)
    P_noanc = np.mean(
        [fit(y, s, coupling, anchor=False, seed=sd)[1] for sd in range(nseed)], axis=0
    )
    P_nosym = np.mean(
        [fit(y, s, coupling, symbolic=False, seed=sd)[1] for sd in range(nseed)], axis=0
    )
    return dict(
        slope=float(co[0]),
        r2=float(r2),
        beta=float(np.mean(bs)),
        profile_pct=float(prof),
        abl_anchor=float(np.median(np.abs(P_full - P_noanc))),
        abl_symbolic=float(np.median(np.abs(P_full - P_nosym))),
        n=len(y),
    )


TARG = {"original target": y_orig, "recompiled target": y_re}
res = {}
print(
    "%-22s %-9s %9s %9s %11s %11s"
    % ("target", "coupling", "slope", "profile%", "abl(anchor)", "abl(symbolic)")
)
for tag, y in TARG.items():
    for cp in ("add", "pen"):
        r = cell(y, s_, cp)
        res["%s|%s" % (cp, tag)] = r
        print(
            "%-22s %-9s %+9.4f %9.1f %11.4f %11.4f"
            % (
                tag,
                cp,
                r["slope"],
                r["profile_pct"],
                r["abl_anchor"],
                r["abl_symbolic"],
            ),
            flush=True,
        )
# ---- G3-2: sigma shuffle control
print("\nsigma-shuffle control (10 shuffles, original target)")
rng = np.random.default_rng(0)
for cp in ("add", "pen"):
    bb = []
    aa = []
    for k in range(10):
        ss = s_.copy()
        rng.shuffle(ss)
        r = cell(y_orig, ss, cp, nseed=1)
        bb.append(r["beta"])
        aa.append(r["abl_symbolic"])
    base = cell(y_orig, s_, cp, nseed=1)
    res["shuffle|" + cp] = dict(
        beta_shuffled_mean=float(np.mean(bb)),
        beta_shuffled_sd=float(np.std(bb, ddof=1)),
        beta_real=float(base["beta"]),
        abl_shuffled_mean=float(np.mean(aa)),
        abl_real=float(base["abl_symbolic"]),
    )
    print(
        "  %-4s  beta real %.3f  shuffled %.3f +- %.3f | abl real %.4f  shuffled %.4f"
        % (
            cp,
            base["beta"],
            np.mean(bb),
            np.std(bb, ddof=1),
            base["abl_symbolic"],
            np.mean(aa),
        ),
        flush=True,
    )
json.dump(res, open("g31.json", "w"), indent=1)
print("\nsaved g31.json")

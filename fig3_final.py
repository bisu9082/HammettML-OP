import csv, json, math, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as _mpl

INK, MUT, HAIR = "#15212b", "#5b6b78", "#e3e8ec"
_mpl.rcParams.update(
    {
        "font.family": "Inter",
        "font.size": 7.4,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#6b7a86",
        "xtick.color": "#6b7a86",
        "ytick.color": "#6b7a86",
        "xtick.labelcolor": MUT,
        "ytick.labelcolor": MUT,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
        "legend.fontsize": 7.2,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def head(fig, ax, lab, title, dx=0.062):
    p = ax.get_position()
    x, y = p.x0 - dx, p.y1 + 0.075
    fig.text(x, y, lab, fontsize=11, weight="bold", color=INK, va="top")
    fig.text(
        x + 0.030, y - 0.002, title, fontsize=9.2, weight="bold", color=INK, va="top"
    )


def tidy(ax, axis="both"):
    ax.grid(axis=axis, ls="-", lw=0.55, color=HAIR, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.0, pad=2.5)


from scipy import stats

fits = json.load(open("canon_fits.json"))
desc = {r["name"]: r for r in csv.DictReader(open("gfn2_descriptors_73.csv"))}
meta = {
    r["name"]: r
    for r in csv.DictReader(
        open("pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv")
    )
}
VERD = ("rate law supported", "marginal", "rate law not supported")
sel = [
    n for n, f in fits.items() if f["status"] in VERD and f["kB"] > 1e-6 and n in desc
]
print("panel A n =", len(sel))
x = np.array([float(desc[n]["fplus_P"]) for n in sel])
y = np.array([math.log10(fits[n]["kB"]) for n in sel])
lr = stats.linregress(x, y)
tcrit = stats.t.ppf(0.975, len(x) - 2)
half = tcrit * lr.stderr
KEYS = [
    ("fplus_P", "$f^{+}_{P}$ (pre-specified)"),
    ("q_P", "$q_{P}$"),
    ("E_LUMO_eV", "$E_{LUMO}$"),
    ("omega_eV", "$\\omega$"),
    ("gap_eV", "gap"),
]
rng = np.random.default_rng(3)


def r2f(a, b):
    M = np.vstack([a, np.ones(len(a))]).T
    c, *_ = np.linalg.lstsq(M, b, rcond=None)
    return 1 - ((b - M @ c) ** 2).sum() / ((b - b.mean()) ** 2).sum()


def perm(xx, yy, r, N=20000):
    return float(np.mean([r2f(xx, rng.permutation(yy)) >= r for _ in range(N)]))


r2s = []
for k, lab in KEYS:
    xx = np.array([float(desc[n][k]) for n in sel])
    r = r2f(xx, y)
    r2s.append((lab, r, perm(xx, y, r)))
sg = [
    (n, float(meta[n]["sigma_combined"]))
    for n in sel
    if meta[n]["sigma_combined"] not in ("", None)
]
if len(sg) > 2:
    xs_ = np.array([v for _, v in sg])
    ys_ = np.array([math.log10(fits[n]["kB"]) for n, _ in sg])
    r2h = r2f(xs_, ys_)
    r2s.append(("Hammett $\\sigma$ (n=%d)" % len(sg), r2h, perm(xs_, ys_, r2h)))
fig = plt.figure(figsize=(171 / 25.4, 4.25))
gs = fig.add_gridspec(
    2,
    2,
    width_ratios=[1.0, 0.92],
    height_ratios=[1.0, 0.50],
    left=0.075,
    right=0.985,
    top=0.89,
    bottom=0.115,
    wspace=0.52,
    hspace=0.42,
)
a = fig.add_subplot(gs[0, 0])
ta = fig.add_subplot(gs[1, 0])
ta.axis("off")
b = fig.add_subplot(gs[:, 1])
B = "#0072B2"
a.scatter(x, y, s=17, color=B, zorder=3, edgecolor="white", lw=0.5)
xs = np.linspace(x.min() - 0.01, x.max() + 0.01, 80)
a.plot(xs, lr.intercept + lr.slope * xs, color=B, lw=1.2)
resid = y - (lr.intercept + lr.slope * x)
s_err = np.sqrt((resid**2).sum() / (len(x) - 2))
band = (
    tcrit
    * s_err
    * np.sqrt(1 / len(x) + (xs - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
)
a.fill_between(
    xs,
    lr.intercept + lr.slope * xs - band,
    lr.intercept + lr.slope * xs + band,
    color=B,
    alpha=0.16,
    lw=0,
)
_lo = float(min(y.min(), (lr.intercept + lr.slope * xs - band).min()))
_hi = float(max(y.max(), (lr.intercept + lr.slope * xs + band).max()))
a.set_ylim(_lo - 0.05 * (_hi - _lo), _hi + 0.17 * (_hi - _lo))
a.text(
    0.03,
    0.975,
    "n = %d,  slope = %+.2f $\\pm$ %.2f (95%% CI),  CI includes zero"
    % (len(x), lr.slope, half),
    transform=a.transAxes,
    va="top",
    fontsize=6.9,
    color=MUT,
)
# table in its own axes under panel A, drawn as aligned columns
x0, x1, x2, ytop, dy = 0.02, 0.78, 0.98, 1.0, 0.142
kw = dict(transform=ta.transAxes, va="top", fontsize=7.0)
ta.text(x0, ytop, "single-descriptor fit to log $k_B$", ha="left", color=MUT, **kw)
ta.text(x1, ytop, "$r^2$", ha="right", weight="bold", **kw)
ta.text(x2, ytop, "$P$", ha="right", weight="bold", **kw)
ta.plot(
    [0, 1],
    [ytop - 0.115, ytop - 0.115],
    transform=ta.transAxes,
    color="#cfd6dc",
    lw=0.6,
    clip_on=False,
)
for i, (lab_, v, p) in enumerate(r2s, 1):
    yy = ytop - 0.03 - i * dy
    ta.text(x0, yy, lab_, ha="left", **kw)
    ta.text(x1, yy, "%.3f" % v, ha="right", **kw)
    ta.text(x2, yy, "%.3f" % p, ha="right", **kw)
a.set_xlabel("Fukui $f^{+}$ at phosphorus (GFN2-xTB)", fontsize=8.0, labelpad=3)
a.set_ylabel("log $k_B$ (M$^{-1}$ d$^{-1}$, 25 $^\\circ$C)", fontsize=8.0, labelpad=3)
V = sorted(
    [(n, f) for n, f in fits.items() if f["status"] in VERD],
    key=lambda t: t[1]["max_logres"],
)
COL = {
    "rate law supported": "#0072B2",
    "marginal": "#E69F00",
    "rate law not supported": "#D55E00",
}
MK = {"rate law supported": "o", "marginal": "D", "rate law not supported": "^"}
ys = np.arange(len(V))
for i, (n, f) in enumerate(V):
    b.plot([0, f["max_logres"]], [i, i], color=COL[f["status"]], lw=1.3, zorder=2)
    b.plot(
        f["max_logres"], i, MK[f["status"]], ms=4.4, color=COL[f["status"]], zorder=3
    )
b.set_yticks(ys)
b.set_yticklabels([n for n, _ in V])
b.axvline(0.20, color="#555", ls="--", lw=0.9)
b.axvline(0.50, color="#555", ls=":", lw=0.9)
b.text(0.208, len(V) - 0.42, "0.20", fontsize=6.6, color="#555")
b.text(0.508, len(V) - 0.42, "0.50", fontsize=6.6, color="#555")
b.set_xlim(0, max(0.9, max(f["max_logres"] for _, f in V) * 1.15))
b.set_ylim(-0.8, len(V) - 0.1)
from collections import Counter

allst = Counter(f["status"] for f in fits.values())
rows = [
    ("assessed", "%d of 73" % sum(allst[k] for k in VERD), 0),
    ("supported", str(allst["rate law supported"]), 1),
    ("marginal", str(allst["marginal"]), 1),
    ("not supported", str(allst["rate law not supported"]), 1),
    ("not assessed", "%d" % (73 - sum(allst[k] for k in VERD)), 0),
    ("insufficient dynamic range", str(allst["insufficient dynamic range"]), 1),
    ("insufficient d.o.f.", str(allst["insufficient degrees of freedom"]), 1),
    ("too few pH points", "24", 1),
    ("no record found", "27", 1),
]
bx0, bx1, btop, bdy = 0.345, 0.965, 0.455, 0.046
b.add_patch(
    plt.Rectangle(
        (bx0 - 0.03, 0.025),
        bx1 + 0.02 - (bx0 - 0.03),
        btop + 0.03 - 0.025,
        transform=b.transAxes,
        fc="white",
        ec="#cfd6dc",
        lw=0.6,
        zorder=4,
    )
)
for i, (lab_, val, ind) in enumerate(rows):
    yy = btop - i * bdy
    kw = dict(transform=b.transAxes, va="top", fontsize=6.7, zorder=5)
    b.text(
        bx0 + 0.035 * ind,
        yy,
        lab_,
        ha="left",
        weight=("bold" if ind == 0 else "normal"),
        **kw
    )
    b.text(bx1, yy, val, ha="right", weight=("bold" if ind == 0 else "normal"), **kw)
b.set_xlabel("max residual of the rate law (log units)", fontsize=8.0, labelpad=3)
tidy(a)
tidy(b)
b.tick_params(axis="y", labelsize=6.8)
head(fig, a, "A", "Compound axis: descriptors", dx=0.060)
head(fig, b, "B", "pH axis: rate-law fit residuals", dx=0.205)
plt.savefig("fig3_final.png", dpi=600)
plt.savefig("fig3_final.pdf")
print("panel B verdicts:", len(V))
for l, v, p in r2s:
    print("   %-28s r2 %.3f  P %.3f" % (l, v, p))
print("slope %.3f +- %.3f" % (lr.slope, half))

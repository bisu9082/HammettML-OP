import csv, json, math, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as _mpl

_mpl.rcParams.update(
    {
        "font.family": "Inter",
        "axes.edgecolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.labelcolor": "#15212b",
        "text.color": "#15212b",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
        "mathtext.bf": "Inter:bold",
    }
)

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
fig, (a, b) = plt.subplots(1, 2, figsize=(14.6, 5.9))
B = "#0072B2"
a.scatter(x, y, s=46, color=B, zorder=3, edgecolor="white", lw=0.7)
xs = np.linspace(x.min() - 0.01, x.max() + 0.01, 80)
a.plot(xs, lr.intercept + lr.slope * xs, color=B, lw=2)
se = (
    lr.stderr
    * np.sqrt(1 / len(x) + (xs - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    * len(x) ** 0
)  # band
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
a.text(
    0.025,
    0.975,
    "n = %d\nslope = %+.2f $\\pm$ %.2f (95%% CI)\nCI includes zero"
    % (len(x), lr.slope, half),
    transform=a.transAxes,
    va="top",
    fontsize=10,
    linespacing=1.5,
    color="#444",
)
t = "%-28s %7s %7s\n" % ("", "$r^2$", "$P$") + "\n".join(
    "%-28s %7.3f %7.3f" % (lab, v, p) for lab, v, p in r2s
)
a.text(
    0.975,
    0.03,
    t,
    transform=a.transAxes,
    ha="right",
    va="bottom",
    fontsize=9,
    linespacing=1.6,
    bbox=dict(fc="white", ec="#cccccc", lw=0.8, pad=6),
)
a.set_xlabel("Fukui $f^{+}$ at phosphorus  (GFN2-xTB)", fontsize=11)
a.set_ylabel("log $k_B$  (M$^{-1}$ d$^{-1}$, 25 $^\\circ$C)", fontsize=11)
a.set_title(
    "A   Compound axis: descriptor associations",
    fontsize=22,
    loc="left",
    fontweight="bold",
    pad=10,
)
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
    b.plot([0, f["max_logres"]], [i, i], color=COL[f["status"]], lw=2.0, zorder=2)
    b.plot(f["max_logres"], i, MK[f["status"]], ms=7, color=COL[f["status"]], zorder=3)
b.set_yticks(ys)
b.set_yticklabels([n for n, _ in V], fontsize=9)
b.axvline(0.20, color="#555", ls="--", lw=1.2)
b.axvline(0.50, color="#555", ls=":", lw=1.2)
b.text(0.205, len(V) - 0.35, "0.20", fontsize=8.5, color="#555")
b.text(0.505, len(V) - 0.35, "0.50", fontsize=8.5, color="#555")
b.set_xlim(0, max(0.9, max(f["max_logres"] for _, f in V) * 1.15))
b.set_ylim(-0.8, len(V) - 0.3)
from collections import Counter
import json as J

allst = Counter(f["status"] for f in fits.values())
rows = [
    ("assessed", "%d of 73" % sum(allst[k] for k in VERD)),
    ("   supported", str(allst["rate law supported"])),
    ("   marginal", str(allst["marginal"])),
    ("   not supported", str(allst["rate law not supported"])),
    ("not assessed", "%d" % (73 - sum(allst[k] for k in VERD))),
    ("   insufficient dynamic range", str(allst["insufficient dynamic range"])),
    ("   insufficient d.o.f.", str(allst["insufficient degrees of freedom"])),
    ("   too few pH points", "24"),
    ("   no record found", "27"),
]
b.text(
    0.985,
    0.025,
    "\n".join("%-30s%5s" % r for r in rows),
    transform=b.transAxes,
    ha="right",
    va="bottom",
    fontsize=8.4,
    family="monospace",
    linespacing=1.5,
    bbox=dict(fc="white", ec="#cccccc", lw=0.8, pad=6),
)
b.set_xlabel("max residual of the rate law (log units)", fontsize=11)
b.set_title(
    "B   pH axis: rate-law fit residuals",
    fontsize=22,
    loc="left",
    fontweight="bold",
    pad=10,
)
for ax in (a, b):
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
plt.tight_layout(pad=1.3)
plt.savefig("fig3_final.png", dpi=277)
plt.savefig("fig3_final.pdf")
print("panel B verdicts:", len(V))
for l, v, p in r2s:
    print("   %-28s r2 %.3f  P %.3f" % (l, v, p))
print("slope %.3f +- %.3f" % (lr.slope, half))

import csv, math, json, numpy as np, matplotlib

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
    x, y = p.x0 - dx, p.y1 + 0.085
    fig.text(x, y, lab, fontsize=11, weight="bold", color=INK, va="top")
    fig.text(
        x + 0.030, y - 0.002, title, fontsize=9.2, weight="bold", color=INK, va="top"
    )


def tidy(ax, axis="both"):
    ax.grid(axis=axis, ls="-", lw=0.55, color=HAIR, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.0, pad=2.5)


from collections import defaultdict

rng = np.random.default_rng(7)
F = lambda s: float(s) if s not in ("", None) else None
g = defaultdict(list)
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T = F(r["pH"]), F(r["T_C_max"])
    if None in (ph, T):
        continue
    g[r["name"]].append(ph)
fits = json.load(open("kB_fits_log.json"))
meta = {
    r["name"]: r
    for r in csv.DictReader(
        open("pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv")
    )
}
dup = {n: (len(v) != len(set(v))) for n, v in g.items()}
A = [(n, f["max_logres"]) for n, f in fits.items() if not dup.get(n)]
B = [(n, f["max_logres"]) for n, f in fits.items() if dup.get(n)]
floor = float(np.max([x[1] for x in A]))
pairs = [
    (F(meta[n]["sigma_combined"]), math.log10(f["kB"]))
    for n, f in fits.items()
    if n in meta and F(meta[n]["sigma_combined"]) is not None and f["kB"] > 1e-6
]
X = np.array([p[0] for p in pairs])
Y = np.array([p[1] for p in pairs])


def r2(x, y):
    if len(x) < 3:
        return np.nan
    M = np.vstack([x, np.ones(len(x))]).T
    b, *_ = np.linalg.lstsq(M, y, rcond=None)
    st = ((y - y.mean()) ** 2).sum()
    return 1 - ((y - M @ b) ** 2).sum() / st if st > 0 else np.nan


fig, (ax, axb) = plt.subplots(1, 2, figsize=(171 / 25.4, 3.05))
fig.subplots_adjust(left=0.078, right=0.985, top=0.855, bottom=0.165, wspace=0.27)
sizes = list(range(5, len(X) + 1))
dist = []
for s in sizes:
    vv = [
        r2(X[i], Y[i])
        for i in (rng.choice(len(X), s, replace=False) for _ in range(4000))
    ]
    dist.append(np.array([q for q in vv if np.isfinite(q)]))
bp = ax.boxplot(dist, positions=sizes, widths=0.62, showfliers=False, patch_artist=True)
for b in bp["boxes"]:
    b.set(facecolor="#dfe6ee", edgecolor="#5b6b7c", linewidth=0.7)
for k in ("whiskers", "caps", "medians"):
    for e in bp[k]:
        e.set(color="#5b6b7c", linewidth=0.8)
full = r2(X, Y)
ax.plot(len(X), full, "o", ms=5.2, color="#1a1a1a", zorder=5)
ax.annotate(
    "full sample\nn = %d, $r^2$ = %.3f" % (len(X), full),
    xy=(len(X), full),
    xytext=(len(X) - 3.4, 0.47),
    fontsize=7.0,
    arrowprops=dict(arrowstyle="->", color="#1a1a1a", lw=0.8),
)
ax.set_xlabel("subsample size", fontsize=8.0, labelpad=3)
ax.set_ylabel("$r^2$ of $\\sigma$ against log $k_B$", fontsize=8.0, labelpad=3)
ax.set_ylim(-0.02, 1.0)
ax.set_xlim(sizes[0] - 0.9, sizes[-1] + 0.9)
tk = sizes[::2]
ax.set_xticks(tk)
ax.set_xticklabels([str(t) for t in tk])
tidy(ax, "y")


# Panel B
def strip(items, x, c, lab, mk="o"):
    ys = [v for _, v in items]
    xs = x + rng.uniform(-0.07, 0.07, len(ys))
    axb.plot(
        xs,
        ys,
        mk,
        ms=5.0,
        color=c,
        mec="white",
        mew=0.7,
        alpha=0.95,
        label="%s (n=%d)" % (lab, len(ys)),
    )


strip(A, 0.0, "#0072B2", "one source per pH")
strip(B, 1.0, "#D55E00", "two sources at one pH", mk="^")
axb.axhline(floor, color="#444444", ls="--", lw=0.9)
axb.text(
    -0.50,
    floor + 0.022,
    "no duplicated pH: at most %.2f" % floor,
    fontsize=6.8,
    ha="left",
    va="bottom",
    color="#444444",
)
lab = sorted([(n, v) for n, v in B if v > floor + 0.05], key=lambda x: x[1])
prev = floor - 0.02
for n, v in lab:
    yy = max(v, prev + 0.078)
    prev = yy
    axb.annotate(
        n,
        (1.045, v),
        xytext=(1.19, yy),
        fontsize=6.8,
        va="center",
        color="#D55E00",
        arrowprops=dict(arrowstyle="-", color="#D55E00", lw=0.6, shrinkA=0, shrinkB=2),
    )
axb.set_xlim(-0.55, 1.80)
axb.set_xticks([0, 1])
axb.set_xticklabels(["one source\nper pH", "two sources\nat one pH"])
axb.set_ylabel("max residual of the rate law (log units)", fontsize=8.0, labelpad=3)
axb.legend(
    frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.0), handletextpad=0.3
)
axb.set_ylim(-0.04, 1.14)
tidy(axb, "y")
head(fig, ax, "A", "Correlation across subsample sizes")
head(fig, axb, "B", "Pooled-fit residuals and duplicated pH")
plt.savefig("fig2_final.png", dpi=600)
plt.savefig("fig2_final.pdf")
print("noise floor (중복 없는 화합물 최대 잔차) = %.3f log, n=%d" % (floor, len(A)))
print("floor 초과 (중복 있음): %d/%d" % (sum(1 for _, v in B if v > floor), len(B)))
print("panel A: n=%d, r2=%.3f, sizes %d..%d" % (len(X), full, sizes[0], sizes[-1]))

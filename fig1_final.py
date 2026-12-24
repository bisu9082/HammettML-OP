import json, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Patch
from matplotlib.lines import Line2D
from matplotlib import gridspec

VER, BLU, GRN = "#D55E00", "#0072B2", "#009E73"
INK, MUT, HAIR = "#15212b", "#5b6b78", "#e3e8ec"
NAVY = "#17344d"
TINT = {VER: "#FCF1E9", BLU: "#ECF3F9", GRN: "#EAF6F1"}
TAU = 0.328

plt.rcParams.update(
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

g = json.load(open("grid2x2.json"))
cu = json.load(open("curves.json"))
sd = json.load(open("seeds_abl.json"))
CELLS = [
    ("cascade", "penalty", VER, "o"),
    ("linear", "penalty", BLU, "s"),
    ("linear", "additive", GRN, "^"),
]

fig = plt.figure(figsize=(171 / 25.4, 5.45))
gs = gridspec.GridSpec(
    2,
    2,
    height_ratios=[1, 1.0],
    hspace=0.58,
    wspace=0.42,
    left=0.088,
    right=0.985,
    top=0.905,
    bottom=0.195,
)


def head(ax, lab, title):
    p = ax.get_position()
    x, y = p.x0 - 0.072, p.y1 + 0.058
    fig.text(x, y, lab, fontsize=11, weight="bold", color=INK, va="top")
    fig.text(
        x + 0.030, y - 0.001, title, fontsize=9.2, weight="bold", color=INK, va="top"
    )


def tidy(ax):
    ax.grid(axis="both", ls="-", lw=0.55, color=HAIR, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.0, pad=2.5)


# ================= a
a = fig.add_subplot(gs[0, 0])
a.set_xlim(0, 10)
a.set_ylim(0.0, 10.2)
a.axis("off")
rows = [
    (
        8.42,
        VER,
        "Cascade net",
        r"$\hat{y}$ = encoder $\to$ heads",
        [
            (r"$L$ = MSE + $\gamma(\beta-\beta_{lit})^{2}$", INK),
            (r"       + 0.01 $\|\hat{y}-(\alpha+\beta\sigma)\|^{2}$", VER),
        ],
        None,
    ),
    (
        5.08,
        BLU,
        "Linear, penalty",
        r"$\hat{y}$ = $Xw+b$",
        [
            (r"$L$ = MSE + $\lambda\|w\|^{2}$ + $\gamma(\beta-\beta_{lit})^{2}$", INK),
            (r"       + 0.01 $\|\hat{y}-(\alpha+\beta\sigma)\|^{2}$", BLU),
        ],
        None,
    ),
    (
        1.74,
        GRN,
        "Linear, additive",
        r"$\hat{y}$ = $Xw+b$ $\bf{+\ \beta\sigma}$",
        [(r"$L$ = MSE + $\lambda\|w\|^{2}$ + $\gamma(\beta-\beta_{lit})^{2}$", INK)],
        "no extra term: the coupling is inside the prediction",
    ),
]
for yc, col, arch, yhat, lines, note in rows:
    a.add_patch(
        FancyBboxPatch(
            (0.50, yc - 1.46),
            9.30,
            2.92,
            boxstyle="round,pad=0.02,rounding_size=0.34",
            fc=TINT[col],
            ec="none",
            zorder=1,
        )
    )
    a.add_patch(
        FancyBboxPatch(
            (0.50, yc - 1.46),
            0.17,
            2.92,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            fc=col,
            ec="none",
            zorder=2,
        )
    )
    a.text(
        1.02,
        yc + 0.86,
        arch,
        fontsize=8.1,
        color=col,
        weight="bold",
        va="center",
        zorder=4,
    )
    a.text(
        9.45,
        yc + 0.86,
        yhat,
        fontsize=7.6,
        color=MUT,
        va="center",
        ha="right",
        zorder=4,
    )
    yy = yc - 0.06
    for L, c in lines:
        a.text(1.02, yy, L, fontsize=7.6, color=c, va="center", zorder=4)
        yy -= 0.84
    if note:
        a.text(
            1.02,
            yy + 0.06,
            note,
            fontsize=7.1,
            color=MUT,
            style="italic",
            va="center",
            zorder=4,
        )

# ================= b
b = fig.add_subplot(gs[0, 1])
xs = g["cascade|original target"]["sweep_x"]
b.plot([-1.35, 4.35], [-1.35, 4.35], ls=(0, (1.6, 2.2)), c="#c7ced4", lw=1.2, zorder=1)
b.text(
    3.30,
    3.80,
    "identity",
    fontsize=6.9,
    color="#9aa6af",
    rotation=36,
    ha="center",
    style="italic",
)
for arch, coup, col, mk in CELLS:
    for tgt, ls, mfc in (
        ("original target", "-", col),
        ("recompiled target", (0, (4.5, 2.2)), "white"),
    ):
        y = (
            g["cascade|" + tgt]["sweep_y"]
            if arch == "cascade"
            else cu[("add" if coup == "additive" else "pen") + "|" + tgt]["sweep_y"]
        )
        b.plot(
            xs,
            y,
            ls=ls,
            color=col,
            lw=1.6,
            marker=mk,
            ms=4.4,
            mfc=mfc,
            mec=col,
            mew=1.25,
            zorder=3,
        )
b.set_xlabel(r"initial $\beta$", fontsize=8.0, labelpad=3)
b.set_ylabel(r"fitted $\hat{\beta}$", fontsize=8.0, labelpad=3)
b.set_xlim(-1.35, 4.35)
b.set_ylim(-1.55, 4.35)
tidy(b)

# ================= c
c = fig.add_subplot(gs[1, 0])
for arch, coup, col, mk in CELLS:
    for tgt, ls, mfc in (
        ("original target", "-", col),
        ("recompiled target", (0, (4.5, 2.2)), "white"),
    ):
        d_ = (
            g["cascade|" + tgt]
            if arch == "cascade"
            else cu[("add" if coup == "additive" else "pen") + "|" + tgt]
        )
        L = np.array(d_["loss"])
        ex = 100 * (L / L.min() - 1)
        ex = np.where(ex <= 1.2e-2, np.nan, ex)
        c.plot(
            d_["grid"],
            ex,
            ls=ls,
            color=col,
            lw=1.6,
            marker=mk,
            ms=4.0,
            mfc=mfc,
            mec=col,
            mew=1.25,
            zorder=3,
        )
c.set_yscale("log")
c.set_ylim(1.5e-2, 460)
c.set_xlim(-1.35, 4.35)
c.set_xlabel(r"$\beta$ held fixed", fontsize=8.0, labelpad=3)
c.set_ylabel("loss above its minimum (%)", fontsize=8.0, labelpad=3)
tidy(c)

# ================= d
d = fig.add_subplot(gs[1, 1])
keys = ["cascade|penalty", "linear|pen", "linear|add"]
w = 0.33
jit = np.random.default_rng(11)
for i, (arch, coup, col, mk) in enumerate(CELLS):
    me = np.array(sd[keys[i]]["measured"])
    sv = np.array(sd[keys[i]]["shuffled"])
    d.bar(i - w / 2 - 0.012, me.mean(), w, color=col, ec="none", zorder=3)
    d.bar(
        i + w / 2 + 0.012,
        sv.mean(),
        w,
        color=TINT[col],
        ec=col,
        lw=1.0,
        hatch="////",
        zorder=3,
    )
    for vals, xc in ((me, i - w / 2 - 0.012), (sv, i + w / 2 + 0.012)):
        d.plot(
            xc + jit.uniform(-0.105, 0.105, len(vals)),
            vals,
            "o",
            ms=2.1,
            mfc=INK,
            mec="white",
            mew=0.35,
            zorder=6,
        )
    d.text(
        i,
        1.18,
        "%.2f×" % (sv.mean() / me.mean()),
        ha="center",
        va="center",
        fontsize=7.3,
        color=MUT,
    )
d.axhline(TAU, ls=(0, (5, 2.6)), color="#2b3a45", lw=1.2, zorder=4)
d.text(
    2.49, TAU * 1.25, r"$\tau$", fontsize=8.4, color="#2b3a45", ha="right", va="bottom"
)
d.set_yscale("log")
d.set_ylim(1.5e-3, 2.2)
d.set_xlim(-0.58, 2.58)
d.set_xticks(range(3))
d.set_xticklabels(["cascade\npenalty", "linear\npenalty", "linear\nadditive"])
d.set_ylabel("ablation (log units)", fontsize=8.0, labelpad=3)
d.set_xlabel("architecture and coupling", fontsize=8.0, labelpad=1)
d.grid(axis="y", ls="-", lw=0.55, color=HAIR, zorder=0)
d.set_axisbelow(True)
d.tick_params(labelsize=7.0, pad=2.5)

for ax_, l, t in [
    (a, "A", "Three Hammett-term couplings"),
    (b, "B", "Sensitivity to $\\beta$ initialization"),
    (c, "C", "Fixed-$\\beta$ loss profiles"),
    (d, "D", "Ablation with measured and shuffled $\\sigma$"),
]:
    head(ax_, l, t)

H = [
    Line2D(
        [], [], color=VER, marker="o", ms=4.3, lw=1.6, mec=VER, label="cascade, penalty"
    ),
    Line2D(
        [], [], color=BLU, marker="s", ms=4.3, lw=1.6, mec=BLU, label="linear, penalty"
    ),
    Line2D(
        [], [], color=GRN, marker="^", ms=4.3, lw=1.6, mec=GRN, label="linear, additive"
    ),
    Line2D([], [], color="#8c98a2", lw=1.6, label="original target"),
    Line2D(
        [], [], color="#8c98a2", lw=1.6, ls=(0, (4.5, 2.2)), label="recompiled target"
    ),
    Patch(fc="#9aa6af", ec="none", label="measured σ"),
    Patch(fc="white", ec="#6b7a86", hatch="////", label="shuffled σ"),
    Line2D(
        [], [], color="none", marker="o", ms=3.2, mfc=INK, mec="white", label="one seed"
    ),
]
lg = fig.legend(
    handles=H,
    loc="lower center",
    bbox_to_anchor=(0.537, 0.008),
    ncol=4,
    frameon=False,
    handlelength=1.8,
    columnspacing=2.1,
    labelspacing=0.62,
    handletextpad=0.65,
)
plt.savefig("fig1_final.png", dpi=600)
plt.savefig("fig1_final.pdf")
print("saved")

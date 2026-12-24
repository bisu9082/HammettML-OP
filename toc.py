import json, statistics as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "Inter", "pdf.fonttype": 42, "axes.linewidth": 1.3})
TAU = json.load(open("ai2_hier.json"))["기준"]["tau"][0]
assert abs(TAU - 0.3283) < 1e-3, TAU
D = json.load(open("seeds_abl.json"))
KEYS = [
    ("linear|pen", "linear + penalty"),
    ("cascade|penalty", "cascade + penalty"),
    ("linear|add", "linear + additive"),
]
VER = "#D55E00"
BLU = "#0072B2"
GRY = "#555555"
DY = 0.17

# 2x draw scale: 6.299 x 3.150 in @ dpi 300 -> 1890 x 945 px = 8.0 x 4.0 cm @ 600 dpi
fig = plt.figure(figsize=(6.299, 3.150))
ax = fig.add_axes([0.280, 0.205, 0.700, 0.545])

rows = []
for i, (k, lab) in enumerate(KEYS):
    m = D[k]["measured"]
    s = D[k]["shuffled"]
    mm, ms = st.mean(m) / TAU, st.mean(s) / TAU
    em, es = st.stdev(m) / TAU, st.stdev(s) / TAU
    rows.append((lab, mm, em, ms, es))
    ax.errorbar(
        ms,
        i - DY,
        xerr=es,
        fmt="o",
        ms=7.5,
        mfc="white",
        mec=BLU,
        mew=2.0,
        ecolor=BLU,
        elinewidth=1.5,
        capsize=3,
        capthick=1.5,
        zorder=3,
    )
    ax.errorbar(
        mm,
        i + DY,
        xerr=em,
        fmt="o",
        ms=7.5,
        color=VER,
        ecolor=VER,
        elinewidth=1.5,
        capsize=3,
        capthick=1.5,
        zorder=4,
    )

ax.set_xscale("log")
ax.set_xlim(2.8e-3, 1.6)
ax.set_ylim(-0.60, 2.60)
ax.set_yticks(range(3))
ax.set_yticklabels([r[0] for r in rows], fontsize=11)
ax.set_xticks([0.01, 0.1, 1.0])
ax.set_xticklabels(["0.01", "0.1", "1"], fontsize=11)
ax.tick_params(axis="both", length=4, width=1.3, pad=4)
ax.axvline(1.0, color=GRY, ls=(0, (4, 3)), lw=1.4, zorder=1)
ax.text(1.0, 2.72, r"$\tau$", color=GRY, fontsize=12, ha="center", va="bottom")
ax.set_xlabel(r"median ablation / $\tau$", fontsize=11.5, labelpad=3)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.grid(axis="x", color="#E2E2E2", lw=0.8, zorder=0)
ax.set_axisbelow(True)

fig.text(
    0.012,
    0.985,
    "Ablation size says nothing without a descriptor-permutation control",
    fontsize=13.0,
    fontweight="bold",
    va="top",
)
ax.legend(
    handles=[
        Line2D([], [], marker="o", ls="", ms=7, color=VER, label=r"measured $\sigma$"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=7,
            mfc="white",
            mec=BLU,
            mew=2.0,
            color=BLU,
            label=r"shuffled $\sigma$",
        ),
    ],
    loc="upper left",
    bbox_to_anchor=(-0.012, 1.165),
    frameon=False,
    ncol=2,
    fontsize=10.5,
    handletextpad=0.25,
    columnspacing=1.3,
    borderpad=0.0,
)

fig.savefig("toc_graphic.png", dpi=300, facecolor="white")
fig.savefig("toc_graphic.pdf", dpi=300, facecolor="white")
for r in rows:
    print("%-20s meas %.3f+-%.3f  shuf %.3f+-%.3f" % r)

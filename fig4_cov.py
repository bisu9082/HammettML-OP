"""Fig 4: data-availability gates, coverage by hazard class, and the measurement
programme. Every count and every bar length is computed from the source tables;
nothing is read from a hand-written summary."""

import csv, collections, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ---------------------------------------------------------------- source data
F = lambda s: float(s) if s not in ("", None) else None
src = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk):
        continue
    src[r["source"]][r["name"]].append(ph)
M = {
    r["name"].strip(): r
    for r in csv.DictReader(
        open("pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv")
    )
}
PC = {r["compound"]: r for r in csv.DictReader(open("ph_canonical.csv"))}
OK = {"rate law supported", "marginal", "rate law not supported"}
HI = {"Ia", "Ib"}


def best_source_points(n):
    """Largest number of distinct pH values any single source gives, counting a
    source as unusable when it repeats a pH (the gate of Section 2.5)."""
    out = [0]
    for s in src:
        v = src[s].get(n)
        if v:
            u = len(set(v))
            out.append(u if len(v) == u else 0)
    return max(out)


shortfall = lambda n: max(0, 3 - best_source_points(n))

st = {n: PC[n]["status"] for n in PC}
N = len(PC)
n_norec = sum(1 for n in PC if st[n] == "no record")
n_phgate = sum(1 for n in PC if st[n] == "insufficient pH points")
n_range = sum(1 for n in PC if st[n] == "insufficient dynamic range")
n_dof = sum(1 for n in PC if st[n] == "insufficient degrees of freedom")
n_ok = sum(1 for n in PC if st[n] in OK)
verdict = collections.Counter(st[n] for n in PC if st[n] in OK)
remaining = [
    N,
    N - n_norec,
    N - n_norec - n_phgate,
    N - n_norec - n_phgate - n_range,
    n_ok,
]
gates = [n_norec, n_phgate, n_range, n_dof]
assert remaining[-1] == n_ok and sum(gates) + n_ok == N


def grp(n):
    if st[n] == "no record":
        return 0
    return 2 if st[n] in OK else 1


classes = ["Ia", "Ib", "II", "III", "U"]
groups = ["no record", "record, not testable", "rate law tested"]
matrix = np.zeros((5, 3), dtype=int)
for n in PC:
    w = M[n]["WHO_class"]
    if w in classes:
        matrix[classes.index(w), grp(n)] += 1
assert matrix.sum() == N

g0 = sorted(n for n in PC if M[n]["WHO_class"] in HI and st[n] == "no record")
g1 = sorted(
    n for n in PC if M[n]["WHO_class"] in HI and st[n] == "insufficient pH points"
)
sf0 = [shortfall(n) for n in g0]
sf1 = [shortfall(n) for n in g1]
print("gates", remaining, gates, "| verdict", dict(verdict))
print("Ia/Ib no record", len(g0), sf0)
print("Ia/Ib pH gate", len(g1), dict(zip(g1, sf1)))

# ---------------------------------------------------------------- figure
dark, gray, grid = "#18222B", "#5B6670", "#E5E9EC"
ORA, AMB, GRN, SLATE = "#D55E00", "#E69F00", "#009E73", "#CBD3D9"
plt.rcParams.update(
    {
        "font.family": "Inter",
        "font.size": 8.4,
        "axes.labelsize": 8.5,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333",
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    }
)
fig = plt.figure(figsize=(171 / 25.4, 148 / 25.4), facecolor="white")


def header(x, y, l, t):
    fig.text(x, y, l, fontsize=11, weight="bold", color=dark, va="top")
    fig.text(x + 0.034, y - 0.001, t, fontsize=9.2, weight="bold", color=dark, va="top")


# --- A
header(0.034, 0.973, "A", "Data-availability gates")
ax = fig.add_axes([0.185, 0.622, 0.30, 0.278])
ax.set_xlim(0, 80)
ax.set_ylim(-0.7, 4.65)
ax.invert_yaxis()
ax.spines[["top", "right", "left"]].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="x", color=grid, lw=0.65)
ax.set_yticks(
    range(5),
    [
        "All compounds",
        "Record retrieved",
        "pH coverage",
        "Dynamic range",
        "Residual d.o.f.",
    ],
)
ax.tick_params(axis="y", length=0, pad=5)
ax.set_xticks([0, 20, 40, 60])
ax.set_xlabel("Number of compounds", labelpad=4)
bars = []
for i, n in enumerate(remaining):
    bars.append(ax.barh(i, n, height=0.53, color=GRN if i == 4 else SLATE, zorder=3)[0])
    if i:
        rem = gates[i - 1]
        bars.append(
            ax.barh(
                i, rem, left=n, height=0.53, color=ORA if i == 1 else AMB, zorder=3
            )[0]
        )
        ax.text(
            n + rem + 1.5,
            i,
            f"\u2212{rem}",
            ha="left",
            va="center",
            fontsize=8,
            color=ORA if i == 1 else "#9A6900",
            weight="bold",
        )
    ax.text(
        n - 1.5,
        i,
        str(n),
        ha="right",
        va="center",
        fontsize=8.6,
        color="white" if i == 4 else dark,
        weight="bold",
    )
fig.text(
    0.035,
    0.535,
    "%d assessed: %d supported, %d marginal, %d not supported"
    % (
        n_ok,
        verdict["rate law supported"],
        verdict["marginal"],
        verdict["rate law not supported"],
    ),
    fontsize=7.8,
    color=gray,
)

# --- B
header(0.527, 0.973, "B", "Coverage by hazard class")
bx = fig.add_axes([0.59, 0.622, 0.382, 0.278])
bx.set_ylim(0, 34)
bx.set_xlim(-0.55, 4.55)
bx.set_axisbelow(True)
bx.grid(axis="y", color=grid, lw=0.65)
bx.set_ylabel("Compounds", labelpad=4)
bx.spines[["top", "right"]].set_visible(False)
bx.set_xticks(range(5), classes)
bx.set_yticks([0, 10, 20, 30])
bx.set_xlabel("WHO acute hazard class", labelpad=5)
bottom = np.zeros(5, dtype=int)
bp = []
for j, (g, col) in enumerate(zip(groups, [ORA, AMB, GRN])):
    v = matrix[:, j]
    p = bx.bar(
        range(5),
        v,
        bottom=bottom,
        color=col,
        width=0.7,
        edgecolor="white",
        linewidth=0.6,
        zorder=3,
    )
    bp.extend(p)
    for xi, vv, bt in zip(range(5), v, bottom):
        if vv >= 3:
            bx.text(
                xi,
                bt + vv / 2,
                str(vv),
                ha="center",
                va="center",
                fontsize=7.6,
                color="white" if j != 1 else dark,
                weight="bold",
            )
    bottom += v
for xi, v in enumerate(bottom):
    bx.text(
        xi,
        v + 0.65,
        str(v),
        ha="center",
        va="bottom",
        fontsize=8.5,
        weight="bold",
        color=dark,
    )
fig.legend(
    handles=[Patch(facecolor=c, label=g) for c, g in zip([ORA, AMB, GRN], groups)],
    loc="upper left",
    bbox_to_anchor=(0.532, 0.553),
    frameon=False,
    fontsize=7.5,
    ncol=1,
    handlelength=1.25,
    handletextpad=0.45,
    borderaxespad=0,
    labelspacing=0.35,
)

# --- C
header(
    0.034, 0.445, "C", "What the %d class Ia/Ib compounds need" % (len(g0) + len(g1))
)
fig.text(
    0.034,
    0.396,
    "Distinct pH values still required from a single source.",
    fontsize=8,
    color=gray,
)
caxes = []
marks = []
for xx, gp, sf, col, lab, mk in [
    (0.197, g0, sf0, ORA, "No record (n = %d)" % len(g0), "o"),
    (0.705, g1, sf1, AMB, "Insufficient coverage (n = %d)" % len(g1), "s"),
]:
    cx = fig.add_axes([xx, 0.117, 0.258, 0.233])
    cx.set_xlim(0, 3.35)
    cx.set_ylim(-0.60, 8.60)
    cx.invert_yaxis()
    cx.spines[["left", "top", "right"]].set_visible(False)
    cx.set_axisbelow(True)
    cx.grid(axis="x", color=grid, lw=0.65)
    cx.set_yticks(np.arange(len(gp)), gp)
    cx.tick_params(axis="y", length=0, pad=5, labelsize=8)
    cx.set_xticks([0, 1, 2, 3])
    cx.set_xlabel("pH values required", labelpad=4)
    cx.set_title(lab, fontsize=8.5, weight="bold", color=dark, pad=5, loc="left")
    cx.hlines(np.arange(len(gp)), 0, sf, color=col, lw=1.3, zorder=2)
    marks.append(
        cx.scatter(sf, np.arange(len(gp)), s=22, marker=mk, color=col, zorder=3)
    )
    caxes.append(cx)
odd = [n for n, v in zip(g1, sf1) if v != 2]
fig.text(
    0.034,
    0.015,
    "%s needs three because its only source repeats one pH." % (", ".join(odd)),
    fontsize=7.7,
    color=gray,
)

assert [int(p.get_width()) for p in bars] == [73, 46, 27, 22, 24, 16, 6, 14, 2], [
    int(p.get_width()) for p in bars
]
assert [int(p.get_height()) for p in bp] == matrix.T.reshape(-1).tolist()
for sc, sf, axl, gp in zip(marks, [sf0, sf1], caxes, [g0, g1]):
    assert np.array_equal(np.asarray(sc.get_offsets()), np.c_[sf, np.arange(len(gp))])
    assert [t.get_text() for t in axl.get_yticklabels()] == gp
fig.savefig("fig4_cov.png", dpi=600)
fig.savefig("fig4_cov.pdf")
print("saved; shortfalls:", collections.Counter(sf0 + sf1))

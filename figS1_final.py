import csv, math, json, numpy as np, matplotlib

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

R = 8.314
LN10 = math.log(10)
TAU = 0.328
F = lambda s: float(s) if s not in ("", None) else None
recs = []
for r in csv.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk):
        continue
    recs.append((ph, T))


def sh(T, Ea):
    return -((Ea - 65.4e3) / (R * LN10)) * (1 / 298.15 - 1 / (T + 273.15))


KEYS = ["fplus_P", "q_P", "E_LUMO_eV", "omega_eV", "gap_eV"]
LBL = [r"$f^{+}_{\rm P}$", r"$q_{\rm P}$", r"$E_{\rm LUMO}$", r"$\omega$", "gap"]
cs = json.load(open("conf_sens.json"))
ok = {n: v for n, v in cs.items() if "error" not in v[0]}
base = {r["name"]: r for r in csv.DictReader(open("gfn2_descriptors_73.csv"))}
fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.5))
C1, C2 = "#1f6fb4", "#1e8449"
a = ax[0]
for Ea, c, m in ((50e3, "#c0392b", "o"), (80e3, "#e67e22", "s")):
    d = np.array(sorted(abs(sh(T, Ea)) for _, T in recs))
    a.plot(
        d,
        np.arange(1, len(d) + 1) / len(d),
        "-",
        color=c,
        lw=1.9,
        label="$E_a$ = %.0f kJ mol$^{-1}$" % (Ea / 1000),
    )
a.axvline(TAU, color="#333", ls="--", lw=1.4)
a.text(
    TAU * 0.985,
    0.45,
    "$\\tau$ = %.2f log" % TAU,
    rotation=90,
    ha="right",
    va="center",
    fontsize=9.5,
)
a.set_xlim(0, 0.42)
a.set_ylim(0, 1.02)
a.set_xlabel("|shift in normalized log $k$| (log units)", fontsize=10.5)
a.set_ylabel("cumulative fraction of records", fontsize=10.5)
a.set_title(
    "A   Sensitivity to activation energy",
    fontsize=17,
    loc="left",
    fontweight="bold",
    pad=10,
)
a.legend(fontsize=9, frameon=False, loc="lower left", bbox_to_anchor=(0.015, 0.02))
a.text(
    0.072,
    0.66,
    "112 records, re-normalized to 25$^\\circ$C\nfrom the adopted 65.4 kJ mol$^{-1}$",
    fontsize=8.6,
    va="top",
    linespacing=1.35,
)
b = ax[1]
data = []
for k in KEYS:
    s = np.array([float(base[n][k]) for n in ok if n in base]).std(ddof=1)
    data.append(
        np.array(
            [(max(c[k] for c in v) - min(c[k] for c in v)) / s for v in ok.values()]
        )
    )
bp = b.boxplot(
    data,
    vert=True,
    widths=0.55,
    patch_artist=True,
    showfliers=True,
    flierprops=dict(marker="o", ms=3, mfc="none", mec="#888"),
)
for p in bp["boxes"]:
    p.set(facecolor="#d6e7f5", edgecolor=C1, lw=1.2)
for p in bp["medians"]:
    p.set(color=C1, lw=2)
for p in bp["whiskers"] + bp["caps"]:
    p.set(color=C1, lw=1.1)
b.axhline(1.0, color="#333", ls="--", lw=1.4)
b.text(
    5.45,
    1.05,
    "conformer spread equals the\nspread across compounds",
    fontsize=8.8,
    ha="right",
    va="bottom",
    linespacing=1.3,
)
b.set_xticks(range(1, 6))
b.set_xticklabels(LBL, fontsize=11)
b.set_ylabel("conformer spread / across-compound s.d.", fontsize=10.5)
b.set_title(
    "B   Sensitivity to conformer selection",
    fontsize=17,
    loc="left",
    fontweight="bold",
    pad=10,
)
b.set_ylim(0, 2.28)
b.text(
    0.62, 2.22, "73 compounds, 5 ETKDGv3/MMFF94 conformers each", fontsize=8.6, va="top"
)
for x in (a, b):
    x.grid(alpha=0.25, lw=0.6)
    x.set_axisbelow(True)
    for sp in ("top", "right"):
        x.spines[sp].set_visible(False)
plt.tight_layout(pad=1.3)
plt.savefig("figS1_final.png", dpi=348)
plt.savefig("figS1_final.pdf")
print("saved")

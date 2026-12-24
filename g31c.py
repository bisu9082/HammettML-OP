"""G3-1b: one ablation definition for every cell -- remove the symbolic term entirely.
For the cascade that means zeroing the Bronsted penalty weight AND the anchor,
since beta enters the loss only through those two."""

exec(open("grid2x2.py").read().split("SWEEP = ")[0])
import numpy as np, json, torch


def cascade_w(Yu, Mu, binit, blit, gam, wpen=0.01, ep=200, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(np.nan_to_num(Yu.values), dtype=torch.float32)
    mt = torch.tensor(Mu, dtype=torch.float32)
    st = torch.tensor(sig, dtype=torch.float32)
    mdl = CascadeNet(X.shape[1], beta_init=binit)
    pb = [mdl.beta, mdl.alpha]
    pr = [p for n, p in mdl.named_parameters() if n not in ("beta", "alpha")]
    opt = torch.optim.AdamW(
        [{"params": pr, "lr": 1e-3}, {"params": pb, "lr": 5e-3}], weight_decay=1e-4
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
    blt = torch.tensor(list(blit))
    for _ in range(ep):
        mdl.train()
        opt.zero_grad()
        yp = mdl(Xt)
        L = mse(yp, yt, mt)
        if wpen > 0:
            L = L + wpen * bron(yp, st, mdl.alpha, mdl.beta, mt)
        if gam > 0:
            L = L + gam * ((mdl.beta - blt) ** 2).mean()
        L.backward()
        opt.step()
        sch.step()
    mdl.eval()
    with torch.no_grad():
        return mdl(Xt).numpy()[:, KI]


# the 28 compounds common to both targets, same selection as grid_ctrl
import csv as _c, math

R = 8.314
EA = 65.4e3
F = lambda s: float(s) if s not in ("", None) else None
best = {}
for r in _c.DictReader(open("recollect/recollected_v5.csv")):
    if r["constant_type"] == "no value found":
        continue
    ph, T, lk = F(r["pH"]), F(r["T_C_max"]), F(r["log_k"])
    if None in (ph, T, lk) or ph != 7.0 or not (18 <= T <= 26):
        continue
    p = 0 if r["source"] == "PPDB" else 1
    n = r["name"].strip()
    if n not in best or p < best[n][0]:
        best[n] = (
            p,
            math.log10(10**lk * math.exp(-EA / R * (1 / 298.15 - 1 / (T + 273.15)))),
        )
gd = {r["name"]: r for r in _c.DictReader(open("gfn2_descriptors_73.csv"))}
common = np.array(
    [
        i
        for i, n in enumerate(names)
        if sig_ok[i] and n in best and M[i, KI] > 0 and n in gd
    ]
)
print("common compounds: %d" % len(common))

out = {}
B = (-0.5, 2.5, -0.5)
for tag, (Yu, Mu) in {
    "original target": (Y, M),
    "recompiled target": (Yre, Mre),
}.items():
    P_full = np.mean(
        [cascade_w(Yu, Mu, B, B, 0.01, 0.01, seed=s) for s in range(3)], axis=0
    )
    P_noanc = np.mean(
        [cascade_w(Yu, Mu, B, B, 0.00, 0.01, seed=s) for s in range(3)], axis=0
    )
    P_nosym = np.mean(
        [cascade_w(Yu, Mu, B, B, 0.00, 0.00, seed=s) for s in range(3)], axis=0
    )
    sel = Mu[:, KI] > 0
    rec = dict(
        abl_anchor_all=float(np.median(np.abs(P_full - P_noanc)[sel])),
        abl_symbolic_all=float(np.median(np.abs(P_full - P_nosym)[sel])),
        abl_anchor_28=float(np.median(np.abs(P_full - P_noanc)[common])),
        abl_symbolic_28=float(np.median(np.abs(P_full - P_nosym)[common])),
        n_all=int(sel.sum()),
    )
    out[tag] = rec
    print(
        "%-18s n=%2d | anchor: all %.4f / 28 %.4f | SYMBOLIC: all %.4f / 28 %.4f  (= %.3f tau)"
        % (
            tag,
            rec["n_all"],
            rec["abl_anchor_all"],
            rec["abl_anchor_28"],
            rec["abl_symbolic_all"],
            rec["abl_symbolic_28"],
            rec["abl_symbolic_28"] / TAU,
        ),
        flush=True,
    )
json.dump(out, open("g31c.json", "w"), indent=1)
print("\nsaved g31c.json")

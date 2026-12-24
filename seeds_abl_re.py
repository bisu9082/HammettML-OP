"""RECOMPILED TARGET: per-seed ablation, measured vs shuffled sigma, all three cells.
Each seed gives one independent ablation value, so the spread can be shown."""

exec(open("g31c.py").read().split("out = {}")[0])
import numpy as np, json


def cascade_w2(Yu, Mu, binit, blit, gam, wpen, sg, ep=200, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(np.nan_to_num(Yu.values), dtype=torch.float32)
    mt = torch.tensor(Mu, dtype=torch.float32)
    st = torch.tensor(sg, dtype=torch.float32)
    mdl = CascadeNet(X.shape[1], beta_init=binit)
    pr = [p for n, p in mdl.named_parameters() if n not in ("beta", "alpha")]
    opt = torch.optim.AdamW(
        [{"params": pr, "lr": 1e-3}, {"params": [mdl.beta, mdl.alpha], "lr": 5e-3}],
        weight_decay=1e-4,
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


B = (-0.5, 2.5, -0.5)
NS = 24
rng = np.random.default_rng(7)


def shuf(a, ok):
    b = a.copy()
    v = b[ok].copy()
    rng.shuffle(v)
    b[ok] = v
    return b


res = {}
# ---- cascade + penalty
meas = [
    float(
        np.median(
            np.abs(
                cascade_w2(Yre, Mre, B, B, 0.01, 0.01, sig, seed=s)
                - cascade_w2(Yre, Mre, B, B, 0.00, 0.00, sig, seed=s)
            )[common]
        )
    )
    for s in range(NS)
]
shufv = [
    float(
        np.median(
            np.abs(
                cascade_w2(
                    Yre, Mre, B, B, 0.01, 0.01, (sg := shuf(sig, sig_ok)), seed=s
                )
                - cascade_w2(Yre, Mre, B, B, 0.00, 0.00, sg, seed=s)
            )[common]
        )
    )
    for s in range(NS)
]
res["cascade|penalty"] = dict(measured=meas, shuffled=shufv)
print(
    "cascade  measured %.4f +- %.4f | shuffled %.4f +- %.4f"
    % (np.mean(meas), np.std(meas, ddof=1), np.mean(shufv), np.std(shufv, ddof=1)),
    flush=True,
)
# ---- the two linear cells
exec(open("g31.py").read().split("TARG = {")[0])
for cp, nm in (("pen", "linear|pen"), ("add", "linear|add")):
    m = []
    sv = []
    for s in range(NS):
        P1 = fit(y_re, s_, cp, seed=s)[1]
        P0 = fit(y_re, s_, cp, symbolic=False, seed=s)[1]
        m.append(float(np.median(np.abs(P1 - P0))))
        ss = s_.copy()
        rng.shuffle(ss)
        Q1 = fit(y_re, ss, cp, seed=s)[1]
        Q0 = fit(y_re, ss, cp, symbolic=False, seed=s)[1]
        sv.append(float(np.median(np.abs(Q1 - Q0))))
    res[nm] = dict(measured=m, shuffled=sv)
    print(
        "%-10s measured %.4f +- %.4f | shuffled %.4f +- %.4f"
        % (nm, np.mean(m), np.std(m, ddof=1), np.mean(sv), np.std(sv, ddof=1)),
        flush=True,
    )
json.dump(res, open("seeds_abl_re.json", "w"), indent=1)
print("\nsaved seeds_abl_re.json")

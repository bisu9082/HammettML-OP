"""Cascade cell with the substituent-constant columns removed from the inputs.

The cascade network receives sigma twice: as input columns and through the
symbolic term. seeds_abl.py permutes only the copy the term reads. Here the
input copies are deleted, so the term is the only path by which sigma can reach
a prediction, and the same paired control is repeated on both targets."""

exec(open("g31c.py").read().split("out = {}")[0])
import numpy as np, json, pandas as pd
from scipy.stats import wilcoxon

master = pd.read_csv("pkg/bakboyeon1_ml_package/data/master_dataset_FINAL.csv")
master = master.set_index(master["name"].str.strip()).loc[names]


def exact_cols(v):
    v = np.nan_to_num(np.asarray(v, dtype=float))
    out = []
    for j in range(X.shape[1]):
        if X[:, j].std() > 0 and abs(np.corrcoef(X[:, j], v)[0, 1]) > 0.999:
            out.append(j)
    return out


SIG_COLS = sorted(
    set(exact_cols(master["sigma_combined"]) + exact_cols(master["sigma_p_main"]))
)
X_NS = np.delete(X, SIG_COLS, axis=1)
print("sigma columns removed from the inputs:", SIG_COLS, "->", X_NS.shape, flush=True)


def run(Xu, Yu, Mu, binit, blit, gam, wpen, sg, ep=200, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(Xu, dtype=torch.float32)
    yt = torch.tensor(np.nan_to_num(Yu.values), dtype=torch.float32)
    mt = torch.tensor(Mu, dtype=torch.float32)
    st = torch.tensor(sg, dtype=torch.float32)
    mdl = CascadeNet(Xu.shape[1], beta_init=binit)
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
res = {"sigma_columns_removed": SIG_COLS, "tau": TAU}
for tag, Yu, Mu, rs in (("original", Y, M, 1), ("recompiled", Yre, Mre, 7)):
    rng = np.random.default_rng(rs)
    rng_in = np.random.default_rng(rs + 100)
    meas, shv, path, path_perm, fulls = [], [], [], [], []
    for s in range(NS):
        on = run(X_NS, Yu, Mu, B, B, 0.01, 0.01, sig, seed=s)
        off = run(X_NS, Yu, Mu, B, B, 0.00, 0.00, sig, seed=s)
        meas.append(float(np.median(np.abs(on - off)[common])))
        sg = sig.copy()
        v = sg[sig_ok].copy()
        rng.shuffle(v)
        sg[sig_ok] = v
        on_s = run(X_NS, Yu, Mu, B, B, 0.01, 0.01, sg, seed=s)
        off_s = run(X_NS, Yu, Mu, B, B, 0.00, 0.00, sg, seed=s)
        shv.append(float(np.median(np.abs(on_s - off_s)[common])))
        full = run(X, Yu, Mu, B, B, 0.01, 0.01, sig, seed=s)
        path.append(float(np.median(np.abs(full - on)[common])))
        # same shape and same initialization: permute the input copies of sigma
        Xp = X.copy()
        rows = np.where(sig_ok)[0]
        Xp[rows[:, None], SIG_COLS] = X[rng_in.permutation(rows)[:, None], SIG_COLS]
        perm_in = run(Xp, Yu, Mu, B, B, 0.01, 0.01, sig, seed=s)
        path_perm.append(float(np.median(np.abs(full - perm_in)[common])))
        fulls.append(full)
    seed_ref = [
        float(np.median(np.abs(fulls[s] - fulls[s - 1])[common])) for s in range(NS)
    ]
    d = np.array(meas) - np.array(shv)
    p = float(wilcoxon(meas, shv).pvalue)
    res[tag] = dict(
        measured=meas,
        shuffled=shv,
        input_columns_deleted=path,
        input_columns_permuted=path_perm,
        seed_to_seed=seed_ref,
        paired_diff_mean=float(d.mean()),
        paired_diff_over_tau=float(d.mean() / TAU),
        p_wilcoxon=p,
        n_measured_larger=int((d > 0).sum()),
    )
    print(
        "%-10s measured %.4f +- %.4f | shuffled %.4f +- %.4f | diff %.5f = %.4f tau | p %.4g | meas>shuf %d/24 | inputs deleted %.4f | inputs permuted %.4f | seed-to-seed %.4f"
        % (
            tag,
            np.mean(meas),
            np.std(meas, ddof=1),
            np.mean(shv),
            np.std(shv, ddof=1),
            d.mean(),
            d.mean() / TAU,
            p,
            (d > 0).sum(),
            np.mean(path),
            np.mean(path_perm),
            np.mean(seed_ref),
        ),
        flush=True,
    )
json.dump(res, open("seeds_abl_inputs.json", "w"), indent=1)
print("saved seeds_abl_inputs.json")

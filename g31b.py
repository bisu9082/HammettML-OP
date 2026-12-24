exec(open("g31.py").read().split("TARG = {")[0])
import numpy as np, json

rng = np.random.default_rng(0)
print("penalty coupling, anchor OFF  (does the data or the anchor set beta?)")
print("%-14s %-8s %9s %9s" % ("target", "sigma", "beta_hat", "slope"))
out = {}
for tag, y in {"original target": y_orig, "recompiled target": y_re}.items():
    for lab, get in (("real", lambda: s_), ("shuffled", None)):
        bl = []
        sl = []
        for k in (range(8) if lab == "shuffled" else range(1)):
            ss = s_.copy()
            if lab == "shuffled":
                rng.shuffle(ss)
            bs = [
                np.mean(
                    [
                        fit(y, ss, "pen", b0=b, anchor=False, seed=sd)[0]
                        for sd in range(2)
                    ]
                )
                for b in SWEEP
            ]
            co, *_ = np.linalg.lstsq(A, np.array(bs), rcond=None)
            bl.append(float(np.mean(bs)))
            sl.append(float(co[0]))
        print(
            "%-14s %-8s %9.3f %9.4f" % (tag, lab, np.mean(bl), np.mean(sl)), flush=True
        )
        out["%s|%s" % (tag, lab)] = dict(
            beta=float(np.mean(bl)),
            slope=float(np.mean(sl)),
            beta_sd=float(np.std(bl, ddof=1)) if len(bl) > 1 else 0.0,
        )
json.dump(out, open("g31b.json", "w"), indent=1)
print("saved")

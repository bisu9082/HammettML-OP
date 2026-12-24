"""Sweep and profile curves for the linear+penalty cell (not stored by g31)."""

exec(open("g31.py").read().split("TARG = {")[0])
import numpy as np, json

out = {}
for tag, y in {"original target": y_orig, "recompiled target": y_re}.items():
    for cp in ("add", "pen"):
        bs = [
            float(np.mean([fit(y, s_, cp, b0=b, seed=sd)[0] for sd in range(3)]))
            for b in SWEEP
        ]
        L = [
            float(min(fit(y, s_, cp, beta=float(b), seed=sd)[2] for sd in range(3)))
            for b in GRID
        ]
        out["%s|%s" % (cp, tag)] = dict(
            sweep_x=list(SWEEP), sweep_y=bs, grid=[float(v) for v in GRID], loss=L
        )
        print("%s / %-18s done" % (cp, tag), flush=True)
json.dump(out, open("curves.json", "w"), indent=1)
print("saved")

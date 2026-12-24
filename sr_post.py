import json, numpy as np, re

out = json.load(open("sr_real.json"))
# 식을 {H, OH, 1} 기저로 수치 분해: 3개 탐침점에서 선형계 풀기
probes = [(1e-4, 1e-10), (1e-7, 1e-7), (1e-9, 1e-5)]
A = np.array([[h, o, 1.0] for h, o in probes])


def coef(eq):
    vals = []
    for h, o in probes:
        try:
            vals.append(eval(eq, {"__builtins__": {}}, {"H": h, "OH": o}))
        except Exception:
            return None
    try:
        return np.linalg.solve(A, np.array(vals, float))
    except Exception:
        return None


rows = []
for o in out:
    c = coef(o["eq"])
    if c is None:
        rows.append((o, None, None))
        continue
    kA, kB, kN = c
    # 부호 정규화: 예측이 전부 음수면 전체 뒤집기
    if (kA * 1e-4 + kB * 1e-10 + kN) < 0 and (kA * 1e-9 + kB * 1e-5 + kN) < 0:
        kA, kB, kN = -kA, -kB, -kN
    # 지배항: 환경 pH 4-9 구간에서 기여 비교
    contribOH = abs(kB) * 1e-5
    contribH = abs(kA) * 1e-4
    contribN = abs(kN)
    dom = max(
        [("OH", contribOH), ("H", contribH), ("N", contribN)], key=lambda x: x[1]
    )[0]
    valid = (
        (kA >= -1e-12 or abs(kA) * 1e-4 < 0.01 * max(contribOH, contribN))
        and (kB >= -1e-12 or abs(kB) * 1e-5 < 0.01 * max(contribH, contribN))
        and (kN >= -1e-12 or abs(kN) < 0.01 * max(contribOH, contribH))
    )
    rows.append((o, (kA, kN, kB), dict(dom=dom, valid=bool(valid))))
print(
    "%-24s %5s %5s %12s %12s %12s %4s %6s %12s"
    % ("화합물", "range", "c", "k_A", "k_N", "k_B", "dom", "valid", "k_B(NNLS)")
)
nv = 0
agree = []
for o, c, m in rows:
    if c is None:
        print("%-24s  해석 실패  %s" % (o["name"], o["eq"]))
        continue
    kA, kN, kB = c
    nv += m["valid"]
    kbn = o.get("kB_nnls")
    d = np.log10(abs(kB) / kbn) if (kbn and kbn > 0 and abs(kB) > 0) else float("nan")
    if m["valid"] and m["dom"] == "OH" and d == d:
        agree.append(d)
    print(
        "%-24s %5.2f %5d %12.3e %12.3e %12.3e %4s %6s %12.3e  Δ=%s"
        % (
            o["name"],
            o["dyn"],
            o["c"],
            kA,
            kN,
            kB,
            m["dom"],
            m["valid"],
            kbn or float("nan"),
            ("%.2f" % d if d == d else "-"),
        )
    )
print("\n부호 정규화 후 물리적으로 타당: %d/%d" % (nv, len(rows)))
from collections import Counter

print("지배항 분포:", dict(Counter(m["dom"] for _, c, m in rows if c is not None)))
if agree:
    print(
        "OH 지배·타당 화합물의 k_B: SR 대 NNLS 중앙 |Δlog| = %.3f (n=%d)"
        % (float(np.median(np.abs(agree))), len(agree))
    )

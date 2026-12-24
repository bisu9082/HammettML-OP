import csv, json, sys, time, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from tblite.interface import Calculator

RDLogger.DisableLog("rdApp.*")
B = 1.8897259886
HV = 27.211386


def gfn2(Z, pos, charge=0.0, uhf=0):
    c = Calculator("GFN2-xTB", Z, pos, charge=charge, uhf=uhf)
    c.set("verbosity", 0)
    return c.singlepoint()


def desc(Z, pos, P):
    n0 = gfn2(Z, pos)
    q0 = np.array(n0.get("charges"))
    e = np.array(n0.get("orbital-energies"))
    occ = np.array(n0.get("orbital-occupations"))
    nocc = int(round(occ.sum() / 2))
    homo, lumo = float(e[nocc - 1]) * HV, float(e[nocc]) * HV
    I, A = -homo, -lumo
    gap = lumo - homo
    om = ((I + A) ** 2) / (8 * (I - A)) if (I - A) > 1e-6 else float("nan")
    q1 = np.array(gfn2(Z, pos, charge=-1.0, uhf=1).get("charges"))
    return dict(
        q_P=float(q0[P]),
        fplus_P=float(q0[P] - q1[P]),
        E_LUMO_eV=lumo,
        gap_eV=gap,
        omega_eV=float(om),
    )


rows = list(csv.DictReader(open(sys.argv[1])))
out = {}
t0 = time.time()
for k, r in enumerate(rows, 1):
    try:
        m = Chem.AddHs(Chem.MolFromSmiles(r["SMILES"]))
        ps = AllChem.ETKDGv3()
        ps.randomSeed = 42
        ids = list(AllChem.EmbedMultipleConfs(m, numConfs=5, params=ps))
        if not ids:
            AllChem.EmbedMolecule(m, randomSeed=42)
            ids = [0]
        res = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=2000)
        Z = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
        P = [i for i, a in enumerate(m.GetAtoms()) if a.GetSymbol() == "P"][0]
        per = []
        for j, cid in enumerate(ids):
            d = desc(Z, m.GetConformer(cid).GetPositions() * B, P)
            d["mmff_E"] = float(res[j][1]) if res[j][1] is not None else None
            per.append(d)
        out[r["name"]] = per
    except Exception as ex:
        out[r["name"]] = [{"error": type(ex).__name__ + ": " + str(ex)[:80]}]
    if k % 10 == 0:
        print("  %d/%d  %.0fs" % (k, len(rows), time.time() - t0), flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
print("done %d compounds in %.0fs" % (len(out), time.time() - t0))

import json, sys
from collections import defaultdict
import numpy as np
import scipy
from scipy.stats import wilcoxon

from pathlib import Path
PATH = str(Path(__file__).resolve().parent / "results" / "main.jsonl")
rows = [json.loads(l) for l in open(PATH) if l.strip()]
rows = [r for r in rows if r.get("repeat", 0) == 0]

ops = {}
fails = 0
for r in rows:
    if not r.get("success", True):
        fails += 1
    key = (r["corpus"], r["circuit"], r["arch"], r["method"], r["seed"])
    ops[key] = r["ops"]
print("rows(repeat0)", len(rows), "unsuccessful", fails)

def p_of(vals):
    nz = [v for v in vals if v != 0]
    if not nz:
        return 0, float("nan")
    return len(nz), wilcoxon(nz).pvalue

corpora = sorted({k[0] for k in ops})
for c in ["mqt", "qasmbench", "internal", "families"]:
    if c not in corpora:
        continue
    circs = sorted({k[1] for k in ops if k[0] == c})
    archs = sorted({k[2] for k in ops if k[0] == c})
    hcirc, lcirc, pair = [], [], []
    missing = 0
    for ci in circs:
        dh, dl = [], []
        for a in archs:
            h = ops.get((c, ci, a, "H", 0))
            ps = []
            for s in (0, 1, 2):
                q = ops.get((c, ci, a, "SQG", s))
                l = ops.get((c, ci, a, "LIG", s))
                if q is None or h is None or l is None:
                    missing += 1
                    continue
                dh.append(h - q)
                dl.append(l - q)
                ps.append(l - q)
            if ps:
                pair.append(np.mean(ps))
        if dh:
            hcirc.append(np.mean(dh)); lcirc.append(np.mean(dl))
    n1, p1 = p_of(hcirc)
    n2, p2 = p_of(lcirc)
    w2 = sum(v > 0 for v in lcirc); l2 = sum(v < 0 for v in lcirc)
    w1 = sum(v > 0 for v in hcirc); l1 = sum(v < 0 for v in hcirc)
    n3, p3 = p_of(pair)
    w3 = sum(v > 0 for v in pair); l3 = sum(v < 0 for v in pair)
    print(f"{c}: circuits={len(hcirc)} archs={len(archs)} missing={missing}")
    print(f"  [1] SQG vs H circuit-level: n={len(hcirc)} nonzero={n1} SQG-better={w1} H-better={l1} p={p1:.6g}")
    print(f"  [2] SQG vs LIG circuit-level: nonzero={n2} wins={w2} losses={l2} p={p2:.6g}")
    print(f"  [3] SQG vs LIG pair-level: pairs={len(pair)} nonzero={n3} wins={w3} losses={l3} p={p3:.6g}")

print("scipy", scipy.__version__)
try:
    from scipy.optimize import _highspy
    print("highspy module", _highspy)
except Exception as e:
    print("no _highspy:", e)
for mod in ["scipy.optimize._highspy._core", "scipy.optimize._highs._highs_wrapper", "scipy.optimize._highs"]:
    try:
        m = __import__(mod, fromlist=["x"])
        attrs = [a for a in dir(m) if "version" in a.lower() or "HIGHS" in a]
        print(mod, attrs, {a: getattr(m, a) for a in attrs if not callable(getattr(m, a))})
        for a in attrs:
            v = getattr(m, a)
            if callable(v):
                try: print("  ", a, v())
                except Exception as e: print("  ", a, "err", e)
    except Exception as e:
        print(mod, "import fail:", e)

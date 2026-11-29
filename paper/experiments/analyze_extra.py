"""Summaries for the legality audit, exact-solver window study, and cost sensitivity."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
BASE = {"swap": 10.0, "merge_split": 80.0, "move": 10.0, "ion_swap": 300.0}
ALT = {
    "base": BASE,
    "ionswap_30": {**BASE, "ion_swap": 30.0},
    "ionswap_1000": {**BASE, "ion_swap": 1000.0},
    "split_200": {**BASE, "merge_split": 200.0},
}


def jl(name):
    p = RES / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def audit():
    rs = jl("audit")
    print(f"audit: {len(rs)} routes, legal {sum(r['legal'] for r in rs)}, "
          f"op count matches main run {sum(bool(r.get('matches_main')) for r in rs)}")
    bad = [r for r in rs if not r["legal"] or not r.get("matches_main")]
    for r in bad[:10]:
        print("  ", r["corpus"], r["circuit"], r["arch"], r["method"], r["errors"])
    mix = defaultdict(Counter)
    for r in rs:
        mix[r["method"]].update(r.get("mix", {}))
    for m, c in mix.items():
        tot = sum(c.values())
        print(f"  mix {m}: " + ", ".join(f"{k} {100*v/tot:.1f}%" for k, v in sorted(c.items())))
    # Post-hoc duration under alternative cost models for the ops-optimized routes.
    by = {(r["corpus"], r["circuit"], r["arch"], r["method"]): r.get("mix", {}) for r in rs}
    out = {}
    for tag, model in ALT.items():
        for m in ["SQG", "LIG"]:
            h = sum(sum(model[k] * v for k, v in by[k3[:3] + ("H",)].items())
                    for k3 in by if k3[3] == m and k3[:3] + ("H",) in by)
            x = sum(sum(model[k] * v for k, v in by[k3].items())
                    for k3 in by if k3[3] == m and k3[:3] + ("H",) in by)
            out[(tag, m)] = 100 * (h - x) / h
        print(f"  post-hoc duration saving under {tag:13s}: SQG {out[(tag, 'SQG')]:+.2f}%  LIG {out[(tag, 'LIG')]:+.2f}%")
    return out


def windows():
    rs = [r for r in jl("windows") if r.get("window") is not None]
    runs = {(r["corpus"], r["circuit"], r["arch"]) for r in jl("windows")}
    print(f"windows: {len(rs)} sampled QUBOs from {len(runs)} routing runs")
    nv = np.array([r["nvars"] for r in rs])
    print(f"  variables: median {np.median(nv):.0f}, p90 {np.percentile(nv, 90):.0f}, max {nv.max()}; "
          f"exhaustive (<=16): {sum(r['solver'] == 'exact' for r in rs)}")
    moved = sum(r["tabu_moved"] for r in rs)
    lower = sum(r["best_e"] < r["warm_e"] - 1e-9 for r in rs)
    print(f"  chosen sample differs from warm start: {moved}/{len(rs)}; strictly lower energy: {lower}")
    att = [r for r in rs if r["nvars"] <= 400]
    pr = [r for r in att if r["proven"]]
    print(f"  exact attempted (<=400 vars): {len(att)}, proven optimal: {len(pr)}")
    if pr:
        warm_opt = sum(abs(r["warm_e"] - r["exact_e"]) < 1e-6 for r in pr)
        best_opt = sum(abs(r["best_e"] - r["exact_e"]) < 1e-6 for r in pr)
        print(f"  proven windows: warm start already optimal {warm_opt}/{len(pr)}, chosen sample optimal {best_opt}/{len(pr)}")
        c = [r for r in pr if r["exact_cost"] is not None and r["chosen_cost"] is not None]
        gap_ch = [r["chosen_cost"] - r["exact_cost"] for r in c]
        print(f"  plan cost (ops), proven windows with decodable optimum: n={len(c)}; chosen == optimal-energy plan: "
              f"{sum(g == 0 for g in gap_ch)}; chosen worse: {sum(g > 0 for g in gap_ch)} (total {sum(g for g in gap_ch if g > 0)} ops); "
              f"chosen better: {sum(g < 0 for g in gap_ch)}")
        w = [r for r in c if r["warm_cost"] is not None]
        print(f"  warm (greedy) plan vs optimal-energy plan: equal {sum(r['warm_cost'] == r['exact_cost'] for r in w)}/{len(w)}, "
              f"optimum cheaper {sum(r['warm_cost'] > r['exact_cost'] for r in w)}, total ops saved {sum(max(r['warm_cost'] - r['exact_cost'], 0) for r in w)}")
        undec = sum(r["exact_cost"] is None for r in pr)
        print(f"  proven optima that do not decode to a schedulable plan: {undec}")
    big = [r for r in rs if r["nvars"] > 400]
    print(f"  windows > 400 vars (no proof attempted): {len(big)}; of these chosen != warm: {sum(r['tabu_moved'] for r in big)}")
    return rs


def sensitivity():
    rs = [r for r in jl("sensitivity") if r["corpus"] == "families_dev" and r.get("success")]
    ops = {(r["circuit"], r["arch"], r["method"]): r for r in rs}
    print(f"sensitivity: {len(rs)} runs")
    for tag in ALT:
        hd = {k[:2]: v["duration_us"] for k, v in ops.items() if k[2] == f"H_{tag}"}
        for m in ["SQG", "LIG"]:
            pairs = [(hd[k[:2]], v["duration_us"], ops[k[:2] + (f"H_{tag}",)]["ops"], v["ops"])
                     for k, v in ops.items() if k[2] == f"{m}_{tag}" and k[:2] in hd]
            if pairs:
                H, M = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
                HO, MO = sum(p[2] for p in pairs), sum(p[3] for p in pairs)
                print(f"  {tag:13s} {m}: n={len(pairs)} duration saved {100*(H-M)/H:+.2f}%  ops saved {100*(HO-MO)/HO:+.2f}%")


if __name__ == "__main__":
    for part in sys.argv[1:] or ["audit", "windows", "sensitivity"]:
        globals()[part]()

"""Aggregate main/ablation results into the numbers, tables and figures of the paper."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
METHODS = ["SQ", "SQG", "LI", "LIG"]
ARCHS = ["linear", "junction_grid", "grid", "grid_dense"]
CORPORA = ["mqt", "qasmbench", "internal", "families"]
LABEL = {"mqt": "MQT Bench", "qasmbench": "QASMBench", "internal": "Synthetic-200", "families": "Structured"}


def load(name):
    rows = [json.loads(l) for l in (RES / f"{name}.jsonl").read_text().splitlines() if l.strip()]
    fails = [r for r in rows if not r.get("success")]
    return rows, fails


def index(rows):
    ops, dur, cpu = {}, {}, defaultdict(list)
    for r in rows:
        if not r.get("success"):
            continue
        k = (r["corpus"], r["circuit"], r["arch"], r["method"])
        if r["repeat"] == 0:
            ops[k + (r["seed"],)] = r["ops"]
            dur[k + (r["seed"],)] = r["duration_us"]
        if r["seed"] == 0:
            cpu[k].append(r["cpu_s"])
    cpu = {k: st.median(v) for k, v in cpu.items()}
    return ops, dur, cpu


def compare(ops, dur, cpu, corpus, method, base="H", seeds=(0, 1, 2), archs=ARCHS, circuits=None):
    pairs = []
    for (c, name, arch, m, s), o in ops.items():
        if c != corpus or m != method or s not in seeds or arch not in archs:
            continue
        if circuits is not None and name not in circuits:
            continue
        hb = ops.get((c, name, arch, base, 0 if base == "H" else s))
        if hb is None:
            continue
        pairs.append(dict(name=name, arch=arch, seed=s, h=hb, m=o,
                          hd=dur[(c, name, arch, base, 0 if base == "H" else s)], md=dur[(c, name, arch, m, s)]))
    if not pairs:
        return None
    H, M = sum(p["h"] for p in pairs), sum(p["m"] for p in pairs)
    HD, MD = sum(p["hd"] for p in pairs), sum(p["md"] for p in pairs)
    w = sum(p["m"] < p["h"] for p in pairs)
    l = sum(p["m"] > p["h"] for p in pairs)
    keys = {(p["name"], p["arch"]) for p in pairs}
    hc = sum(cpu.get((corpus, n, a, base), 0) for n, a in keys)
    mc = sum(cpu.get((corpus, n, a, method), 0) for n, a in keys)
    per_seed = []
    for s in seeds:
        ps = [p for p in pairs if p["seed"] == s]
        if ps:
            per_seed.append(100 * (sum(p["h"] for p in ps) - sum(p["m"] for p in ps)) / sum(p["h"] for p in ps))
    # bootstrap over circuits (seed-averaged), 95% CI of aggregate saving
    byc = defaultdict(lambda: [0.0, 0.0])
    for p in pairs:
        byc[p["name"]][0] += p["h"]
        byc[p["name"]][1] += p["m"]
    arr = np.array(list(byc.values()))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(5000):
        idx = rng.integers(0, len(arr), len(arr))
        s = arr[idx].sum(0)
        boots.append(100 * (s[0] - s[1]) / s[0])
    # Wilcoxon on per-(circuit, arch) seed-mean differences
    d = defaultdict(list)
    for p in pairs:
        d[(p["name"], p["arch"])].append(p["h"] - p["m"])
    diffs = [np.mean(v) for v in d.values()]
    nz = [x for x in diffs if x != 0]
    pval = wilcoxon(nz).pvalue if len(nz) >= 5 else float("nan")
    paired_pct = [100 * (p["h"] - p["m"]) / p["h"] for p in pairs if p["h"] > 0]
    return dict(n=len(pairs), H=H, M=M, save=100 * (H - M) / H, dsave=100 * (HD - MD) / HD,
                w=w, t=len(pairs) - w - l, l=l, cpu_h=hc, cpu_m=mc, ratio=mc / hc if hc else float("nan"),
                seed_mean=st.mean(per_seed), seed_sd=st.pstdev(per_seed) if len(per_seed) > 1 else 0.0,
                ci=(float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))), p=pval,
                mean_paired=float(np.mean(paired_pct)))


def fmt(r):
    return (f"n={r['n']} H={r['H']} M={r['M']} save={r['save']:+.2f}% [{r['ci'][0]:+.2f},{r['ci'][1]:+.2f}] "
            f"seeds {r['seed_mean']:+.2f}±{r['seed_sd']:.2f} dur={r['dsave']:+.2f}% W/T/L={r['w']}/{r['t']}/{r['l']} "
            f"cpu {r['cpu_h']:.1f}s->{r['cpu_m']:.1f}s ({r['ratio']:.2f}x) p={r['p']:.2g} meanpaired={r['mean_paired']:+.2f}%")


def family_of(corpus, name):
    if corpus == "mqt":
        return name.rsplit("_n", 1)[0]
    if corpus == "qasmbench":
        return name.rsplit("_n", 1)[0]
    if corpus == "internal":
        import re
        m = re.search(r"\d+_([a-z_]+)_\d+q", name)
        return m.group(1) if m else name.replace(".qasm", "")
    return name.rsplit("_", 1)[0]


def main_report():
    rows, fails = load("main")
    print(f"main: {len(rows)} records, {len(fails)} failures")
    for f in fails[:10]:
        print("  FAIL", f)
    ops, dur, cpu = index(rows)
    out = {}
    for corpus in CORPORA:
        print(f"\n== {LABEL[corpus]} ==")
        for m in METHODS:
            r = compare(ops, dur, cpu, corpus, m)
            if r:
                out[(corpus, m)] = r
                print(f"  {m:4s}", fmt(r))
        r = compare(ops, dur, cpu, corpus, "SQG", base="LIG")
        if r:
            print("  SQG vs LIG:", fmt(r))
            out[(corpus, "SQGvsLIG")] = r
        for arch in ARCHS:
            line = []
            for m in METHODS:
                r = compare(ops, dur, cpu, corpus, m, archs=[arch])
                if r:
                    out[(corpus, m, arch)] = r
                    line.append(f"{m} {r['save']:+.2f}% ({r['ratio']:.1f}x, L={r['l']})")
            print(f"   {arch:14s}", " | ".join(line))
    # all corpora pooled
    print("\n== pooled ==")
    for m in METHODS:
        tot = [out[(c, m)] for c in CORPORA if (c, m) in out]
        H, M = sum(r["H"] for r in tot), sum(r["M"] for r in tot)
        ch, cm = sum(r["cpu_h"] for r in tot), sum(r["cpu_m"] for r in tot)
        print(f"  {m}: save {100*(H-M)/H:+.2f}% cpu {ch:.0f}s->{cm:.0f}s ({cm/ch:.2f}x) L={sum(r['l'] for r in tot)} W={sum(r['w'] for r in tot)} n={sum(r['n'] for r in tot)}")
    # families on external corpora
    print("\n== family results (mean paired % over arch x seed) ==")
    fam = {}
    for corpus in ["mqt", "qasmbench", "internal", "families"]:
        names = sorted({k[1] for k in ops if k[0] == corpus})
        groups = defaultdict(list)
        for n in names:
            groups[family_of(corpus, n)].append(n)
        for g, ns in sorted(groups.items()):
            res = {m: compare(ops, dur, cpu, corpus, m, circuits=set(ns)) for m in ["SQG", "LIG", "SQ"]}
            if res["SQG"]:
                fam[(corpus, g)] = res
                print(f"  {corpus:9s} {g:26s} n={len(ns)} SQG agg {res['SQG']['save']:+6.2f}% mp {res['SQG']['mean_paired']:+6.2f}% {res['SQG']['ratio']:.1f}x | LIG agg {res['LIG']['save']:+6.2f}% {res['LIG']['ratio']:.1f}x | SQ {res['SQ']['save']:+6.2f}%")
    # absolute times
    print("\n== absolute CPU per routing (median of medians, s) ==")
    for m in ["H"] + METHODS:
        v = [t for (c, n, a, mm), t in cpu.items() if mm == m]
        print(f"  {m}: median {st.median(v):.3f}s, p95 {np.percentile(v, 95):.2f}s, max {max(v):.1f}s, total {sum(v):.0f}s")
    # timing repeat noise
    reps = defaultdict(list)
    for r in rows:
        if r.get("success") and r["seed"] == 0:
            reps[(r["corpus"], r["circuit"], r["arch"], r["method"])].append(r["cpu_s"])
    cv = [np.std(v) / np.mean(v) for v in reps.values() if len(v) == 3 and np.mean(v) > 0.05]
    print(f"  timing repeat CV (jobs > 50 ms): median {np.median(cv):.3f}, p90 {np.percentile(cv, 90):.3f}")
    # QUBO activity
    act = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        if r.get("success") and r["repeat"] == 0 and r["method"] in METHODS:
            a = act[r["method"]]
            a[0] += r["triggers"]; a[1] += r["accepted"]; a[2] += r["qubo_solved"]
    print("  activity (triggers, accepted, qubo_solved):", dict(act))
    sel = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.get("success") and r["repeat"] == 0 and r["method"] in ("SQG", "LIG"):
            sel[r["method"]][r["selected"]] += 1
    print("  guard selection:", {k: dict(v) for k, v in sel.items()})
    figures(out)
    json.dump({"|".join(map(str, k)): v for k, v in out.items()}, open(RES / "summary_main.json", "w"), indent=1, default=float)
    json.dump({f"{c}|{g}": {m: v for m, v in r.items()} for (c, g), r in fam.items()}, open(RES / "summary_families.json", "w"), indent=1, default=float)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    colors = {"SQ": "#9aa5b1", "SQG": "#1f5aa6", "LI": "#e3a33b", "LIG": "#b5471b"}
    # Fig: aggregate savings with bootstrap CI
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    x = np.arange(len(CORPORA))
    for i, m in enumerate(METHODS):
        vals = [out[(c, m)]["save"] for c in CORPORA]
        lo = [out[(c, m)]["save"] - out[(c, m)]["ci"][0] for c in CORPORA]
        hi = [out[(c, m)]["ci"][1] - out[(c, m)]["save"] for c in CORPORA]
        ax.bar(x + (i - 1.5) * 0.2, vals, 0.2, yerr=[lo, hi], capsize=1.5, color=colors[m], label=m,
               error_kw={"elinewidth": 0.6})
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x, ["MQT", "QASMBench", "Synthetic", "Structured"])
    ax.set_ylabel("Ops saved vs. H (%)")
    ax.legend(ncol=4, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "main_quality.pdf"); fig.savefig(RES / "main_quality.png", dpi=150)
    plt.close(fig)
    # Fig: quality vs CPU ratio
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    markers = {"mqt": "o", "qasmbench": "s", "internal": "^", "families": "D"}
    for c in CORPORA:
        for m in METHODS:
            r = out[(c, m)]
            ax.scatter(r["ratio"], r["save"], color=colors[m], marker=markers[c], s=22, edgecolor="black", linewidth=0.3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Routing CPU time / heuristic (log)")
    ax.set_ylabel("Ops saved vs. H (%)")
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], marker="o", ls="", color=colors[m], label=m) for m in METHODS]
    h2 = [Line2D([], [], marker=markers[c], ls="", color="gray", label=LABEL[c]) for c in CORPORA]
    ax.legend(handles=h1 + h2, frameon=False, fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "quality_latency.pdf"); fig.savefig(RES / "quality_latency.png", dpi=150)
    plt.close(fig)
    # Fig: layout effect for SQ / SQG / LIG
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.0), sharey=True)
    for ax, m in zip(axes, ["SQ", "SQG", "LIG"]):
        for i, c in enumerate(CORPORA):
            vals = [out[(c, m, a)]["save"] for a in ARCHS]
            ax.bar(np.arange(4) + (i - 1.5) * 0.2, vals, 0.2, label=LABEL[c])
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(range(4), ["linear", "junction", "grid", "dense"])
        ax.set_title(m)
    axes[0].set_ylabel("Ops saved vs. H (%)")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "layout_effect.pdf"); fig.savefig(RES / "layout_effect.png", dpi=150)
    plt.close(fig)


def ablation_report():
    rows, fails = load("ablation")
    print(f"ablation: {len(rows)} records, {len(fails)} failures")
    ops, dur, cpu = index(rows)
    res = {}
    variants = sorted({k[3] for k in ops if k[3] != "H"})
    for v in variants:
        r = compare(ops, dur, cpu, "families_dev", v)
        res[v] = r
        print(f"  {v:16s}", fmt(r))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
    order = ["default", "effort_200", "effort_16000", "no_search", "window_8", "window_24", "lookahead_0",
             "lookahead_1", "learned_trigger", "objective_time", "incumbent", "guard", "incumbent_guard"]
    order = [v for v in order if v in res]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)
    y = np.arange(len(order))[::-1]
    col = ["#b5471b" if "incumbent" in v else "#1f5aa6" for v in order]
    a1.barh(y, [res[v]["save"] for v in order], color=col)
    a1.axvline(0, color="black", lw=0.6)
    a1.set_yticks(y, [v.replace("_", " ") for v in order], fontsize=6.5)
    a1.set_xlabel("Ops saved vs. H (%)")
    a2.barh(y, [res[v]["ratio"] for v in order], color=col)
    a2.set_xlabel("CPU ratio vs. H")
    fig.tight_layout()
    fig.savefig(FIG / "ablation_tradeoff.pdf"); fig.savefig(RES / "ablation_tradeoff.png", dpi=150)
    plt.close(fig)
    json.dump(res, open(RES / "summary_ablation.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    if "ablation" in sys.argv:
        ablation_report()
    elif "equiv" not in sys.argv:
        main_report()


def equivalence(margin=1.0):
    """Savings difference S_SQG - S_LIG (percentage points of H's operations):
    point estimate, 90% bootstrap CI over circuits (TOST at alpha=0.05 with
    margin +-margin pp), and 95% CI."""
    rows, _ = load("main")
    ops, dur, cpu = index(rows)
    out = {}
    for corpus in CORPORA:
        byc = defaultdict(lambda: np.zeros(3))
        for (c, name, arch, m, s), o in ops.items():
            if c != corpus or m not in ("SQG", "LIG"):
                continue
            h = ops[(c, name, arch, "H", 0)]
            v = byc[name]
            if m == "SQG":
                v[0] += h; v[1] += o
            else:
                v[2] += o
        arr = np.array(list(byc.values()))
        def diff(a):
            s = a.sum(0)
            return 100 * (s[2] - s[1]) / s[0]
        rng = np.random.default_rng(1)
        boots = np.array([diff(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(10000)])
        est = diff(arr)
        lo90, hi90 = np.percentile(boots, [5, 95])
        lo95, hi95 = np.percentile(boots, [2.5, 97.5])
        out[corpus] = dict(diff_pp=est, ci90=(lo90, hi90), ci95=(lo95, hi95),
                           equivalent=bool(lo90 > -margin and hi90 < margin), n_circuits=len(arr))
        print(f"{corpus:10s} S_SQG-S_LIG = {est:+.2f} pp  90% CI [{lo90:+.2f},{hi90:+.2f}]  95% CI [{lo95:+.2f},{hi95:+.2f}]  equivalent(+-{margin}pp): {out[corpus]['equivalent']}")
    json.dump(out, open(RES / "summary_equivalence.json", "w"), indent=1, default=float)


if __name__ == "__main__" and "equiv" in sys.argv:
    equivalence()

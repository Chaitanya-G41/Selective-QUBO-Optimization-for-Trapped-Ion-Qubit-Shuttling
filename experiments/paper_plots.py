"""Regenerate quality versus CPU compile-time plot from runs.csv."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((args.run_dir / "runs.csv").open(encoding="utf-8")))
    base = {(r["case_id"], r["architecture"], r["seed"], r["repeat"]): r
            for r in rows if r["method"] == "H" and r["status"] == "success"}
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = sorted({r["method"] for r in rows if r["method"] != "H"})
    for method in methods:
        x, y = [], []
        for r in rows:
            if r["method"] != method or r["status"] != "success":
                continue
            h = base.get((r["case_id"], r["architecture"], r["seed"], r["repeat"]))
            if not h or h.get("compile_time_s") is None or h.get("total_ops") is None:
                continue
            h_ops = float(h["total_ops"])
            h_time = float(h["compile_time_s"])
            if h_time <= 0:
                continue
            x.append(float(r["compile_time_s"]) / h_time)
            y.append(100.0 * (h_ops - float(r["total_ops"])) / h_ops if h_ops > 0 else 0.0)
        if x:
            ax.scatter(x, y, s=20, alpha=.5, label=f"{method} (n={len(x)})")
    ax.axhline(0, color="grey", linewidth=.8)
    ax.axvline(1, color="grey", linewidth=.8)
    ax.set_xlabel("CPU routing compile time / heuristic compile time")
    ax.set_ylabel("Physical operations reduction versus heuristic (%)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(args.run_dir / "quality_vs_compile_time.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

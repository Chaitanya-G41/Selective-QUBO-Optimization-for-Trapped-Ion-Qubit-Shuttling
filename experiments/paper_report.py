"""Summarize paired paper runs without hiding failures or timeouts."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import statistics


def paired_ci(deltas, seed=17, draws=2000):
    if len(deltas) < 2:
        return None
    rng = random.Random(seed)
    n = len(deltas)
    boot = sorted(statistics.mean(rng.choice(deltas) for _ in range(n)) for _ in range(draws))
    return [boot[int(.025 * draws)], boot[int(.975 * draws)]]


def make_report(directory: Path):
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((directory / "records").glob("*.json"))]
    if not records:
        raise ValueError("no run records")
    with (directory / "runs.csv").open("w", newline="", encoding="utf-8") as handle:
        cols = ["case_id", "family", "source", "method", "architecture", "seed", "repeat", "status",
                "total_s", "import_s", "compile_time_s", "total_ops", "shuttle_ops", "swap_ops",
                "movement_time_us", "qubo_triggers", "qubo_solved", "qubo_accepted", "selected_route", "error"]
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for r in records:
            m = r.get("metrics", {})
            writer.writerow({**{k: r.get(k, "") for k in cols},
                             "compile_time_s": m.get("compile_time_s", ""),
                             "total_ops": m.get("total_shuttle_ops", 0) + m.get("swap_count", 0) if m else "",
                             "shuttle_ops": m.get("total_shuttle_ops", ""),
                             "swap_ops": m.get("swap_count", ""),
                             "movement_time_us": m.get("movement_time_us", ""),
                             "qubo_triggers": m.get("qubo_triggers", ""),
                             "qubo_solved": m.get("qubo_solved", ""),
                             "qubo_accepted": m.get("qubo_accepted", ""),
                             "selected_route": m.get("selected_route", "")})
    by_key = {(r["case_id"], r["architecture"], r["seed"], r["repeat"], r["method"]): r for r in records}
    groups = defaultdict(list)
    for r in records:
        groups[(r.get("family"), r["architecture"], r["method"])].append(r)
    summary = []
    for (family, arch, method), rows in sorted(groups.items()):
        successful = [r for r in rows if r["status"] == "success"]
        deltas, time_ratios = [], []
        by_circuit = defaultdict(list)
        for r in successful:
            key = (r["case_id"], arch, r["seed"], r["repeat"], "H")
            baseline = by_key.get(key)
            if not baseline or baseline["status"] != "success" or method == "H":
                continue
            h, m = baseline["metrics"], r["metrics"]
            h_ops = h["total_shuttle_ops"] + h["swap_count"]
            m_ops = m["total_shuttle_ops"] + m["swap_count"]
            if h_ops:
                delta = (h_ops - m_ops) / h_ops * 100
                deltas.append(delta)
                by_circuit[r["case_id"]].append(delta)
            if h["compile_time_s"]:
                time_ratios.append(m["compile_time_s"] / h["compile_time_s"])
        summary.append({"family": family, "architecture": arch, "method": method,
                        "attempts": len(rows), "status_counts": dict(Counter(r["status"] for r in rows)),
                        "paired_successes": len(deltas),
                        "paired_circuits": len(by_circuit),
                        "mean_ops_reduction_pct": statistics.mean(deltas) if deltas else None,
                        "median_ops_reduction_pct": statistics.median(deltas) if deltas else None,
                        "mean_ops_reduction_ci95_pct": paired_ci([statistics.mean(v) for v in by_circuit.values()]),
                        "median_compile_time_ratio": statistics.median(time_ratios) if time_ratios else None,
                        "guard_selected_heuristic": sum(r["metrics"].get("selected_route") == "baseline" for r in successful) if method == "SQG" else None})
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Paper benchmark summary", "", "CPU compile times; movement duration is modelled. Percentages use matched successful pairs only; 95% intervals resample per-circuit means across seeds. Check failure counts before interpretation.", "",
             "| Family | Architecture | Method | Attempts | Success | Excluded | Failed | Timeout | Paired | Mean ops reduction % | 95% CI | Median compile ratio |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for row in summary:
        c = row["status_counts"]
        value = row["mean_ops_reduction_pct"]
        ci = row["mean_ops_reduction_ci95_pct"]
        ratio = row["median_compile_time_ratio"]
        lines.append(f"| {row['family']} | {row['architecture']} | {row['method']} | {row['attempts']} | {c.get('success', 0)} | {c.get('excluded', 0)} | {c.get('failed', 0)} | {c.get('timeout', 0)} | {row['paired_successes']} | {value:.2f} | {f'[{ci[0]:.2f}, {ci[1]:.2f}]' if ci else 'n/a'} | {ratio:.2f} |" if value is not None else
                     f"| {row['family']} | {row['architecture']} | {row['method']} | {row['attempts']} | {c.get('success', 0)} | {c.get('excluded', 0)} | {c.get('failed', 0)} | {c.get('timeout', 0)} | 0 | — | — | — |")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    make_report(parser.parse_args().run_dir)

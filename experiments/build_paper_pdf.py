"""Build a single evidence PDF from a completed final-results directory."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

MAIN = ("internal", "mqt", "qasmbench")
FACTORS = ("trigger", "lookahead", "window", "effort", "objective", "guard", "solver")


def add_page(pdf, title, lines):
    chunks = []
    for line in lines:
        chunks.extend(textwrap.wrap(str(line), 105, subsequent_indent="    ") or [""])
    for start in range(0, max(1, len(chunks)), 43):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.075, .95, title, ha="left", va="top", fontsize=15, weight="bold")
        block = "\n".join(chunks[start:start + 43])
        fig.text(.075, .91, block, ha="left", va="top", fontsize=8.4,
                 family="DejaVu Sans Mono", linespacing=1.45)
        fig.text(.075, .04, "Generated from frozen run records; CPU compilation and modelled movement are distinct.",
                 fontsize=7, color="0.4")
        pdf.savefig(fig)
        plt.close(fig)


def add_plot(pdf, title, path):
    if not path.is_file():
        return
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.075, .95, title, ha="left", va="top", fontsize=15, weight="bold")
    ax = fig.add_axes([.08, .20, .84, .65])
    ax.imshow(plt.imread(path))
    ax.axis("off")
    pdf.savefig(fig)
    plt.close(fig)


def run_lines(run_dir):
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    records = [json.loads(p.read_text(encoding="utf-8")) for p in (run_dir / "records").glob("*.json")]
    config = manifest["config"]
    counts = Counter(r["status"] for r in records)
    lines = [f"Directory: {run_dir}", f"Git: {manifest['git_revision']}",
             f"Corpus hash: {config['corpus_sha256']}",
             f"Methods: {', '.join(config['methods'])}; architectures: {', '.join(config['architectures'])}",
             f"Seeds: {config['seeds']}; repeats: {config['repeats']}; timeout: {config['timeout_s']} s",
             f"Attempts: {len(records)}; success: {counts['success']}; excluded: {counts['excluded']}; failed: {counts['failed']}; timeout: {counts['timeout']}",
             "", "Method totals on successful runs (unpaired; failures above):"]
    methods = sorted({r["method"] for r in records})
    for method in methods:
        successful = [r for r in records if r["method"] == method and r["status"] == "success"]
        ops = sum(r["metrics"]["total_shuttle_ops"] + r["metrics"]["swap_count"] for r in successful)
        movement_ms = sum(r["metrics"].get("movement_time_us", 0) for r in successful) / 1000
        cpu_s = sum(r["metrics"]["compile_time_s"] for r in successful)
        lines.append(f"{method:7} n={len(successful):4} ops={ops:9} estimated movement={movement_ms:10.1f} ms routing CPU={cpu_s:10.1f} s")
    lines += ["",
             "Family | arch | method | pairs/circuits | mean ops reduction % [95% CI] | median compile ratio"]
    for row in summary:
        mean, ci, ratio = row["mean_ops_reduction_pct"], row["mean_ops_reduction_ci95_pct"], row["median_compile_time_ratio"]
        quality = f"{mean:.2f} [{ci[0]:.2f},{ci[1]:.2f}]" if mean is not None and ci else (f"{mean:.2f} [n/a]" if mean is not None else "n/a")
        latency = f"{ratio:.2f}x" if ratio is not None else "n/a"
        lines.append(f"{row['family'][:16]:16} | {row['architecture'][:13]:13} | {row['method']:5} | {row['paired_successes']:4}/{row.get('paired_circuits', 0):4} | {quality:27} | {latency}")
    bad = [r for r in records if r["status"] not in ("success", "excluded")]
    if bad:
        lines += ["", "Failures/timeouts (first 30; full details in records/*.json):"]
        lines += [f"{r['case_id']} {r['architecture']} {r['method']} {r['status']}: {r.get('error','')[:80]}" for r in bad[:30]]
    return lines


def circuit_lines(run_dir):
    records = [json.loads(p.read_text(encoding="utf-8")) for p in (run_dir / "records").glob("*.json")]
    groups = {}
    for record in records:
        key = (record["case_id"], record["architecture"], record["method"])
        groups.setdefault(key, []).append(record)
    lines = ["Case | architecture | method | success/attempt | mean ops | estimated movement ms | mean routing CPU s"]
    for (case, arch, method), rows in sorted(groups.items()):
        success = [r["metrics"] for r in rows if r["status"] == "success"]
        ops = statistics.mean(r["total_shuttle_ops"] + r["swap_count"] for r in success) if success else None
        movement = statistics.mean(r.get("movement_time_us", 0) for r in success) / 1000 if success else None
        cpu = statistics.mean(r["compile_time_s"] for r in success) if success else None
        lines.append(f"{case[:32]:32} | {arch[:13]:13} | {method:5} | {len(success):2}/{len(rows):2} | " +
                     (f"{ops:8.1f} | {movement:8.2f} | {cpu:8.3f}" if success else "n/a | n/a | n/a"))
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final_dir", type=Path)
    parser.add_argument("--allow-incomplete", action="store_true", help="draft only; label missing runs")
    parser.add_argument("--external-only", action="store_true", help="validate and report MQT, QASMBench, and ablations while internal results are pending")
    args = parser.parse_args()
    root = args.final_dir.resolve()
    protocol_path = root / "final_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else None
    main_sources = MAIN[1:] if args.external_only else MAIN
    ablation_dirs = sorted(p for factor in FACTORS for p in (root / "ablations" / factor).glob("*") if p.is_dir())
    missing = [] if protocol else ["final_protocol.json"]
    expected_dirs = [(root / "main" / name, "main", name) for name in main_sources]
    if protocol:
        from paper_ablations import FACTORS as ABLATION_FACTORS
        expected_dirs += [(root / "ablations" / factor / variant, "ablation", factor)
                          for factor, variants in protocol["ablation_variants"].items() for variant in variants]
    for run, kind, source in expected_dirs:
        if not (run / "summary.json").is_file() or not (run / "run_manifest.json").is_file():
            missing.append(str(run.relative_to(root)))
            continue
        if protocol:
            config = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["config"]
            corpus_name = protocol["main_corpora"][source] if kind == "main" else protocol["ablation_corpus"]
            corpus = root / "corpora" / corpus_name
            expected_hash = hashlib.sha256(corpus.read_bytes()).hexdigest()
            expected_cases = json.loads(corpus.read_text(encoding="utf-8"))
            expected_records = len(expected_cases) * len(config["methods"]) * len(protocol["architectures"]) * len(protocol["seeds"]) * protocol["repeats"]
            actual_records = len(list((run / "records").glob("*.json")))
            expected_methods = protocol["main_methods"] if kind == "main" else None
            if kind == "ablation":
                variant_args = dict(ABLATION_FACTORS[source])[run.name]
                i = variant_args.index("--methods")
                expected_methods = []
                for item in variant_args[i + 1:]:
                    if item.startswith("--"):
                        break
                    expected_methods.append(item)
            if (config["corpus_sha256"] != expected_hash or len(config["cases"]) != len(expected_cases)
                    or config["architectures"] != protocol["architectures"]
                    or config["seeds"] != protocol["seeds"] or config["repeats"] != protocol["repeats"]
                    or config["timeout_s"] != protocol["timeout_s"] or actual_records != expected_records
                    or config["methods"] != expected_methods):
                missing.append(f"{run.relative_to(root)}: protocol or record-count mismatch")
    if missing and not args.allow_incomplete:
        raise SystemExit("Missing required results; PDF not created:\n" + "\n".join(missing))
    pdf_path = root / ("paper_results_draft.pdf" if missing else
                       "paper_results_external.pdf" if args.external_only else "paper_results.pdf")
    with PdfPages(pdf_path) as pdf:
        add_page(pdf, "Selective QUBO: paper evaluation evidence",
                 ["This document summarizes recorded experiments. It is a drafting aid, not an independent validation of hardware execution.",
                  f"Root: {root}",
                  "Completion: INCOMPLETE DRAFT" if missing else "Completion: all required directories found",
                  "", "Missing:", *missing] if missing else
                 ["This document summarizes recorded experiments. It is a drafting aid, not an independent validation of hardware execution.",
                  f"Root: {root}", "Completion: all required directories found",
                  "Scope: external circuits and ablations; internal 200-circuit results pending elsewhere." if args.external_only else "Scope: full protocol"])
        for source in main_sources:
            audit = root / "corpora" / f"{source}_audit.json"
            if audit.exists():
                rows = json.loads(audit.read_text(encoding="utf-8"))
                counts = Counter(r["status"] for r in rows)
                lines = [f"Attempted: {len(rows)}; supported: {counts['supported']}; excluded: {counts['excluded']}",
                         "Eligibility was decided before routing. Exclusion reasons remain in the JSON audit.", ""]
                lines += [f"{r['id']}: {r.get('reason','')[:90]}" for r in rows if r["status"] == "excluded"]
                add_page(pdf, f"Corpus audit: {source}", lines)
            run = root / "main" / source
            if (run / "summary.json").exists():
                add_page(pdf, f"Main results: {source}", run_lines(run))
                add_plot(pdf, f"Quality versus compile time: {source}", run / "quality_vs_compile_time.png")
                add_page(pdf, f"Circuit appendix: {source}", circuit_lines(run))
        for factor in FACTORS:
            for run in sorted(p for p in ablation_dirs if p.parent.name == factor):
                if (run / "summary.json").exists():
                    add_page(pdf, f"Ablation: {factor}/{run.name}", run_lines(run))
                    add_plot(pdf, f"Ablation plot: {factor}/{run.name}", run / "quality_vs_compile_time.png")
                    add_page(pdf, f"Ablation circuits: {factor}/{run.name}", circuit_lines(run))
        add_page(pdf, "Interpretation and limits", [
            "H = heuristic; SQ = raw selective QUBO; SQG = guarded portfolio; LI = deterministic local incumbent; BROAD = QUBO on blocked paths without the lower-bound skip; LEARNED = prior learned trigger.",
            "SQG compiles both complete routes and keeps the cheaper one. Its non-regression is partly guaranteed by selection and costs extra CPU time.",
            "Quality percentages compare successful matched circuit/architecture/seed/repeat pairs. Failures and timeouts are counted separately; inspect the raw records before drafting claims.",
            "Compile time is CPU routing time. Movement duration is an estimated cost model, not a device measurement. No matched external-compiler comparison is included unless separately validated.",
            "All inputs, manifests, raw records, exclusions, and generated plots should be retained alongside this PDF."])
    print(pdf_path)


if __name__ == "__main__":
    main()

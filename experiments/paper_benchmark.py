"""Reproducible, resumable paper benchmark. See PAPER_EVALUATION.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments"), str(ROOT)]

from benchmark_runner import BenchmarkRunner
from paper_import import UnsupportedCircuit, load_for_paper, sha256
from walk_planner import TIME_COSTS_US

METHODS = ("H", "SQ", "SQG", "LI", "BROAD", "LEARNED")
DEFAULT_METHODS = ("H", "SQ", "SQG", "LI", "BROAD")
FAMILIES = ("internal", "mqt", "qasmbench", "structured")


def package_versions():
    names = ("bqskit", "dimod", "dwave-samplers", "networkx", "qiskit", "qiskit-qasm3-import")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def git_output(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def cases_from_manifest(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("corpus manifest must be a JSON list")
    ids = set()
    cases = []
    for row in data:
        for key in ("id", "family", "source", "path"):
            if not row.get(key):
                raise ValueError(f"missing {key} in corpus entry")
        if row["id"] in ids or not row["id"].replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"duplicate or unsafe ID: {row['id']}")
        ids.add(row["id"])
        file = (path.parent / row["path"]).resolve()
        digest = sha256(file) if file.is_file() else None
        if row.get("expected_sha256") and row["expected_sha256"] != digest:
            raise ValueError(f"source hash mismatch: {file}")
        cases.append({**row, "absolute_path": str(file), "sha256": digest})
    return cases


def method_options(method, args):
    handler = {"record_events": True, "window_max_nodes": args.window_nodes,
               "lookahead_weight": args.lookahead_weight,
               "max_time_horizon": args.max_horizon,
               "max_bqm_variables": args.max_bqm_variables,
               "solver_options": {"tabu_effort": args.tabu_effort},
               "cost_model": TIME_COSTS_US if args.objective == "time" else None}
    if method == "LI":
        handler["planning_mode"] = "incumbent"
    if method == "LEARNED":
        handler["learned_trigger"] = True
    if method == "BROAD":
        handler["depth_threshold"] = -1
        handler["skip_lower_bound"] = False
    return handler, {"baseline_guard": method == "SQG"}


def run_one(case, method, arch, seed, repeat, args, output):
    started = time.perf_counter()
    record = {"case_id": case["id"], "family": case["family"], "source": case["source"],
              "input_sha256": case["sha256"], "method": method, "architecture": arch,
              "seed": seed, "repeat": repeat, "status": "failed"}
    try:
        circuit, audit = load_for_paper(Path(case["absolute_path"]), verify_unitary=args.verify_unitary)
        record["import_s"] = time.perf_counter() - started
        record["import_audit"] = {k: v for k, v in audit.items() if k != "normalized_qasm"}
        normalized_dir = output / "normalized"
        normalized_dir.mkdir(exist_ok=True)
        if "normalized_qasm" in audit:
            normalized_file = normalized_dir / f"{case['id']}.qasm"
            if not normalized_file.exists():
                normalized_file.write_text(audit["normalized_qasm"], encoding="utf-8")
        handler, pass_options = method_options(method, args)
        runner = BenchmarkRunner(architecture=arch, seed=seed,
                                 kappa_threshold=-1.0 if method == "BROAD" else 0.0,
                                 rho_threshold=-1.0 if method == "BROAD" else 0.0,
                                 handler_options=handler,
                                 pass_options=pass_options)
        metrics = runner.run_baseline(case["id"], circuit) if method == "H" else runner.run_hybrid(case["id"], circuit)
        record["metrics"] = asdict(metrics)
        record["status"] = "success" if metrics.success else "failed"
        if not metrics.success:
            record["error"] = metrics.error_msg
    except (UnsupportedCircuit, FileNotFoundError) as exc:
        record["status"] = "excluded"
        record["error"] = str(exc)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["total_s"] = time.perf_counter() - started
    return record


def worker(args):
    case = json.loads(args.case_json)
    record = run_one(case, args.method, args.arch, args.seed, args.repeat, args, Path(args.output))
    Path(args.record).write_text(json.dumps(record, indent=2), encoding="utf-8")


def main(args):
    corpus = cases_from_manifest(args.corpus)
    if args.limit:
        corpus = corpus[:args.limit]
    if args.output.exists() and not args.resume:
        raise SystemExit(f"Output exists: {args.output}. Choose a new directory or --resume.")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "run_manifest.json"
    config = {"corpus": str(args.corpus.resolve()), "corpus_sha256": sha256(args.corpus),
              "cases": corpus, "methods": args.methods, "architectures": args.architectures,
              "seeds": args.seeds, "repeats": args.repeats, "window_nodes": args.window_nodes,
              "lookahead_weight": args.lookahead_weight, "tabu_effort": args.tabu_effort,
              "max_horizon": args.max_horizon, "max_bqm_variables": args.max_bqm_variables,
              "objective": args.objective, "verify_unitary": args.verify_unitary,
              "timeout_s": args.timeout_s}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["config"] != config:
            raise SystemExit("Resume configuration or source hashes differ from the saved run")
    else:
        manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
                    "git_revision": git_output("rev-parse", "HEAD"),
                    "working_tree_status": git_output("status", "--short"),
                    "python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
                    "packages": package_versions(), "command": sys.argv}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    records_dir = args.output / "records"
    records_dir.mkdir(exist_ok=True)
    for case in corpus:
        for arch in args.architectures:
            for seed in args.seeds:
                for repeat in range(args.repeats):
                    for method in args.methods:
                        name = f"{case['id']}__{arch}__s{seed}__r{repeat}__{method}.json"
                        target = records_dir / name
                        if target.exists():
                            continue
                        command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                                   "--case-json", json.dumps(case), "--method", method, "--arch", arch,
                                   "--seed", str(seed), "--repeat", str(repeat), "--output", str(args.output),
                                   "--record", str(target), "--window-nodes", str(args.window_nodes),
                                   "--lookahead-weight", str(args.lookahead_weight),
                                   "--tabu-effort", str(args.tabu_effort), "--max-horizon", str(args.max_horizon),
                                   "--max-bqm-variables", str(args.max_bqm_variables), "--objective", args.objective]
                        if args.verify_unitary:
                            command.append("--verify-unitary")
                        try:
                            subprocess.run(command, cwd=ROOT, timeout=args.timeout_s, check=True,
                                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                        except subprocess.TimeoutExpired:
                            target.write_text(json.dumps({"case_id": case["id"], "family": case["family"],
                                "method": method, "architecture": arch, "seed": seed, "repeat": repeat,
                                "status": "timeout", "total_s": args.timeout_s}, indent=2), encoding="utf-8")
                        except subprocess.CalledProcessError as exc:
                            target.write_text(json.dumps({"case_id": case["id"], "family": case["family"],
                                "method": method, "architecture": arch, "seed": seed, "repeat": repeat,
                                "status": "failed", "error": exc.stderr[-2000:]}, indent=2), encoding="utf-8")
                        result = json.loads(target.read_text(encoding="utf-8"))
                        print(case["id"], arch, seed, repeat, method, result["status"], flush=True)
    from paper_report import make_report
    make_report(args.output)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    parser.add_argument("--architectures", nargs="+", choices=["linear", "junction_grid", "grid", "grid_dense"], default=["junction_grid"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-unitary", action="store_true")
    parser.add_argument("--window-nodes", type=int, default=16)
    parser.add_argument("--lookahead-weight", type=float, default=0.5)
    parser.add_argument("--tabu-effort", type=int, default=4000)
    parser.add_argument("--max-horizon", type=int, default=24)
    parser.add_argument("--max-bqm-variables", type=int, default=3000)
    parser.add_argument("--objective", choices=["ops", "time"], default="ops")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case-json")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--arch")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--record")
    args = parser.parse_args()
    if args.worker:
        if not all([args.case_json, args.method, args.arch, args.record, args.output]):
            parser.error("incomplete worker arguments")
    elif not args.corpus or not args.output:
        parser.error("--corpus and --output are required")
    if args.repeats < 1 or args.timeout_s <= 0 or args.window_nodes < 2 or args.tabu_effort <= 0:
        parser.error("invalid run budget")
    return args


if __name__ == "__main__":
    options = parse_args()
    worker(options) if options.worker else main(options)

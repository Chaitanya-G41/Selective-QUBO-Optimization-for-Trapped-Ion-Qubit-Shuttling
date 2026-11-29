"""Paired routing experiments for the paper.

Each job = (corpus, circuit, architecture, method, seed, repeat). Results are
appended as JSON lines so interrupted runs resume. Routing CPU time is the
worker's process CPU time around the routing call (import excluded).

    python harness.py main      # test corpora x 4 architectures x 5 methods
    python harness.py ablation  # development split, interleaved variants
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora import PAPER, REPO, load_corpus  # noqa: E402

RESULTS = PAPER / "experiments" / "results"
ARCHS = ["linear", "junction_grid", "grid", "grid_dense"]

# method -> (qubo routing?, handler options, pass options, incumbent-only patch)
BASE_Q = {"planning_mode": "qubo"}
METHODS = {
    "H":   None,
    "SQ":  ({"planning_mode": "qubo"}, {"baseline_guard": False}, False),
    "SQG": ({"planning_mode": "qubo"}, {"baseline_guard": True}, False),
    "LI":  ({"planning_mode": "incumbent"}, {"baseline_guard": False}, False),
    "LIG": ({"planning_mode": "incumbent"}, {"baseline_guard": True}, False),
}
# Ablations: every variant is raw (unguarded) unless it says otherwise, so the
# factor effect is not masked by route selection.
ABLATIONS = {
    "default":         ({}, {"baseline_guard": False}, False),
    "effort_200":      ({"solver_options": {"tabu_effort": 200}}, {"baseline_guard": False}, False),
    "effort_16000":    ({"solver_options": {"tabu_effort": 16000}}, {"baseline_guard": False}, False),
    "window_8":        ({"window_max_nodes": 8}, {"baseline_guard": False}, False),
    "window_24":       ({"window_max_nodes": 24}, {"baseline_guard": False}, False),
    "lookahead_0":     ({"lookahead_weight": 0.0}, {"baseline_guard": False}, False),
    "lookahead_1":     ({"lookahead_weight": 1.0}, {"baseline_guard": False}, False),
    "learned_trigger": ({"learned_trigger": True}, {"baseline_guard": False}, False),
    "objective_time":  ({"cost_model": "TIME"}, {"baseline_guard": False}, False),
    "no_search":       ({}, {"baseline_guard": False}, True),
    "incumbent":       ({"planning_mode": "incumbent"}, {"baseline_guard": False}, False),
    "guard":           ({}, {"baseline_guard": True}, False),
    "incumbent_guard": ({"planning_mode": "incumbent"}, {"baseline_guard": True}, False),
}

_CACHE: dict = {}


def _circuit(corpus: str, name: str):
    if corpus not in _CACHE:
        _CACHE[corpus] = load_corpus(corpus)
    return _CACHE[corpus][name]


def run_job(job: dict) -> dict:
    import logging
    logging.disable(logging.WARNING)
    from benchmark_runner import BenchmarkRunner
    from walk_planner import TIME_COSTS_US
    spec = job["spec"]
    circuit = _circuit(job["corpus"], job["circuit"])
    patcher = None
    # Optional evaluation cost model for movement duration (sensitivity runs).
    import shaw_routing_pass
    eval_costs = None
    if isinstance(spec, tuple) and spec and spec[0] == "BASELINE":
        eval_costs, spec = spec[1], None
    elif spec is not None and isinstance(spec[0].get("cost_model"), dict):
        eval_costs = spec[0]["cost_model"]
    shaw_routing_pass.TIME_COSTS_US = eval_costs or TIME_COSTS_US
    if spec is None:
        runner = BenchmarkRunner(architecture=job["arch"], seed=job["seed"])
        hybrid = False
    else:
        handler, pass_opts, no_search = spec
        handler = dict(handler)
        if handler.get("cost_model") == "TIME":
            handler["cost_model"] = TIME_COSTS_US
        runner = BenchmarkRunner(architecture=job["arch"], seed=job["seed"],
                                 handler_options=handler, pass_options=pass_opts)
        hybrid = True
        if no_search:
            from unittest.mock import patch
            from qubo_solver import QUBOSolver, QUBOSolution

            def incumbent(self, problem, initial_state=None):
                sample = problem.complete(initial_state or {})
                return QUBOSolution([sample], [float(problem.bqm.energy(sample))], "incumbent_only", 0., problem)
            patcher = patch.object(QUBOSolver, "solve", incumbent)
            patcher.start()
    cpu0, wall0 = time.process_time(), time.perf_counter()
    try:
        m = runner._route(job["circuit"], circuit, hybrid=hybrid)
    finally:
        cpu = time.process_time() - cpu0
        wall = time.perf_counter() - wall0
        if patcher:
            patcher.stop()
    rec = {k: job[k] for k in ("corpus", "circuit", "arch", "method", "seed", "repeat")}
    rec.update(ops=m.total_ops, shuttles=m.total_shuttle_ops, swaps=m.swap_count,
               duration_us=m.movement_time_us, depth=m.depth, cpu_s=cpu, wall_s=wall,
               success=m.success, error=m.error_msg[:200], qubits=m.num_qudits,
               gates=m.num_gates_original, triggers=m.qubo_triggers, accepted=m.qubo_accepted,
               qubo_solved=m.qubo_solved, incumbent_plans=m.incumbent_plans,
               build_s=m.qubo_build_time_s, solve_s=m.qubo_solve_time_s,
               decode_s=m.qubo_decode_time_s, selected=m.selected_route)
    return rec


def key(r: dict) -> tuple:
    return (r["corpus"], r["circuit"], r["arch"], r["method"], r["seed"], r["repeat"])


def build_jobs(corpora, methods: dict, seeds, timing_repeats: int, archs=ARCHS) -> list:
    jobs = []
    for corpus in corpora:
        for name in load_corpus(corpus):
            for arch in archs:
                for method, spec in methods.items():
                    seed_list = [0] if spec is None else seeds
                    for seed in seed_list:
                        reps = timing_repeats if seed == 0 else 1
                        for rep in range(reps):
                            jobs.append(dict(corpus=corpus, circuit=name, arch=arch, method=method,
                                             seed=seed, repeat=rep, spec=spec))
    return jobs


def execute(jobs: list, out: Path, workers: int) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(key(json.loads(line)))
    todo = [j for j in jobs if key(j) not in done]
    random.Random(2026).shuffle(todo)  # interleave methods so machine drift is shared
    print(f"{len(jobs)} jobs, {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as fh:
        futures = {pool.submit(run_job, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            j = futures[fut]
            try:
                rec = fut.result()
            except Exception as exc:  # record crashes as failures
                rec = {k: j[k] for k in ("corpus", "circuit", "arch", "method", "seed", "repeat")}
                rec.update(success=False, error=f"crash: {exc!r}"[:200])
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if i % 200 == 0:
                print(f"{i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


def manifest(name: str, extra: dict) -> None:
    import importlib.metadata
    import platform
    import subprocess
    info = {
        "repo_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "repo_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "src", "qccd"], cwd=REPO, text=True).strip()),
        "python": platform.python_version(), "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(),
        "packages": {p: importlib.metadata.version(p) for p in ["bqskit", "dimod", "dwave-samplers", "networkx", "numpy", "scipy"]},
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), **extra,
    }
    (RESULTS / f"{name}_manifest.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    what = sys.argv[1]
    workers = int(os.environ.get("WORKERS", "10"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    if what == "main":
        corpora = sys.argv[2:] or ["internal", "families", "qasmbench", "mqt"]
        jobs = build_jobs(corpora, METHODS, seeds=[0, 1, 2], timing_repeats=3)
        manifest("main", {"corpora": corpora, "methods": list(METHODS), "seeds": [0, 1, 2],
                          "timing_repeats_seed0": 3, "workers": workers})
        execute(jobs, RESULTS / "main.jsonl", workers)
    elif what == "ablation":
        methods = {"H": None, **ABLATIONS}
        jobs = build_jobs(["families_dev"], methods, seeds=[0, 1, 2], timing_repeats=3)
        manifest("ablation", {"corpora": ["families_dev"], "variants": list(methods), "seeds": [0, 1, 2],
                              "timing_repeats_seed0": 3, "workers": workers})
        execute(jobs, RESULTS / "ablation.jsonl", workers)
    elif what == "smoke":
        jobs = [j for j in build_jobs(sys.argv[2:], METHODS, seeds=[0], timing_repeats=1)]
        random.Random(1).shuffle(jobs)
        execute(jobs[:int(os.environ.get("N", "60"))], RESULTS / "smoke.jsonl", workers)

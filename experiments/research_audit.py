"""Reproducible research probes; leaves production code and prior CSVs untouched.

Run: .venv/Scripts/python.exe experiments/research_audit.py
These are screening experiments, not a statistically representative benchmark.
"""
from __future__ import annotations

import asyncio
import cProfile
import csv
import importlib.metadata
import io
import json
import math
import platform
import pstats
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import networkx as nx
from bqskit.ir.circuit import Circuit
from bqskit.ir.gates import CNOTGate, HGate, RXGate, RYGate, RZGate
from benchmark_runner import BenchmarkRunner, load_qasm_circuit
from congestion_handler import CongestionHandler
from position_graph import Placement, PositionGraph, build_linear_qccd
from qubo_formulator import QUBOFormulator
from qubo_solver import QUBOSolver
from solution_decoder import SolutionDecoder
from walk_planner import plan_walk

OUT = ROOT / "experiments" / "results" / "research_audit"


def circuit_for(family, n):
    c = Circuit(n)
    cx = lambda a, b: c.append_gate(CNOTGate(), (a, b))
    if family == "ghz_chain":
        c.append_gate(HGate(), (0,))
        for i in range(n - 1):
            cx(i, i + 1)
    elif family == "qft":
        # Controlled phase via RZ/CX, up to global phase; no output reversal.
        for a in range(n):
            c.append_gate(HGate(), (a,))
            for b in range(a + 1, n):
                theta = math.pi / 2 ** (b - a)
                c.append_gate(RZGate(), (a,), [theta / 2])
                cx(a, b)
                c.append_gate(RZGate(), (b,), [-theta / 2])
                cx(a, b)
                c.append_gate(RZGate(), (b,), [theta / 2])
    elif family.startswith("qaoa"):
        graph = nx.cycle_graph(n) if family == "qaoa_ring" else nx.random_regular_graph(3, n, seed=17)
        for i in range(n):
            c.append_gate(HGate(), (i,))
        for layer in range(3):
            for a, b in sorted(graph.edges()):
                cx(a, b)
                c.append_gate(RZGate(), (b,), [0.37 + layer * 0.1])
                cx(a, b)
            for i in range(n):
                c.append_gate(RXGate(), (i,), [0.23])
    elif family == "vqe_brickwork":
        for layer in range(6):
            for i in range(n):
                c.append_gate(RYGate(), (i,), [0.11 * (i + 1)])
            for a in range(layer % 2, n - 1, 2):
                cx(a, a + 1)
    elif family == "parity_check_proxy":
        # Repeated bipartite interaction kernel only: NO measurement/reset/QEC claims.
        half = n // 2
        for _ in range(3):
            for offset in range(3):
                for a in range(half):
                    cx((a + offset) % half, half + a)
    else:
        raise ValueError(family)
    return c


def saved_results():
    summary = {}
    for path in sorted((ROOT / "experiments/results").glob("comparison*.csv")):
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        valid = [r for r in rows if r["baseline_success"] == r["hybrid_success"] == "True"]
        def ops(r, mode):
            return int(r[mode + "_total_shuttle_ops"]) + int(r[mode + "_swap_count"])
        b = sum(ops(r, "baseline") for r in valid)
        h = sum(ops(r, "hybrid") for r in valid)
        summary[path.name] = dict(rows=len(rows), valid=len(valid), baseline_ops=b, hybrid_ops=h,
            better=sum(ops(r, "hybrid") < ops(r, "baseline") for r in valid),
            worse=sum(ops(r, "hybrid") > ops(r, "baseline") for r in valid),
            baseline_seconds=sum(float(r["baseline_compile_time_s"]) for r in valid),
            hybrid_seconds=sum(float(r["hybrid_compile_time_s"]) for r in valid))
    return summary


def micro_probes():
    pg = PositionGraph()
    pg.add_trap("t", 5)
    # Use a path graph of occupied nodes to expose recursion depth > 1.
    pg.graph.remove_edges_from(list(pg.graph.edges))
    for i in range(4):
        pg.connect(f"t:{i}", f"t:{i+1}", "swap")
    pl = Placement(pg)
    for i in range(5):
        pl.place(i, f"t:{i}")
    depth = CongestionHandler()._compute_blockage_depth(["t:0"], pl, pg)
    pg = build_linear_qccd(2, 2)
    pl = Placement(pg)
    pl.place(0, "t0:1")
    pl.place(1, "seg0")
    actions = plan_walk(pg, pl, ["t0:1", "seg0", "t1:0"], 0)
    return {"occupied_chain_depth_expected_capped": 3, "occupied_chain_depth_actual": depth,
            "transport_blocked_greedy_actions": actions}


def profile_one(arch, name):
    c = load_qasm_circuit(ROOT / "tests" / name)
    stages = Counter()
    windows = []
    originals = []
    def wrap(cls, method, label):
        old = getattr(cls, method)
        originals.append((cls, method, old))
        def timed(self, *args, **kwargs):
            start = time.perf_counter()
            result = old(self, *args, **kwargs)
            stages[label] += time.perf_counter() - start
            stages[label + "_calls"] += 1
            if label == "build":
                groups = Counter((ion, t) for ion, _, t in result.var_map)
                windows.append(dict(variables=len(result.bqm), auxiliaries=result.num_aux_variables,
                    couplings=len(result.bqm.quadratic), horizon=result.time_horizon,
                    singleton_groups=sum(v == 1 for v in groups.values())))
            return result
        setattr(cls, method, timed)
    wrap(QUBOFormulator, "build", "build")
    wrap(QUBOSolver, "solve", "solve")
    wrap(SolutionDecoder, "valid_plans", "decode")
    profiler = cProfile.Profile()
    try:
        profiler.enable()
        metrics = BenchmarkRunner(architecture=arch).run_hybrid(name, c)
        profiler.disable()
    finally:
        for cls, method, old in originals:
            setattr(cls, method, old)
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(35)
    (OUT / f"profile_{arch}.txt").write_text(stream.getvalue(), encoding="utf-8")
    return dict(name=name, arch=arch, compile_time_s=metrics.compile_time_s,
                stages=dict(stages), windows=windows, success=metrics.success)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = dict(python=sys.version, platform=platform.platform(),
        packages={n: importlib.metadata.version(n) for n in
                  ["bqskit", "dimod", "dwave-samplers", "networkx", "scipy"]},
        saved_results=saved_results(), probes=micro_probes())
    (OUT / "audit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    families = ["ghz_chain", "qft", "qaoa_ring", "qaoa_cubic", "vqe_brickwork", "parity_check_proxy"]
    for arch in ["linear", "junction_grid"]:
        for family in families:
            for n in [8, 12]:
                c = circuit_for(family, n)
                baseline = BenchmarkRunner(architecture=arch).run_baseline(family, c)
                for seed in [0, 1, 2]:
                    for fast in [False, True]:
                        hybrid = BenchmarkRunner(architecture=arch, seed=seed,
                            handler_options={"learned_trigger": fast}).run_hybrid(family, c)
                        rows.append(dict(arch=arch, family=family, n=n, seed=seed, fast=fast,
                            gates=c.num_operations, baseline_ops=baseline.total_ops,
                            hybrid_ops=hybrid.total_ops, baseline_s=baseline.compile_time_s,
                            hybrid_s=hybrid.compile_time_s, accepted=hybrid.qubo_accepted,
                            success=baseline.success and hybrid.success))
                print(arch, family, n, "complete", flush=True)
                with (OUT / "circuit_screen.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    profiles = [profile_one(a, "184_random_17q.qasm") for a in ["linear", "junction_grid"]]
    (OUT / "profiles.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")
    print("Research audit complete:", OUT, flush=True)


if __name__ == "__main__":
    main()

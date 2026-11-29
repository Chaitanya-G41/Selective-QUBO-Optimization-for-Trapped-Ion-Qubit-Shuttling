"""Isolated latency probes; monkeypatches are restored, production files unchanged."""
import csv
import json
import random
import statistics
import time
from collections import defaultdict
from dataclasses import replace

from research_audit import OUT, ROOT
from benchmark_runner import BenchmarkRunner, load_qasm_circuit
from position_graph import PositionGraph
from qubo_solver import QUBOSolver
from solution_decoder import SolutionDecoder


def cache_probe():
    original = PositionGraph.shortest_path
    def cached(self, a, b):
        cache = self.__dict__.setdefault("_research_paths", {})
        if (a, b) not in cache:
            cache[a, b] = tuple(original(self, a, b))
        return list(cache[a, b])
    rows = []
    for arch in ["linear", "junction_grid"]:
        for name in ["019_chain_18q.qasm", "184_random_17q.qasm"]:
            circuit = load_qasm_circuit(ROOT / "tests" / name)
            # Alternate ordering across repeats, time the whole hybrid routing call.
            for repeat in range(3):
                for use_cache in ([False, True] if repeat % 2 == 0 else [True, False]):
                    PositionGraph.shortest_path = cached if use_cache else original
                    try:
                        m = BenchmarkRunner(architecture=arch).run_hybrid(name, circuit)
                    finally:
                        PositionGraph.shortest_path = original
                    rows.append(dict(arch=arch, name=name, repeat=repeat, cache=use_cache,
                                     seconds=m.compile_time_s, ops=m.total_ops, success=m.success))
            print("cache", arch, name, flush=True)
    return rows


def singleton_probe():
    original = QUBOSolver.solve
    captured = []
    def capture(self, problem, initial_state=None):
        captured.append((problem, initial_state, self.seed))
        return original(self, problem, initial_state)
    QUBOSolver.solve = capture
    try:
        BenchmarkRunner(architecture="junction_grid").run_hybrid(
            "probe", load_qasm_circuit(ROOT / "tests/184_random_17q.qasm"))
    finally:
        QUBOSolver.solve = original
    rows = []
    rng = random.Random(0)
    for problem, initial, seed in captured:
        groups = defaultdict(list)
        for (ion, pos, t), label in problem.var_map.items():
            groups[ion, t].append(label)
        fixed = {labels[0]: 1 for labels in groups.values() if len(labels) == 1}
        reduced = problem.bqm.copy()
        reduced.fix_variables(fixed)
        # Identity holds for EVERY assignment to remaining variables, not only valid plans.
        for _ in range(10):
            sample = {v: rng.randrange(2) for v in reduced.variables}
            assert abs(reduced.energy(sample) - problem.bqm.energy({**sample, **fixed})) < 1e-6
        results = {}
        for mode, p, state in [("full", problem, initial),
                ("fixed", replace(problem, bqm=reduced),
                 {v: initial.get(v, 0) for v in reduced.variables})]:
            start = time.perf_counter()
            solution = QUBOSolver(seed=seed).solve(p, state)
            elapsed = time.perf_counter() - start
            if mode == "fixed":
                solution.samples = [{**s, **fixed} for s in solution.samples]
                solution.problem = problem
            plans = SolutionDecoder().valid_plans(solution)
            results[mode] = dict(seconds=elapsed, energy=solution.energy,
                best_ops=min((p.cost for p in plans), default=None), valid=bool(plans))
        rows.append(dict(variables=len(problem.bqm), fixed=len(fixed),
                         remaining=len(reduced), results=results))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"cache": cache_probe(), "singletons": singleton_probe()}
    (OUT / "ablations.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Ablations complete", flush=True)

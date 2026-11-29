"""Exact-solver study of the local QUBO windows.

Routes circuits with raw selective QUBO (seed 0), captures every QUBO that is
actually solved, and for a bounded, evenly spaced sample per routing run
compares three solutions of the SAME model:
  warm   the greedy-walk warm start (what the no-search control returns)
  tabu   the router's chosen sample (tabu search, or exhaustive if <= 16 vars)
  exact  a proven optimum of the BQM (MILP linearisation, SciPy/HiGHS)
in BQM energy and in decoded plan cost (physical operations). This separates
formulation limits (exact plan no better than warm) from search limits (tabu
misses a better optimum).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from corpora import REPO, load_corpus  # noqa: E402
from harness import ARCHS, RESULTS  # noqa: E402

PER_RUN = int(os.environ.get("PER_RUN", "10"))
TIME_LIMIT = float(os.environ.get("TIME_LIMIT", "10"))
MAX_EXACT = int(os.environ.get("MAX_EXACT", "400"))
MAX_QUBITS = int(os.environ.get("MAX_QUBITS", "8"))


def study(job):
    import logging
    logging.disable(logging.WARNING)
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix
    import congestion_handler as ch

    def exact_minimum(bqm, time_limit):
        """MILP linearisation of a binary BQM (as in the repo's optimality_gap.py),
        also returning the solver's proven lower bound on the energy."""
        labels = list(bqm.variables)
        index = {v: i for i, v in enumerate(labels)}
        quad = list(bqm.quadratic.items())
        n, m = len(labels), len(quad)
        c = np.zeros(n + m)
        for v, bias in bqm.linear.items():
            c[index[v]] = bias
        rows_ = lil_matrix((2 * m, n + m))
        lo, hi, r = [], [], 0
        for k, ((u, v), bias) in enumerate(quad):
            i, j, y = index[u], index[v], n + k
            c[y] = bias
            if bias > 0:
                rows_[r, y], rows_[r, i], rows_[r, j] = 1, -1, -1
                lo.append(-1); hi.append(np.inf); r += 1
            else:
                rows_[r, y], rows_[r, i] = 1, -1
                lo.append(-np.inf); hi.append(0)
                rows_[r + 1, y], rows_[r + 1, j] = 1, -1
                lo.append(-np.inf); hi.append(0); r += 2
        res = milp(c, constraints=LinearConstraint(rows_[:r].tocsr(), lo, hi),
                   integrality=np.r_[np.ones(n), np.zeros(m)], bounds=Bounds(0, 1),
                   options={"time_limit": time_limit})
        bound = getattr(res, "mip_dual_bound", None)
        bound = None if bound is None or not np.isfinite(bound) else float(bound + bqm.offset)
        if res.x is None:
            return None, None, False, bound
        sample = {v: int(round(res.x[index[v]])) for v in labels}
        return sample, bqm.energy(sample), res.status == 0, bound
    from benchmark_runner import BenchmarkRunner
    from solution_decoder import InvalidSample, SolutionDecoder

    corpus, name, arch = job
    circuit = load_corpus(corpus)[name]
    captured = []
    original = ch.QUBOSolver.solve

    def capture(self, problem, initial_state=None):
        sol = original(self, problem, initial_state)
        captured.append((sol, problem.complete(initial_state or {})))
        return sol
    ch.QUBOSolver.solve = capture
    try:
        BenchmarkRunner(architecture=arch, seed=0, pass_options={"baseline_guard": False})._route(name, circuit, hybrid=True)
    finally:
        ch.QUBOSolver.solve = original
    dec = SolutionDecoder()
    idx = sorted({round(i * (len(captured) - 1) / max(PER_RUN - 1, 1)) for i in range(PER_RUN)}) if captured else []
    rows = []

    def plan_cost(sample, problem):
        try:
            return dec.to_plan(sample, problem).cost
        except InvalidSample:
            return None
    for i in idx:
        sol, warm = captured[i]
        p = sol.problem
        best_plan, _ = dec.best_plan(sol)
        t0 = time.perf_counter()
        nv = len(p.bqm.variables)
        ex, ex_e, proven, bound = exact_minimum(p.bqm, TIME_LIMIT) if nv <= MAX_EXACT else (None, None, False, None)
        rows.append(dict(
            corpus=corpus, circuit=name, arch=arch, window=i, n_windows=len(captured),
            nvars=len(p.bqm.variables), solver=sol.solver_used,
            warm_e=float(p.bqm.energy(warm)), best_e=float(sol.energies[0]),
            tabu_moved=sol.samples[0] != warm,
            exact_e=None if ex is None else float(ex_e), proven=bool(proven), lower_bound=bound,
            milp_s=time.perf_counter() - t0,
            warm_cost=plan_cost(warm, p), chosen_cost=None if best_plan is None else best_plan.cost,
            exact_cost=None if ex is None else plan_cost(ex, p)))
    return rows


def main():
    jobs = []
    for corpus in ["families_dev", "mqt", "qasmbench"]:
        for name, c in load_corpus(corpus).items():
            if c.num_qudits <= MAX_QUBITS:
                jobs += [(corpus, name, a) for a in ARCHS]
    out = RESULTS / "windows.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["corpus"], r["circuit"], r["arch"]))
    todo = [j for j in jobs if j not in done]
    print(len(jobs), "runs,", len(todo), "to do", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as pool, out.open("a") as fh:
        futs = {pool.submit(study, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                rows = f.result()
            except Exception as exc:
                print("FAIL", futs[f], repr(exc)[:200], flush=True)
                continue
            if not rows:  # record runs with no solved QUBO
                c, n, a = futs[f]
                rows = [dict(corpus=c, circuit=n, arch=a, window=None)]
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fh.flush()
            if k % 50 == 0:
                print(k, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

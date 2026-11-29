# Paper evaluation workflow

For the complete final-run command sequence and combined PDF, follow [FINAL_BENCHMARK_RUNBOOK.md](FINAL_BENCHMARK_RUNBOOK.md).

This workflow implements the experiment protocol in `plan.md`. It does not claim that a paper comparison has already been completed. Every run gets a unique directory and keeps failures, exclusions and timeouts. None of these commands pushes to Git.

## What is implemented and verified

- `experiments/paper_benchmark.py`: isolated per-circuit/method executions with wall-clock timeout, resumable records, frozen manifest and matched methods H, SQ, SQG, LI, BROAD and LEARNED.
- `experiments/paper_import.py`: QASM 2/3 import, terminal-measurement removal, barrier removal, rejection of dynamic circuits, conversion to a common `u3`/`cx` gate basis and optional small-circuit unitary check. It records the SHA-256 of original and normalized inputs. The unitary check covers Qiskit basis conversion; routed-circuit semantic tests remain separate.
- `experiments/paper_report.py` and `paper_plots.py`: paired summaries, failure counts, circuit-level bootstrap intervals and quality versus CPU compile-time scatter plot.
- `experiments/paper_ablations.py`: predeclared single-factor variants for trigger, lookahead, window size, solver effort, objective, guard and local incumbent.
- `experiments/make_paper_corpus.py`, `generate_mqt_corpus.py`, `add_external_corpus.py`, `split_paper_corpus.py`, `paper_import_audit.py`: corpus preparation, source hashes, independent suite import audit and development/test split.

The broad trigger invokes QUBO on blocked paths even when the greedy lower bound says no improvement is possible. It retains the same acceptance threshold as SQ. It is a local-window control, not a whole-circuit QUBO.

## Setup and corpus freeze (PowerShell)

Run from the repository root in the project `.venv`:

```powershell
.venv\Scripts\python.exe -m pip install -e '.[paper]'
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe experiments/make_paper_corpus.py --output experiments/results/paper_corpus_internal.json --limit 200
.venv\Scripts\python.exe experiments/generate_mqt_corpus.py --directory experiments/external/mqt_2_2_3 --manifest experiments/results/paper_mqt_manifest.json
.venv\Scripts\python.exe experiments/paper_import_audit.py --corpus experiments/results/paper_mqt_manifest.json --output experiments/results/paper_mqt_audit.json --verify-unitary
```

MQT Bench 2.2.3 is used because this project currently runs Python 3.10; newer MQT Bench releases require Python 3.11 or later. The generator uses target-independent circuits on a common `u3`/`cx` basis with no architecture mapping. It currently produces 18 QFT, QAOA, Grover, graph-state, GHZ and adder circuits at 4, 6 and 8 qubits. Generation failures are recorded in `experiments/external/mqt_2_2_3/generation_failures.json`.

For QASMBench, obtain a pinned official snapshot, then freeze and audit it:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/pnnl/QASMBench.git experiments/external/qasmbench
git -C experiments/external/qasmbench sparse-checkout set small medium
git -C experiments/external/qasmbench rev-parse HEAD
.venv\Scripts\python.exe experiments/add_external_corpus.py --directory experiments/external/qasmbench/small --source qasmbench --revision <paste-the-commit-hash> --output experiments/results/paper_qasmbench_small.json
.venv\Scripts\python.exe experiments/paper_import_audit.py --corpus experiments/results/paper_qasmbench_small.json --output experiments/results/paper_qasmbench_small_audit.json --verify-unitary
```

For the pinned QASMBench commit `357b942396d5c2b7cbc1c229c585a6ef5ccaebac`, the small directory contained 85 QASM files. In this environment 29 imported and 56 were excluded with reasons in the audit JSON. Do not silently drop the excluded cases or select only winners. In particular, many pre-transpiled files use undeclared `sx` in their OpenQASM 2 text; other files include mid-circuit measurement or reset. Paper tables should show attempted, supported and excluded counts.

## Manual verification before a long run

1. Inspect `experiments/results/paper_mqt_manifest.json` and the import audit. Check source, level, width, family, SHA-256 and any exclusion reason.
2. Run one imported circuit through the paper harness and inspect raw records:

```powershell
.venv\Scripts\python.exe experiments/paper_benchmark.py --corpus experiments/results/paper_mqt_manifest.json --output experiments/results/paper_runs/mqt_smoke_01 --methods H SQ SQG LI BROAD --architectures junction_grid --seeds 0 --repeats 1 --timeout-s 120 --limit 1 --verify-unitary
Get-Content experiments/results/paper_runs/mqt_smoke_01/summary.md
Get-Content experiments/results/paper_runs/mqt_smoke_01/run_manifest.json
.venv\Scripts\python.exe experiments/paper_plots.py experiments/results/paper_runs/mqt_smoke_01
```

3. Check that the five records reference the same `case_id`, `input_sha256`, architecture and seed. Confirm SQ's `selected_route` is `hybrid`, while SQG may select `baseline`. Compare `qubo_solved`, `qubo_windows`, `window_improved`, `compile_time_s` and `total_s` in the JSON. `total_s` includes import and routing inside the worker, while `compile_time_s` is the routing call only.
4. Check `runs.csv` and `summary.json` against the raw records. Any failure or timeout must appear in `status_counts`. Plot only paired successful records, with the denominator stated.
5. Run a second smoke from QASMBench with `--limit 1`, then inspect its import audit and normalized QASM in the run directory.

Each distinct run needs a fresh `--output` directory. If a run is interrupted, rerun with the exact same arguments plus `--resume`; the harness verifies corpus and parameter hashes and skips completed records. Results from the old `src/benchmark_runner.py` remain untouched.

## Development and held-out test runs

Predeclare splits and tune only on `dev`:

```powershell
.venv\Scripts\python.exe experiments/split_paper_corpus.py --corpus experiments/results/paper_mqt_manifest.json --out-prefix experiments/results/paper_mqt --seed 17
.venv\Scripts\python.exe experiments/paper_ablations.py --corpus experiments/results/paper_mqt_dev.json --output experiments/results/paper_ablations/mqt_dev_01 --factor effort --architectures linear junction_grid --seeds 0 1 2 --timeout-s 120
.venv\Scripts\python.exe experiments/paper_ablations.py --corpus experiments/results/paper_mqt_dev.json --output experiments/results/paper_ablations/mqt_dev_01 --factor lookahead --architectures linear junction_grid --seeds 0 1 2 --timeout-s 120
.venv\Scripts\python.exe experiments/paper_benchmark.py --corpus experiments/results/paper_mqt_test.json --output experiments/results/paper_runs/mqt_test_01 --methods H SQ SQG LI BROAD --architectures linear junction_grid --seeds 0 1 2 --timeout-s 120 --verify-unitary
```

Run the remaining factors (`trigger`, `window`, `objective`, `guard`, `solver`) similarly. The `LEARNED` trigger reflects a rule learned earlier from the internal suite; do not claim an independent held-out learned-trigger result on that same suite. Freeze thresholds and budgets after development, then execute the held-out MQT and QASMBench runs without further tuning. Add `--repeats 3` for timing stability if the machine is otherwise idle. Do not pool repeated seeds as independent circuits for uncertainty intervals.

One 2-circuit, 5-method junction-grid smoke took about 29 seconds on this machine, including Python process startup. A 200-circuit Ã— 5-method Ã— 3-seed run has 3,000 method executions and can take hours; monitor after a small pilot and use the timeout cap. The 120-second cap is per method execution, not a total run limit.

## External compiler comparison gate

No matched external-compiler result is claimed yet. SHAW/SHAPER is the closest conceptual baseline, but the [published paper](https://arxiv.org/abs/2501.12470) still has a placeholder for its source code; do not label this repository's SHAW-style route as the authors' implementation. [MQT IonShuttler](https://github.com/munich-quantum-toolkit/ionshuttler) and [Muzzle the Shuttle](https://github.com/ashsaki/MTS-QCCD-Compiler) have code, but use different device/movement abstractions. Before any numerical table, fill in and review the following matrix for the chosen external compiler:

| Compatibility item | QubRoute setting | External setting | Match or adaptation |
| --- | --- | --- | --- |
| Trap topology/capacity | State exact architecture and capacity | To inspect | To decide |
| Initial placement | One home ion per trap except grid_dense | To inspect | To decide |
| Elementary movements | Individual legal hops and in-trap swaps | To inspect | To decide |
| Processing zones | Gates when partners share a trap | To inspect | To decide |
| Gate order/scheduling | Dependency-aware routing | To inspect | To decide |
| Cost objective | Moves+swaps or modelled duration | To inspect | To decide |
| Output trace evaluator | `movement_trace` | To inspect | To decide |

Only use a shared circuit and operation evaluator if all relevant rows can be aligned. Otherwise present a qualitative prior-work comparison and explain why operation counts have different units. Do not copy percentages from an external paper into a side-by-side performance table.

## Research log for future paper work

For every run, keep its directory intact. Add a dated line to `docs/experiments/PAPER_RUN_LOG.md` with: run ID, purpose, corpus manifest and hash, git revision, dirty-tree state, command, machine, runtime, attempted/success/excluded/failed/timeout counts, key observed effects, and any decision made from the result. The immutable `run_manifest.json`, per-run `records/*.json`, `runs.csv`, `summary.json`, `summary.md`, `normalized/*.qasm` and regenerated plots are the evidence behind that line. Keep unfavorable runs and superseded runs; use a new ID for corrections.

Paper claims should distinguish CPU compilation time from modelled shuttling duration. The guarded method's no-regression guarantee is a portfolio property, not direct evidence that QUBO itself always improves a route.


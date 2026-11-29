# Paper experiments: reproduction guide

All scripts run with the router repository's Python environment
(`Selective-QUBO-Optimization-for-Trapped-Ion-Qubit-Shuttling/.venv`, Python 3.10,
router revision `94f1a73`). Paths below are relative to this folder.

## 1. Corpora
| Step | Command | Output |
|---|---|---|
| QASMBench small + medium (source commit in `../benchmarks/qasmbench/SOURCE_COMMIT.txt`) | downloaded with `gh api` from `pnnl/QASMBench` | `../benchmarks/qasmbench/` |
| MQT Bench export (separate venv with `mqt.bench==2.4.0`) | `python export_mqt.py` | `../benchmarks/mqt/` + `_export_log.json` |
| Normalization + eligibility audit | `python corpora.py qasmbench mqt` | `normalized/<corpus>/*.qasm`, `_audit.json` |

Synthetic-200 and the structured / development families come from the router repository.

## 2. Experiments
| Experiment | Command | Records |
|---|---|---|
| Main grid (29,440 runs) | `python harness.py main` | `results/main.jsonl`, `results/main_manifest.json` |
| Ablations (3,264 runs) | `python harness.py ablation` | `results/ablation.jsonl` |
| Unitary checks (819) | `python verify_unitaries.py` | `results/unitaries.json` |
| Legality audit (6,400 routes) | `python audit.py` | `results/audit.jsonl`, `results/audit_fault_injection.json` |
| Exact-solver window study | `PER_RUN=5 TIME_LIMIT=15 MAX_EXACT=400 MAX_QUBITS=8 python window_study.py` | `results/windows.jsonl` |
| Cost sensitivity | `python sensitivity.py` | `results/sensitivity.jsonl` |

All runners resume from existing records. `WORKERS` sets the number of processes (default 10).

## 3. Tables and figures
```
python analyze.py            # main tables, family table, figures 3-5
python analyze.py ablation   # ablation table, figure 6
python analyze.py equiv      # SQG vs LIG equivalence (TOST, +-1 pp)
python analyze_extra.py      # audit, window study, cost sensitivity
```
Figures are written to `../figures/`. Text outputs are in `results/analysis_*.txt`.

## Note on raw QASMBench files
The raw QASMBench downloads are not included in this repository (too large). `normalized/` already
contains the processed circuits, so the corpora load without them. To re-run normalization
(`corpora.prepare_external`), re-download QASMBench at the commit recorded in
`../benchmarks/qasmbench/SOURCE_COMMIT.txt` into `../benchmarks/qasmbench/`.

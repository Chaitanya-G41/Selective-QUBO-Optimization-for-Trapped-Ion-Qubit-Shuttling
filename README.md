# QubRoute: Selective QUBO Routing for Trapped Ion Circuits

QubRoute compiles quantum circuits for trapped ion architectures. It routes ions with a heuristic and applies a local Quadratic Unconstrained Binary Optimization (QUBO) model when congestion makes a route worth reconsidering. The guarded method compiles both routes and selects the cheaper completed route under the configured objective.

The project includes a BQSKit routing pass, physical movement validation, a Streamlit interface, benchmark scripts, and frozen external benchmark results. CPU compilation time and modelled ion movement duration are reported separately.

## Installation

Python 3.10 is the tested environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Install the optional paper dependencies when running the external corpus workflow:

```powershell
pip install -e ".[paper]"
```

## Run the project

```powershell
python -m streamlit run frontend/app.py
python examples/demo_selective_qubo.py
python src/benchmark_runner.py --arch junction_grid
```

The benchmark CLI supports `linear`, `junction_grid`, `grid`, and `grid_dense` architectures. Its CSV outputs are in `experiments/results/`; plots are in `experiments/plots/`. See the [benchmark runbook](docs/FINAL_BENCHMARK_RUNBOOK.md) for the frozen external evaluation and PDF generation process.

## Evaluation results

The 200-circuit internal comparison below uses the corrected routing rules. Values come from the supplied summary image; the previous baseline column in that image is excluded. Physical operations count shuttle hops plus in-trap swaps. Savings are relative to the corrected heuristic baseline.

| Layout | Heuristic operations | Guarded hybrid operations | Reduction | Hybrid routing CPU time |
|---|---:|---:|---:|---:|
| Linear | 77,872 | 74,119 | 4.82% | 538 s |
| Junction grid | 32,964 | 30,266 | 8.18% | 160 s |
| Grid | 24,346 | 23,159 | 4.88% | 160 s |
| Dense grid | 14,613 | 14,386 | 1.55% | 110 s |
| **Total** | **149,795** | **141,930** | **5.25%** | **968 s** |

The image reports hybrid compile times for the old and current versions. It does not report corrected heuristic compile times, so this table makes no compile speedup claim. The total 5.25% is calculated from aggregate operation counts. The supplied image is a summary rather than a raw run manifest; retain its provenance when using these figures in a paper.

The frozen external evaluation covers 12 MQT test circuits and 29 supported QASMBench circuits, each on four layouts and three seeds. Guarded selective QUBO reduces aggregate physical operations by 2.18% on MQT and 10.46% on QASMBench. The corresponding modelled movement duration reductions are 1.64% and 11.59%; routing CPU ratios to the heuristic are 5.15x and 4.54x. See the [research report](docs/FINAL_RESEARCH_REPORT.md) and its [PDF](docs/FINAL_RESEARCH_REPORT.pdf) for definitions, ablations, circuit results, and limitations.

## Project layout

- `src/`: routing pass, position graph, QUBO formulation, solution validation, and benchmark runner.
- `qccd/`: architecture models and adapters.
- `frontend/`: Streamlit application. [Frontend guide](docs/frontend/README.md).
- `tests/`: automated tests and internal circuit inputs.
- `experiments/`: corpus preparation, benchmark execution, reports, plots, and saved results.
- `docs/`: research plans, runbooks, implementation notes, and PDFs. [Documentation index](docs/README.md).

## Research scope

The reported movement duration comes from a cost model; hardware execution and fidelity require separate measurement. Guarded routing selects a preferred complete route and incurs the CPU cost of compiling its alternatives. The [paper evaluation guide](docs/PAPER_EVALUATION.md) describes corpus eligibility, frozen manifests, and comparison controls.

## License

See the repository license information.

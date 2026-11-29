# Selective QUBO Optimization for Trapped-Ion Qubit Shuttling

External Benchmark Evaluation and Research Findings

## Scope and interpretation

This report covers 12 MQT test circuits, 29 supported QASMBench circuits, and 6 separate MQT development circuits for ablations. Four architectures and three seeds were tested. There are 2,460 main attempts and 2,448 ablation attempts (4,908 total), all successful. The internal 200-circuit evaluation is pending separately.

Physical operations are shuttle hops plus swaps. Movement duration is estimated using the simulator cost model. CPU time measures the routing compilation stage. Positive savings mean fewer operations; negative savings mean a regression.

## Abbreviations and evaluation methods

| Term | Expansion | Explanation |
|---|---|---|
| QUBO | Quadratic Unconstrained Binary Optimization | Represents an optimization objective and constraint penalties using binary variables and quadratic terms. |
| BQM | Binary Quadratic Model | The binary-variable energy model submitted to the classical optimization solver. |
| H | Heuristic baseline | Reference routing strategy used to measure changes in operations and compilation time. |
| SQ | Selective QUBO | Applies local QUBO optimization to selected routing congestion events. |
| SQG | Guarded Selective QUBO | Compiles heuristic and hybrid routes, then selects the route with the preferred configured objective value. |
| LI | Local Incumbent | Classical corridor-clearing candidate used to evaluate the contribution of local routing independently of QUBO search. |
| BROAD | Broad trigger control | Applies QUBO to blocked paths with the lower-bound skip disabled, expanding the set of optimization attempts. |
| LEARNED | Learned trigger control | Uses a learned decision rule to select optimization opportunities. |
| CPU | Central Processing Unit | Host processor executing routing and optimization. Compilation latency is measured in seconds. |
| MQT | Munich Quantum Toolkit | Source of the generated algorithm circuits used in the test and development sets. |
| QASMBench | Quantum Assembly benchmark suite | Source of the published circuit inputs used in the external evaluation. |
| QAOA | Quantum Approximate Optimization Algorithm | Algorithm family used for combinatorial optimization. |
| QFT | Quantum Fourier Transform | Circuit family implementing a Fourier transform over quantum states. |
| GHZ | Greenberger-Horne-Zeilinger | Entangled-state preparation circuit family. |
| HHL | Harrow-Hassidim-Lloyd | Quantum linear-system algorithm family. |
| CDKM | Cuccaro-Draper-Kutin-Moulton | Ripple-carry quantum adder construction. |
| Physical ops | Physical operations | Sum of shuttle hops and in-trap swaps recorded by the router. |
| Movement duration | Modelled transport time | Sum of modelled movement costs, recorded in microseconds. |
| CPU ratio | Relative routing compilation time | Method compilation time divided by heuristic compilation time; 2x indicates twice the CPU time. |
| Win / tie / loss | Paired routing outcomes | Counts of attempts with fewer, equal, or more physical operations than the matched heuristic run. |

## Overall results

Savings below use sums across matched circuit-layout-seed attempts: 100 * (sum H - sum method) / sum H. CPU ratios are sum method CPU / sum H CPU. These aggregates weight circuits by their baseline cost.

| Corpus | Method | H ops | Method ops | Ops saved | Model movement saved | CPU ratio | Win / tie / loss |
|---|---|---:|---:|---:|---:|---:|---|
| mqt | SQ | 104,721 | 105,912 | -1.14% | +0.07% | 3.16x | 34 / 96 / 14 |
| mqt | SQG | 104,721 | 102,438 | +2.18% | +1.64% | 5.15x | 34 / 110 / 0 |
| mqt | LI | 104,721 | 107,718 | -2.86% | -1.95% | 1.08x | 33 / 96 / 15 |
| mqt | BROAD | 104,721 | 106,275 | -1.48% | -0.25% | 3.78x | 33 / 96 / 15 |
| qasmbench | SQ | 23,829 | 22,533 | +5.44% | +7.29% | 2.46x | 84 / 250 / 14 |
| qasmbench | SQG | 23,829 | 21,337 | +10.46% | +11.59% | 4.54x | 84 / 264 / 0 |
| qasmbench | LI | 23,829 | 22,566 | +5.30% | +7.26% | 1.01x | 84 / 249 / 15 |
| qasmbench | BROAD | 23,829 | 22,533 | +5.44% | +7.29% | 3.04x | 84 / 250 / 14 |

Observation: Raw SQ reduces aggregate operations on QASMBench but increases them on MQT. SQG reduces aggregate operations on both sets and has zero operation regressions in these recorded runs, at additional CPU cost. The guard selects routes according to the configured objective, while compilation overhead is evaluated separately.

## Family results

These rows use mean per-attempt percentage reductions and median paired CPU ratios, as recorded in summary.json. This section gives equal weight to each paired percentage within a family and layout. Selected families illustrate the variation in routing benefit.

| Corpus / family | Architecture | Method | Mean ops saved | Median CPU ratio |
|---|---|---|---:|---:|
| mqt / cdkm_ripple_carry_adder | junction_grid | SQG | +10.32% | 5.21x |
| mqt / ghz | junction_grid | SQG | +0.00% | 6.84x |
| mqt / graphstate | junction_grid | SQG | +0.00% | 8.71x |
| mqt / grover | junction_grid | SQG | +5.93% | 5.85x |
| mqt / qaoa | junction_grid | SQG | +10.37% | 5.15x |
| mqt / qft | junction_grid | SQG | +10.20% | 4.66x |
| qasmbench / adder | junction_grid | SQG | +3.95% | 7.56x |
| qasmbench / basis_change | junction_grid | SQG | +64.71% | 3.47x |
| qasmbench / deutsch | junction_grid | SQG | +0.00% | 1.82x |
| qasmbench / error_correctiond3 | linear | SQG | +1.14% | 4.17x |
| qasmbench / hhl | junction_grid | SQG | +38.87% | 4.25x |
| qasmbench / qaoa | junction_grid | SQG | +60.16% | 4.65x |
| qasmbench / teleportation | junction_grid | SQG | +40.00% | 4.38x |

Observation: Benefits vary by algorithm family. On junction_grid, guarded MQT QAOA, CDKM adder, and QFT achieve mean reductions of 10.37%, 10.32%, and 10.20%, respectively. GHZ and graphstate retain the heuristic operation count. QASMBench adder achieves a 3.95% family mean reduction.

## Architecture comparison

Aggregate raw SQ operation savings, computed separately for each corpus and architecture.

| Architecture | MQT | QASMBench |
|---|---:|---:|
| linear | -4.79% | -0.51% |
| junction_grid | +0.32% | +15.01% |
| grid | +6.50% | +0.49% |
| grid_dense | +0.00% | +0.00% |

## Ablation studies

Six development circuits, four architectures, three seeds. Each variant has 72 matched H/method pairs (144 attempts). Below, ops saved is the arithmetic mean of paired percentage reductions; CPU ratio is the arithmetic mean of paired CPU ratios. Each factor is assessed using its own matched baseline runs; CPU measurements can vary between separately executed experiments.

| Factor / variant | Method | Mean ops saved | Mean CPU ratio |
|---|---|---:|---:|
| effort / default | SQ | +0.39% | 5.86x |
| effort / high | SQ | +0.39% | 8.14x |
| effort / low | SQ | +0.39% | 4.33x |
| guard / off | SQ | +0.39% | 8.19x |
| guard / on | SQG | +3.52% | 10.74x |
| trigger / broad | BROAD | +0.39% | 5.46x |
| trigger / default | SQ | +0.39% | 5.28x |
| trigger / learned | LEARNED | +1.42% | 4.00x |
| window / default | SQ | +0.39% | 5.98x |
| window / large | SQ | +0.39% | 6.07x |
| window / small | SQ | +0.39% | 3.19x |
| lookahead / default | SQ | +0.39% | 5.43x |
| lookahead / off | SQ | +0.39% | 4.99x |
| objective / ops | SQ | +0.39% | 6.72x |
| objective / time | SQ | +0.34% | 12.35x |
| solver / incumbent | LI | +0.48% | 1.20x |
| solver / qubo | SQ | +0.39% | 8.09x |

### Interpretation of the ablation studies

- Solver effort: All three budgets achieve 0.39% mean operation savings. The low-effort setting records a 4.33x mean CPU ratio, compared with 8.14x for high effort. Lower effort is a candidate for further latency tuning.
- Whole-circuit guard: Mean operation savings rise from 0.39% to 3.52%, an increase of 3.13 percentage points. Mean CPU ratio rises from 8.19x to 10.74x, quantifying the cost of route selection.
- Congestion trigger: The learned trigger achieves 1.42% mean savings at 4.00x CPU ratio. The default trigger achieves 0.39% at 5.28x. This development-set result motivates evaluation on additional held-out circuits.
- Window size: The small window preserves the observed 0.39% mean savings at a 3.19x CPU ratio. Default and large windows record 5.98x and 6.07x, respectively.
- Lookahead: Both settings achieve 0.39% mean operation savings. Their mean CPU ratios are 4.99x with lookahead off and 5.43x with the default setting.
- Cost objective: The operation objective achieves 0.39% mean operation savings at 6.72x CPU ratio. The time objective achieves 0.34% at 12.35x. Assessment of the time objective also requires its modelled movement-duration results.
- Solver mechanism: LI achieves 0.48% mean savings at 1.20x CPU ratio; SQ achieves 0.39% at 8.09x. The local incumbent provides a competitive, lower-cost alternative on this development set.

## Research conclusions

1. Guarded selective optimization improves aggregate routing quality across both external test sets. SQG reduces total physical operations by 2.18% on MQT and 10.46% on QASMBench, with modelled movement-duration reductions of 1.64% and 11.59%, respectively.

2. Routing improvements involve a measurable classical computation cost. SQG requires 5.15x the heuristic routing CPU time on MQT and 4.54x on QASMBench. These measurements quantify the tradeoff between route quality and compilation latency.

3. Benefits depend on circuit structure and layout. Selected QASMBench families on junction_grid achieve mean operation reductions of 64.71% for basis_change, 60.16% for QAOA, 40.00% for teleportation, and 38.87% for HHL. Across main SQ/SQG attempts, the largest modelled movement-duration reduction is 57.32%.

4. Whole-circuit selection controls operation regressions in the evaluated workload. SQG records zero operation losses across 492 paired main attempts. Raw SQ records 28 losses and increases aggregate MQT operations by 1.14%, demonstrating the practical value of evaluating completed routes.

5. Ablations identify opportunities to reduce compilation overhead. Lower effort and smaller windows preserve the observed development-set operation savings while reducing measured CPU ratios. The learned trigger also merits further evaluation on held-out workloads.

6. Classical local routing is an essential comparison. LI achieves 5.30% aggregate operation savings on QASMBench at 1.01x CPU ratio. Its competitive performance makes it a useful control for assessing the additional value of QUBO search.

## Evaluation scope and future validation

The findings describe CPU routing measurements and movement estimates under the implemented simulator cost model. Hardware execution, fidelity assessment, and comparisons with external compilers require additional experiments under matched conditions.

The three seeds characterize variation within each circuit configuration. Generalization depends on the number and diversity of independent circuits, and several family-level results have small samples. Future evaluation should expand circuit sizes, assess timing variability, and include the pending 200-circuit internal benchmark.

## Provenance

Main results: experiments/results/final_runs/f01/main/{mqt,qasmbench}/runs.csv and summary.json. Ablations: experiments/results/final_runs/f01/ablations/*/*/runs.csv. Frozen protocol and corpus manifests are retained in f01. The report tables are derived from these saved evaluation records.

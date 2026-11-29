# Paper evaluation plan: selective QUBO routing

## Research questions

1. Does selective QUBO improve complete-circuit routing over the same heuristic without QUBO?
2. Does QUBO outperform a cheaper deterministic local incumbent on the windows where it is invoked?
3. Which parts of the method cause the gain, and what compilation time do they cost?
4. Do conclusions hold on independently sourced circuits, different QCCD layouts, and a matched external compiler?

Report negative results. The claim should be conditional on circuit family, architecture, and compile-time budget rather than universal superiority.

## Current evidence and limits

- The existing 200 OpenQASM circuits are an internal test suite. The recorded junction-grid run had 37,656 heuristic operations versus 34,185 guarded-hybrid operations (9.2% fewer), with aggregate compile time 5.5 s versus 64.9 s. Preserve the input CSV and exact revision before using these numbers in a paper.
- The default hybrid compiles both complete routes and selects the cheaper one. Its zero-regression count follows partly from that guard; it does not establish that raw QUBO routing never regresses.
- The benchmark loader currently accepts only a narrow OpenQASM 3 subset (`h`, `cx`, one qubit register). External suites require a validated import/conversion path before benchmarking.
- Estimated movement duration uses a model, not measured device runtime. Routed-circuit depth includes identity markers and is not a calibrated wall-clock schedule.
- The repository baseline is a SHAW-style heuristic. Do not call it an exact reproduction of published SHAW without checking the algorithm and implementation.

## 1. Freeze a benchmark corpus

| Set | Purpose | Selection |
| --- | --- | --- |
| Existing 200 circuits | Internal stress and regression suite | Keep all 200; report separately. |
| MQT Bench | Primary independent suite | Preselect target-independent QFT, QAOA, Grover, graph-state and arithmetic circuits over feasible qubit sizes. |
| QASMBench | Independent cross-check | Preselect small and medium circuits that fit the architecture and supported gate model. |
| Structured in-repo families | Mechanistic study | Keep GHZ, QFT, QAOA, VQE and parity-interaction proxy separate from external suites. |

Use a fixed, published inclusion rule before examining results: supported unitary gates, at most two-qubit gates after decomposition, qubit count that fits the machine, and a stated timeout. Record all attempted circuits, including exclusions with reasons. Avoid choosing circuits because they favor the method. Select a broad range of widths, depths, two-qubit densities and interaction distances. Do not pool all families into one headline percentage.

For MQT Bench, prefer target-independent inputs: device-mapped circuits already include routing decisions for another architecture. Pin the benchmark version, source URL, circuit ID, level, generator settings, QASM file hash and license. Keep original files and normalized files separately. For QASMBench, record the source revision and original file hash.

### Import validation gate

Build an importer or conversion pipeline that handles the selected sources' actual gates, declarations, measurements and barriers. A QCCD routing study may strip terminal measurements only under a documented rule; circuits needing mid-circuit measurement or reset must be excluded or supported explicitly. Decompose higher-arity gates and map single-qubit gates without changing the two-qubit interaction order. Reject unsupported statements with an explicit reason. For representative small circuits, check normalized versus original unitary or statevector up to global phase; separately validate operation counts and gate dependencies. Do not silently rewrite a circuit into `h`/`cx` only.

## 2. Matched method comparisons

Run every method on the same normalized circuit, architecture, initial placement, gate order, objective and machine. Use identical timeouts and failure rules.

| Method | Configuration | Question answered |
| --- | --- | --- |
| H: heuristic only | QUBO disabled | Base quality and latency. |
| SQ: raw selective QUBO | `baseline_guard=False` | Actual contribution and possible whole-circuit regressions. |
| SQ+G: guarded selective QUBO | `baseline_guard=True` | Deployable portfolio quality and full compile cost. |
| LI: local incumbent | `planning_mode=incumbent`, guard off | Whether QUBO search adds value beyond cheaper local planning. |
| Broad-Q: broad eligible-window triggering | Same QUBO solver budget | Benefit and cost of selective triggering. |

The current `--fast` flag is a learned trigger for QUBO, while `--planner incumbent` skips QUBO formulation and solving. Label them separately. If the learned trigger was trained on the existing 200 circuits, do not evaluate it as an unseen policy on those same circuits. Train/tune on a designated development split and freeze the policy for held-out evaluation.

Do not call Broad-Q a full-circuit/global QUBO: it still solves local windows. A genuine whole-circuit QUBO should be limited to tiny instances where the same physical model can be solved within a stated time/memory cap; report timeouts and problem sizes.

## 3. Ablations

Change one factor at a time, keeping the same corpus, placements, seeds and objective. Record both window-level and complete-circuit outcomes.

| Factor | Variants | Evidence needed |
| --- | --- | --- |
| Trigger | Default, learned, broad eligible-window trigger | Solves avoided, wins missed, quality and time. |
| QUBO search | Warm-started QUBO versus deterministic incumbent | Additional accepted wins per solved window and total compile cost. |
| Lookahead | On/off | Complete-route effects, including reversals of local gains. |
| Window limit | Several fixed position limits | Model size, skipped windows, quality and latency. |
| Solver effort | Predefined low/default/high budgets | Quality versus time curve and solver success rate. |
| Guard | Off/on | Regressions prevented and incremental portfolio cost. |
| Objective | Operation count versus modelled movement duration | Whether improvements transfer across metrics. |

First confirm that each switch actually changes only the intended component. Existing scripts under `experiments/research_*.py` are exploratory probes, not a paper-ready ablation harness; audit them before reuse.

## 4. External compiler comparison

At least one *fair, runnable* external baseline is desirable for a full compiler paper. Candidate order:

1. **SHAW/SHAPER:** most relevant conceptually because the published work uses a position-graph abstraction. Check whether a reproducible implementation is available and whether its model can represent our machines.
2. **MQT IonShuttler:** available implementation, but dedicated processing zones and movement primitives may differ. Compare only on a common representable architecture and common output metric.
3. **Muzzle the Shuttle:** available code for linear multi-trap QCCD; use only if circuit, trap, and scheduling assumptions can be aligned.

Before a numerical comparison, write a compatibility table: trap geometry and capacity; initial placement; ion-chain versus individual-ion moves; swaps, split/merge and junction operations; processing zones; gate scheduling/reordering; objective and duration model. Run identical input circuits and count physical operations from emitted traces using one shared evaluator where possible. Include each compiler's own compile time and failures. If normalization changes either method substantially, present results as a constrained comparison and describe the change.

Do not compare our operation counts or percentage savings directly with numbers copied from another paper under a different hardware model. If SHAW/SHAPER code is unavailable or matching its semantics is impractical, document the attempt, compare qualitatively, and strengthen the internal H/SQ/LI results. A loss to an external compiler is still publishable evidence if the selective-QUBO contribution and tradeoff are clear.

## 5. Measurement and statistical protocol

- Primary quality metric: physical movement operations on successful complete circuits, with shuttle moves and in-trap swaps also shown separately. Report modelled movement duration as a secondary metric.
- Primary cost metric: end-to-end CPU compilation wall time, including parsing/conversion if the paper claims end-to-end compilation; also break out routing, QUBO build, solve, decode and guard overhead. Specify whether external compilers include equivalent phases.
- Include success/failure/timeout rates, peak memory if feasible, QUBO variable count, window count, solver-valid rate, accepted plans, and frequency with which the guard picks the heuristic.
- Use paired per-circuit deltas, medians and distributions plus aggregate totals. Report family-level and architecture-level results. Compute confidence intervals by resampling circuits, not treating repeated seeds of one circuit as independent circuits.
- Fix a development set for parameter selection and a held-out test set. Predefine solver seeds and timing repetitions. Run timing on the same host under controlled load; log CPU, OS, Python and package versions, git revision, dirty-tree state and exact command.
- Distinguish compilation time from estimated quantum execution time. Do not present depth-marker counts as measured execution latency or infer hardware fidelity from movement counts alone.

## 6. Reproducible artifacts and completion gates

Create a corpus manifest (source and SHA-256 hashes), normalized inputs, conversion audit, per-run records, failure log, environment manifest, analysis script and figure-generation script. Write new results to run-specific directories; the current benchmark CLI writes fixed `comparison[_arch].csv` paths and can overwrite earlier runs, so add an output-directory option or a dedicated paper harness first. Preserve the current `experiments/results/before/` data.

The evaluation is ready for paper tables only when: (1) conversion checks pass; (2) all methods use matched circuit/machine inputs; (3) raw SQ and guarded SQ are clearly separated; (4) all failures and timeouts are counted; (5) ablations isolate their factors; and (6) every plotted number can be regenerated from a frozen manifest. Then write claims around observed results, including unfavorable cases.

## References

- MQT Bench: https://mqt-bench.app/ and https://github.com/munich-quantum-toolkit/bench
- QASMBench: https://github.com/pnnl/QASMBench
- SHAW/SHAPER position-graph paper: https://arxiv.org/abs/2501.12470
- MQT IonShuttler: https://github.com/munich-quantum-toolkit/ionshuttler
- Muzzle the Shuttle: https://github.com/ashsaki/MTS-QCCD-Compiler

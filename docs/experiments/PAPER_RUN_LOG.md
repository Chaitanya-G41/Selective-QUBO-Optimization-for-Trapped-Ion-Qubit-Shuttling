# Paper experiment log

Add one entry per frozen run. Keep the referenced run directory and do not overwrite it.

| Date | Run ID | Purpose | Corpus | Git revision | Command / manifest | Attempts / success / excluded / failed / timeout | Main observation | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-27 | `paper_smoke2_20261127` | Harness smoke on 2 internal circuits, 5 methods | `paper_corpus_internal.json` (first 2) | `94f1a73` plus uncommitted paper harness | `experiments/results/paper_smoke2_20261127/run_manifest.json` | 10 / 10 / 0 / 0 / 0 | All method paths completed; this is a plumbing check, not a performance claim. | Proceed to external import smoke. |
| 2026-11-27 | `paper_mqt_smoke_20261127` | External QFT import and routing smoke | MQT Bench 2.2.3, QFT 4q | `94f1a73` plus uncommitted paper harness | `experiments/results/paper_mqt_smoke_20261127/run_manifest.json` | 2 / 2 / 0 / 0 / 0 | H and SQ completed on the same normalized circuit. | Expand after audit. |
| 2026-11-27 | `paper_qasmbench_smoke_20261127` | External adder import and routing smoke | QASMBench commit `357b942`, adder 10q | `94f1a73` plus uncommitted paper harness | `experiments/results/paper_qasmbench_smoke_20261127/run_manifest.json` | 2 / 2 / 0 / 0 / 0 | H and SQ completed on the same normalized circuit. | Expand after audit. |

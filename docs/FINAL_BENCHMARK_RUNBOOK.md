# Final benchmark runbook (PowerShell)

Run these commands from the repository root. They create **one new, self-contained folder** under `experiments/results/final_runs/`. That folder holds copied input circuits, hashes, import audits, raw per-method records, summaries, plots, a terminal transcript, and the final PDF. The folder is ignored by Git and nothing here pushes to a remote.

Use a short new ID such as `f01` to avoid Windows path-length problems. Do not reuse an earlier ID. Expect a long run: the final protocol has 200 internal circuits, 12 held-out MQT circuits, 29 supported QASMBench circuits, four architectures, three seeds and five main methods, plus seven ablation factors on the 6-circuit MQT development split. That is **over 16,000 isolated method executions**; based on local smoke tests, allow **many hours, potentially overnight or longer**. Each execution has a 120-second cap. Run on a machine that can stay awake, with enough disk space for thousands of JSON files. The scripts run sequentially and are resumable.

## 1. Check the environment and source corpora

```powershell
.venv\Scripts\python.exe -m pip install -e '.[paper]'
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe experiments/make_paper_corpus.py --output experiments/results/paper_corpus_internal.json --limit 200
.venv\Scripts\python.exe experiments/generate_mqt_corpus.py --directory experiments/external/mqt_2_2_3 --manifest experiments/results/paper_mqt_manifest.json
```

The existing QASMBench checkout must contain the `small` directory. If it is missing, get the same pinned snapshot used for the current audit:

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/pnnl/QASMBench.git experiments/external/qasmbench
git -C experiments/external/qasmbench fetch --depth 1 origin 357b942396d5c2b7cbc1c229c585a6ef5ccaebac
git -C experiments/external/qasmbench sparse-checkout set small medium
git -C experiments/external/qasmbench checkout 357b942396d5c2b7cbc1c229c585a6ef5ccaebac
.venv\Scripts\python.exe experiments/add_external_corpus.py --directory experiments/external/qasmbench/small --source qasmbench --revision 357b942396d5c2b7cbc1c229c585a6ef5ccaebac --output experiments/results/paper_qasmbench_small.json
```

If `experiments/external/qasmbench/small` already exists, verify its commit and regenerate the manifest rather than cloning again:

```powershell
git -C experiments/external/qasmbench rev-parse HEAD
.venv\Scripts\python.exe experiments/add_external_corpus.py --directory experiments/external/qasmbench/small --source qasmbench --revision 357b942396d5c2b7cbc1c229c585a6ef5ccaebac --output experiments/results/paper_qasmbench_small.json
```

The commit should be `357b942396d5c2b7cbc1c229c585a6ef5ccaebac`. Do not proceed with a different checkout while using that revision label.

## 2. Create the final folder and start a transcript

```powershell
$Final = "experiments/results/final_runs/f01"
.venv\Scripts\python.exe experiments/prepare_final_corpus.py --output $Final
Start-Transcript -Path "$Final/console.log"
Get-Content "$Final/final_protocol.json"
```

Preparation copies each source QASM into `$Final/inputs/`, writes `$Final/corpora/*.json`, and checks conversion. Expected counts here are **internal 200/200, MQT 18/18, QASMBench 29/85**. The six MQT development circuits are for ablations; the other 12 are held out for the main result. If these counts change, inspect the audit before running.

## 3. Run the three main benchmark sets

Run all three. Each creates `run_manifest.json`, `records/*.json`, `runs.csv`, `summary.json` and `summary.md` in its own folder.

```powershell
.venv\Scripts\python.exe experiments/paper_benchmark.py --corpus "$Final/corpora/internal_supported.json" --output "$Final/main/internal" --methods H SQ SQG LI BROAD --architectures linear junction_grid grid grid_dense --seeds 0 1 2 --repeats 1 --timeout-s 120
.venv\Scripts\python.exe experiments/paper_benchmark.py --corpus "$Final/corpora/mqt_test.json" --output "$Final/main/mqt" --methods H SQ SQG LI BROAD --architectures linear junction_grid grid grid_dense --seeds 0 1 2 --repeats 1 --timeout-s 120
.venv\Scripts\python.exe experiments/paper_benchmark.py --corpus "$Final/corpora/qasmbench_supported.json" --output "$Final/main/qasmbench" --methods H SQ SQG LI BROAD --architectures linear junction_grid grid grid_dense --seeds 0 1 2 --repeats 1 --timeout-s 120
```

`H` is the heuristic, `SQ` raw selective QUBO, `SQG` the guarded portfolio, `LI` the deterministic local incumbent, and `BROAD` the broader local-QUBO trigger. The preparation step already checked small-circuit unitaries, so full runs omit `--verify-unitary` to avoid repeating that expensive check for every seed and method. Source SHA-256 checks still run.

## 4. Run every ablation on the frozen development split

```powershell
foreach ($Factor in @('trigger','lookahead','window','effort','objective','guard','solver')) {
  .venv\Scripts\python.exe experiments/paper_ablations.py --corpus "$Final/corpora/mqt_dev.json" --output "$Final/ablations" --factor $Factor --architectures linear junction_grid grid grid_dense --seeds 0 1 2 --repeats 1 --timeout-s 120
  if ($LASTEXITCODE -ne 0) { throw "Ablation failed: $Factor" }
}
```

The factors are fixed in `experiments/paper_ablations.py`: trigger/default/learned/broad; lookahead/off/default; window/small/default/large; effort/low/default/high; objective/ops/time; guard/off/on; solver/qubo/incumbent. Each variant has a separate run folder. The learned trigger was derived earlier from internal circuits, so its MQT development result is a sensitivity check, not a final unseen-policy claim.

## 5. Resume if interrupted

Use the **same** `$Final` path and the same arguments. Add `--resume` to each incomplete `paper_benchmark.py` command. For ablations, rerun the loop above with `--resume` added to `paper_ablations.py`. Completed records are skipped; input hashes and parameters are checked. Do not delete partial records or reuse the output folder for changed parameters.

## 6. Make plots and the single PDF

```powershell
Get-ChildItem "$Final/main", "$Final/ablations" -Recurse -Filter runs.csv | ForEach-Object {
  .venv\Scripts\python.exe experiments/paper_plots.py $_.DirectoryName
  if ($LASTEXITCODE -ne 0) { throw "Plot failed: $($_.DirectoryName)" }
}
.venv\Scripts\python.exe experiments/build_paper_pdf.py $Final
Stop-Transcript
```

The final artifact is **`$Final/paper_results.pdf`**. It contains the corpus audits, method totals, paired quality and CPU compile-time summaries, confidence intervals, failure counts, ablation summaries, plots and per-circuit appendices. The PDF builder checks the final protocol and record counts; if any required run is missing or partial, it exits without creating `paper_results.pdf`. For a progress preview only, run `build_paper_pdf.py $Final --allow-incomplete`; that creates `paper_results_draft.pdf` with missing sections clearly labelled.

## 7. Manual checks before paper drafting

```powershell
Get-Content "$Final/main/internal/summary.md"
Get-Content "$Final/main/mqt/summary.md"
Get-Content "$Final/main/qasmbench/summary.md"
Get-ChildItem "$Final/main", "$Final/ablations" -Recurse -Filter summary.json | Measure-Object
Get-Item "$Final/paper_results.pdf" | Select-Object FullName,Length,LastWriteTime
```

Check that each main run reports its expected attempts: internal **12,000** (200Ã—4Ã—3Ã—5), MQT **720** (12Ã—4Ã—3Ã—5), QASMBench **1,740** (29Ã—4Ã—3Ã—5). Inspect failed and timeout counts before quoting the mean reduction. Compare SQ with H to attribute QUBO's effect; SQG is a portfolio and pays for both complete routes. Quote compilation time as CPU time and shuttling time as a model estimate. Enter the final run ID, command, counts, notable losses and PDF path in `docs/experiments/PAPER_RUN_LOG.md`. Retain the entire `$Final` folder for reproducibility.


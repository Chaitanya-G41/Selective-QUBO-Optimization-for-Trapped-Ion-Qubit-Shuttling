"""Copy and hash all frozen paper inputs into a self-contained final folder."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from paper_benchmark import cases_from_manifest
from paper_import import load_for_paper, sha256

SOURCES = {
    "internal": ROOT / "experiments/results/paper_corpus_internal.json",
    "mqt": ROOT / "experiments/results/paper_mqt_manifest.json",
    "qasmbench": ROOT / "experiments/results/paper_qasmbench_small.json",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"Final folder already exists: {out}. Use a new run ID.")
    out.mkdir(parents=True)
    for source, manifest in SOURCES.items():
        if not manifest.is_file():
            raise SystemExit(f"Missing {manifest}; follow PAPER_EVALUATION.md to generate it")
        rows, audit, supported = [], [], []
        for case in cases_from_manifest(manifest):
            original = Path(case["absolute_path"])
            if not original.is_file():
                raise SystemExit(f"Missing input: {original}")
            target = out / "inputs" / source / f"{case['id']}.qasm"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            row = {k: v for k, v in case.items() if k not in ("absolute_path", "sha256")}
            row["path"] = str(Path("..") / target.relative_to(out))
            row["expected_sha256"] = sha256(target)
            rows.append(row)
            try:
                circuit, conversion = load_for_paper(target, verify_unitary=True)
                audit.append({"id": case["id"], "status": "supported", "qubits": circuit.num_qudits,
                              "gates": circuit.num_operations, "sha256": row["expected_sha256"],
                              "unitary_check": conversion.get("unitary_check", "not_run_over_8_qubits")})
                supported.append(row)
            except Exception as exc:
                audit.append({"id": case["id"], "status": "excluded",
                              "reason": f"{type(exc).__name__}: {exc}", "sha256": row["expected_sha256"]})
        corpus_dir = out / "corpora"
        corpus_dir.mkdir(exist_ok=True)
        for label, content in ((source, rows), (source + "_supported", supported), (source + "_audit", audit)):
            (corpus_dir / f"{label}.json").write_text(json.dumps(content, indent=2), encoding="utf-8")
        print(f"{source}: {len(supported)}/{len(rows)} supported; copied to {out}", flush=True)
    mqt_rows = json.loads((out / "corpora/mqt_supported.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in mqt_rows:
        groups[row["family"]].append(row)
    dev, test = [], []
    for group in groups.values():
        ordered = sorted(group, key=lambda r: hashlib.sha256(f"17:{r['id']}".encode()).hexdigest())
        test.extend(ordered[:2])
        dev.extend(ordered[2:])
    for label, rows in (("mqt_dev", dev), ("mqt_test", test)):
        (out / "corpora" / f"{label}.json").write_text(json.dumps(sorted(rows, key=lambda r: r["id"]), indent=2), encoding="utf-8")
    from paper_ablations import FACTORS
    protocol = {"main_corpora": {"internal": "internal_supported.json", "mqt": "mqt_test.json",
                                  "qasmbench": "qasmbench_supported.json"},
                "ablation_corpus": "mqt_dev.json",
                "main_methods": ["H", "SQ", "SQG", "LI", "BROAD"],
                "architectures": ["linear", "junction_grid", "grid", "grid_dense"],
                "seeds": [0, 1, 2], "repeats": 1, "timeout_s": 120,
                "ablation_variants": {factor: [name for name, _ in variants] for factor, variants in FACTORS.items()}}
    (out / "final_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    (out / "README.txt").write_text("Frozen inputs and run outputs for the paper. Keep this folder intact.\n", encoding="utf-8")


if __name__ == "__main__":
    main()

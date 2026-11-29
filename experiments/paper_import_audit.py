"""Validate a frozen corpus before expensive routing runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]
from paper_benchmark import cases_from_manifest
from paper_import import load_for_paper


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-unitary", action="store_true")
    args = parser.parse_args()
    rows = []
    for case in cases_from_manifest(args.corpus):
        result = {k: case.get(k) for k in ("id", "family", "source", "sha256", "source_revision")}
        try:
            circuit, audit = load_for_paper(Path(case["absolute_path"]), verify_unitary=args.verify_unitary)
            result.update(status="supported", qubits=circuit.num_qudits, gates=circuit.num_operations,
                          audit={k: v for k, v in audit.items() if k != "normalized_qasm"})
        except Exception as exc:
            result.update(status="excluded", reason=f"{type(exc).__name__}: {exc}")
        rows.append(result)
        print(case["id"], result["status"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"supported {sum(r['status'] == 'supported' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()

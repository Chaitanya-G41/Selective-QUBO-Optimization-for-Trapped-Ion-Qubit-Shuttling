"""Freeze a deterministic internal corpus; external files are added by manifest."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    files = sorted((ROOT / "tests").glob("*.qasm"))[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f.stem, "family": f.stem.split("_")[1] if f.stem[:3].isdigit() else "utility",
             "source": "internal_200",
             "path": os.path.relpath(f.resolve(), args.output.parent.resolve())} for f in files]
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} circuits to {args.output}")


if __name__ == "__main__":
    main()

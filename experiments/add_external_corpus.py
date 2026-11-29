"""Create a pinned manifest from downloaded external QASM files.

Input directory must be a fixed, unmodified snapshot. This script lists all
QASM files it finds; selection is by name/width rules before seeing results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--source", choices=["mqt", "qasmbench"], required=True)
    parser.add_argument("--revision", required=True, help="Release/tag/commit of the source")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-files", type=int, default=0, help="0 means all; deterministic alphabetical prefix")
    args = parser.parse_args()
    files = sorted(args.directory.rglob("*.qasm"))
    if args.max_files:
        files = files[:args.max_files]
    rows = []
    for file in files:
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        rows.append({"id": f"{args.source}_{file.stem}_{digest[:8]}",
                     "family": file.stem.split("_n")[0] if args.source == "qasmbench" else file.stem.split("_")[0],
                     "source": args.source, "source_revision": args.revision,
                     "path": os.path.relpath(file.resolve(), args.output.parent.resolve()),
                     "expected_sha256": digest})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Manifest: {len(rows)} files, {args.output}")


if __name__ == "__main__":
    main()

"""Make a stable development/test split stratified by source and family."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out-prefix", type=Path, required=True)
    parser.add_argument("--test-fraction", type=float, default=0.7)
    parser.add_argument("--seed", type=str, default="17")
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        parser.error("test fraction must be between 0 and 1")
    rows = json.loads(args.corpus.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source"], row["family"])].append(row)
    dev, test = [], []
    for group in groups.values():
        ranked = sorted(group, key=lambda r: hashlib.sha256(f"{args.seed}:{r['id']}".encode()).hexdigest())
        n_test = min(len(group) - 1, max(1, round(len(group) * args.test_fraction))) if len(group) > 1 else 1
        test.extend(ranked[:n_test])
        dev.extend(ranked[n_test:])
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    for label, subset in (("dev", dev), ("test", test)):
        path = args.out_prefix.with_name(args.out_prefix.name + f"_{label}.json")
        path.write_text(json.dumps(sorted(subset, key=lambda r: r["id"]), indent=2), encoding="utf-8")
        print(label, len(subset), path)


if __name__ == "__main__":
    main()

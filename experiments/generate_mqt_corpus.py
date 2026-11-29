"""Generate a frozen MQT Bench 2.2.3 target-independent QASM corpus."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random

import numpy as np
from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import qasm2, transpile

ALGORITHMS = ("qft", "qaoa", "grover", "graphstate", "ghz", "cdkm_ripple_carry_adder")
SIZES = (4, 6, 8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    version = importlib.metadata.version("mqt.bench")
    args.directory.mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for algorithm in ALGORITHMS:
        for size in SIZES:
            random.seed(args.seed)
            np.random.seed(args.seed)
            try:
                qc = get_benchmark(benchmark=algorithm, level=BenchmarkLevel.INDEP,
                                   circuit_size=size, random_parameters=True)
                # QASM 2 cannot declare several modern standard gates (cp,
                # rzz); use a target-independent u3/cx basis at opt level 0.
                source = qasm2.dumps(transpile(qc, basis_gates=["u3", "cx"], optimization_level=0))
                file = args.directory / f"{algorithm}_{size}q.qasm"
                file.write_text(source, encoding="utf-8")
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                rows.append({"id": f"mqt_{algorithm}_{size}q", "family": algorithm, "source": "mqt",
                             "source_revision": version, "level": "target_independent", "seed": args.seed,
                             "path": os.path.relpath(file.resolve(), args.manifest.parent.resolve()),
                             "expected_sha256": digest})
                print("generated", file, flush=True)
            except Exception as exc:
                failures.append({"algorithm": algorithm, "size": size, "error": f"{type(exc).__name__}: {exc}"})
                print("excluded", algorithm, size, exc, flush=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.directory / "generation_failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(f"Generated {len(rows)} circuits; {len(failures)} generation failures")


if __name__ == "__main__":
    main()

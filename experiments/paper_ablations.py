"""Run predeclared single-factor ablations into separate immutable directories."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FACTORS = {
    "trigger": [("default", ["--methods", "H", "SQ"]), ("learned", ["--methods", "H", "LEARNED"]),
                ("broad", ["--methods", "H", "BROAD"])],
    "lookahead": [("off", ["--methods", "H", "SQ", "--lookahead-weight", "0"]),
                  ("default", ["--methods", "H", "SQ", "--lookahead-weight", "0.5"])],
    "window": [("small", ["--methods", "H", "SQ", "--window-nodes", "12"]),
               ("default", ["--methods", "H", "SQ", "--window-nodes", "16"]),
               ("large", ["--methods", "H", "SQ", "--window-nodes", "20"])],
    "effort": [("low", ["--methods", "H", "SQ", "--tabu-effort", "200"]),
               ("default", ["--methods", "H", "SQ", "--tabu-effort", "4000"]),
               ("high", ["--methods", "H", "SQ", "--tabu-effort", "8000"])],
    "objective": [("ops", ["--methods", "H", "SQ", "--objective", "ops"]),
                  ("time", ["--methods", "H", "SQ", "--objective", "time"])],
    "guard": [("off", ["--methods", "H", "SQ"]), ("on", ["--methods", "H", "SQG"])],
    "solver": [("qubo", ["--methods", "H", "SQ"]), ("incumbent", ["--methods", "H", "LI"])],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--factor", choices=FACTORS, required=True)
    parser.add_argument("--architectures", nargs="+", default=["junction_grid"])
    parser.add_argument("--seeds", nargs="+", default=["0", "1", "2"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=120)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for label, extra in FACTORS[args.factor]:
        command = [sys.executable, str(ROOT / "experiments" / "paper_benchmark.py"),
                   "--corpus", str(args.corpus.resolve()), "--output", str((args.output / args.factor / label).resolve()),
                   "--architectures", *args.architectures, "--seeds", *args.seeds,
                   "--repeats", str(args.repeats), "--timeout-s", str(args.timeout_s)]
        if args.limit:
            command.extend(["--limit", str(args.limit)])
        if args.resume:
            command.append("--resume")
        command.extend(extra)
        print("Running", args.factor, label, flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

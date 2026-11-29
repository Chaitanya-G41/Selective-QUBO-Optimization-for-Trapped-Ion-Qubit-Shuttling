"""Movement-cost sensitivity: route with the duration objective under several
cost models and record modelled duration under that same model."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import RESULTS, build_jobs, execute  # noqa: E402

BASE = {"swap": 10.0, "merge_split": 80.0, "move": 10.0, "ion_swap": 300.0}
MODELS = {
    "base": BASE,
    "ionswap_30": {**BASE, "ion_swap": 30.0},
    "ionswap_1000": {**BASE, "ion_swap": 1000.0},
    "split_200": {**BASE, "merge_split": 200.0},
}
METHODS = {}
for tag, model in MODELS.items():
    METHODS[f"H_{tag}"] = ("BASELINE", model)
    METHODS[f"SQG_{tag}"] = ({"cost_model": model}, {"baseline_guard": True}, False)
    METHODS[f"LIG_{tag}"] = ({"cost_model": model, "planning_mode": "incumbent"}, {"baseline_guard": True}, False)

if __name__ == "__main__":
    jobs = build_jobs(["families_dev"], METHODS, seeds=[0], timing_repeats=1)
    execute(jobs, RESULTS / "sensitivity.jsonl", int(os.environ.get("WORKERS", "10")))

"""Export target-independent MQT Bench circuits as OpenQASM 2 (run in a venv with mqt.bench)."""
import json, sys, importlib.metadata as md
from pathlib import Path
from mqt.bench import get_benchmark, BenchmarkLevel
from mqt.bench.benchmarks import get_available_benchmark_names
from qiskit import qasm2, transpile
OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "mqt"
FAMILIES = ["ghz", "qft", "qftentangled", "qaoa", "dj", "graphstate", "wstate", "ae", "qpeexact", "vqe_real_amp", "vqe_su2", "bv", "qnn", "randomcircuit", "cdkm_ripple_carry_adder", "draper_qft_adder", "qwalk"]
SIZES = [5, 8, 12, 16]
avail = set(get_available_benchmark_names()); print(sorted(avail))
log = []
for fam in FAMILIES:
    if fam not in avail: log.append({"family": fam, "status": "not in catalog"}); continue
    for n in SIZES:
        try:
            qc = get_benchmark(fam, BenchmarkLevel.INDEP, n, random_parameters=True)
            qc.remove_final_measurements(inplace=True)
            qc = transpile(qc, basis_gates=["u3", "cx", "h", "rz", "rx", "ry", "x", "s", "sdg", "t", "tdg"], optimization_level=0, seed_transpiler=0)
            (OUT / f"{fam}_n{n}.qasm").write_text(qasm2.dumps(qc), encoding="utf-8")
            log.append({"family": fam, "n": n, "status": "ok", "ops": qc.size()})
        except Exception as e:
            log.append({"family": fam, "n": n, "status": f"error {e!r}"[:120]})
(OUT / "_export_log.json").write_text(json.dumps({"mqt.bench": md.version("mqt.bench"), "qiskit": md.version("qiskit"), "log": log}, indent=1))
print(json.dumps(log, indent=0))

"""Independent semantic checks on small external circuits (<= 7 qubits).

(a) normalization: original (measurements/barriers removed, no decomposition)
    equals the normalized circuit up to global phase;
(b) routing: for H, SQ, SQG, LI, LIG on all four architectures, the routed
    circuit (movement markers are identities) equals the normalized circuit.
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora import BENCH, load_corpus  # noqa: E402
from harness import ARCHS, METHODS, RESULTS  # noqa: E402
from bqskit.compiler.passdata import PassData  # noqa: E402
from bqskit.ir.circuit import Circuit  # noqa: E402
from bqskit.ir.gates import IdentityGate  # noqa: E402
from benchmark_runner import make_machine  # noqa: E402
from congestion_handler import CongestionHandler  # noqa: E402
from shaw_routing_pass import ShawRoutingPass  # noqa: E402

MAXQ = 7


def err(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    ov = np.vdot(a, b)
    return float(np.max(np.abs(b - a * ov / abs(ov)))) if abs(ov) > 1e-12 else 1.0


def strip(c: Circuit) -> Circuit:
    c = c.copy()
    c.unfold_all()
    out = Circuit(c.num_qudits)
    for op in c.operations():
        if op.gate.name in ("measurement", "barrier") or isinstance(op.gate, IdentityGate):
            continue
        out.append_gate(op.gate, tuple(op.location), op.params)
    return out


def main():
    rows = []
    for corpus in ("qasmbench", "mqt"):
        audit = json.loads((Path(__file__).parent / "normalized" / corpus / "_audit.json").read_text())
        normalized = load_corpus(corpus)
        for rec in audit:
            if rec["status"] != "supported" or rec["qubits"] > MAXQ:
                continue
            norm = normalized[rec["name"]]
            orig = strip(Circuit.from_file(str(next((BENCH / corpus).rglob(rec["file"].split("/")[-1])))))
            rows.append(dict(corpus=corpus, circuit=rec["name"], check="normalization",
                             error=err(orig.get_unitary(), norm.get_unitary())))
            target = norm.get_unitary()
            for arch in ARCHS:
                for method, spec in METHODS.items():
                    pg, placement = make_machine(arch, norm.num_qudits) or (None, None)
                    if spec is None:
                        handler, popts = CongestionHandler(qubo_enabled=False), {}
                    else:
                        handler, popts = CongestionHandler(**spec[0]), spec[1]
                    routed = norm.copy()
                    asyncio.run(ShawRoutingPass(pg, placement, handler, **popts).run(routed, PassData(routed)))
                    rows.append(dict(corpus=corpus, circuit=rec["name"], check=f"route:{arch}:{method}",
                                     error=err(target, routed.get_unitary())))
            print(corpus, rec["name"], "max err", max(r["error"] for r in rows[-21:]), flush=True)
    passed = sum(r["error"] < 1e-8 for r in rows)
    (RESULTS / "unitaries.json").write_text(json.dumps({"passed": passed, "total": len(rows), "rows": rows}, indent=1))
    print(f"{passed}/{len(rows)} checks passed")


if __name__ == "__main__":
    main()

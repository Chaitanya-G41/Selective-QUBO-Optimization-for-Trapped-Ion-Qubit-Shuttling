"""Corpus loading and normalization for the paper experiments.

Normalization rules (fixed before any routing run):
  * drop measurements and barriers; drop explicit identity gates (they would be
    confused with the router's movement markers);
  * circuits with mid-circuit reset are dynamic and are excluded;
  * flatten composite gates; decompose CCX (6-CNOT Clifford+T form) and
    controlled-SWAP (CX . CCX . CX); any other gate on >2 qubits excludes the circuit;
  * require >= 3 qubits, >= 1 two-qubit gate, <= MAX_TWO_QUBIT two-qubit gates.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from bqskit.ir.circuit import Circuit  # noqa: E402
from bqskit.ir.gates import (CNOTGate, HGate, IdentityGate, TGate, TdgGate)  # noqa: E402

MAX_TWO_QUBIT = 2000
MAX_FILE_BYTES = 2_000_000
BENCH = PAPER / "benchmarks"
NORMALIZED = PAPER / "experiments" / "normalized"


class Excluded(Exception):
    pass


def _ccx(out: Circuit, a: int, b: int, c: int) -> None:
    g = out.append_gate
    g(HGate(), (c,)); g(CNOTGate(), (b, c)); g(TdgGate(), (c,)); g(CNOTGate(), (a, c))
    g(TGate(), (c,)); g(CNOTGate(), (b, c)); g(TdgGate(), (c,)); g(CNOTGate(), (a, c))
    g(TGate(), (b,)); g(TGate(), (c,)); g(HGate(), (c,)); g(CNOTGate(), (a, b))
    g(TGate(), (a,)); g(TdgGate(), (b,)); g(CNOTGate(), (a, b))


def normalize(circuit: Circuit) -> Circuit:
    circuit = circuit.copy()
    circuit.unfold_all()
    out = Circuit(circuit.num_qudits)
    for op in circuit.operations():
        name = op.gate.name
        loc = tuple(op.location)
        if name in ("measurement", "barrier") or isinstance(op.gate, IdentityGate):
            continue
        if name == "Reset":
            raise Excluded("mid-circuit reset (dynamic circuit)")
        if len(loc) <= 2:
            out.append_gate(op.gate, loc, op.params)
        elif name == "CCXGate":
            _ccx(out, *loc)
        elif name == "Controlled(SwapGate)" and len(loc) == 3:
            c, t1, t2 = loc
            out.append_gate(CNOTGate(), (t2, t1)); _ccx(out, c, t1, t2); out.append_gate(CNOTGate(), (t2, t1))
        else:
            raise Excluded(f"unsupported {len(loc)}-qubit gate {name}")
    two = sum(len(op.location) == 2 for op in out.operations())
    if out.num_qudits < 3:
        raise Excluded("fewer than 3 qubits")
    if two == 0:
        raise Excluded("no two-qubit gates")
    if two > MAX_TWO_QUBIT:
        raise Excluded(f"{two} two-qubit gates > {MAX_TWO_QUBIT}")
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def prepare_external(corpus: str) -> dict:
    """Normalize every QASM file of an external corpus; write audit + normalized QASM."""
    src = BENCH / corpus
    dst = NORMALIZED / corpus
    dst.mkdir(parents=True, exist_ok=True)
    audit = []
    for path in sorted(src.rglob("*.qasm")):
        rec = {"file": str(path.relative_to(src)).replace("\\", "/"), "sha256_16": _sha(path)}
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                raise Excluded(f"file larger than {MAX_FILE_BYTES} bytes")
            try:
                raw = Circuit.from_file(str(path))
            except Exception as exc:  # parser limitation
                raise Excluded(f"parse error: {str(exc).splitlines()[0][:80]}")
            norm = normalize(raw)
            name = path.stem
            norm.save(str(dst / f"{name}.qasm"))
            rec.update(status="supported", name=name, qubits=norm.num_qudits,
                       ops=norm.num_operations,
                       two_qubit=sum(len(o.location) == 2 for o in norm.operations()))
        except Excluded as exc:
            rec.update(status="excluded", reason=str(exc))
        audit.append(rec)
    (dst / "_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    return {"supported": sum(r["status"] == "supported" for r in audit), "total": len(audit)}


def load_corpus(corpus: str) -> dict:
    """name -> bqskit Circuit for corpora: internal, families_dev, families, qasmbench, mqt*."""
    if corpus == "internal":
        from benchmark_runner import BenchmarkRunner, TESTS_DIR, load_qasm_circuit
        return {n: load_qasm_circuit(TESTS_DIR / n) for n in BenchmarkRunner.circuit_names()}
    if corpus.startswith("families"):
        from benchmark_circuits import FAMILIES, circuit_for
        sizes = [8, 12] if corpus == "families_dev" else [16, 20]
        return {f"{f}_{n}": circuit_for(f, n) for f in FAMILIES for n in sizes}
    d = NORMALIZED / corpus
    return {p.stem: Circuit.from_file(str(p)) for p in sorted(d.glob("*.qasm"))}


if __name__ == "__main__":
    for corpus in sys.argv[1:]:
        print(corpus, prepare_external(corpus))

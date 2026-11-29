"""Import external OpenQASM for routing without silently dropping operations.

External QASM requires the optional `paper` dependencies (Qiskit and its
OpenQASM 3 importer). The in-repository h/cx QASM 3 subset stays dependency-free.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from bqskit.ir.circuit import Circuit
from bqskit.ir.lang.qasm2 import OPENQASM2Language

from benchmark_runner import load_qasm_circuit


class UnsupportedCircuit(ValueError):
    pass


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_for_paper(path: Path, *, verify_unitary: bool = False) -> tuple[Circuit, dict]:
    """Return routed input and a conversion audit. Reject dynamic circuits.

    Measurements are removed only when all are terminal. Barriers are removed
    because this router does not model timing barriers. All other instructions
    must survive Qiskit's basis conversion and BQSKit's import.
    """
    source = path.read_text(encoding="utf-8")
    audit = {"source_sha256": sha256(path), "source": str(path.resolve())}
    try:
        circuit = load_qasm_circuit(path)
        audit.update(importer="internal_h_cx", terminal_measurements_removed=0,
                     barriers_removed=0, normalized_gates=circuit.num_operations)
        return circuit, audit
    except ValueError:
        pass
    try:
        from qiskit import qasm2, qasm3, transpile
        from qiskit.quantum_info import Operator
    except ImportError as exc:
        raise UnsupportedCircuit("External QASM needs pip install -e '.[paper]'") from exc
    try:
        qc = qasm3.loads(source) if "OPENQASM 3" in source[:200] else qasm2.loads(source)
    except Exception as exc:
        raise UnsupportedCircuit(f"QASM parser rejected input: {exc}") from exc
    if qc.num_qubits < 2:
        raise UnsupportedCircuit("routing corpus requires at least two qubits")
    seen_measurement = False
    removed_measurements = removed_barriers = 0
    keep = []
    for instruction in qc.data:
        name = instruction.operation.name
        if name == "barrier":
            removed_barriers += 1
            continue
        if name == "measure":
            seen_measurement = True
            removed_measurements += 1
            continue
        if seen_measurement:
            raise UnsupportedCircuit("mid-circuit measurement or operation after measurement")
        if name in {"reset", "delay", "initialize"} or getattr(instruction.operation, "condition", None) is not None:
            raise UnsupportedCircuit(f"unsupported dynamic instruction: {name}")
        keep.append(instruction)
    unitary_qc = qc.copy()
    unitary_qc.data.clear()
    for instruction in keep:
        unitary_qc.append(instruction)
    try:
        normalized = transpile(unitary_qc, basis_gates=["u3", "cx"], optimization_level=0)
        normalized_text = qasm2.dumps(normalized)
        circuit = OPENQASM2Language().decode(normalized_text)
    except Exception as exc:
        raise UnsupportedCircuit(f"basis conversion rejected input: {exc}") from exc
    if circuit.num_qudits != qc.num_qubits or any(len(op.location) > 2 for op in circuit.operations()):
        raise UnsupportedCircuit("conversion changed width or left higher-arity gates")
    if verify_unitary and qc.num_qubits <= 8:
        import numpy as np
        # Check basis conversion before export. BQSKit parsing is checked by
        # the width/arity checks above and the routing smoke tests.
        lhs = Operator(unitary_qc).data
        rhs = Operator(normalized).data
        phase = np.vdot(rhs.ravel(), lhs.ravel())
        if abs(phase) == 0 or not np.allclose(lhs, rhs * phase / abs(phase), atol=1e-8):
            raise UnsupportedCircuit("unitary check failed")
        order = [int(f"{i:0{qc.num_qubits}b}"[::-1], 2) for i in range(2 ** qc.num_qubits)]
        bqskit_matrix = np.asarray(circuit.get_unitary())[np.ix_(order, order)]
        phase = np.vdot(rhs.ravel(), bqskit_matrix.ravel())
        if abs(phase) == 0 or not np.allclose(bqskit_matrix, rhs * phase / abs(phase), atol=1e-8):
            raise UnsupportedCircuit("BQSKit imported unitary differs from normalized QASM")
        audit["unitary_check"] = "passed_source_basis_and_bqskit"
    audit.update(importer="qiskit_to_bqskit_qasm2", terminal_measurements_removed=removed_measurements,
                 barriers_removed=removed_barriers, original_gates=len(qc.data),
                 normalized_gates=circuit.num_operations, normalized_qasm_sha256=hashlib.sha256(normalized_text.encode()).hexdigest(),
                 normalized_qasm=normalized_text)
    return circuit, audit

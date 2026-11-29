from pathlib import Path
import sys

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from paper_import import UnsupportedCircuit, load_for_paper


def test_external_qasm2_terminal_measurement(tmp_path: Path):
    pytest.importorskip("qiskit")
    source = tmp_path / "bell.qasm"
    source.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q[0] -> c[0];\nmeasure q[1] -> c[1];\n')
    circuit, audit = load_for_paper(source, verify_unitary=True)
    assert circuit.num_qudits == 2
    assert audit["terminal_measurements_removed"] == 2
    assert audit["unitary_check"] == "passed_source_basis_and_bqskit"
    assert circuit.num_operations >= 2
    from qiskit import qasm2
    from qiskit.quantum_info import Operator
    normalized = qasm2.loads(audit["normalized_qasm"])
    order = [0, 2, 1, 3]
    assert np.allclose(np.asarray(circuit.get_unitary())[np.ix_(order, order)], Operator(normalized).data)


def test_external_qasm2_rejects_mid_measurement(tmp_path: Path):
    pytest.importorskip("qiskit")
    source = tmp_path / "bad.qasm"
    source.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[1];\nmeasure q[0] -> c[0];\ncx q[0],q[1];\n')
    with pytest.raises(UnsupportedCircuit, match="mid-circuit"):
        load_for_paper(source)


def test_external_qasm3_rotation(tmp_path: Path):
    pytest.importorskip("qiskit_qasm3_import")
    source = tmp_path / "rotation.qasm"
    source.write_text('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nrz(0.3) q[0];\ncx q[0], q[1];\n')
    circuit, audit = load_for_paper(source, verify_unitary=True)
    assert circuit.num_qudits == 2
    assert audit["importer"] == "qiskit_to_bqskit_qasm2"

"""Check generated-circuit routing semantics and physical move legality."""
import asyncio
import json
import numpy as np
import sys

from research_audit import OUT, ROOT, circuit_for
from benchmark_runner import BenchmarkRunner, make_machine, load_qasm_circuit
from bqskit.compiler.passdata import PassData
from congestion_handler import CongestionHandler
from position_graph import Placement
from shaw_routing_pass import ShawRoutingPass


if __name__ == "__main__":
    families = ["ghz_chain", "qft", "qaoa_ring", "qaoa_cubic", "vqe_brickwork", "parity_check_proxy"]
    existing = "--existing" in sys.argv
    workloads = ([(name, load_qasm_circuit(ROOT / "tests" / name)) for name in
                  ["019_chain_18q.qasm", "184_random_17q.qasm"]] if existing else
                 [(family, circuit_for(family, n)) for family in families for n in [8, 12]])
    violations = []
    checks = []
    context = {}
    old_move, old_swap = Placement.move, Placement.swap
    def move(self, ion, target):
        source = self.position_of(ion)
        if not self._pg.graph.has_edge(source, target):
            violations.append({**context, "kind": "nonadjacent_move", "source": source, "target": target})
        return old_move(self, ion, target)
    def swap(self, a, b):
        u, v = self.position_of(a), self.position_of(b)
        graph = self._pg.graph
        if not graph.has_edge(u, v) or graph.edges[u, v].get("label") != "swap":
            violations.append({**context, "kind": "illegal_swap", "source": u, "target": v})
        return old_swap(self, a, b)
    Placement.move, Placement.swap = move, swap
    try:
        for arch in ["linear", "junction_grid"]:
            for family, c in workloads:
                for hybrid in [False, True]:
                    context = dict(arch=arch, family=family, n=c.num_qudits, hybrid=hybrid)
                    runner = BenchmarkRunner(architecture=arch)
                    m = runner._route(family, c, hybrid=hybrid)
                    checks.append({**context, "success": m.success})
        unitaries = []
        for arch in ([] if existing else ["linear", "junction_grid"]):
            for family in families:
                for hybrid in [False, True]:
                    context = dict(arch=arch, family=family, n=4, hybrid=hybrid)
                    c = circuit_for(family, 4)
                    original = c.get_unitary()
                    pg, pl = make_machine(arch, 4) or (None, None)
                    routing = ShawRoutingPass(pg, pl, CongestionHandler(qubo_enabled=hybrid))
                    asyncio.run(routing.run(c, PassData(c)))
                    distance = float(original.get_distance_from(c.get_unitary()))
                    # BQSKit's overlap distance has cancellation near zero.
                    before, after = np.asarray(original), np.asarray(c.get_unitary())
                    overlap = np.vdot(before, after)
                    phase = overlap / abs(overlap)
                    max_error = float(np.max(np.abs(after - phase * before)))
                    unitaries.append({**context, "unitary_distance": distance,
                                      "phase_aligned_max_error": max_error,
                                      "passed": max_error < 1e-10})
    finally:
        Placement.move, Placement.swap = old_move, old_swap
    (OUT / ("existing_validation.json" if existing else "validation.json")).write_text(json.dumps(dict(checks=checks, unitaries=unitaries,
                                                        violations=violations), indent=2), encoding="utf-8")
    print(len(checks), "routing checks;", len(unitaries), "unitary checks;", len(violations), "illegal operations")

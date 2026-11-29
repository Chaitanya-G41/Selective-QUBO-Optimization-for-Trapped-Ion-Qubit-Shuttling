"""Screen a stronger cheap move selector before claiming QUBO-specific gains."""
import csv

from research_audit import OUT, circuit_for
from benchmark_runner import BenchmarkRunner
from shaw_routing_pass import ShawRoutingPass
from walk_planner import walk_cost


def choose_by_walk(self, pg, placement, a, b, ta, tb, lookahead, dag):
    best, score = (None, None), float("inf")
    for mover, trap in [(a, tb), (b, ta)]:
        if trap is None:
            continue
        for slot in pg.slots_of(trap):
            if placement.is_occupied(slot):
                continue
            path = pg.shortest_path(placement.position_of(mover), slot)
            value = walk_cost(pg, placement, path, mover, self.congestion_handler.costs)
            value -= self._parallelism_bonus(pg, placement, mover, slot, lookahead, dag)
            if value < score:
                best, score = (mover, slot), value
    if best[0] is None:
        return ORIGINAL(self, pg, placement, a, b, ta, tb, lookahead, dag)
    return best


ORIGINAL = ShawRoutingPass._choose_move
if __name__ == "__main__":
    rows = []
    try:
        for arch in ["linear", "junction_grid"]:
            for family in ["qft", "qaoa_ring", "vqe_brickwork", "parity_check_proxy"]:
                for n in [8, 12]:
                    c = circuit_for(family, n)
                    for improved in [False, True]:
                        ShawRoutingPass._choose_move = choose_by_walk if improved else ORIGINAL
                        runner = BenchmarkRunner(architecture=arch)
                        baseline = runner.run_baseline(family, c)
                        hybrid = runner.run_hybrid(family, c)
                        rows.append(dict(arch=arch, family=family, n=n, improved=improved,
                            baseline_ops=baseline.total_ops, hybrid_ops=hybrid.total_ops,
                            baseline_s=baseline.compile_time_s, hybrid_s=hybrid.compile_time_s,
                            success=baseline.success and hybrid.success))
                print(arch, family, flush=True)
    finally:
        ShawRoutingPass._choose_move = ORIGINAL
    with (OUT / "policy_probe.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

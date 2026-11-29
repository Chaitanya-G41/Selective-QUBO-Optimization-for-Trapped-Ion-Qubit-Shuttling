"""Independent physical-legality audit and movement-cost breakdown.

For every (corpus, circuit, layout, method) at seed 0, the circuit is routed
again and the output is replayed by a checker that shares no code with the
router's own validation:
  * every movement marker in the routed circuit is matched, in order, to the
    router's movement trace;
  * a move must follow an existing edge from the ion's current position into an
    empty position; an occupied exchange must join two slots of the same trap;
  * every non-marker two-qubit gate must act on two ions in the same trap;
  * the non-marker gate sequence must equal the input circuit's gate multiset;
  * the operation count must equal the one recorded in the main run.
It also records the operation mix (in-trap repositioning, split/merge,
transport, ion swap) so durations can be recomputed under other cost models.
"""
from __future__ import annotations

import asyncio
import copy
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from corpora import load_corpus  # noqa: E402
from harness import ARCHS, METHODS, RESULTS  # noqa: E402

_CACHE: dict = {}


def check_one(job, inject=None):
    import logging
    logging.disable(logging.WARNING)
    from bqskit.compiler.passdata import PassData
    from bqskit.ir.gates import IdentityGate
    from benchmark_runner import make_machine
    from congestion_handler import CongestionHandler
    from shaw_routing_pass import ShawRoutingPass

    corpus, name, arch, method = job
    if corpus not in _CACHE:
        _CACHE[corpus] = load_corpus(corpus)
    circuit = _CACHE[corpus][name]
    spec = METHODS[method]
    machine = make_machine(arch, circuit.num_qudits)
    pg, placement = machine if machine else (None, None)
    if spec is None:
        handler, popts = CongestionHandler(qubo_enabled=False), {}
    else:
        handler, popts = CongestionHandler(seed=0, **spec[0]), spec[1]
    router = ShawRoutingPass(position_graph=pg, placement=placement, congestion_handler=handler, **popts)
    pg, placement = router._get_or_build_machine_model(circuit)
    graph = copy.deepcopy(pg.graph)
    pos = {q: placement.position_of(q) for q in range(circuit.num_qudits)}
    # Log every append in insertion order (circuit.operations() iterates by
    # cycle, which can reorder moves of different ions).
    from bqskit.ir.circuit import Circuit
    streams: dict = {}
    original_append = Circuit.append

    keep_alive = []  # holding references prevents id() reuse between circuits

    def logging_append(self, op):
        if id(self) not in streams:
            keep_alive.append(self)
        streams.setdefault(id(self), []).append((op.gate, tuple(op.location)))
        return original_append(self, op)
    Circuit.append = logging_append
    try:
        routed = circuit.copy()
        asyncio.run(router.run(routed, PassData(routed)))
    finally:
        Circuit.append = original_append
    trace = list(router.movement_trace)

    def marker_locs(stream):
        return [loc for g, loc in stream if isinstance(g, IdentityGate)]
    want = [(op[1],) if op[0] == "move" else (op[1], op[2]) for op in trace]
    chosen = [s for s in streams.values() if marker_locs(s) == want
              and sum(not isinstance(g, IdentityGate) for g, _ in s) == circuit.num_operations]
    ops_stream = chosen[0] if chosen else []
    if inject and ops_stream:  # fault injection: the checker must reject these
        mk = [k for k, (g, _) in enumerate(ops_stream) if isinstance(g, IdentityGate)]
        if inject == "drop_edge":
            k = next(i for i, op in enumerate(trace) if op[0] == "move")
            p = dict(pos)
            for op in trace[:k]:
                if op[0] == "move":
                    p[op[1]] = op[2]
                else:
                    p[op[1]], p[op[2]] = p[op[2]], p[op[1]]
            graph.remove_edge(p[trace[k][1]], trace[k][2])
        elif inject == "reorder":  # execute the first gate before its moves
            g = next(i for i, (gt, loc) in enumerate(ops_stream) if not isinstance(gt, IdentityGate) and len(loc) == 2 and i > mk[0])
            ops_stream = [ops_stream[g]] + ops_stream[:g] + ops_stream[g + 1:]
        elif inject == "drop_move":  # lose one movement step
            k = mk[0]
            ops_stream = ops_stream[:k] + ops_stream[k + 1:]
            trace = trace[1:]

    occ = {v: q for q, v in pos.items()}
    trap = lambda v: graph.nodes[v].get("trap_id")  # noqa: E731
    errors, mix, ti = [], Counter(), 0
    gates_out = Counter()
    if not chosen:
        errors.append("no emitted gate stream matches the movement trace")
    for gate, location in ops_stream:
        if isinstance(gate, IdentityGate):
            kind, a, b = trace[ti]; ti += 1
            if kind == "move":
                src = pos[a]
                if not graph.has_edge(src, b):
                    errors.append(f"move along non-edge {src}->{b}")
                if b in occ:
                    errors.append(f"move into occupied {b}")
                label = graph.edges[src, b].get("label") if graph.has_edge(src, b) else "?"
                mix[label] += 1
                del occ[src]; occ[b] = a; pos[a] = b
            else:
                pa, pb = pos[a], pos[b]
                if not graph.has_edge(pa, pb) or trap(pa) is None or trap(pa) != trap(pb):
                    errors.append(f"exchange outside a trap {pa}<->{pb}")
                mix["ion_swap"] += 1
                occ[pa], occ[pb] = b, a; pos[a], pos[b] = pb, pa
        else:
            gates_out[(gate.name, len(location))] += 1
            if len(location) == 2:
                qa, qb = location
                if trap(pos[qa]) is None or trap(pos[qa]) != trap(pos[qb]):
                    errors.append(f"gate on separated ions {qa},{qb}")
        if len(errors) > 5:
            break
    if ti != len(trace):
        errors.append(f"{len(trace) - ti} trace ops without markers")
    gates_in = Counter((op.gate.name, len(op.location)) for op in circuit.operations())
    if gates_in != gates_out:
        errors.append("gate multiset changed")
    if len(set(pos.values())) != len(pos):
        errors.append("two ions share a position")
    return dict(corpus=corpus, circuit=name, arch=arch, method=method, ops=len(trace),
                legal=not errors, errors=errors[:5], mix=dict(mix))


def main():
    rec = {}
    for line in (RESULTS / "main.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["seed"] == 0 and r["repeat"] == 0:
            rec[(r["corpus"], r["circuit"], r["arch"], r["method"])] = r["ops"]
    jobs = sorted(rec)
    out = RESULTS / "audit.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); done.add((r["corpus"], r["circuit"], r["arch"], r["method"]))
    todo = [j for j in jobs if j not in done]
    print(len(jobs), "jobs", len(todo), "to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as pool, out.open("a") as fh:
        futs = {pool.submit(check_one, j): j for j in todo}
        for i, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            try:
                r = f.result()
                r["matches_main"] = r["ops"] == rec[j]
            except Exception as exc:
                r = dict(corpus=j[0], circuit=j[1], arch=j[2], method=j[3], legal=False,
                         errors=[f"crash {exc!r}"[:200]], matches_main=False)
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 500 == 0:
                print(i, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

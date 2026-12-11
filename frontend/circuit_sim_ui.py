"""
frontend/circuit_sim_ui.py
Shared real-circuit selector, per-congestion-event stepper, exact_sim
renderer, and data-driven verdict for Overview and Live Routing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import streamlit as st
import base64

from data_loader import load_benchmark_csv
from exact_sim import EXACT_SIM_HEIGHT, ops_from_plan, render_exact_sim
from live_router import get_available_circuits, run_live_compilation
from theme import get_current_theme
from trap_sim import positions_for_exact_sim
from walk_planner import TIME_COSTS_US


def costs_for_ops(pg: Any, start: Dict[Any, Any], ops: List[Dict[str, str]]) -> List[float]:
    """Compute per-op duration in µs using TIME_COSTS_US and edge labels."""
    at = {str(k): v for k, v in start.items()}
    G = pg.graph
    costs: List[float] = []
    for o in ops:
        if o["t"] == "swap":
            costs.append(float(TIME_COSTS_US.get("ion_swap", 300.0)))
            a, b = o["a"], o["b"]
            if a in at and b in at:
                at[a], at[b] = at[b], at[a]
        else:
            ion, dest = o["i"], o["to"]
            src = at.get(ion)
            label = (
                G.edges[src, dest].get("label", "move")
                if (src in G and dest in G and G.has_edge(src, dest))
                else "move"
            )
            costs.append(float(TIME_COSTS_US.get(label, 10.0)))
            at[ion] = dest
    return costs


def build_csv_strip(architecture: str) -> List[Dict[str, str]]:
    """Build the 2-item result strip entirely from the benchmark CSV."""
    try:
        df = load_benchmark_csv(architecture)
        if df.empty:
            raise ValueError("empty benchmark CSV")
        b_ops = int(df["baseline_total_ops"].sum())
        h_ops = int(df["hybrid_total_ops"].sum())
        # Positive = QUBO used fewer operations than greedy
        pct = (b_ops - h_ops) / b_ops * 100 if b_ops else 0.0
        pct_str = f"{abs(pct):.1f}%"
        ops_word = "fewer" if pct >= 0 else "more"
        n = len(df)
        improved = int((df["hybrid_total_ops"] < df["baseline_total_ops"]).sum())
        improved_str = f"{improved} of {n}"
        count_text = f"{n} circuits"
        machine_label = architecture.replace("_", " ")
    except Exception:
        pct_str = "—"
        ops_word = "fewer"
        improved_str = "—"
        count_text = "the benchmark circuits"
        machine_label = architecture

    return [
        {"value": pct_str, "label": f"{ops_word} operations over {count_text}, {machine_label}"},
        {"value": improved_str, "label": "circuits improved by QUBO"},
    ]


CURATED_CIRCUITS = [
    "basic_2qubit.qasm",
    "congestion.qasm",
    "high_contention.qasm",
    "linear_chain.qasm",
    "long_distance.qasm",
    "repeated_interactions.qasm",
    "large_benchmark.qasm",
]


def render_circuit_selector(key_prefix: str, default_circuit: str = "010_chain_6q.qasm") -> Optional[str]:
    """
    Render family filter (including curated list) + searchable dropdown listing all 200 circuits in tests/.
    Returns the selected circuit filename (e.g. '010_chain_6q.qasm').
    """
    all_circuits = get_available_circuits()
    if not all_circuits:
        st.error("No benchmark circuits found in tests/ directory.")
        return None

    c_col1, c_col2 = st.columns([1, 3])
    with c_col1:
        family_filter = st.selectbox(
            "Filter Family",
            ["all", "curated", "chain", "random", "layered", "star", "long_range", "other"],
            index=0,
            key=f"{key_prefix}_family_filter",
        )

    if family_filter == "all":
        filtered = all_circuits
    elif family_filter == "curated":
        curated_set = set(CURATED_CIRCUITS)
        filtered = [c for c in all_circuits if c[0] in curated_set]
    else:
        filtered = [c for c in all_circuits if c[1] == family_filter]
    if not filtered:
        st.warning("No circuits match this family filter.")
        return None

    labels = [f"{c[0]} ({c[2]} qubits, {c[3]} gates, {c[1]})" for c in filtered]
    files = [c[0] for c in filtered]
    default_idx = files.index(default_circuit) if default_circuit in files else 0

    with c_col2:
        selected_label = st.selectbox(
            f"Select Circuit ({len(all_circuits)} total, {len(filtered)} shown)",
            labels,
            index=default_idx,
            key=f"{key_prefix}_circuit_select",
        )
    return files[labels.index(selected_label)]


def compile_or_get_cached(
    circuit_name: str,
    architecture: str,
    kappa_th: float = 0.0,
    rho_th: float = 0.0,
    depth_th: int = 2,
    routing_mode: str = "Full QUBO search",
    solver_engine: str = "Tabu Search (dwave-samplers)",
    tabu_effort: int = 4000,
    solver_seed: int = 0,
    objective: str = "Operations (unit count)",
    baseline_guard: bool = True,
    fast_trigger: bool = False,
    num_traps: int = 0,
    trap_capacity: int = 0,
) -> Dict[str, Any]:
    """Compile the circuit with real SHAW greedy + selective QUBO and cache in session_state."""
    cache_key = (
        circuit_name,
        architecture,
        kappa_th,
        rho_th,
        depth_th,
        routing_mode,
        solver_engine,
        tabu_effort,
        solver_seed,
        objective,
        baseline_guard,
        fast_trigger,
        num_traps,
        trap_capacity,
    )
    cache = st.session_state.setdefault("_live_compile_cache", {})
    if cache_key not in cache:
        cache[cache_key] = run_live_compilation(
            circuit_name=circuit_name,
            architecture=architecture,
            kappa_th=kappa_th,
            rho_th=rho_th,
            depth_th=depth_th,
            routing_mode=routing_mode,
            solver_engine=solver_engine,
            tabu_effort=tabu_effort,
            solver_seed=solver_seed,
            objective=objective,
            baseline_guard=baseline_guard,
            fast_trigger=fast_trigger,
            num_traps=num_traps,
            trap_capacity=trap_capacity,
        )
    return cache[cache_key]


def render_circuit_simulation_and_verdict(
    res: Dict[str, Any],
    architecture: str,
    key_prefix: str,
    autoplay: bool = False,
) -> None:
    """
    Feed real SHAW greedy and selective QUBO results into render_exact_sim,
    let the user step through each congestion event, and show a data-only verdict.
    """
    theme = get_current_theme()
    theme_name = st.session_state.get("qubroute_theme", "dark")
    pg = res["pg"]
    pos = positions_for_exact_sim(pg, architecture)
    strip = build_csv_strip(architecture)
    events: List[Dict[str, Any]] = res.get("event_records", [])

    if events:
        # Default to first event where QUBO strictly beat greedy, else event 0
        default_ev = next(
            (i for i, ev in enumerate(events) if ev["accepted"] and ev["qubo_count"] < ev["greedy_count"]),
            0,
        )
        ev_labels = []
        for i, ev in enumerate(events):
            tag = (
                f"QUBO better ({ev['qubo_count']} vs {ev['greedy_count']} ops)"
                if ev["accepted"] and ev["qubo_count"] < ev["greedy_count"]
                else ("triggered, greedy kept" if ev["triggered"] else "below trigger, greedy kept")
            )
            ev_labels.append(f"Event {i + 1} / {len(events)} — Q{ev['mover']} — {tag}")

        ev_col1, ev_col2 = st.columns([3, 1])
        with ev_col1:
            selected_ev_label = st.selectbox(
                f"Congestion Events in {res['circuit_name']} ({len(events)} total)",
                ev_labels,
                index=default_ev,
                key=f"{key_prefix}_event_select_{res['circuit_name']}_{architecture}",
            )
            ev_idx = ev_labels.index(selected_ev_label)
        with ev_col2:
            st.metric("Events in Circuit", str(len(events)))

        ev = events[ev_idx]
        start = ev["start"]
        g_ops = ops_from_plan(ev["greedy_ops"])
        q_ops = ops_from_plan(ev["qubo_ops"])
        g_costs = costs_for_ops(pg, start, g_ops)
        q_costs = costs_for_ops(pg, start, q_ops)

        scenarios = [
            {"name": "SHAW Greedy Walk", "ops": g_ops, "costs": g_costs},
            {"name": "Selective QUBO Plan", "ops": q_ops, "costs": q_costs},
        ]
        metrics = {
            "kappa": ev["kappa"],
            "rho": ev["rho"],
            "depth": ev["depth"],
            "kappa_th": ev["kappa_th"],
            "rho_th": ev["rho_th"],
            "depth_th": ev["depth_th"],
            "greedy_cost": ev["greedy_count"],
            "lower_bound": ev["lower_bound"],
            "qubo_vars": ev["qubo_vars"],
            "solver": ev["solver"],
            "solve_ms": ev["solve_ms"],
            "triggered": ev["triggered"],
        }

        html = render_exact_sim(
            pg,
            start,
            scenarios,
            mover=ev["mover"],
            path=ev["path"],
            window=ev["window_nodes"],
            blocked=ev["blocked"],
            positions=pos,
            metrics=metrics,
            strip=strip,
            theme=theme_name,
            autoplay=autoplay,
        )
        st.iframe(
            "data:text/html;base64," + base64.b64encode(html.encode()).decode(),
            height=EXACT_SIM_HEIGHT,
        )

        # Data-only verdict under the animation
        g_cnt, g_us = ev["greedy_count"], ev["greedy_us"]
        q_cnt, q_us = ev["qubo_count"], ev["qubo_us"]
        trig_str = (
            f"Triggered (κ={ev['kappa']:.3f}, ρ={ev['rho']:.3f}, d={ev['depth']})"
            if ev["triggered"]
            else f"Not triggered (κ={ev['kappa']:.3f}, ρ={ev['rho']:.3f}, d={ev['depth']})"
        )
        if q_cnt < g_cnt:
            verdict_text = (
                f"QUBO is better: {q_cnt} ops ({q_us:.0f} µs) vs greedy {g_cnt} ops ({g_us:.0f} µs) "
                f"— saved {g_cnt - q_cnt} ops and {g_us - q_us:.0f} µs."
            )
            badge_cls = "badge-ok"
        elif q_us < g_us:
            verdict_text = (
                f"QUBO is better on time: {q_us:.0f} µs ({q_cnt} ops) vs greedy {g_us:.0f} µs ({g_cnt} ops)."
            )
            badge_cls = "badge-ok"
        else:
            verdict_text = (
                f"Greedy kept: QUBO was not better ({q_cnt} ops, {q_us:.0f} µs vs greedy {g_cnt} ops, {g_us:.0f} µs)."
            )
            badge_cls = "badge-neutral"

    else:
        # 0 congestion events — replay the whole circuit trace
        start = res["initial_phi"]
        g_ops = ops_from_plan(res["base_trace"])[:24]
        q_ops = ops_from_plan(res["hyb_trace"])[:24]
        g_costs = costs_for_ops(pg, start, g_ops)
        q_costs = costs_for_ops(pg, start, q_ops)
        scenarios = [
            {"name": "SHAW Greedy Walk", "ops": g_ops, "costs": g_costs},
            {"name": "Selective QUBO Plan", "ops": q_ops, "costs": q_costs},
        ]
        html = render_exact_sim(
            pg,
            start,
            scenarios,
            mover=None,
            path=[],
            window=[],
            blocked=[],
            positions=pos,
            metrics=None,
            strip=strip,
            theme=theme_name,
            autoplay=autoplay,
        )
        st.iframe(
            "data:text/html;base64," + base64.b64encode(html.encode()).decode(),
            height=EXACT_SIM_HEIGHT,
        )

        g_cnt, g_us = res["base_total_ops"], res["base_time_us"]
        q_cnt, q_us = res["hyb_total_ops"], res["hyb_time_us"]
        trig_str = "Not triggered (0 blocked congestion events)"
        if q_cnt < g_cnt:
            verdict_text = f"QUBO is better: {q_cnt} ops ({q_us:.0f} µs) vs greedy {g_cnt} ops ({g_us:.0f} µs)."
            badge_cls = "badge-ok"
        else:
            verdict_text = f"Greedy kept: QUBO was not better ({q_cnt} ops, {q_us:.0f} µs vs greedy {g_cnt} ops, {g_us:.0f} µs)."
            badge_cls = "badge-neutral"

    # Render data-only verdict box under animation
    with st.container(border=True):
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Event Greedy", f"{g_cnt} ops", f"{g_us:.0f} µs")
        v2.metric("Event QUBO", f"{q_cnt} ops", f"{q_us:.0f} µs")
        v3.metric(
            "Circuit Total (Greedy → QUBO)",
            f"{res['base_total_ops']} → {res['hyb_total_ops']} ops",
            f"{res['base_time_us']:.0f} → {res['hyb_time_us']:.0f} µs",
        )
        v4.metric("Trigger", "FIRED" if (events and events[ev_idx]["triggered"]) else "NOT FIRED")
        st.caption(f"Trigger details: {trig_str}  |  Whole-circuit selected route: {res['selected_route']}")
        st.markdown(f'<div class="{badge_cls}">{verdict_text}</div>', unsafe_allow_html=True)

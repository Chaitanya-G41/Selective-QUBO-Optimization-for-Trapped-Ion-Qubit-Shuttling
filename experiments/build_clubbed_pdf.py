"""Create a concise, data-derived PDF for sharing external benchmark results."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

METHODS = ["H", "SQ", "SQG", "LI", "BROAD"]
ARCHES = ["linear", "junction_grid", "grid", "grid_dense"]
FACTORS = ["trigger", "lookahead", "window", "effort", "objective", "guard", "solver"]
ROOT_COLOR = "#19324d"
ACCENT = "#157a8c"


def page(pdf, title, subtitle=""):
    fig = plt.figure(figsize=(11.7, 8.3), facecolor="white")
    fig.text(.055, .95, title, fontsize=19, fontweight="bold", color=ROOT_COLOR, va="top")
    fig.text(.055, .905, subtitle, fontsize=10, color="#526173", va="top")
    fig.text(.055, .035, "External benchmark evidence | CPU routing time and modelled movement | Internal 200 circuits pending", fontsize=8, color="#657385")
    return fig


def table(fig, rows, cols, box, widths=None, font=9):
    ax = fig.add_axes(box)
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="upper left", cellLoc="center", colLoc="center", colWidths=widths)
    t.auto_set_font_size(False)
    t.set_fontsize(font)
    t.scale(1, 1.55)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#dce4eb")
        cell.set_facecolor(ROOT_COLOR if r == 0 else ("#f3f7fa" if r % 2 == 0 else "white"))
        cell.get_text().set_color("white" if r == 0 else ROOT_COLOR)
        if r == 0:
            cell.get_text().set_weight("bold")
    return t


def note(fig, text, y):
    fig.text(.06, y, text, fontsize=10, color=ROOT_COLOR, va="top", wrap=True)


def pivot(run):
    d = pd.read_csv(run / "runs.csv")
    if not (d.status == "success").all():
        raise ValueError(f"Non-successful records in {run}")
    return d, d.pivot_table(index=["case_id", "family", "architecture", "seed", "repeat"], columns="method",
                            values=["total_ops", "movement_time_us", "compile_time_s"])


def metrics(p, method):
    h, v = p.total_ops.H, p.total_ops[method]
    delta = h - v
    return {"base": int(h.sum()), "ops": int(v.sum()), "saving": 100 * delta.sum() / h.sum(),
            "movement": 100 * (p.movement_time_us.H.sum() - p.movement_time_us[method].sum()) / p.movement_time_us.H.sum(),
            "cpu": p.compile_time_s[method].sum() / p.compile_time_s.H.sum(),
            "win": int((delta > 0).sum()), "tie": int((delta == 0).sum()), "loss": int((delta < 0).sum())}


def ablation_metrics(run):
    d = pd.read_csv(run / "runs.csv")
    if not (d.status == "success").all():
        raise ValueError(f"Non-successful records in {run}")
    method = next(m for m in d.method.unique() if m != "H")
    p = d.pivot_table(index=["case_id", "architecture", "seed", "repeat"], columns="method", values=["total_ops", "compile_time_s"])
    h, v = p.total_ops.H, p.total_ops[method]
    return method, 100 * (h.sum() - v.sum()) / h.sum(), p.compile_time_s[method].sum() / p.compile_time_s.H.sum(), int((h-v>0).sum()), int((h-v<0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    root = args.run_dir.resolve()
    sources = {name: pivot(root / "main" / name) for name in ("mqt", "qasmbench")}
    for name, (d, _) in sources.items():
        expected = 12 if name == "mqt" else 29
        if d.case_id.nunique() != expected or len(d) != expected * 4 * 3 * 5:
            raise ValueError(f"Incomplete {name} matrix")
    ablations = [(factor, variant.name, *ablation_metrics(variant)) for factor in FACTORS
                 for variant in sorted((root / "ablations" / factor).iterdir()) if variant.is_dir()]
    if len(ablations) != 17:
        raise ValueError("Incomplete ablations")
    out = root / "paper_results_clubbed_external.pdf"
    with PdfPages(out) as pdf:
        fig = page(pdf, "Selective QUBO: external benchmark results", "Shareable summary from frozen f01 records | MQT test and QASMBench small")
        note(fig, "Scope: 12 MQT test circuits and 29 supported QASMBench circuits, each on four layouts and three seeds. All 2,460 main attempts succeeded. The 200 internal circuits are being run separately.", .81)
        rows=[]
        for source, (_, p) in sources.items():
            for method in METHODS[1:]:
                m=metrics(p,method)
                rows.append([source.upper(),method,f"{m['base']:,} -> {m['ops']:,}",f"{m['saving']:+.2f}%",f"{m['movement']:+.2f}%",f"{m['cpu']:.2f}x",f"{m['win']}/{m['tie']}/{m['loss']}"])
        table(fig,rows,["Corpus","Method","Physical ops H -> method","Ops saved","Movement saved","CPU ratio","Win/tie/loss"],[.055,.34,.89,.39],font=8.7)
        note(fig, "Observation: SQG (guarded selective QUBO) lowers total operations in both corpora. Raw SQ lowers QASMBench operations by 5.44%, but increases MQT operations by 1.14%.", .27)
        note(fig, "Interpretation: The guard selects the cheaper completed route and adds CPU cost. A positive movement percentage is a reduction in the simulator's estimated movement duration, not measured hardware speed.", .19)
        pdf.savefig(fig); plt.close(fig)

        fig=page(pdf,"Quality versus routing CPU cost","Each bar is aggregate physical-operation reduction relative to the heuristic; dots show aggregate CPU ratio")
        ax=fig.add_axes([.09,.22,.79,.58]); x=np.arange(4); width=.33
        for off,(source,(_,p)) in zip([-.5,.5],sources.items()):
            vals=[metrics(p,m)["saving"] for m in METHODS[1:]]
            ax.bar(x+off*width,vals,width,label=source.upper())
        ax.set_xticks(x, METHODS[1:]); ax.set_ylabel("Physical operations saved vs H (%)");ax.axhline(0,color="#777",linewidth=.8);ax.grid(axis="y",alpha=.2);ax.legend()
        note(fig,"Observation: Guarding removes operation regressions in these recorded runs, but SQG takes 5.15x H CPU time on MQT and 4.54x on QASMBench. LI is close to H CPU time and is competitive on QASMBench.",.13)
        pdf.savefig(fig);plt.close(fig)

        fig=page(pdf,"Where raw selective QUBO helps","Aggregate operation reduction by layout; positive means fewer operations than H")
        rows=[]
        for arch in ARCHES:
            vals=[]
            for _,p in sources.values():
                g=p.xs(arch,level="architecture"); vals.append(metrics(g,"SQ")["saving"])
            rows.append([arch,f"{vals[0]:+.2f}%",f"{vals[1]:+.2f}%"])
        table(fig,rows,["Layout","MQT SQ saved","QASMBench SQ saved"],[.10,.57,.80,.23],font=9)
        ax=fig.add_axes([.11,.29,.78,.28]); x=np.arange(4); width=.34
        ax.bar(x-width/2,[float(r[1].replace('%','')) for r in rows],width,label="MQT")
        ax.bar(x+width/2,[float(r[2].replace('%','')) for r in rows],width,label="QASMBench")
        ax.set_xticks(x,ARCHES,fontsize=8);ax.set_ylabel("SQ operations saved (%)");ax.axhline(0,color="#777",linewidth=.8);ax.grid(axis="y",alpha=.2);ax.legend(fontsize=8)
        note(fig,"Observation: QASMBench's largest SQ gain is on junction_grid (+15.01%). MQT's largest is on grid (+6.50%). Linear MQT regresses (-4.79%).",.20)
        note(fig,"Aggregate totals weight circuits by heuristic operation counts; architecture and family mix affect the result.",.12)
        pdf.savefig(fig);plt.close(fig)

        fig=page(pdf,"Ablation results on MQT development circuits","Six development circuits x four layouts x three seeds; values compare each variant with its matched H runs")
        rows=[[f"{factor}/{variant}",method,f"{saving:+.2f}%",f"{cpu:.2f}x",f"{win}/{loss}"] for factor,variant,method,saving,cpu,win,loss in ablations]
        table(fig,rows,["Factor / variant","Method","Ops saved","CPU ratio","Win/loss"],[.055,.30,.89,.52],font=8.4)
        note(fig,"Observation: Guard-on eliminates regressions in this development set, while increasing routing CPU cost. Read each factor within its own matched experiment; timings vary across separately executed runs.",.12)
        pdf.savefig(fig);plt.close(fig)

        fig=page(pdf,"What these results support","Definitions, limitations, and data trail")
        lines=[
            "H: heuristic baseline. SQ: raw selective QUBO. SQG: guarded route selection. LI: local incumbent. BROAD: wider QUBO trigger.",
            "Physical operations = shuttle operations + swaps. Savings = 100 x (sum H operations - sum method operations) / sum H operations.",
            "Movement saved uses the same aggregate formula on modelled movement_time_us. CPU ratio = sum method routing compile_time_s / sum H routing compile_time_s.",
            "Win/tie/loss counts paired circuit-layout-seed attempts. All reported main and ablation attempts completed successfully; the PDF includes only MQT test, QASMBench, and MQT development ablations.",
            "MQT and QASMBench are separate circuit sets. The MQT development set used for ablations is excluded from the MQT test summary.",
            "The report does not establish device execution speed, hardware fidelity, or superiority to external compilers with different movement models.",
            "Source: final_runs/f01/main/{mqt,qasmbench}/runs.csv and final_runs/f01/ablations/*/*/runs.csv. Frozen inputs, manifests, and raw records remain beside this PDF."
        ]
        for i,line in enumerate(lines): note(fig,f"{i+1}. {line}",.80-i*.095)
        pdf.savefig(fig);plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()

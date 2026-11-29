"""Tables of baseline scores of the paper (LaTeX).

    python scripts/analysis/make_baseline_tables.py [suffix]      (from the repository root)

Reads, in output/stats/: baselines<suffix>.json (scripts/evaluation/run_baselines.py),
dino<suffix>.json (scripts/evaluation/dino_adjacency.py), dino_greedy<suffix>.json
(run_baselines.py --allowed-dir) and seg_scores<suffix>.json (scripts/evaluation/seg_baseline.py).
Writes table_baseline_long<suffix>.tex and table_seg<suffix>.tex there.
Cells not scored yet are shown as "..".
"""
import json
import sys
from pathlib import Path

STATS = Path(__file__).resolve().parents[2] / "output" / "stats"
V = sys.argv[1] if len(sys.argv) > 1 else ""          # suffix of the score files, e.g. "_v4"
R = json.loads((STATS / f"baselines{V}.json").read_text())
CONFIGS = [("poly_balanced", "poly\\_balanced"), ("mono_compact", "mono\\_compact")]
KS = [("k02", "2"), ("k03", "3"), ("k05", "5"), ("k10-15", "10--15")]
LEVELS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]


def get(cell, method, key):
    try:
        return R[cell][method][key]
    except KeyError:
        return None


def solver(cell):
    return "implode" if cell.endswith("L0_explode") else "greedy"


def pct(v):
    return ".." if v is None else f"{100 * v:.0f}"


def f2(v):
    return ".." if v is None else f"{v:.2f}"


def rows(cols):
    """cols: list of functions (config, k) -> list of cell strings."""
    out = []
    for c, cname in CONFIGS:
        for k, kname in KS:
            cells = [x for col in cols for x in col(c, k)]
            out.append(f"\\texttt{{{cname}}} & {kname} & " + " & ".join(cells) + " \\\\")
        out.append("\\midrule")
    return out[:-1]


all_pairs = lambda c, k: [f2(get(f"{c}/{k}/L1_translation", "all_pairs", "adjacency_f1"))]
placed = lambda c, k: [pct(get(f"{c}/{k}/{L}", solver(L), "placed")) for L in LEVELS]
solved = lambda c, k: [pct(get(f"{c}/{k}/{L}", solver(L), "solved")) for L in LEVELS]
adj = lambda c, k: [f2(get(f"{c}/{k}/{L}", solver(L), "adjacency_f1")) for L in LEVELS]

# ---------------------------------------------------------------- baselines
long = ["\\setlength{\\tabcolsep}{2.6pt}", "\\begin{tabular}{@{}ll@{\\hskip 0.7em}c@{\\hskip 0.7em}ccccc@{\\hskip 0.7em}ccccc@{\\hskip 0.7em}ccccc@{}}", "\\toprule",
        " & & all pairs & \\multicolumn{5}{c}{adjacency F1} & \\multicolumn{5}{c}{placed, \\%} & \\multicolumn{5}{c}{solved, \\%} \\\\",
        "Configuration & $k$ & F1 & " + " & ".join(["L0", "L1", "L2", "L3", "L4"] * 3) + " \\\\", "\\midrule"]
span = lambda text: f"\\multicolumn{{18}}{{@{{}}l}}{{\\textit{{{text}}}}} \\\\"
long += [span("Greedy assembler (at L0, exploded view contracted)"), "\\midrule"]
long += rows([all_pairs, adj, placed, solved])
dino_f, dg_f = STATS / f"dino{V}.json", STATS / f"dino_greedy{V}.json"
if dino_f.exists():                         # written by scripts/evaluation/dino_adjacency.py and run_baselines.py --allowed-dir
    DN = json.loads(dino_f.read_text())
    DG = json.loads(dg_f.read_text()) if dg_f.exists() else {}
    g2 = lambda src, cell, key: (src.get(cell) or {}).get(key)
    d_adj = lambda c, k: [f2(g2(DN, f"{c}/{k}/{L}", "adjacency_f1")) for L in LEVELS]
    d_pl = lambda c, k: [pct(g2(DG.get(f"{c}/{k}/{L}", {}), "dino_greedy", "placed")) for L in LEVELS]
    d_so = lambda c, k: [pct(g2(DG.get(f"{c}/{k}/{L}", {}), "dino_greedy", "solved")) for L in LEVELS]
    long += ["\\midrule", span("DINOv3 features: adjacency from DINOv3, pose from the assembler restricted to its pairs, at every level"),"\\midrule"]
    long += rows([lambda c, k: [""], d_adj, d_pl, d_so])
long += ["\\bottomrule", "\\end{tabular}"]
(STATS / f"table_baseline_long{V}.tex").write_text("\n".join(long) + "\n")
SEG = json.loads((STATS / f"seg_scores{V}.json").read_text())      # written by scripts/evaluation/seg_baseline.py
seg = lambda n, key, fmt: [fmt(SEG[f"{n}-to-L{i}"][key]) for i in range(5)]
# ------------------------------------------------- segmentation
d3 = lambda v: f"{v:.3f}"
segt = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule", "Measure & Trained on & L0 & L1 & L2 & L3 & L4 \\\\", "\\midrule"]
for key, name in (("mask_map50_95", "Mask mAP50--95"),):      # the measure of the protocol only
    for i, n in enumerate(("L0", "L1")):
        segt.append(f"{name if i == 0 else ''} & {n} & " + " & ".join(seg(n, key, d3)) + " \\\\")
    segt.append("\\midrule")
segt[-1] = "\\bottomrule"
segt.append("\\end{tabular}")
(STATS / f"table_seg{V}.tex").write_text("\n".join(segt) + "\n")
print("tables written;", sum(1 for c in R), "cells in baselines.json")

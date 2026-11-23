"""Assemble the numbers quoted in the paper from output/stats/*.json.

Reads   output/stats/<config>_<k>_L0.json  (stats_dataset.py on the eight L0 archives)
        output/stats/repair_summary.json   (stats_repair.py)
        output/stats/hf_sizes.json         (hf_sizes.py)
Writes  output/stats/paper_numbers.json    every figure quoted in the text
        output/stats/table_numbers.tex     the "dataset in numbers" tabular, \\input by paper.tex

Usage : python make_tables.py
"""
import json
from pathlib import Path

ST = Path(__file__).resolve().parents[2] / "output" / "stats"
CONFIGS = [(c, k) for c in ("poly_balanced", "mono_compact") for k in ("k02", "k03", "k05", "k10-15")]
K_TEX = {"k02": "2", "k03": "3", "k05": "5", "k10-15": "10--15"}

sizes = json.loads((ST / "hf_sizes.json").read_text())
rep = json.loads((ST / "repair_summary.json").read_text())

rows, tot_frag, tot_edges = [], 0, 0
numbers = {"configs": {}}
for cfg, k in CONFIGS:
    f = ST / f"{cfg}_{k}_L0.json"
    if not f.exists():
        print("missing", f.name)
        continue
    s = json.loads(f.read_text())
    pf, pm = s["per_fragment"], s["per_mosaic"]
    gb = sizes["per_config_bytes"][f"{cfg}/{k}"] / 1e9
    tot_frag += s["n_fragments_total"]
    tot_edges += s["n_edges_total"]
    numbers["configs"][f"{cfg}/{k}"] = {
        "mosaics": s["n_mosaics"], "fragments": s["n_fragments_total"],
        "fragments_per_mosaic_min": pm["n_fragments"]["min"], "fragments_per_mosaic_max": pm["n_fragments"]["max"],
        "fragments_per_mosaic_mean": pm["n_fragments"]["mean"],
        "edges_per_mosaic_mean": pm["n_edges"]["mean"], "mean_degree": pm["mean_degree"]["mean"],
        "vertices_median": pf["n_vertices"]["median"], "vertices_p95": pf["n_vertices"]["p95"],
        "vertices_max": pf["n_vertices"]["max"],
        "encoding_loss_median": pf["encoding_loss"]["median"], "encoding_loss_p95": pf["encoding_loss"]["p95"],
        "encoding_loss_max": pf["encoding_loss"]["max"],
        "solidity_median": pf["solidity"]["median"], "circularity_median": pf["circularity"]["median"],
        "aspect_median": pf["aspect"]["median"], "reflex_share_median": pf["reflex_share"]["median"],
        "area_cv_median": pm["area_cv"]["median"],
        "pieces_per_fragment_median": pf["pieces_per_fragment"]["median"],
        "tiles_per_mosaic_mean": pm["n_pieces"]["mean"],
        "distinct_cuts": s["distinct_cuts"], "largest_cut_group": s["largest_cut_group"],
        "canvas_L0": s["canvas_sizes"], "gigabytes_5_levels": gb,
        "appledouble_junk": s["members_per_archive"].get("<AppleDouble ._* junk>", 0),
    }
    name = cfg.replace("_", r"\_")
    kk = K_TEX[k]
    if pm["n_fragments"]["min"] == pm["n_fragments"]["max"] and k == "k10-15":
        kk = f'{int(pm["n_fragments"]["min"])}$^\\ast$'
    rows.append(
        f'\\texttt{{{name}}} & {kk} & {s["n_fragments_total"]:,} & {pm["n_edges"]["mean"]:.1f} & '
        f'{pf["n_vertices"]["median"]:.0f} & {pf["n_vertices"]["p95"]:.0f} & {pf["solidity"]["median"]:.2f} & '
        f'{pm["area_cv"]["median"]:.2f} & {s["distinct_cuts"]:,} \\\\'.replace(",", "{,}"))

a = rep["all"]
rows.append("\\midrule")
rows.append(
    f'RePAIR 2D (real) & {rep["fragments_per_object"]["min"]:.0f}--{rep["fragments_per_object"]["max"]:.0f} & '
    f'{rep["n_fragments"]} & -- & {a["n_vertices"]["median"]:.0f} & {a["n_vertices"]["p95"]:.0f} & '
    f'{a["solidity"]["median"]:.2f} & {rep["area_cv_within_object"]["median"]:.2f} & -- \\\\')
HEAD = r"""\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
 & & fragments & edges per & \multicolumn{2}{c}{outline vertices} & & size & distinct \\
Configuration & $k$ & per level & mosaic & median & 95th pct & solidity & inequality & cuts \\
\midrule
"""
(ST / "table_numbers.tex").write_text(HEAD + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

numbers["totals"] = {
    "configurations": len(numbers["configs"]), "levels": 5,
    "instances": sum(c["mosaics"] for c in numbers["configs"].values()) * 5,
    "distinct_fragments_per_level": tot_frag, "fragment_instances": tot_frag * 5,
    "adjacency_edges_per_level": tot_edges,
    "release_gigabytes": sizes["total_bytes_release"] / 1e9, "archives": sizes["n_archives_release"],
    "legacy_gigabytes": sizes["total_bytes_legacy"] / 1e9,
}
numbers["repair"] = {
    "fragments_measured": rep["n_fragments"], "objects": rep["n_assembled_objects"],
    "fragments_per_object": rep["fragments_per_object"], "area_cv_median": rep["area_cv_within_object"]["median"],
    **{k: a[k]["median"] for k in ("n_raw", "n_vertices", "solidity", "circularity", "aspect", "reflex_share")},
    "n_vertices_p05": a["n_vertices"]["p05"], "n_vertices_p95": a["n_vertices"]["p95"],
}
(ST / "paper_numbers.json").write_text(json.dumps(numbers, indent=1))
print("\n".join(rows))
print(json.dumps(numbers["totals"], indent=1))

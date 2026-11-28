"""Descriptive statistics of one published level archive (<config>/<k>/L*.tar.gz).

Streams the tar.gz and reads ONLY the small JSON members (no image is decoded), so a
10 GB archive costs no disk beyond the archive itself.

Per mosaic  : fragments, missing fragments, adjacency edges, canvas size, mean lost
              area fraction, inequality of fragment areas (CV), signature of the cut.
Per fragment: vertices of the encoded outline, encoding loss, solidity, circularity,
              aspect ratio, share of reflex vertices, area lost to degradation.

Usage : python stats_dataset.py <archive.tar.gz> <label>      (label e.g. poly_balanced/k10-15/L0)
        several archives of one cell (train, val, test) may be given, separated by commas;
        an optional third argument is the output directory.
Output: output/stats/<label with _>.json  (+ .mosaics.csv)
"""
import csv
import hashlib
import json
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from shape_descriptors import describe, summarise

archives, label = [Path(a) for a in sys.argv[1].split(",")], sys.argv[2]
out = Path(__file__).resolve().parents[2] / "output" / "stats"
out.mkdir(parents=True, exist_ok=True)
if len(sys.argv) > 3:
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
stem = label.replace("/", "_")

per_mosaic = defaultdict(dict)
frag = defaultdict(list)
members = Counter()

for archive in archives:
  with tarfile.open(archive, "r|gz") as tar:
    for m in tar:
            if not m.isfile():
                continue
            parts = Path(m.name).parts
            if parts[-1].startswith("._"):                 # macOS AppleDouble junk left by `tar` on a Mac
                members["<AppleDouble ._* junk>"] += 1
                continue
            mosaic = next((p for p in parts if p.startswith("mosaic_")), None)
            if mosaic is None:
                members["<outside mosaic dirs>/" + parts[-1]] += 1
                continue
            rel = "/".join(parts[parts.index(mosaic) + 1:])
            members["fragments/frag_XX.png" if rel.startswith("fragments/") else rel] += 1
            if rel == "graph_complete.json":
                g = json.load(tar.extractfile(m))
                pm = per_mosaic[mosaic]
                pm["n_fragments"] = len(g["nodes"])
                pm["n_missing"] = sum(bool(n.get("missing")) for n in g["nodes"])
                pm["n_edges"] = len(g["edges"])
                deg = Counter()
                for e in g["edges"]:
                    deg[e["src"]] += 1
                    deg[e["dst"]] += 1
                pm["mean_degree"] = float(np.mean([deg[n["node_id"]] for n in g["nodes"]]))
                pm["n_pieces"] = int(sum(n["target_info"]["n_pieces"] for n in g["nodes"]))
                frag["shared_length"] += [e["features"][0] for e in g["edges"]]
                frag["pieces_per_fragment"] += [n["target_info"]["n_pieces"] for n in g["nodes"]]
            elif rel == "gt_layout.json":
                gl = json.load(tar.extractfile(m))
                pm = per_mosaic[mosaic]
                pm["canvas_w"], pm["canvas_h"] = gl["canvas_size"]
                pm["target_w"], pm["target_h"] = gl["target_size"]
                pm["mean_lost_frac"] = gl["mean_degradation_lost_frac"]
                areas = []
                for f in gl["fragments"]:
                    d = describe(f["polygon_raw"], f["polygon_n"])      # polygon_n is the stored encoding
                    frag["lost_frac"].append(f["degradation_lost_frac"])
                    rot = (f.get("source_placement") or {}).get("rotation_deg")
                    if rot is not None:
                        frag["rotation_deg"].append(rot)
                    if d is None:
                        continue
                    areas.append(d["area"])
                    for k in ("n_raw", "n_vertices", "solidity", "circularity", "aspect", "reflex_share"):
                        frag[k].append(d[k])
                    # encoding loss is defined w.r.t. the outline the encoder saw (degraded one)
                    dd = describe(f["polygon_raw_degraded"], f["polygon_n"])
                    if dd is not None:
                        frag["encoding_loss"].append(dd["encoding_loss"])
                pm["area_cv"] = float(np.std(areas) / np.mean(areas)) if len(areas) >= 2 else float("nan")
                sig = json.dumps([f["polygon_raw"] for f in gl["fragments"]], sort_keys=True)
                pm["cut_signature"] = hashlib.md5(sig.encode()).hexdigest()

mos = sorted(per_mosaic)
cuts = Counter(per_mosaic[m]["cut_signature"] for m in mos)
summary = {
    "label": label,
    "archive_bytes": sum(a.stat().st_size for a in archives),
    "n_mosaics": len(mos),
    "members_per_archive": dict(members.most_common()),
    "n_fragments_total": int(sum(per_mosaic[m]["n_fragments"] for m in mos)),
    "n_missing_total": int(sum(per_mosaic[m]["n_missing"] for m in mos)),
    "n_edges_total": int(sum(per_mosaic[m]["n_edges"] for m in mos)),
    "n_pieces_total": int(sum(per_mosaic[m]["n_pieces"] for m in mos)),
    "distinct_cuts": len(cuts),
    "largest_cut_group": cuts.most_common(1)[0][1],
    "canvas_sizes": Counter(f'{per_mosaic[m]["canvas_w"]}x{per_mosaic[m]["canvas_h"]}' for m in mos).most_common(5),
    "per_mosaic": {k: summarise([per_mosaic[m][k] for m in mos])
                   for k in ("n_fragments", "n_missing", "n_edges", "mean_degree", "n_pieces",
                             "canvas_w", "canvas_h", "mean_lost_frac", "area_cv")},
    "per_fragment": {k: summarise(v) for k, v in frag.items()},
    "share_fragments_with_loss": float(np.mean(np.asarray(frag["lost_frac"]) > 0)),
}
(out / f"{stem}.json").write_text(json.dumps(summary, indent=1))
with open(out / f"{stem}.mosaics.csv", "w", newline="") as f:
    keys = ["mosaic"] + [k for k in per_mosaic[mos[0]]]
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for m in mos:
        w.writerow({"mosaic": m, **per_mosaic[m]})
np.savez_compressed(out / f"{stem}.fragments.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in frag.items()})

pf, pmz = summary["per_fragment"], summary["per_mosaic"]
print(f"{label}: {summary['n_mosaics']} mosaics | fragments {summary['n_fragments_total']} "
      f"(mean {pmz['n_fragments']['mean']:.2f}/mosaic) | edges mean {pmz['n_edges']['mean']:.2f} | "
      f"vertices med {pf['n_vertices']['median']:.0f} p95 {pf['n_vertices']['p95']:.0f} max {pf['n_vertices']['max']:.0f} | "
      f"enc. loss med {100 * pf['encoding_loss']['median']:.2f}% max {100 * pf['encoding_loss']['max']:.2f}% | "
      f"lost med {100 * pf['lost_frac']['median']:.2f}% | distinct cuts {summary['distinct_cuts']} "
      f"(largest group {summary['largest_cut_group']}) | members {dict(members.most_common(12))}")

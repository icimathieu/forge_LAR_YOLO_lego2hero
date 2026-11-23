"""Shape statistics of the REAL RePAIR 2D fragments, through our own contour encoding.

Input  : the public RePAIR 2D release (Zenodo 10.5281/zenodo.13993089, 2D_Fragments.zip),
         unzipped; pass its path as argv[1]. Images are only read and compared, never
         redistributed (RePAIR licence).
Output : output/stats/repair_fragments.csv (one row per fragment) + output/stats/repair_summary.json
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from shape_descriptors import describe, extract_polygon, summarise

root = Path(sys.argv[1])
out = Path(__file__).resolve().parents[2] / "output" / "stats"
out.mkdir(parents=True, exist_ok=True)

rows = []
for kind in ("assembled_objects", "isolated_pieces"):
    for png in sorted((root / "2D_Images" / kind).glob("*/*.png")):
        alpha = np.array(Image.open(png).convert("RGBA"))[..., 3]
        mask = (alpha > 0).astype(np.uint8)
        d = describe(extract_polygon(mask))
        if d is None:
            print("skip", png.name)
            continue
        rows.append({"subset": kind, "object": png.parent.name, "fragment": png.stem, **d})

keys = list(rows[0].keys())
with open(out / "repair_fragments.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

# per-object size inequality (coefficient of variation of fragment areas) + fragment counts
objs = {}
for r in rows:
    if r["subset"] == "assembled_objects":
        objs.setdefault(r["object"], []).append(r["area"])
counts = [len(v) for v in objs.values()]
cvs = [float(np.std(v) / np.mean(v)) for v in objs.values() if len(v) >= 2]

summary = {
    "n_fragments": len(rows),
    "n_assembled_objects": len(objs),
    "n_fragments_assembled": sum(counts),
    "n_isolated": sum(r["subset"] == "isolated_pieces" for r in rows),
    "fragments_per_object": summarise(counts),
    "area_cv_within_object": summarise(cvs),
}
for subset, sel in (("all", rows), ("isolated_pieces", [r for r in rows if r["subset"] == "isolated_pieces"])):
    summary[subset] = {k: summarise([r[k] for r in sel])
                       for k in ("n_raw", "n_vertices", "encoding_loss", "solidity", "circularity", "aspect", "reflex_share")}
(out / "repair_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))

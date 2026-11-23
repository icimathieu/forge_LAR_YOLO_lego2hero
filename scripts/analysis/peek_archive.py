"""Read the FIRST mosaics of a published level archive without downloading it all.

Streams the first <max_bytes> of <config>/<k>/<level>.tar.gz over HTTP and parses the
ground-truth JSON of every complete mosaic it contains. Used for the quantities that
exist only at levels L2-L4 (rotation, wear, missing fragments), where an archive
weighs 7-12 GB.

Usage : python peek_archive.py <repo_id> <config/k/level> <max_megabytes>
Output: output/stats/peek_<config>_<k>_<level>.json
"""
import json
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

repo, cell, max_mb = sys.argv[1], sys.argv[2], int(sys.argv[3])
url = f"https://huggingface.co/datasets/{repo}/resolve/main/{cell}.tar.gz"
req = urllib.request.Request(url, headers={"Range": f"bytes=0-{max_mb * 1_000_000 - 1}", "User-Agent": "research-client/1.0"})
rows = []
try:
    with urllib.request.urlopen(req, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
        for m in tar:
            name = Path(m.name)
            if m.isfile() and name.name == "gt_layout.json" and not name.name.startswith("._"):
                gl = json.load(tar.extractfile(m))
                fr = gl["fragments"]
                rows.append({
                    "mosaic": name.parent.name,
                    "n_fragments": len(fr),
                    "n_missing": sum(f["missing"] for f in fr),
                    "mean_lost": gl["mean_degradation_lost_frac"],
                    "lost": [f["degradation_lost_frac"] for f in fr],
                    "rotations": [round(f["source_placement"]["rotation_deg"], 3) if f["source_placement"] else None for f in fr],
                    "canvas": gl["canvas_size"],
                })
except (EOFError, tarfile.ReadError, OSError) as e:          # truncated stream: expected
    print("stream ended:", type(e).__name__)

rot = Counter(tuple(r["rotations"]) for r in rows)
first = Counter(r["rotations"][0] for r in rows)
lost = np.array([x for r in rows for x in r["lost"]])
out = {
    "cell": cell, "megabytes_read": max_mb, "mosaics": len(rows),
    "fragments_per_mosaic": dict(sorted(Counter(r["n_fragments"] for r in rows).items())),
    "distinct_rotation_sequences": len(rot), "largest_rotation_group": rot.most_common(1)[0][1] if rot else 0,
    "distinct_rotations_of_fragment_0": len(first),
    "missing_per_mosaic": dict(sorted(Counter(r["n_missing"] for r in rows).items())),
    "mean_lost_fraction": float(lost.mean()) if len(lost) else None,
    "median_lost_fraction": float(np.median(lost)) if len(lost) else None,
    "p95_lost_fraction": float(np.percentile(lost, 95)) if len(lost) else None,
    "max_lost_fraction": float(lost.max()) if len(lost) else None,
    "canvas_height_range": [min(r["canvas"][1] for r in rows), max(r["canvas"][1] for r in rows)] if rows else None,
    "canvas_widths": dict(Counter(r["canvas"][0] for r in rows).most_common(4)),
}
p = Path(__file__).resolve().parents[2] / "output" / "stats" / ("peek_" + cell.replace("/", "_") + ".json")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1))
print(json.dumps(out))

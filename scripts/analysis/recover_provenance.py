"""Recover which WikiArt image each mosaic was forged from.

The forge named its mosaics with random uuid4 and kept no link to the source painting.
The link is recoverable because the forge is deterministic: re-reading `huggan/wikiart`
in dataset order and re-quantising every image to the 96x96 brick-palette grid
reproduces, cell for cell, the grid stored in `piece_grid_<uuid>.json`.

Input : the first parquet shards of https://huggingface.co/datasets/huggan/wikiart
        (data/train-0000N-of-00072.parquet, read in order), label_names.json (class
        names taken from the dataset's dataset_infos.json) and the forge inputs.
Output: output/stats/provenance.csv  (uuid, wikiart_index, artist, genre, style, hamming)
        output/stats/provenance_summary.json
Usage : python recover_provenance.py <dir with piece_grid_*.json> <dir with parquet shards>
"""
import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "forge_LAR_2mosaic"))
from mosaic import image_to_color_grid, quantize_to_palette   # noqa: E402
from palette import LEGO_PALETTE                               # noqa: E402

Image.MAX_IMAGE_PIXELS = None
grid_dir, shard_dir = Path(sys.argv[1]), Path(sys.argv[2])
out = Path(__file__).resolve().parents[2] / "output" / "stats"
out.mkdir(parents=True, exist_ok=True)

# --- stored grids -> (N, 9216) palette-index array ---------------------------------
pal = {tuple(c): i for i, c in enumerate(LEGO_PALETTE)}
files = sorted(grid_dir.glob("piece_grid_*.json"))
uuids, G = [], np.zeros((len(files), 96 * 96), dtype=np.uint8)
for n, f in enumerate(files):
    g = json.loads(f.read_text())
    grid = np.zeros((96, 96), dtype=np.uint8)
    for p in g["pieces"]:
        grid[p["row"]:p["row"] + p["height"], p["col"]:p["col"] + p["width"]] = pal[tuple(p["color_rgb"])]
    G[n] = grid.ravel()
    uuids.append(f.stem[len("piece_grid_"):])
by_grid = {}
for n in range(len(files)):
    by_grid.setdefault(G[n].tobytes(), []).append(n)
print(f"{len(files)} stored grids loaded, {len(by_grid)} distinct", flush=True)

shards = sorted(shard_dir.glob("train-*-of-00072.parquet"))
# class names are not in the parquet files: they come from the dataset's dataset_infos.json
# (https://huggingface.co/datasets/huggan/wikiart/raw/main/dataset_infos.json -> features),
# saved next to the shards as label_names.json = {"artist": [...], "genre": [...], "style": [...]}
names = json.loads((shard_dir / "label_names.json").read_text())

rows, matched, idx, t0 = [], set(), -1, time.time()
seen = n_small = n_bad = 0
for shard in shards:
    pf = pq.ParquetFile(shard)
    for batch in pf.iter_batches(batch_size=64):
        for ex in batch.to_pylist():
            idx += 1
            seen += 1
            try:
                img = Image.open(io.BytesIO(ex["image"]["bytes"])).convert("RGB")
            except Exception:
                n_bad += 1
                continue
            if min(img.size) < 96:
                n_small += 1
                continue
            q = quantize_to_palette(image_to_color_grid(img, 96, 96), LEGO_PALETTE).astype(np.uint8).ravel()
            cand, ham = by_grid.get(q.tobytes()), 0
            if cand is None:                                  # tolerate library drift: nearest grid
                d = (G != q[None, :]).sum(axis=1)
                j = int(d.argmin())
                if d[j] <= 0.02 * q.size:
                    cand, ham = by_grid[G[j].tobytes()], int(d[j])
            if cand is None:
                continue
            free = [n for n in cand if n not in matched]
            if not free:
                continue
            n = free[0]                                       # duplicates: one uuid per occurrence
            matched.add(n)
            rows.append({"uuid": uuids[n], "wikiart_index": idx,
                         "artist": names["artist"][ex["artist"]], "genre": names["genre"][ex["genre"]],
                         "style": names["style"][ex["style"]], "hamming": ham})
    print(f"{shard.name}: stream index {idx}, {len(matched)}/{len(files)} matched ({time.time() - t0:.0f}s)", flush=True)
    if len(matched) == len(files):
        break

rows.sort(key=lambda r: r["wikiart_index"])
with open(out / "provenance.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["uuid", "wikiart_index", "artist", "genre", "style", "hamming"])
    w.writeheader()
    w.writerows(rows)
summary = {
    "n_mosaics": len(files), "n_matched": len(matched), "n_distinct_grids": len(by_grid),
    "images_read": seen, "unreadable": n_bad, "too_small": n_small,
    "first_index": rows[0]["wikiart_index"] if rows else None,
    "last_index": rows[-1]["wikiart_index"] if rows else None,
    "inexact_matches": sum(r["hamming"] > 0 for r in rows),
    "styles": Counter(r["style"] for r in rows).most_common(),
    "genres": Counter(r["genre"] for r in rows).most_common(),
    "artists_top20": Counter(r["artist"] for r in rows).most_common(20),
    "n_artists": len({r["artist"] for r in rows}),
}
(out / "provenance_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps({k: v for k, v in summary.items() if k not in ("artists_top20",)}, indent=1))

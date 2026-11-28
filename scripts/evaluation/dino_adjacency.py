#!/usr/bin/env python3
"""Adjacency from DINOv3 features, without training: the team's first method, on the test split.

    python scripts/evaluation/dino_adjacency.py --work output/dino --out dino_scores.json

Port of the pipeline in `ContentBasedWorks/Dino.ipynb` (github.com/Phineaax/FromLegoToHero),
with its best setting (k_border = 6, threshold = 0.75, pair kept when its score >= 0.1).
For each fragment crop, padded to a square with grey and resized to 224 px:

1. DINOv3 ViT-B/16 patch tokens; foreground = patches whose cosine similarity to the
   class token exceeds 0.5; border = foreground minus its erosion (2 patches);
2. the border is cut into 8 angular sectors around its centre; one mean embedding per sector;
3. every pair of sectors of two different fragments is scored by cosine similarity; for each
   sector, the k_border best partners above the threshold are kept;
4. a pair of fragments scores mean(similarity) x min(n_sectors / 10, 1); it is predicted
   adjacent when that score is at least 0.1.

Crops (--crops): `source` (default) cuts each fragment out of `source.png` with its reference
mask (`source_yolo.txt`), grey outside the mask: the input of the greedy assembler, as a solver
sees it (turned from L2 on). `fragments` reads `fragments/frag_XX.png` as the team did; those
crops keep the orientation of the assembled mosaic, and their transparent pixels hold the
neighbouring fragments of `target.png`, so they leak the answer: kept for reproduction only.

Weights: `timm/vit_base_patch16_dinov3.lvd1689m` (the weights of
`facebook/dinov3-vitb16-pretrain-lvd1689m`, without the gated download).
Scores with `evaluate.py` (adjacency only: the method predicts no pose).
Requires torch, timm, opencv: uv run --with torch --with timm --with opencv-python-headless ...
"""
import argparse
import io
import json
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None           # source.png reaches 16,128 px a side at L0
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402

CONFIGS = ["poly_balanced", "mono_compact"]
KS = ["k10-15", "k05", "k03", "k02"]
LEVELS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]
MODEL = "vit_base_patch16_dinov3.lvd1689m"
SIDE, MEAN, STD = 224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Encoder:
    def __init__(self, device):
        import timm
        self.device = device
        self.model = timm.create_model(MODEL, pretrained=True, dynamic_img_size=True).to(device).eval()
        self.prefix = self.model.num_prefix_tokens          # class token + registers
        self.patch = 16

    @torch.inference_mode()
    def __call__(self, images):
        x = []
        for im in images:
            side = max(im.size)
            sq = ImageOps.pad(im, (side, side), color=(128, 128, 128)).resize((SIDE, SIDE), Image.BILINEAR)
            a = (np.asarray(sq, np.float32) / 255.0 - MEAN) / STD
            x.append(a.transpose(2, 0, 1))
        t = torch.from_numpy(np.stack(x).astype(np.float32)).to(self.device)
        tok = self.model.forward_features(t)
        g = SIDE // self.patch
        cls = tok[:, 0].float().cpu().numpy()
        grid = tok[:, self.prefix:].reshape(len(images), g, g, -1).float().cpu().numpy()
        return cls, grid


def border_segments(cls, grid, fg_thresh=0.5, band=2, n_seg=8):
    flat = grid.reshape(-1, grid.shape[-1])
    sims = flat @ cls / (np.linalg.norm(flat, axis=1) * np.linalg.norm(cls) + 1e-8)
    fg = (sims.reshape(grid.shape[:2]) > fg_thresh).astype(np.uint8)
    eroded = cv2.erode(fg, np.ones((3, 3), np.uint8), iterations=band)
    border = fg.astype(bool) & ~eroded.astype(bool)
    ys, xs = np.where(border)
    if len(ys) == 0:
        return {}
    ang = np.arctan2(ys - ys.mean(), xs - xs.mean())
    bins = ((ang + np.pi) / (2 * np.pi) * n_seg).astype(int) % n_seg
    return {s: grid[ys[bins == s], xs[bins == s]].mean(axis=0) for s in range(n_seg) if (bins == s).any()}


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def predict_edges(segs, threshold=0.75, k_border=6, keep=0.1):
    flat = [(f, s, e) for f in segs for s, e in segs[f].items()]
    seen, pair = set(), defaultdict(list)
    for fa, sa, ea in flat:
        scored = []
        for fb, sb, eb in flat:
            if fb == fa:
                continue
            key = tuple(sorted([(fa, sa), (fb, sb)]))
            if key in seen:
                continue
            sim = cosine(ea, eb)
            if sim > threshold:
                scored.append((fb, sim, key))
        for fb, sim, key in sorted(scored, key=lambda x: x[1], reverse=True)[:k_border]:
            seen.add(key)
            pair[tuple(sorted((fa, fb)))].append(sim)
    return [list(p) for p, s in pair.items() if float(np.mean(s)) * min(len(s) / 10.0, 1.0) >= keep]


GREY = 128
JS = ("graph_complete.json", "gt_layout.json", "graph_fragments.json")


def source_crops(png, yolo, graph_fragments):
    """{node_id: RGB crop of the fragment in source.png, grey outside its reference mask}."""
    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    h, w = img.shape[:2]
    ids = [int(n["node_id"]) for n in graph_fragments["nodes"]]
    polys = [np.array(l.split()[1:], float).reshape(-1, 2) * [w, h] for l in yolo.splitlines() if l.strip()]
    if len(polys) != len(ids):
        raise ValueError(f"{len(polys)} polygons for {len(ids)} nodes")
    out = {}
    for i, p in zip(ids, polys):
        x0, y0 = np.maximum(np.floor(p.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(p.max(0)).astype(int) + 1, [w, h])
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.rint(p - [x0, y0]).astype(np.int32)], 1)
        crop = np.where(mask[..., None] > 0, img[y0:y1, x0:x1], GREY).astype(np.uint8)
        out[i] = Image.fromarray(crop)
    return out


def mosaics(archive, crops="source"):
    """Yield (mosaic, {node_id: PIL image}, graph_complete, gt_layout) from a tar.gz, in one pass."""
    cur, frags, js, raw = None, {}, {}, {}

    def done():
        if crops == "source":
            return source_crops(raw["source.png"], raw["source_yolo.txt"], js["graph_fragments.json"])
        return frags
    with tarfile.open(archive, "r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts = PurePosixPath(m.name).parts
            mos = next((p for p in parts if p.startswith("mosaic_")), None)
            if mos is None:
                continue
            if mos != cur:
                if cur and len(js) == 3:
                    yield cur, done(), js["graph_complete.json"], js["gt_layout.json"]
                cur, frags, js, raw = mos, {}, {}, {}
            rel = "/".join(parts[parts.index(mos) + 1:])
            if crops == "fragments" and rel.startswith("fragments/frag_") and rel.endswith(".png"):
                frags[int(rel[len("fragments/frag_"):-4])] = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB")
            elif crops == "source" and rel == "source.png":
                raw[rel] = tar.extractfile(m).read()
            elif crops == "source" and rel == "source_yolo.txt":
                raw[rel] = tar.extractfile(m).read().decode()
            elif rel in JS:
                js[rel] = json.load(tar.extractfile(m))
    if cur and len(js) == 3:
        yield cur, done(), js["graph_complete.json"], js["gt_layout.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="icimathieu/lego2hero-v4")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--work", required=True, help="predictions (and download cache, unless --cache-dir)")
    ap.add_argument("--cache-dir", help="download cache (default: <work>/hf)")
    ap.add_argument("--crops", default="source", choices=["source", "fragments"])
    ap.add_argument("--out", required=True, help="JSON file of scores, updated after each cell")
    ap.add_argument("--cells", nargs="*", help="e.g. poly_balanced/k10-15/L1_translation (default: all 40)")
    ap.add_argument("--limit", type=int, default=None, help="first N mosaics of each archive only")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
                    ("cuda" if torch.cuda.is_available() else "cpu"))
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    (work / "pred").mkdir(parents=True, exist_ok=True)
    scores = json.loads(out.read_text()) if out.exists() else {}
    cells = a.cells or [f"{c}/{k}/{lv}" for c in CONFIGS for k in KS for lv in LEVELS]
    enc = Encoder(a.device)
    for cell in cells:
        if cell in scores:
            print(cell, "done, skipped", flush=True)
            continue
        t0 = time.time()
        arc = hf_hub_download(a.repo, f"{cell}/{a.split}.tar.gz", repo_type="dataset", cache_dir=a.cache_dir or work / "hf")
        rows, lines = [], []
        for mos, frags, graph, layout in mosaics(arc, a.crops):
            ids = sorted(frags)
            cls, grid = enc([frags[i] for i in ids])
            segs = {i: border_segments(cls[j], grid[j]) for j, i in enumerate(ids)}
            pred = {"mosaic": mos, "edges": predict_edges(segs)}
            lines.append(json.dumps(pred))
            tol_px = layout["target_size"][0] / E.GRID
            rows.append(E.score_mosaic(graph, layout, pred, tol_px, 2.0))
            if a.limit and len(rows) >= a.limit:
                break
        (work / "pred" / (cell.replace("/", "__") + ".jsonl")).write_text("\n".join(lines) + "\n")
        s = E.aggregate(rows)
        s["seconds"] = round(time.time() - t0)
        if not a.limit:
            scores[cell] = s
            out.write_text(json.dumps(scores, indent=1))
        print(cell, json.dumps(s), flush=True)


if __name__ == "__main__":
    main()

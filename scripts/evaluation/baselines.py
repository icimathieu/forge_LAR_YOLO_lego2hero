#!/usr/bin/env python3
"""Non-learned baselines for LEGO2HERO, in the prediction format of evaluate.py.

    python scripts/evaluation/baselines.py --data <dir of mosaic_*/> --out pred.jsonl
        --method {all_pairs,implode,greedy} [--rotations] [--allowed edges.jsonl] [--limit N] [--jobs N]

Each baseline reads only what a solver is given: `source.png`, the fragment masks of
`source_yolo.txt` (line k = k-th node of `graph_fragments.json`) and the node ids.
Nothing is read from `graph_complete.json`, `gt_layout.json`, `target.png` or
`fragments/`.

  all_pairs  adjacency only: every pair of fragments is predicted adjacent.
  implode    level L0 only: the exploded view is the mosaic scaled about its centre,
             so dividing fragment positions by canvas width / mosaic width solves it.
             A sanity check of the data and of the metrics.
  greedy     colour-and-shape assembler on the stud grid. Each fragment is resampled
             to one colour per stud (after estimating its tilt, with --rotations);
             clusters are then merged greedily at the relative offset (and quarter
             turn) whose contact is longest and most alike in colour, without
             overlap and inside a 96 x 96 frame. With --allowed, two clusters may be
             merged only if they hold a pair predicted adjacent by another method
             (e.g. dino_adjacency.py): the poses of a two-stage pipeline.

The greedy assembler exploits what is known of the bench: the stud grid (40 px), the
96-stud frame, rotations close to quarter turns. Real fragments offer none of this.
It is a reference point for the bench, not a method for real material.
"""
import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2 ** 31))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
STUD = 40            # pixels per stud, in source.png as in the mosaic
GRID = 96            # studs per mosaic side
NFFT = 200           # >= 2 * GRID + 2
COVER = 0.5          # a stud belongs to a fragment if at least half of it lies in its mask
SIGMA = 30.0         # width (CIELAB units) of the colour similarity exp(-d^2 / 2 SIGMA^2)
RHO = 0.10           # a contact scores similarity - RHO: it must look alike to count for a join
RANK = 16            # the similarity is factorised on at most RANK colour features


def rot(deg):
    """Counter-clockwise on screen (y down), as evaluate.rot and PIL.Image.rotate."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, s], [-s, c]])


# ---------------------------------------------------------------- reading an instance
def read_instance(d):
    """node ids, fragment polygons (pixel-corner coordinates) and canvas size."""
    d = Path(d)
    ids = [int(n["node_id"]) for n in json.loads((d / "graph_fragments.json").read_text())["nodes"]]
    w, h = Image.open(d / "source.png").size                    # header only, no decoding
    polys = [np.array(line.split()[1:], float).reshape(-1, 2) * [w, h] + 0.5
             for line in (d / "source_yolo.txt").read_text().splitlines() if line.strip()]
    if len(polys) != len(ids):
        raise ValueError(f"{d.name}: {len(polys)} polygons for {len(ids)} nodes")
    return ids, polys, (w, h)


# ---------------------------------------------------------------- fragment -> stud grid
def crop_mask(poly, shape):
    """Binary mask of the polygon on its bounding box; returns (mask, x0, y0)."""
    x0, y0 = np.maximum(np.floor(poly.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(poly.max(0)).astype(int) + 3, [shape[1], shape[0]])
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [np.rint(poly - 0.5 - [x0, y0]).astype(np.int32)], 1)
    return mask, x0, y0


def tilt(img, poly):
    """Angle (deg, in (-45, 45]) by which the fragment is turned away from the axes.

    Every edge of a brick mosaic follows the stud grid, so the image gradients of an
    upright fragment point along the axes; the fourth power of their direction
    cancels the quarter-turn ambiguity and its mean gives the tilt.
    """
    mask, x0, y0 = crop_mask(poly, img.shape)
    crop = img[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
    total = 0j
    for ch in range(3):
        g = crop[..., ch].astype(np.float32)
        z = (cv2.Scharr(g, cv2.CV_32F, 1, 0) + 1j * cv2.Scharr(g, cv2.CV_32F, 0, 1))[mask > 0]
        m2 = z.real ** 2 + z.imag ** 2
        z = z[m2 > 0.05 * m2.max()] if m2.size else z
        total += np.sum(z ** 4 / (z.real ** 2 + z.imag ** 2))
    return -math.degrees(np.angle(total)) / 4.0


def stud_grid(img, poly, beta=0.0):
    """Resample a fragment on the stud grid.

    Returns occupancy (h, w), one BGR colour per stud (h, w, 3), or None without
    image, and the motion (M, t): source pixel p -> M @ p + t, pixels counted from
    the top-left corner of the grid.
    """
    c = (poly.min(0) + poly.max(0)) / 2.0
    M = rot(-beta)                                            # u = M @ (p - c): upright frame
    u = (poly - c) @ M.T
    lo, hi = u.min(0), u.max(0)
    n = np.maximum(1, np.rint((hi - lo) / STUD)).astype(int)  # studs along x, y
    org = (lo + hi) / 2.0 - n * STUD / 2.0                    # grid corner; erosion is symmetric
    mask, x0, y0 = crop_mask(poly, img.shape if img is not None else (10 ** 9, 10 ** 9))

    def sample(offsets):                                      # source pixels of points in each stud
        ox, oy = np.meshgrid(offsets, offsets)
        ux = org[0] + (np.arange(n[0])[None, :, None] + 0.5) * STUD + ox.ravel()[None, None, :]
        uy = org[1] + (np.arange(n[1])[:, None, None] + 0.5) * STUD + oy.ravel()[None, None, :]
        ux, uy = np.broadcast_arrays(ux, uy)
        p = np.stack([ux, uy], -1) @ M + c                    # p = M^T u + c
        return np.floor(p[..., 0]).astype(int), np.floor(p[..., 1]).astype(int)

    px, py = sample([-15.0, -5.0, 5.0, 15.0])
    inside = (px >= x0) & (px < x0 + mask.shape[1]) & (py >= y0) & (py < y0 + mask.shape[0])
    cover = np.zeros(px.shape, bool)
    cover[inside] = mask[py[inside] - y0, px[inside] - x0] > 0
    occ = cover.mean(-1) >= COVER

    col = None
    if img is not None:
        px, py = sample([-8.0, 0.0, 8.0])
        px, py = np.clip(px, 0, img.shape[1] - 1), np.clip(py, 0, img.shape[0] - 1)
        col = np.median(img[py, px].astype(np.float32), axis=2)
    return occ, col, M, -M @ c - org


def colour_features(grids):
    """Per-stud features f such that f(c1) . f(c2) ~ exp(-|c1 - c2|^2 / 2 SIGMA^2) in CIELAB.

    A mosaic holds few distinct colours, so the similarity matrix of its palette is
    factorised once (eigenvectors); summing products of feature planes over contacts
    then gives a colour agreement that one odd pair of studs cannot dominate.
    """
    cells = np.concatenate([col[occ] for occ, col in grids]).astype(np.uint8)
    palette, counts = np.unique(cells, axis=0, return_counts=True)
    palette = palette[np.argsort(-counts)][:128]
    plab = cv2.cvtColor(palette[None], cv2.COLOR_BGR2LAB).astype(np.float32)[0] * [100 / 255.0, 1, 1]
    d2 = ((plab[:, None] - plab[None]) ** 2).sum(-1)
    lam, vec = np.linalg.eigh(np.exp(-d2 / (2 * SIGMA ** 2)))
    feats = (vec[:, -RANK:] * np.sqrt(np.maximum(lam[-RANK:], 0))).astype(np.float32)
    out = []
    for occ, col in grids:
        c = cv2.cvtColor(col.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32) * [100 / 255.0, 1, 1]
        idx = ((c[:, :, None] - plab[None, None]) ** 2).sum(-1).argmin(-1)      # nearest palette colour
        out.append((occ, feats[idx] * occ[..., None]))
    return out


# ---------------------------------------------------------------- greedy assembly
class Cluster:
    """Fragments already assembled: stud occupancy, colours, and where each one sits."""

    def __init__(self, occ, col, members):
        self.occ, self.col, self.members = occ, col, members    # members: {i: (quarter turns, row, col, h, w)}
        self.spec = {}

    def turned(self, k):
        members = {}
        for i, (q, r, c, h, w) in self.members.items():
            H, W = self.occ.shape
            for _ in range(k):                                  # np.rot90: (r, c) -> (W - 1 - c, r)
                r, c, h, w, H, W = W - c - w, r, w, h, W, H
            members[i] = ((q + k) % 4, r, c, h, w)
        return Cluster(np.rot90(self.occ, k), np.rot90(self.col, k), members)

    def spectra(self, k):
        """FFTs of the occupancy and of each colour-feature plane, turned k quarter turns."""
        if k not in self.spec:
            occ, col = np.rot90(self.occ, k), np.rot90(self.col, k)
            planes = [occ.astype(np.float32)] + [col[..., j] for j in range(col.shape[-1])]
            self.spec[k] = np.stack([np.fft.rfft2(p, s=(NFFT, NFFT)) for p in planes]).astype(np.complex64)
        return self.spec[k]


def best_join(a, b, turns):
    """Best (score, k, dy, dx) to attach b, turned k quarter turns, at offset (dy, dx) of a."""
    A = a.spectra(0)
    d = np.arange(NFFT)
    d = np.where(d >= NFFT // 2, d - NFFT, d)                   # signed offsets
    best = (-np.inf, 0, 0, 0)
    for k in turns:
        B = b.spectra(k)
        hb, wb = (b.occ.shape if k % 2 == 0 else b.occ.shape[::-1])
        ha, wa = a.occ.shape
        overlap = np.fft.irfft2(A[0] * np.conj(B[0]), s=(NFFT, NFFT))
        alike = np.fft.irfft2((A[1:] * np.conj(B[1:])).sum(0), s=(NFFT, NFFT))
        shifts = [(1, 0), (-1, 0), (1, 1), (-1, 1)]             # the four neighbours
        contact = sum(np.roll(overlap, s, ax) for s, ax in shifts)
        score = sum(np.roll(alike, s, ax) for s, ax in shifts) - RHO * contact
        height = np.maximum(ha, d + hb) - np.minimum(0, d)
        width = np.maximum(wa, d + wb) - np.minimum(0, d)
        ok = ((overlap < 0.5) & (contact > 0.5) & (height[:, None] <= GRID) & (width[None, :] <= GRID)
              & (np.abs(d)[:, None] <= GRID) & (np.abs(d)[None, :] <= GRID))
        if ok.any():
            score = np.where(ok, score, -np.inf)
            iy, ix = np.unravel_index(np.argmax(score), score.shape)
            if score[iy, ix] > best[0]:
                best = (float(score[iy, ix]), k, int(d[iy]), int(d[ix]))
    return best


def join(a, b, k, dy, dx):
    b = b.turned(k)
    (ha, wa), (hb, wb) = a.occ.shape, b.occ.shape
    top, left = min(0, dy), min(0, dx)
    H, W = max(ha, dy + hb) - top, max(wa, dx + wb) - left
    occ, col = np.zeros((H, W), bool), np.zeros((H, W, a.col.shape[-1]), np.float32)
    members = {}
    for cl, oy, ox in ((a, -top, -left), (b, dy - top, dx - left)):
        h, w = cl.occ.shape
        occ[oy:oy + h, ox:ox + w] |= cl.occ
        col[oy:oy + h, ox:ox + w][cl.occ] = cl.col[cl.occ]
        for i, (q, r, c, fh, fw) in cl.members.items():
            members[i] = (q, r + oy, c + ox, fh, fw)
    return Cluster(occ, col, members)


def assemble(grids, turns, allowed=None):
    """Greedy agglomeration. Returns {i: (quarter turns, row, col)} in one common frame.

    allowed: optional set of fragment pairs (i, j), i < j, predicted adjacent by another method;
    two groups may then be joined only if they hold such a pair."""
    clusters = {i: Cluster(occ, col, {i: (0, 0, 0) + occ.shape}) for i, (occ, col) in enumerate(grids)}
    none = (-np.inf, 0, 0, 0)

    def may(a, b):
        return allowed is None or any((min(x, y), max(x, y)) in allowed for x in a.members for y in b.members)

    def bj(a, b):
        return best_join(a, b, turns) if may(a, b) else none

    joins = {(i, j): bj(clusters[i], clusters[j]) for i in clusters for j in clusters if i < j}
    while len(clusters) > 1:
        (i, j), (score, k, dy, dx) = max(joins.items(), key=lambda kv: kv[1][0])
        if not np.isfinite(score):
            break                                               # nothing left that fits
        merged = join(clusters.pop(i), clusters.pop(j), k, dy, dx)
        joins = {p: v for p, v in joins.items() if i not in p and j not in p}
        for o in clusters:
            joins[(min(o, i), max(o, i))] = (bj(clusters[o], merged) if o < i else bj(merged, clusters[o]))
        clusters[i] = merged
    placed, shift = {}, 0
    for cl in clusters.values():                                # leftovers side by side, apart
        for f, (q, r, c, h, w) in cl.members.items():
            placed[f] = (q, r, c + shift)
        shift += cl.occ.shape[1] + GRID
    return placed


# ---------------------------------------------------------------- predictions
def contacts(grids, placed):
    """Pairs of fragments sharing a stud side in the assembly."""
    r0 = min(r for _, r, _ in placed.values())
    c0 = min(c for _, _, c in placed.values())
    boxes = {i: (np.rot90(grids[i][0], q), r - r0, c - c0) for i, (q, r, c) in placed.items()}
    H = max(r + o.shape[0] for o, r, c in boxes.values())
    W = max(c + o.shape[1] for o, r, c in boxes.values())
    label = np.full((H + 1, W + 1), -1, int)
    for i, (o, r, c) in boxes.items():
        label[r:r + o.shape[0], c:c + o.shape[1]][o] = i
    edges = set()
    for u, v in ((label[:, :-1], label[:, 1:]), (label[:-1, :], label[1:, :])):
        m = (u != v) & (u >= 0) & (v >= 0)
        edges |= {tuple(sorted(e)) for e in zip(u[m].tolist(), v[m].tolist())}
    return sorted(edges)


def pose(M, t, shape, q, r, c):
    """[rot_deg, tx, ty] of source -> assembly for a grid turned q quarter turns, put at stud (r, c)."""
    h, w = shape
    for _ in range(q):                                          # (x, y) -> (y, width - x)
        M, t, h, w = rot(90) @ M, rot(90) @ t + [0.0, w * STUD], w, h
    t = t + [c * STUD, r * STUD]
    return [math.degrees(math.atan2(M[0, 1], M[0, 0])), float(t[0]), float(t[1])]


def solve(args):
    d, method, rotations, allowed = args
    ids, polys, (cw, ch) = read_instance(d)
    out = {"mosaic": Path(d).name}
    n = len(ids)
    if method == "all_pairs":
        out["edges"] = [[ids[i], ids[j]] for i in range(n) for j in range(i + 1, n)]
        return out
    if method == "implode":
        fac = cw / float(GRID * STUD)
        frames = [stud_grid(None, p) for p in polys]
        placed = {}
        for i, (p, (occ, _, M, t)) in enumerate(zip(polys, frames)):
            centre = (p.min(0) + p.max(0)) / 2.0
            corner = (centre - [cw / 2.0, ch / 2.0]) / fac + GRID * STUD / 2.0 - np.array(occ.shape[::-1]) * STUD / 2.0
            placed[i] = (0, int(round(corner[1] / STUD)), int(round(corner[0] / STUD)))
    else:
        img = cv2.imread(str(Path(d) / "source.png"), cv2.IMREAD_COLOR)
        frames = [stud_grid(img, p, tilt(img, p) if rotations else 0.0) for p in polys]
        del img
        if allowed is not None:                                 # node_id pairs -> indices of `ids`
            index = {v: i for i, v in enumerate(ids)}
            allowed = {tuple(sorted((index[a], index[b]))) for a, b in allowed if a in index and b in index}
        placed = assemble(colour_features([f[:2] for f in frames]), range(4) if rotations else (0,), allowed)
    out["edges"] = [[ids[i], ids[j]] for i, j in contacts([f[:2] for f in frames], placed)]
    out["poses"] = {str(ids[i]): pose(frames[i][2], frames[i][3], frames[i][0].shape, *placed[i]) for i in range(n)}
    return out


def safe_solve(args):
    """solve(), but a mosaic that raises is reported and left without prediction."""
    try:
        return solve(args)
    except Exception as e:                                      # scored as empty by evaluate.py
        print(f"{Path(args[0]).name}: {e!r}", file=sys.stderr, flush=True)
        return {"mosaic": Path(args[0]).name, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory holding mosaic_*/ (an extracted archive)")
    ap.add_argument("--method", required=True, choices=["all_pairs", "implode", "greedy"])
    ap.add_argument("--rotations", action="store_true", help="greedy: estimate tilts and try the four quarter turns (levels L2-L4)")
    ap.add_argument("--allowed", help="greedy: JSON lines of predicted edges ({mosaic, edges}); only groups "
                    "holding a predicted pair may be joined")
    ap.add_argument("--limit", type=int, help="first N mosaics only")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = sorted(p for p in Path(a.data).rglob("mosaic_*") if (p / "source_yolo.txt").exists())[:a.limit]
    allowed = None
    if a.allowed:
        allowed = {}
        for line in open(a.allowed):
            if line.strip():
                r = json.loads(line)
                allowed[r["mosaic"]] = {tuple(e) for e in r.get("edges", [])}
    tasks = [(str(p), a.method, a.rotations, None if allowed is None else allowed.get(p.name, set())) for p in dirs]
    failed = 0
    with open(a.out, "w") as f, Pool(a.jobs) as pool:
        for r in pool.imap(safe_solve, tasks, chunksize=1):
            failed += "error" in r
            f.write(json.dumps(r) + "\n")
    print(f"{len(tasks)} mosaics -> {a.out}" + (f"  ({failed} failed, left without prediction)" if failed else ""))


if __name__ == "__main__":
    main()

"""Figure — the three measures on one test mosaic (poly_balanced, 10-15 fragments, L2).

(a) segmentation: reference polygons of source.png and the masks of the YOLO11n-seg model;
(b) adjacency: true edges found, false edges and missed edges of the greedy assembler;
(c) pose: the greedy layout moved onto the ground truth by the anchor that places the most
    fragments; placed fragments (centre within 1 stud, rotation within 2 degrees) and the others.

Usage: python make_fig_eval.py <mosaic dir> <greedy.jsonl> <yolo_pred.json> <source_1024.jpg> <out.pdf>
"""
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from matplotlib.patches import Polygon               # noqa: E402
from PIL import Image                                # noqa: E402

Image.MAX_IMAGE_PIXELS = None
D, GREEDY, YOLO, SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
INK, MUTED, ACCENT, SURFACE, ERR, LINE = "#0b0b0b", "#52514e", "#2a78d6", "#ffffff", "#d6402a", "#9a9890"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42})
CM = 1 / 2.54


def rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, s], [-s, c]])


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


layout = json.loads((D / "gt_layout.json").read_text())
graph = json.loads((D / "graph_complete.json").read_text())
pred = next(json.loads(l) for l in open(GREEDY) if json.loads(l)["mosaic"] == D.name)
frags = {int(f["node_id"]): f for f in layout["fragments"] if not f.get("missing") and f.get("source_placement")}
ids = sorted(frags)
TW = layout["target_size"][0]

# true poses (as evaluate.py)
gt = {}
for i, f in frags.items():
    sp = f["source_placement"]
    x0, y0, x1, y1 = f["bbox_target"]
    c_tgt = np.array([x0 + (x1 - x0 + 1) / 2.0, y0 + (y1 - y0 + 1) / 2.0])
    c_src = np.array([sp["x"] + sp["w"] / 2.0, sp["y"] + sp["h"] / 2.0])
    th = -sp["rotation_deg"]
    gt[i] = (th, c_tgt - rot(th) @ c_src, c_src, c_tgt)

# alignment on the best anchor (as evaluate.count_placed)
P = {int(k): v for k, v in pred["poses"].items()}
q = np.array([rot(P[i][0]) @ gt[i][2] + np.array(P[i][1:3]) for i in ids])
th = np.array([float(P[i][0]) for i in ids])
g = np.array([gt[i][3] for i in ids])
gth = np.array([gt[i][0] for i in ids])
tol = TW / 96
best = (-1, None, None)
for a in range(len(ids)):
    psi = gth[a] - th[a]
    ok = (np.linalg.norm((q - q[a]) @ rot(psi).T + g[a] - g, axis=1) <= tol) & (np.abs(wrap(th + psi - gth)) <= 2.0)
    if ok.sum() > best[0]:
        best = (int(ok.sum()), a, ok)
n_placed, a, placed = best
psi = gth[a] - th[a]


def moved(i):
    """Vertices of fragment i's true footprint, carried by its predicted pose then by the alignment."""
    poly = np.asarray(frags[i]["polygon_raw"], float)
    th_i, t_i = gt[i][0], gt[i][1]
    src = (poly - t_i) @ rot(th_i)                       # inverse of the true pose (rot is orthogonal)
    k = ids.index(i)
    asm = src @ rot(P[i][0]).T + np.array(P[i][1:3])
    return (asm - q[a]) @ rot(psi).T + g[a]


# adjacency of the greedy prediction
true = {tuple(sorted((e["src"], e["dst"]))) for e in graph["edges"]}
got = {tuple(sorted(map(int, e))) for e in pred["edges"]}
tp, fp, fn = got & true, got - true, true - got
cent = {i: np.asarray(frags[i]["polygon_raw"], float).mean(0) for i in ids}

# ------------------------------------------------------------------------- figure
src_img = np.asarray(Image.open(SRC).convert("RGB"))
tgt = Image.open(D / "target.png").convert("RGB").resize((900, 900), Image.LANCZOS)
tgt_img = np.asarray(tgt)
sx = 900 / TW

allpts = np.vstack([moved(i) * sx for i in ids] + [np.array([[0, 0], [900, 900]])])
lo, hi = allpts.min(0) - 25, allpts.max(0) + 25
H = 6.6
fig = plt.figure(figsize=(15.6 * CM, H * CM))
ha = src_img.shape[0] / src_img.shape[1]
wa = 5.0 / ha
wc = min(15.6 - (wa + 0.55 + 5.0 + 0.45), 5.0 * (hi[0] - lo[0]) / (hi[1] - lo[1]))
axa = fig.add_axes([0.0, 0.0, wa / 15.6, 5.0 / H])
axb = fig.add_axes([(wa + 0.55) / 15.6, 0.0, 5.0 / 15.6, 5.0 / H])
axc = fig.add_axes([(wa + 0.55 + 5.0 + 0.45) / 15.6, 0.0, wc / 15.6, 5.0 / H])
for ax in (axa, axb, axc):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c3c2b7"); s.set_linewidth(0.5)


def title(ax, x_cm, head, sub):
    fig.text(x_cm / 15.6, (5.0 + 1.15) / H, head, fontweight="bold", color=INK, va="baseline")
    fig.text(x_cm / 15.6, (5.0 + 0.35) / H, sub, color=MUTED, va="baseline", linespacing=1.25)


# (a) segmentation
axa.imshow(src_img)
hS, wS = src_img.shape[:2]
ref = []
for line in (D / "source_yolo.txt").read_text().split("\n"):
    v = line.split()
    if len(v) > 6:
        ref.append(np.array(v[1:], float).reshape(-1, 2) * [wS, hS])
yp = json.loads(YOLO.read_text())
for p in ref:
    axa.add_patch(Polygon(p, closed=True, fill=False, ec=INK, lw=1.6, alpha=0.55))
for p in yp["polys_norm"]:
    axa.add_patch(Polygon(np.array(p) * [wS, hS], closed=True, fill=False, ec=ACCENT, lw=0.7))
axa.set_xlim(0, wS); axa.set_ylim(hS, 0)
title(axa, 0.0, "(a) Segmentation", "reference (dark)\nYOLO11n-seg (blue)")

# (b) adjacency
axb.imshow(tgt_img, alpha=0.35)
for i in ids:
    axb.add_patch(Polygon(np.asarray(frags[i]["polygon_raw"]) * sx, closed=True, fill=False, ec=LINE, lw=0.4))
def edges(es, color, ls, lw):
    segs = [[cent[u] * sx, cent[v] * sx] for u, v in es if u in cent and v in cent]
    axb.add_collection(LineCollection(segs, colors=color, linestyles=ls, linewidths=lw, capstyle="round"))
edges(fn, MUTED, (0, (2, 1.5)), 0.8)
edges(tp, ACCENT, "solid", 1.1)
edges(fp, ERR, "solid", 1.1)
xy = np.array([cent[i] * sx for i in ids])
axb.scatter(xy[:, 0], xy[:, 1], s=9, c=INK, edgecolors=SURFACE, linewidths=0.5, zorder=5)
axb.set_xlim(0, 900); axb.set_ylim(900, 0)
P_, R_ = len(tp) / max(1, len(got)), len(tp) / max(1, len(true))
title(axb, (wa + 0.55), "(b) Adjacency",
      f"found (blue) {len(tp)}, false (red) {len(fp)}, missed (dashed) {len(fn)}\n"
      f"precision {P_:.2f}, recall {R_:.2f}, F1 {2 * P_ * R_ / (P_ + R_):.2f}")

# (c) pose
for i in ids:
    axc.add_patch(Polygon(np.asarray(frags[i]["polygon_raw"]) * sx, closed=True, fill=False, ec=LINE, lw=0.5, ls=(0, (2, 1.5))))
for k, i in enumerate(ids):
    m = moved(i) * sx
    col = ACCENT if placed[k] else ERR
    axc.add_patch(Polygon(m, closed=True, fc=col, ec=col, alpha=0.38 if placed[k] else 0.45, lw=0.6))
c_a = cent[ids[a]] * sx
axc.scatter([c_a[0]], [c_a[1]], marker="+", s=40, c=INK, linewidths=1.0, zorder=6)
axc.set_xlim(lo[0], hi[0]); axc.set_ylim(hi[1], lo[1]); axc.set_aspect('equal', adjustable='datalim')
title(axc, (wa + 0.55 + 5.0 + 0.45), "(c) Pose",
      f"layout aligned on the anchor (+); placed (blue) {n_placed} of {len(ids)},\n"
      f"misplaced (red); dashed: true footprints. Not solved")

fig.savefig(OUT, dpi=450)
fig.savefig(OUT.with_suffix(".png"), dpi=220)
print(f"{D.name}: {len(ids)} fragments, placed {n_placed}, edges tp {len(tp)} fp {len(fp)} fn {len(fn)}")

"""Figure 1 — one painting through the dataset: what an instance holds and the three axes.

Row 1  what one instance holds: the mosaic, a close-up showing that cuts follow tile
       joints, the adjacency graph (ground truth), the scattered input with its
       instance polygons.
Row 2  axis A (number of fragments k) x axis B (cut pattern), same painting.
Row 3  axis C: the five levels L0..L4, same painting, same partition.

Usage : python make_fig_instance.py <examples_dir> <out.pdf>
        <examples_dir>/<config>/<k>/<level>/  holds target.png, source.png,
        source_yolo.txt, gt_layout.json, graph_complete.json for ONE painting
        (see extract_examples.py).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
from matplotlib.collections import LineCollection   # noqa: E402
from PIL import Image                                # noqa: E402

Image.MAX_IMAGE_PIXELS = None
EX, OUT = Path(sys.argv[1]), Path(sys.argv[2])

INK, MUTED, ACCENT, SURFACE = "#0b0b0b", "#52514e", "#2a78d6", "#ffffff"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
                     "font.size": 6.5, "pdf.fonttype": 42, "svg.fonttype": "none"})
CM = 1 / 2.54
KS = ["k02", "k03", "k05", "k10-15"]
K_LABEL = {"k02": "k = 2", "k03": "k = 3", "k05": "k = 5", "k10-15": "k = 10–15"}
LEVELS = [("L0_explode", "L0", "exploded view"), ("L1_translation", "L1", "random scatter"),
          ("L2_rotation", "L2", "+ rotation"), ("L3_light", "L3", "+ light wear"),
          ("L4_strong", "L4", "+ strong wear")]


def inst(config, k, level):
    d = EX / config / k / level
    return {"dir": d, "layout": json.loads((d / "gt_layout.json").read_text()),
            "graph": json.loads((d / "graph_complete.json").read_text())}


def load_rgb(path, max_side):
    im = Image.open(path).convert("RGB")
    s = max_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return np.asarray(im), im.size


def centroid(poly):
    P = np.asarray(poly, dtype=np.float64)
    x, y = P[:, 0], P[:, 1]
    a = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = a.sum() / 2.0
    return np.array([((x + np.roll(x, -1)) * a).sum() / (6 * A), ((y + np.roll(y, -1)) * a).sum() / (6 * A)])


def outlines(ax, polys, lw=0.9, color=SURFACE, halo=INK, halo_lw=None):
    segs = [np.vstack([p, p[:1]]) for p in (np.asarray(q, dtype=np.float64) for q in polys)]
    ax.add_collection(LineCollection(segs, colors=halo, linewidths=(halo_lw or lw * 2.2), capstyle="round", joinstyle="round"))
    ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, capstyle="round", joinstyle="round"))


def frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
        s.set_color("#c3c2b7")


def show_target(ax, I, max_side=900, dim=0.0, cuts=True, graph=False, lw=0.8):
    img, _ = load_rgb(I["dir"] / "target.png", max_side)
    W, H = I["layout"]["target_size"]
    if dim:
        img = (img * (1 - dim) + 255 * dim).astype(np.uint8)
    ax.imshow(img, extent=(0, W, H, 0), interpolation="lanczos")
    polys = [f["polygon_raw"] for f in I["layout"]["fragments"]]
    if cuts:
        outlines(ax, polys, lw=lw)
    if graph:
        C = {f["node_id"]: centroid(f["polygon_raw"]) for f in I["layout"]["fragments"]}
        segs = [np.vstack([C[e["src"]], C[e["dst"]]]) for e in I["graph"]["edges"]]
        ax.add_collection(LineCollection(segs, colors=SURFACE, linewidths=2.0, capstyle="round", zorder=3))
        ax.add_collection(LineCollection(segs, colors=ACCENT, linewidths=1.0, capstyle="round", zorder=4))
        xy = np.array(list(C.values()))
        ax.scatter(xy[:, 0], xy[:, 1], s=13, c=ACCENT, edgecolors=SURFACE, linewidths=0.8, zorder=5)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    frame(ax)


def junction(I, half=7):
    """Centre (in px) of a window where at least three fragments meet, nearest to the image centre."""
    from matplotlib.path import Path as MPath
    W, H = I["layout"]["target_size"]
    stud = W // 96
    yy, xx = np.mgrid[0:96, 0:96]
    pts = np.c_[(xx.ravel() + 0.5) * stud, (yy.ravel() + 0.5) * stud]
    lab = np.full(96 * 96, -1)
    for f in I["layout"]["fragments"]:
        lab[MPath(np.asarray(f["polygon_raw"])).contains_points(pts)] = f["node_id"]
    lab = lab.reshape(96, 96)
    best, score = (48, 48), -1
    for r in range(half, 96 - half):
        for c in range(half, 96 - half):
            n = len(set(lab[r - 3:r + 3, c - 3:c + 3].ravel()) - {-1})
            s = n * 100 - abs(r - 48) - abs(c - 48)
            if n >= 3 and s > score:
                best, score = (r, c), s
    return best[1] * stud, best[0] * stud, half * stud


def show_zoom(ax, I):
    cx, cy, h = junction(I)
    im = Image.open(I["dir"] / "target.png").convert("RGB").crop((cx - h, cy - h, cx + h, cy + h))
    ax.imshow(np.asarray(im), extent=(cx - h, cx + h, cy + h, cy - h), interpolation="nearest")
    outlines(ax, [f["polygon_raw"] for f in I["layout"]["fragments"]], lw=1.6, halo_lw=3.4)
    ax.set_xlim(cx - h, cx + h)
    ax.set_ylim(cy + h, cy - h)
    frame(ax)
    return cx, cy, h


def content_box(img, pad=0.03):
    ink = np.argwhere(img.min(axis=2) < 250)
    (y0, x0), (y1, x1) = ink.min(0), ink.max(0)
    p = int(pad * max(img.shape[:2]))
    return max(0, x0 - p), max(0, y0 - p), min(img.shape[1], x1 + p), min(img.shape[0], y1 + p)


def show_source(ax, I, max_side=1400, polygons=False, crop=True, window=None):
    """window = (x0, y0, x1, y1) as fractions of the canvas: show that part only."""
    img, _ = load_rgb(I["dir"] / "source.png", max_side)
    h, w = img.shape[:2]
    if window is not None:
        x0, y0, x1, y1 = (int(round(window[0] * w)), int(round(window[1] * h)),
                          int(round(window[2] * w)), int(round(window[3] * h)))
    else:
        x0, y0, x1, y1 = content_box(img) if crop else (0, 0, w, h)
    ax.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0), interpolation="lanczos")
    if polygons:
        polys = []
        for line in (I["dir"] / "source_yolo.txt").read_text().split("\n"):
            v = line.split()
            if len(v) > 6:
                polys.append(np.asarray(v[1:], dtype=np.float64).reshape(-1, 2) * [w, h])
        outlines(ax, polys, lw=0.8, color=ACCENT, halo=SURFACE, halo_lw=1.9)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_aspect("equal")
    frame(ax)
    return (x1 - x0) / (y1 - y0)


# ---------------------------------------------------------------- layout (cm) ----------
W_CM, EDGE = 15.0, 0.03                    # EDGE keeps the outer frames inside the canvas
GAP, LAB = 0.22, 0.40                      # gap between panels, height of a label line
r1 = (W_CM - 2 * EDGE - 3 * GAP) / 4       # row 1: four square panels
MID = 0.40                                 # wider gap between the two cut patterns
r2 = (W_CM - 2 * EDGE - 6 * GAP - MID) / 8 # row 2: eight square panels
main = inst("poly_balanced", "k10-15", "L2_rotation")
worn = inst("poly_balanced", "k10-15", "L4_strong")

# row 3 panel widths follow each canvas' content aspect ratio
lv = [inst("poly_balanced", "k10-15", L) for L, _, _ in LEVELS]
asp = []
for I in lv:
    img, _ = load_rgb(I["dir"] / "source.png", 500)
    x0, y0, x1, y1 = content_box(img)
    asp.append((x1 - x0) / (y1 - y0))
r3 = (W_CM - 2 * EDGE - 4 * GAP) / sum(asp)   # common height: the five panels fill the width
SEP = 0.22
H_CM = LAB + r1 + SEP + 2 * LAB + r2 + LAB + SEP + 2 * LAB + r3 + EDGE
fig = plt.figure(figsize=(W_CM * CM, H_CM * CM))


def axes(x, y_top, w, h):
    return fig.add_axes([x / W_CM, 1 - (y_top + h) / H_CM, w / W_CM, h / H_CM])


def label(x, y_top, text, **kw):
    fig.text(x / W_CM, 1 - (y_top + 0.29) / H_CM, text, ha=kw.pop("ha", "left"), va="baseline",
             color=kw.pop("color", INK), **kw)


# --- row 1: what one instance holds ---
y = 0.0
titles = ["a  Brick mosaic of a painting", "b  Cuts follow tile joints",
          "c  Ground truth: adjacency", "d  Input: worn pieces, masks"]
for i, t in enumerate(titles):
    label(EDGE + i * (r1 + GAP), y, t, fontweight="bold")
y += LAB
a1 = axes(EDGE, y, r1, r1)
show_target(a1, main, cuts=False)
a2 = axes(EDGE + r1 + GAP, y, r1, r1)
cx, cy, h = show_zoom(a2, main)
a1.add_patch(plt.Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec=SURFACE, lw=1.6))
a1.add_patch(plt.Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec=INK, lw=0.7))
a3 = axes(EDGE + 2 * (r1 + GAP), y, r1, r1)
show_target(a3, main, dim=0.55, graph=True, lw=0.7)
a4 = axes(EDGE + 3 * (r1 + GAP), y, r1, r1)
cw, ch = worn["layout"]["canvas_size"]
show_source(a4, worn, max_side=2600, polygons=True, window=(0.0, 0.02, 1.0, 0.02 + cw / ch))
y += r1 + SEP

# --- row 2: axes A and B ---
label(EDGE, y, "Axes A and B: number of fragments k, under two cut patterns", fontweight="bold")
y += LAB
half = 4 * r2 + 3 * GAP
label(EDGE, y, "poly_balanced: variable tiles, fragments of equal size", color=MUTED)
label(EDGE + half + MID, y, "mono_compact: 1×1 tiles, band-shaped fragments", color=MUTED)
y += LAB
for j, cfg in enumerate(["poly_balanced", "mono_compact"]):
    for i, k in enumerate(KS):
        x = EDGE + j * (half + MID) + i * (r2 + GAP)
        show_target(axes(x, y, r2, r2), inst(cfg, k, "L0_explode"), max_side=420, lw=0.6)
        label(x + r2 / 2, y + r2 + 0.03, K_LABEL[k], ha="center", color=MUTED)
y += r2 + LAB + SEP

# --- row 3: axis C ---
label(EDGE, y, "Axis C: five levels, same mosaic and same partition", fontweight="bold")
y += LAB
x = EDGE
for (L, short, name), a in zip(LEVELS, asp):
    fig.text(x / W_CM, 1 - (y + 0.29) / H_CM, short, ha="left", va="baseline", color=INK, fontweight="bold")
    fig.text((x + 0.42) / W_CM, 1 - (y + 0.29) / H_CM, name, ha="left", va="baseline", color=MUTED)
    x += a * r3 + GAP
y += LAB
x = EDGE
for I, a in zip(lv, asp):
    show_source(axes(x, y, a * r3, r3), I)
    x += a * r3 + GAP

fig.savefig(OUT, dpi=450)
fig.savefig(OUT.with_suffix(".png"), dpi=220)
print("wrote", OUT, f"({W_CM:.1f} x {H_CM:.1f} cm)")

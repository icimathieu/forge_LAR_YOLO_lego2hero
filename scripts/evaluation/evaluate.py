#!/usr/bin/env python3
"""LEGO2HERO evaluation: adjacency F1, placement accuracy, solved rate.

    python scripts/evaluation/evaluate.py --gt <test.tar.gz | dir of mosaic_*> --pred pred.jsonl

Ground truth is read from `graph_complete.json` (edges) and `gt_layout.json` (pose)
of each mosaic. Predictions: one JSON object per line,

    {"mosaic": "mosaic_<uid>",
     "edges": [[0, 3], [1, 2]],                       # pairs of node_id, optional
     "poses": {"0": [rot_deg, tx, ty], "1": [...]}}   # optional

A pose is the rigid motion that takes a fragment from `source.png` to the assembly:
p_assembly = R(rot_deg) . p_source + (tx, ty), in pixels, rot_deg counter-clockwise
on screen (the convention of PIL.Image.rotate). The assembly frame is free: the
predicted layout is aligned on the ground truth on one of its fragments, and the
fragment that places the most others is kept (so one misplaced fragment does not
spoil the alignment of the rest).

Metrics, over the mosaics of --gt (a mosaic without prediction counts as empty):
  adjacency  precision / recall / F1 on edges between fragments present in the
             input, micro-averaged (pooled over mosaics) and macro (mean of
             per-mosaic F1);
  placed     share of present fragments whose centre is within --tol-studs of its
             true position and whose rotation is within --tol-deg, after that
             alignment; a fragment that agrees with no other one is not placed;
  solved     share of mosaics whose present fragments are all placed.
Missing fragments (level L4) are left out of every metric.
"""
import argparse
import json
import math
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np

GRID = 96                                    # studs per mosaic side


def rot(deg):
    """Counter-clockwise on screen (image coordinates, y down), as PIL.Image.rotate."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, s], [-s, c]])


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def read_gt(path):
    """Yield (mosaic, graph_complete, gt_layout) from a directory or a .tar(.gz)."""
    path = Path(path)
    want = ("graph_complete.json", "gt_layout.json")
    if path.is_dir():
        for d in sorted(path.rglob("mosaic_*")):
            if d.is_dir() and all((d / f).exists() for f in want):
                yield d.name, json.loads((d / want[0]).read_text()), json.loads((d / want[1]).read_text())
        return
    pending = {}
    with tarfile.open(path, "r|*") as tar:
        for m in tar:
            parts = PurePosixPath(m.name).parts
            if not m.isfile() or parts[-1] not in want or parts[-1].startswith("._"):
                continue
            mosaic = next((p for p in parts if p.startswith("mosaic_")), None)
            if mosaic is None or parts[-2] != mosaic:
                continue
            pending.setdefault(mosaic, {})[parts[-1]] = json.load(tar.extractfile(m))
            if len(pending[mosaic]) == 2:
                d = pending.pop(mosaic)
                yield mosaic, d[want[0]], d[want[1]]


def gt_poses(layout):
    """node_id -> (rot_deg, t, source centre, target centre) for present fragments."""
    out = {}
    for f in layout["fragments"]:
        sp = f.get("source_placement")
        if f.get("missing") or sp is None:
            continue
        x0, y0, x1, y1 = f["bbox_target"]
        c_tgt = np.array([x0 + (x1 - x0 + 1) / 2.0, y0 + (y1 - y0 + 1) / 2.0])
        c_src = np.array([sp["x"] + sp["w"] / 2.0, sp["y"] + sp["h"] / 2.0])
        theta = -sp["rotation_deg"]                       # undo the scatter rotation
        out[int(f["node_id"])] = (theta, c_tgt - rot(theta) @ c_src, c_src, c_tgt)
    return out


def count_placed(q, theta, g, g_theta, tol_px, tol_deg):
    """Largest number of fragments placed by an alignment on one fragment.

    q, theta: predicted centres and rotations; g, g_theta: true ones. For each anchor
    a, the predicted layout is moved rigidly so that fragment a sits exactly on its
    true pose; the anchor that places the most fragments wins. A group of one (the
    anchor alone) counts for nothing.
    """
    best = 0
    for a in range(len(q)):
        psi = g_theta[a] - theta[a]
        t_err = np.linalg.norm((q - q[a]) @ rot(psi).T + g[a] - g, axis=1)
        r_err = np.abs(wrap(theta + psi - g_theta))
        best = max(best, int(((t_err <= tol_px) & (r_err <= tol_deg)).sum()))
    return best if best >= 2 else 0


def score_mosaic(graph, layout, pred, tol_px, tol_deg):
    gt = gt_poses(layout)
    present = set(gt)
    true = {tuple(sorted((e["src"], e["dst"]))) for e in graph["edges"]}
    true = {e for e in true if e[0] in present and e[1] in present}
    r = {"n_frag": len(present), "has_edges": "edges" in pred, "has_poses": "poses" in pred}

    got = {tuple(sorted((int(a), int(b)))) for a, b in pred.get("edges", []) if int(a) != int(b)}
    got = {e for e in got if e[0] in present and e[1] in present}
    r["tp"], r["fp"], r["fn"] = len(got & true), len(got - true), len(true - got)

    poses = {int(k): v for k, v in pred.get("poses", {}).items() if int(k) in present}
    placed = 0
    if len(poses) >= 2:
        ids = sorted(poses)
        q = np.array([rot(poses[i][0]) @ gt[i][2] + np.array(poses[i][1:3], float) for i in ids])
        placed = count_placed(q, np.array([float(poses[i][0]) for i in ids]), np.array([gt[i][3] for i in ids]),
                              np.array([gt[i][0] for i in ids]), tol_px, tol_deg)
    elif len(poses) == 1 and len(present) == 1:
        placed = 1
    r["placed"] = placed
    r["solved"] = int(placed == len(present))
    return r


def aggregate(rows):
    def f1(tp, fp, fn):
        p = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        return p, rec, (2 * p * rec / (p + rec) if p + rec else 0.0)

    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    p, rec, f = f1(tp, fp, fn)
    n_frag = sum(r["n_frag"] for r in rows)
    out = {"mosaics": len(rows), "fragments": n_frag, "true_edges": tp + fn}
    if any(r["has_edges"] for r in rows):
        out.update(adjacency_precision=round(p, 4), adjacency_recall=round(rec, 4), adjacency_f1=round(f, 4),
                   adjacency_f1_macro=round(float(np.mean([f1(r["tp"], r["fp"], r["fn"])[2] for r in rows])), 4))
    if any(r["has_poses"] for r in rows):
        out.update(placed=round(sum(r["placed"] for r in rows) / n_frag, 4),
                   solved=round(sum(r["solved"] for r in rows) / len(rows), 4))
    return out


def evaluate(gt_path, predictions, tol_studs=1.0, tol_deg=2.0, limit=None):
    """predictions: dict mosaic -> prediction object. Returns the aggregate dict."""
    rows = []
    for mosaic, graph, layout in read_gt(gt_path):
        tol_px = tol_studs * layout["target_size"][0] / GRID
        rows.append(score_mosaic(graph, layout, predictions.get(mosaic, {}), tol_px, tol_deg))
        if limit and len(rows) >= limit:
            break
    return aggregate(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="test.tar.gz, or a directory holding mosaic_*/")
    ap.add_argument("--pred", required=True, help="predictions, JSON lines")
    ap.add_argument("--tol-studs", type=float, default=1.0, help="position tolerance, in studs (1/96 of the side)")
    ap.add_argument("--tol-deg", type=float, default=2.0, help="rotation tolerance, in degrees")
    a = ap.parse_args()
    preds = {}
    for line in open(a.pred):
        if line.strip():
            d = json.loads(line)
            preds[d["mosaic"]] = d
    print(json.dumps(evaluate(a.gt, preds, a.tol_studs, a.tol_deg), indent=1))


if __name__ == "__main__":
    main()

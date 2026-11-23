"""Scale-free shape descriptors shared by the synthetic and the real analysis.

Both sides go through the SAME contour encoding as the dataset itself
(scripts/features/fragment_features.py: extract_polygon + resample_reflex_aware,
area budget eps = 1 %), so the numbers are comparable by construction.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]          # .../lego2hero
sys.path.insert(0, str(REPO / "scripts"))
from features.fragment_features import (            # noqa: E402
    _classify_vertices, _polygon_signed_area, extract_polygon, resample_reflex_aware)

EPS = 0.01


def perimeter(P):
    P = np.asarray(P, dtype=np.float64)
    return float(np.linalg.norm(P - np.roll(P, -1, axis=0), axis=1).sum())


def describe(polygon_raw, polygon_n=None):
    """Descriptors of one fragment outline (pixel coordinates, any scale).

    polygon_raw : exact outline. polygon_n : encoded outline (computed if None).
    """
    raw = np.asarray(polygon_raw, dtype=np.float32)
    if len(raw) < 4:
        return None
    if polygon_n is None:
        polygon_n = resample_reflex_aware(raw, n_min=0, max_area_loss=EPS)
    enc = np.asarray(polygon_n, dtype=np.float32)
    a_raw = abs(_polygon_signed_area(raw))
    a_enc = abs(_polygon_signed_area(enc)) if len(enc) >= 3 else 0.0
    if a_raw <= 0 or a_enc <= 0:
        return None
    hull = cv2.convexHull(raw)
    a_hull = float(cv2.contourArea(hull))
    (_, _), (w, h), _ = cv2.minAreaRect(raw)
    p_enc = perimeter(enc)
    kind = _classify_vertices(enc)
    return {
        "n_raw": int(len(raw)),
        "n_vertices": int(len(enc)),
        "encoding_loss": float(1.0 - a_enc / a_raw),
        "area": float(a_raw),
        "solidity": float(a_raw / a_hull) if a_hull > 0 else float("nan"),
        "circularity": float(4.0 * np.pi * a_enc / (p_enc ** 2)) if p_enc > 0 else float("nan"),
        "aspect": float(min(w, h) / max(w, h)) if max(w, h) > 0 else float("nan"),
        "reflex_share": float((kind < 0).mean()) if len(kind) else float("nan"),
    }


def summarise(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=np.float64)
    if len(v) == 0:
        return None
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(len(v)), "mean": float(v.mean()), "min": float(v.min()), "p05": float(q[0]),
            "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4]),
            "max": float(v.max())}


__all__ = ["describe", "summarise", "extract_polygon", "resample_reflex_aware", "EPS", "REPO"]

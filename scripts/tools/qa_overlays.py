#!/usr/bin/env python3
"""Overlays de contrôle sur l'échantillon : YOLO-Seg + reco-B.

Pour chaque (dataset, palier) de `output/qa_sample`, prend la **même** mosaïque
(uuid partagé par tous les paliers → comparaison L0→L4 à contenu constant) et
écrit dans le dossier de la mosaïque :

* `source_yolo_viz.png` — polygones `source_yolo.txt` repeints sur `source.png`
  (contrôle : les masques collent-ils aux fragments ? la normalisation par le
  canvas agrandi est-elle correcte ?)
* `recob_viz.png` — perte de dégradation (hachures grises) vs perte d'encodage
  reco-B (hachures couleur), en repère target.

Les copies sont rassemblées à plat dans `--out` pour la revue.
"""
import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mosaic2fragments"))
Image.MAX_IMAGE_PIXELS = None       # L0 monte à 260 Mpx (cf. qa_contact_sheets)

import visualize  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="output/qa_sample")
    p.add_argument("--out", default="output/qa_overlays")
    p.add_argument("--per-cell", type=int, default=1, help="mosaïques par dataset×palier")
    a = p.parse_args()
    root, out = Path(a.sample), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cells = sorted(d for d in root.glob("*/k*/L*") if d.is_dir())
    for c in cells:
        tag = "_".join(c.parts[-3:])
        for m in sorted(d for d in c.iterdir() if d.is_dir())[:a.per_cell]:
            try:
                visualize.visualize(m)
                visualize.visualize_recob(m)
            except Exception as e:                      # noqa: BLE001
                print(f"✗ {tag}/{m.name[:14]} : {type(e).__name__}: {e}", flush=True)
                continue
            for f, suf in (("source_yolo_viz.png", "yolo"), ("recob_viz.png", "recob")):
                if (m / f).exists():
                    shutil.copy(m / f, out / f"{suf}_{tag}_{m.name[7:15]}.png")
            print(f"✓ {tag}/{m.name[7:15]}", flush=True)


if __name__ == "__main__":
    main()

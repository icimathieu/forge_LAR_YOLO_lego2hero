#!/usr/bin/env python3
"""Planches de contact pour la revue qualitative de l'échantillon `qa_sample_hf.py`.

Deux familles de planches :

* `sheet_<dataset>_<palier>.png` — 50 cellules `target | source` côte à côte
  (une par mosaïque échantillonnée) : on balaye d'un coup d'œil les erreurs de
  placement, les mosaïques dégénérées (aplats), la sévérité de la dégradation.
* `targets_<dataset>.png` — les 50 targets seuls, en grille dense : c'est la vue
  qui fait sauter aux yeux une **répétition** de peinture.

Chaque cellule porte les 8 premiers caractères de l'uuid → un doublon visuel se
retrouve dans `manifest.json`.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

# les `source.png` de L0_explode montent à 16128² (260 Mpx) → au-delà du garde-fou
# anti-« decompression bomb » de PIL, qui lèverait DecompressionBombError.
Image.MAX_IMAGE_PIXELS = None

TH = 190          # côté d'une vignette
PAD = 6
LAB = 13          # bande de label sous la cellule


def _thumb(p, size=TH):
    im = Image.open(p).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    bg = Image.new("RGB", (size, size), (245, 245, 245))
    bg.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return bg


def sheet(mosaics, out, title, pair=True, cols=5):
    """`pair=True` → cellule target|source ; sinon target seul (grille dense)."""
    cw = TH * 2 + PAD if pair else TH
    ch = TH + LAB
    rows = (len(mosaics) + cols - 1) // cols
    W = cols * (cw + PAD) + PAD
    H = rows * (ch + PAD) + PAD + 26
    sh = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sh)
    d.text((PAD, 8), title, fill=(0, 0, 0))

    for i, m in enumerate(sorted(mosaics)):
        x = PAD + (i % cols) * (cw + PAD)
        y = 26 + PAD + (i // cols) * (ch + PAD)
        try:
            sh.paste(_thumb(m / "target.png"), (x, y))
            if pair and (m / "source.png").exists():
                sh.paste(_thumb(m / "source.png"), (x + TH + PAD, y))
        except (FileNotFoundError, OSError) as e:
            d.text((x + 4, y + 4), f"ERR {e.__class__.__name__}", fill=(200, 0, 0))
        d.text((x + 2, y + TH + 1), m.name.replace("mosaic_", "")[:8], fill=(90, 90, 90))
    out.parent.mkdir(parents=True, exist_ok=True)
    sh.save(out)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sample", default="output/qa_sample")
    p.add_argument("--out", default="output/qa_sheets")
    a = p.parse_args()
    root, out = Path(a.sample), Path(a.out)

    paliers = sorted({d.name for d in root.glob("*/*/L*") if d.is_dir()})
    datasets = sorted({f"{d.parent.name}/{d.name}" for d in root.glob("*/k*") if d.is_dir()})

    for ds in datasets:
        tag = ds.replace("/", "_")
        for L in paliers:
            mos = [m for m in (root / ds / L).iterdir() if m.is_dir()] \
                if (root / ds / L).is_dir() else []
            if not mos:
                continue
            o = sheet(mos, out / f"sheet_{tag}_{L}.png", f"{ds}  {L}   ({len(mos)} mosaïques — gauche: target / droite: source)")
            print("[sheet]", o)
        # vue « répétitions » : targets seuls, pris sur le premier palier dispo
        for L in paliers:
            mos = [m for m in (root / ds / L).iterdir() if m.is_dir()] \
                if (root / ds / L).is_dir() else []
            if mos:
                o = sheet(mos, out / f"targets_{tag}.png",
                          f"{ds} — targets seuls ({len(mos)}) — repérage des répétitions",
                          pair=False, cols=10)
                print("[targets]", o)
                break


if __name__ == "__main__":
    main()

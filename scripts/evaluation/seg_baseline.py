#!/usr/bin/env python3
"""Segmentation baseline on the fixed split: YOLO11n-seg, one class (fragment).

    python seg_baseline.py prep  --cell poly_balanced/k10-15/L0_explode --out ds
    python seg_baseline.py train --data ds/poly_balanced__k10-15__L0_explode/data.yaml --name L0
    python seg_baseline.py eval  --weights runs/segment/L0/weights/best.pt \\
        --data ds/poly_balanced__k10-15__L2_rotation/data.yaml --tag L0-to-L2 --out seg.json

`prep` downloads <cell>/{train,val,test}.tar.gz from the Hub (or reads them from
--local), and writes an Ultralytics dataset: source.png reduced to 1024 px on its
long side (JPEG), source_yolo.txt unchanged (its polygons are normalised, so they
stay exact). Training settings follow the team's first experiments
(github.com/Phineaax/FromLegoToHero, train.py): 20 epochs, 1024 px, no mosaic
augmentation, no rotation augmentation (rotation belongs to levels L2 and above).
Requires `ultralytics` (not a dependency of the project): uv run --with ultralytics ...
"""
import argparse
import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SPLITS = ["train", "val", "test"]


def reduce_save(args):
    data, dst, side = args
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    f = max(w, h) // side
    if f > 1:
        im = im.reduce(f)                                   # integer factor first: fast on very large images
    im = im.convert("RGB")
    s = side / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)
    im.save(dst, "JPEG", quality=92)
    return dst


def prep(a):
    out = Path(a.out) / a.cell.replace("/", "__")
    limits = {"train": a.limit_train, "val": a.limit_val, "test": None}
    for split in a.splits.split(","):
        img, lab = out / "images" / split, out / "labels" / split
        if (out / f"{split}.done").exists():
            print(f"[skip] {a.cell} {split}")
            continue
        img.mkdir(parents=True, exist_ok=True)
        lab.mkdir(parents=True, exist_ok=True)
        if a.local:
            src = Path(a.local) / a.cell / f"{split}.tar.gz"
        else:
            from huggingface_hub import hf_hub_download
            src = Path(hf_hub_download(a.repo, f"{a.cell}/{split}.tar.gz", repo_type="dataset", local_dir=a.cache))
        keep, n, jobs = set(), 0, []
        with tarfile.open(src, "r|gz") as tin, ProcessPoolExecutor(a.jobs) as pool:
            for m in tin:
                parts = m.name.split("/")
                if len(parts) != 2 or parts[1] not in ("source.png", "source_yolo.txt"):
                    continue
                uid = parts[0]
                if uid not in keep:
                    if limits[split] and len(keep) >= limits[split]:
                        continue                              # members of one mosaic are contiguous
                    keep.add(uid)
                data = tin.extractfile(m).read()
                if parts[1] == "source_yolo.txt":
                    (lab / f"{uid}.txt").write_bytes(data)
                else:
                    jobs.append(pool.submit(reduce_save, (data, str(img / f"{uid}.jpg"), a.side)))
                    while len(jobs) >= 2 * a.jobs:              # bound the memory held by pending images
                        jobs.pop(0).result()
                        n += 1
                        if n % 200 == 0:
                            print(f"  {a.cell} {split}: {n}", flush=True)
            for j in jobs:
                j.result()
        n_img, n_lab = len(list(img.glob("*.jpg"))), len(list(lab.glob("*.txt")))
        assert n_img == n_lab == len(keep), (n_img, n_lab, len(keep))
        (out / f"{split}.done").write_text(str(n_img))
        print(f"[ok] {a.cell} {split}: {n_img} images", flush=True)
        if not a.local and not a.keep_archives:
            src.unlink()
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: fragment\n")


def train(a):
    from ultralytics import YOLO
    YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, name=a.name,
                        device=a.device, workers=a.workers, exist_ok=True, resume=a.resume,
                        mosaic=0.0, close_mosaic=0, scale=0.3, fliplr=0.5, flipud=0.5, degrees=0.0,
                        overlap_mask=True, plots=False, seed=0)


def evaluate(a):
    from ultralytics import YOLO
    m = YOLO(a.weights).val(data=a.data, imgsz=a.imgsz, split=a.split, device=a.device, batch=a.batch,
                            workers=a.workers, plots=False, name=f"val_{a.tag}", exist_ok=True)
    row = {"mask_map50_95": round(float(m.seg.map), 4), "mask_map50": round(float(m.seg.map50), 4),
           "box_map50_95": round(float(m.box.map), 4), "box_map50": round(float(m.box.map50), 4),
           "weights": a.weights, "data": a.data, "split": a.split}
    p = Path(a.out)
    res = json.loads(p.read_text()) if p.exists() else {}
    res[a.tag] = row
    p.write_text(json.dumps(res, indent=1))
    print(a.tag, row, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--cell", required=True, help="e.g. poly_balanced/k10-15/L0_explode")
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default="icimathieu/lego2hero-v4")
    p.add_argument("--local", default=None, help="directory holding <cell>/<split>.tar.gz (instead of the Hub)")
    p.add_argument("--cache", default="hf_cache")
    p.add_argument("--splits", default="train,val,test")
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--side", type=int, default=1024)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--keep-archives", action="store_true")
    p.set_defaults(fn=prep)
    for name, fn in (("train", train), ("eval", evaluate)):
        p = sub.add_parser(name)
        p.add_argument("--data", required=True)
        p.add_argument("--imgsz", type=int, default=1024)
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--device", default=None, help="cuda index, mps or cpu (default: Ultralytics choice)")
        p.add_argument("--workers", type=int, default=4)
        p.set_defaults(fn=fn)
        if name == "train":
            p.add_argument("--model", default="yolo11n-seg.pt")
            p.add_argument("--epochs", type=int, default=20)
            p.add_argument("--name", required=True)
            p.add_argument("--resume", action="store_true")
        else:
            p.add_argument("--weights", required=True)
            p.add_argument("--split", default="test")
            p.add_argument("--tag", required=True)
            p.add_argument("--out", required=True)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

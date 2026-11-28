#!/usr/bin/env python3
"""Inputs of LEGO2HERO v4: public-domain paintings, different ones in each configuration.

    python scripts/tools/v4_inputs.py manifest --artists artists_pd.json --work W [--jobs 12]
    python scripts/tools/v4_inputs.py select   --work W --per-config 3000
    python scripts/tools/v4_inputs.py forge    --work W [--jobs 12]

manifest  reads `huggan/wikiart` shard by shard. For every painting whose painter is in
          --artists (JSON with a `death_year` map {wikiart label: year}) and died before --pd-year,
          it quantises the image on the brick grid and records its index in the
          dataset, its labels, the share of the dominant colour and a hash of the
          grid                                                  -> W/manifest.csv
select    drops the images rejected by the dominant-colour filter and the duplicate
          grids, caps the largest painters, deals the paintings to the eight
          configurations (stratified by painter, no painting in two configurations)
          and splits each configuration into train / val / test (80 / 10 / 10)
                                                -> W/splits.csv, W/provenance.csv
forge     renders the mosaics of each configuration in its tile mode
                     -> W/inputs/<config>/<k>/canvas_mosaic_<id>.png + piece_grid_<id>.json

Everything is deterministic: no random generator, orders come from sha1 of the image
index; the identifier of a mosaic is a uuid5 of that index.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import uuid
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "forge_LAR_2mosaic"))

REPO = "huggan/wikiart"
GRID = 96
MAX_DOMINANT = 0.55
CONFIGS = ["poly_balanced/k10-15", "mono_compact/k10-15", "poly_balanced/k05", "mono_compact/k05",
           "poly_balanced/k03", "mono_compact/k03", "poly_balanced/k02", "mono_compact/k02"]
FIELDS = ["wikiart_index", "shard", "row", "artist", "genre", "style", "width", "height",
          "status", "dominant_frac", "n_colors", "grid_sha1"]


def shards():
    from huggingface_hub import HfApi
    return sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))


def label_names():
    from datasets import load_dataset_builder
    feats = load_dataset_builder(REPO).info.features
    return {k: feats[k].names for k in ("artist", "genre", "style")}


def open_shard(name):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    return pq.ParquetFile(hf_hub_download(REPO, name, repo_type="dataset"))


def uid_of(index):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"https://huggingface.co/datasets/{REPO}#{index}"))


def h(index):
    return hashlib.sha1(str(index).encode()).hexdigest()


# ------------------------------------------------------------------ manifest
def scan_shard(args):
    """Rows of one shard by a public-domain painter: quantise, measure, hash."""
    import numpy as np
    from PIL import Image
    from mosaic import image_to_color_grid, quantize_to_palette
    from palette import LEGO_PALETTE
    shard_i, name, pd_ids = args
    pf = open_shard(name)
    labels = pf.read(columns=["artist", "genre", "style"]).to_pydict()
    rows = [r for r, a in enumerate(labels["artist"]) if a in pd_ids]
    out = []
    if rows:
        wanted, r0 = set(rows), 0
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            for j, im in enumerate(batch.column("image").to_pylist()):
                r = r0 + j
                if r not in wanted:
                    continue
                rec = dict(shard=shard_i, row=r, artist=labels["artist"][r], genre=labels["genre"][r],
                           style=labels["style"][r], width=0, height=0, status="unreadable",
                           dominant_frac="", n_colors="", grid_sha1="")
                try:
                    img = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
                    rec["width"], rec["height"] = img.size
                    if min(img.size) < GRID:
                        rec["status"] = "too_small"
                    else:
                        idx = quantize_to_palette(image_to_color_grid(img, GRID, GRID), LEGO_PALETTE)
                        counts = np.bincount(idx.ravel(), minlength=len(LEGO_PALETTE))
                        frac = float(counts.max() / idx.size)
                        rec.update(dominant_frac=round(frac, 4), n_colors=int((counts > 0).sum()),
                                   grid_sha1=hashlib.sha1(idx.astype(np.uint8).tobytes()).hexdigest(),
                                   status="ok" if frac <= MAX_DOMINANT else "dominant_colour")
                except Exception as e:                       # unreadable image: recorded, not fatal
                    rec["status"] = f"unreadable:{type(e).__name__}"
                out.append(rec)
            r0 += batch.num_rows
    return shard_i, len(labels["artist"]), out


def manifest(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    names = label_names()
    death = json.loads(Path(a.artists).read_text())["death_year"]
    pd = sorted(s for s, y in death.items() if y is not None and y < a.pd_year)
    unknown = [s for s in pd if s not in names["artist"]]
    if unknown:
        raise SystemExit(f"labels absent from the dataset: {unknown}")
    pd_ids = {names["artist"].index(s) for s in pd}
    files = shards()[:a.max_shards]
    print(f"{len(files)} shards, {len(pd)} public-domain painters (died before {a.pd_year})", flush=True)
    results = {}
    with Pool(a.jobs) as pool:
        for shard_i, n, rows in pool.imap_unordered(scan_shard, [(i, f, pd_ids) for i, f in enumerate(files)]):
            results[shard_i] = (n, rows)
            print(f"  shard {shard_i:2d}: {len(rows)} candidates of {n} ({len(results)}/{len(files)})", flush=True)
    offset, n_rows = 0, 0
    with open(work / "manifest.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i in range(len(files)):
            n, rows = results[i]
            for r in rows:
                r.update(wikiart_index=offset + r["row"], artist=names["artist"][r["artist"]],
                         genre=names["genre"][r["genre"]], style=names["style"][r["style"]])
                w.writerow(r)
                n_rows += 1
            offset += n
    (work / "manifest.csv.tmp").rename(work / "manifest.csv")
    (work / "shards.json").write_text(json.dumps(files))
    print(f"manifest: {n_rows} candidates among {offset} images -> {work / 'manifest.csv'}")


# -------------------------------------------------------------------- select
def select(a):
    work = Path(a.work)
    rows = list(csv.DictReader(open(work / "manifest.csv", newline="")))
    status = Counter(r["status"].split(":")[0] for r in rows)
    ok = sorted((r for r in rows if r["status"] == "ok"), key=lambda r: int(r["wikiart_index"]))
    seen, uniq = set(), []
    for r in ok:                                             # same grid = same image: keep the first
        if r["grid_sha1"] not in seen:
            seen.add(r["grid_sha1"])
            uniq.append(r)
    by = defaultdict(list)
    for r in uniq:
        by[r["artist"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: h(r["wikiart_index"]))
    if len(uniq) < a.per_config * len(CONFIGS):                # not enough: take the largest round number that fits
        a.per_config = len(uniq) // len(CONFIGS) // 10 * 10
        print(f"WARNING: only {len(uniq)} usable paintings, --per-config lowered to {a.per_config}")
    total = a.per_config * len(CONFIGS)
    cap = next(c for c in range(1, max(map(len, by.values())) + 1)
               if sum(min(len(v), c) for v in by.values()) >= total)       # the most balanced cap
    chosen = {k: v[:cap] for k, v in by.items()}
    excess = sum(map(len, chosen.values())) - total
    for k in sorted((k for k, v in chosen.items() if len(v) == cap), key=h)[:excess]:
        chosen[k].pop()                                      # one fewer for some capped painters
    flat = [r for k in sorted(chosen) for r in chosen[k]]    # sorted by painter, then by hash
    per_config = defaultdict(list)
    for i, r in enumerate(flat):                             # dealt like cards: stratified by painter
        per_config[CONFIGS[i % len(CONFIGS)]].append(r)
    with open(work / "splits.csv", "w", newline="") as fs, open(work / "provenance.csv", "w", newline="") as fp:
        ws, wp = csv.writer(fs), csv.writer(fp)
        ws.writerow(["mosaic", "config", "split"])
        wp.writerow(["mosaic", "config", "wikiart_index", "artist", "genre", "style"])
        for config in CONFIGS:
            for j, r in enumerate(per_config[config]):
                split = "test" if j % 10 == 0 else "val" if j % 10 == 5 else "train"
                m = "mosaic_" + uid_of(r["wikiart_index"])
                ws.writerow([m, config, split])
                wp.writerow([m, config, r["wikiart_index"], r["artist"], r["genre"], r["style"]])
    n_art = Counter(r["artist"] for r in flat)
    summary = {"candidates": len(rows), "status": dict(status), "usable_distinct": len(uniq),
               "selected": len(flat), "per_config": a.per_config, "painters": len(n_art), "cap_per_painter": cap,
               "painters_at_cap": sum(1 for v in n_art.values() if v >= cap - 1),
               "smallest_painters": sorted(n_art.items(), key=lambda kv: kv[1])[:5],
               "styles": Counter(r["style"] for r in flat).most_common(),
               "genres": Counter(r["genre"] for r in flat).most_common()}
    (work / "selection.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("styles", "genres")}, indent=1))


# --------------------------------------------------------------------- forge
def forge_shard(args):
    from PIL import Image
    from mosaic import forge_mosaic
    name, todo, out_root = args                              # todo: {row: (uid, config, index, artist)}
    pf, made, r0 = open_shard(name), 0, 0
    for batch in pf.iter_batches(batch_size=64, columns=["image"]):
        if any(r0 <= r < r0 + batch.num_rows for r in todo):
            images = batch.column("image").to_pylist()
            for r in [r for r in todo if r0 <= r < r0 + batch.num_rows]:
                uid, config, index, artist = todo[r]
                out = Path(out_root) / config
                png, js = out / f"canvas_mosaic_{uid}.png", out / f"piece_grid_{uid}.json"
                if png.exists() and js.exists():
                    continue
                out.mkdir(parents=True, exist_ok=True)
                img = Image.open(io.BytesIO(images[r - r0]["bytes"])).convert("RGB")
                mos, grid = forge_mosaic(img, grid_w=GRID, grid_h=GRID, stud_size=40, source_name=uid,
                                         mode="mono" if config.startswith("mono") else "tile",
                                         max_dominant_frac=MAX_DOMINANT)
                if mos is None:
                    raise RuntimeError(f"index {index} rejected at forge time, accepted in the manifest")
                grid.update(wikiart_index=index, artist=artist)
                mos.save(str(png) + ".tmp", format="PNG")
                Path(str(png) + ".tmp").rename(png)
                js.write_text(json.dumps(grid))
                made += 1
        r0 += batch.num_rows
    return name, made


def forge(a):
    work = Path(a.work)
    files = json.loads((work / "shards.json").read_text())
    man = {r["wikiart_index"]: r for r in csv.DictReader(open(work / "manifest.csv", newline=""))}
    todo = defaultdict(dict)
    for r in csv.DictReader(open(work / "provenance.csv", newline="")):
        m = man[r["wikiart_index"]]
        todo[files[int(m["shard"])]][int(m["row"])] = (r["mosaic"][len("mosaic_"):], r["config"], int(r["wikiart_index"]), r["artist"])
    done = 0
    with Pool(a.jobs) as pool:
        for name, made in pool.imap_unordered(forge_shard, [(f, t, str(work / "inputs")) for f, t in todo.items()]):
            done += 1
            print(f"  {name}: {made} mosaics ({done}/{len(todo)} shards)", flush=True)
    n = sum(1 for _ in (work / "inputs").rglob("canvas_mosaic_*.png"))
    want = sum(map(len, todo.values()))
    print(f"forge: {n} mosaics on disk, {want} expected")
    if n != want:
        raise SystemExit("some mosaics are missing")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["manifest", "select", "forge"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--artists", help="JSON with a death_year map {wikiart artist label: year}")
    ap.add_argument("--pd-year", type=int, default=1956, help="painters who died before this year are kept")
    ap.add_argument("--per-config", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-shards", type=int, default=None, help="manifest: first N shards only (tests)")
    a = ap.parse_args()
    {"manifest": manifest, "select": select, "forge": forge}[a.stage](a)


if __name__ == "__main__":
    main()

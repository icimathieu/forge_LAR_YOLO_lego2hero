"""Measures of the v4 release (public-domain paintings, different ones per configuration).

    python scripts/analysis/stats_v4.py      (from the repository root, with the project environment)

For every configuration whose archives are on the Hub and not measured yet:
  - level L0, the three splits together -> output/stats/<config>_<k>_L0.json   (stats_dataset.py)
  - levels L1..L4, test split only      -> output/stats/<config>_<k>_<level>_test.json
    (wear, missing fragments, and the check that the cut is the same at the five levels)
then output/stats/hf_sizes.json, levels_check.json and sources.json
(painters, styles, split sizes, from provenance.csv and splits.csv of the repository).
Resumable; archives are downloaded to --dl and overwritten at the next configuration.
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
ST = HERE.parents[1] / "output" / "stats"
REPO = "icimathieu/lego2hero-v4"
CONFIGS = [f"{c}/{k}" for c in ("poly_balanced", "mono_compact") for k in ("k02", "k03", "k05", "k10-15")]
LEVELS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]
SPLITS = ["train", "val", "test"]


def get(path, dl):
    return hf_hub_download(REPO, path, repo_type="dataset", local_dir=dl)


def run_stats(archives, label):
    subprocess.run([sys.executable, str(HERE / "stats_dataset.py"), ",".join(archives), label, str(ST)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", default=str(HERE.parents[1] / "output" / "stats_dl"))
    a = ap.parse_args()
    ST.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    sizes = {s.rfilename: s.size for s in api.dataset_info(REPO, files_metadata=True).siblings}

    for cfg in CONFIGS:
        stem = cfg.replace("/", "_")
        if all(f"{cfg}/L0_explode/{s}.tar.gz" in sizes for s in SPLITS) and not (ST / f"{stem}_L0.json").exists():
            run_stats([get(f"{cfg}/L0_explode/{s}.tar.gz", a.dl) for s in SPLITS], f"{cfg}/L0")
        for L in LEVELS[1:]:
            lab = f"{cfg}/{L}_test"
            if f"{cfg}/{L}/test.tar.gz" in sizes and not (ST / (lab.replace("/", "_") + ".json")).exists():
                run_stats([get(f"{cfg}/{L}/test.tar.gz", a.dl)], lab)

    # the cut of a mosaic must be the same at the five levels (test split)
    check = {}
    for cfg in CONFIGS:
        stem = cfg.replace("/", "_")
        f0 = ST / f"{stem}_L0.mosaics.csv"
        if not f0.exists():
            continue
        ref = {r["mosaic"]: (r["cut_signature"], r["n_edges"]) for r in csv.DictReader(open(f0))}
        res = {}
        for L in LEVELS[1:]:
            f = ST / f"{stem}_{L}_test.mosaics.csv"
            if not f.exists():
                continue
            rows = list(csv.DictReader(open(f)))
            res[L] = {"mosaics": len(rows),
                      "same_cut": sum(ref.get(r["mosaic"], ("", ""))[0] == r["cut_signature"] for r in rows),
                      "same_edges": sum(ref.get(r["mosaic"], ("", ""))[1] == r["n_edges"] for r in rows)}
        check[cfg] = res
    (ST / "levels_check.json").write_text(json.dumps(check, indent=1))

    # sizes
    arch = {f: v for f, v in sizes.items() if f.count("/") == 3 and f.endswith(".tar.gz")}
    per = Counter()
    for f, v in arch.items():
        per["/".join(f.split("/")[:2])] += v
    (ST / "hf_sizes.json").write_text(json.dumps({"repo": REPO, "per_config_bytes": dict(per), "n_archives_release": len(arch),
                                                  "total_bytes_release": sum(arch.values()), "total_bytes_legacy": 0}, indent=1))

    # sources
    prov = list(csv.DictReader(open(get("provenance.csv", a.dl), newline="")))
    spl = list(csv.DictReader(open(get("splits.csv", a.dl), newline="")))
    cols = prov[0].keys()
    painter = next(c for c in ("artist", "painter", "artist_name") if c in cols)
    by_painter = Counter(r[painter] for r in prov)
    src = {"paintings": len(prov), "columns": list(cols), "painters": len(by_painter),
           "largest_painters": by_painter.most_common(8), "smallest_painter": min(by_painter.values()),
           "median_per_painter": sorted(by_painter.values())[len(by_painter) // 2],
           "split_per_config": {c: dict(Counter(r["split"] for r in spl if r["config"] == c)) for c in sorted({r["config"] for r in spl})},
           "distinct_mosaics_in_splits": len({r["mosaic"] for r in spl})}
    for c in ("style", "genre"):
        if c in cols:
            src[c] = Counter(r[c] for r in prov).most_common(8)
    if "config" in cols:
        per_cfg = {}
        for c in sorted({r["config"] for r in prov}):
            n = Counter(r[painter] for r in prov if r["config"] == c)
            per_cfg[c] = {"painters": len(n), "largest": n.most_common(1)[0]}
        src["per_config"] = per_cfg
    sel = json.load(open(get("selection.json", a.dl)))
    src["selection"] = {k: v for k, v in sel.items() if not isinstance(v, (list, dict))}
    (ST / "sources.json").write_text(json.dumps(src, indent=1, ensure_ascii=False))
    print("measured:", sorted(p.name for p in ST.glob("*_L0.json")))
    print(json.dumps(check, indent=0)[:600])


if __name__ == "__main__":
    main()

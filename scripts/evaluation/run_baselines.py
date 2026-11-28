#!/usr/bin/env python3
"""Run the baselines without learning on one split of every cell and collect the scores.

    python scripts/evaluation/run_baselines.py --work output/eval --out output/stats/baselines.json

For each cell <config>/<k>/<level>: download <cell>/<split>.tar.gz from the Hub,
unpack it, run `baselines.py` (all pairs; exploded view contracted at L0; greedy
assembler at L1-L4, with rotation search from L2 on), score with `evaluate.py`, store
the measures in --out and delete the unpacked files. Resumable: a cell already in
--out is skipped, a cell not yet on the Hub is reported and left for the next run.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402

CONFIGS = ["poly_balanced", "mono_compact"]
KS = ["k02", "k03", "k05", "k10-15"]
LEVELS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]


def run(method, data, pred, jobs, rotations=False, limit=None, allowed=None):
    cmd = [sys.executable, str(HERE / "baselines.py"), "--data", str(data), "--method", method,
           "--jobs", str(jobs), "--out", str(pred)]
    if rotations:
        cmd.append("--rotations")
    if allowed:
        cmd += ["--allowed", str(allowed)]
    if limit:
        cmd += ["--limit", str(limit)]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    preds = {}
    for line in open(pred):
        if line.strip():
            d = json.loads(line)
            preds[d["mosaic"]] = d
    scores = E.evaluate(data, preds, limit=limit)
    scores["seconds"] = round(time.time() - t0)
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="icimathieu/lego2hero-v4")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--work", required=True, help="scratch directory")
    ap.add_argument("--out", required=True, help="JSON file of scores, updated after each cell")
    ap.add_argument("--cells", nargs="*", help="e.g. poly_balanced/k02/L1_translation (default: all 40)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N mosaics of each archive only")
    ap.add_argument("--allowed-dir", help="predicted edges of another method, one <cell with __>.jsonl per cell: "
                    "run only the greedy assembler restricted to those pairs, at every level, stored under --name")
    ap.add_argument("--name", default="greedy_allowed", help="key of the scores with --allowed-dir")
    ap.add_argument("--cache-dir", help="Hub cache to read the archives from (kept, not deleted)")
    a = ap.parse_args()

    work, out = Path(a.work), Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    cells = a.cells or [f"{c}/{k}/{L}" for L in LEVELS for c in CONFIGS for k in KS]
    for cell in cells:
        if cell in results:
            continue
        level = cell.split("/")[-1]
        allowed = None
        if a.allowed_dir:
            allowed = Path(a.allowed_dir) / (cell.replace("/", "__") + ".jsonl")
            if not allowed.exists():
                print("no predicted edges yet:", cell, flush=True)
                continue
        try:
            where = {"cache_dir": a.cache_dir} if a.cache_dir else {"local_dir": work / "dl"}
            tar = hf_hub_download(a.repo, f"{cell}/{a.split}.tar.gz", repo_type="dataset", **where)
        except EntryNotFoundError:
            print("not on the Hub yet:", cell, flush=True)
            continue
        data = work / "data" / cell
        shutil.rmtree(data, ignore_errors=True)
        data.mkdir(parents=True)
        with tarfile.open(tar) as t:
            t.extractall(data, filter="data")
        pred = work / "pred" / (cell.replace("/", "__") + "__{}.jsonl")
        pred.parent.mkdir(parents=True, exist_ok=True)
        if allowed:
            r = {"split": a.split, a.name: run("greedy", data, str(pred).format(a.name), a.jobs,
                                               rotations=level not in ("L0_explode", "L1_translation"),
                                               limit=a.limit, allowed=allowed)}
        else:
            r = {"split": a.split, "all_pairs": run("all_pairs", data, str(pred).format("all_pairs"), a.jobs, limit=a.limit)}
        if allowed:
            pass
        elif level == "L0_explode":
            r["implode"] = run("implode", data, str(pred).format("implode"), a.jobs, limit=a.limit)
        else:
            r["greedy"] = run("greedy", data, str(pred).format("greedy"), a.jobs,
                              rotations=level not in ("L1_translation",), limit=a.limit)
        results[cell] = r
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, sort_keys=True))
        print(cell, json.dumps(r), flush=True)
        shutil.rmtree(data)
        if not a.cache_dir:
            Path(tar).unlink()
    missing = [c for c in cells if c not in results]
    print(f"{len(results)} cells scored; {len(missing)} left", flush=True)


if __name__ == "__main__":
    main()

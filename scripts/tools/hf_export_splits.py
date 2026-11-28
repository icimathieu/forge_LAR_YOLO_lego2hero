#!/usr/bin/env python3
"""Pack one generated level by split and upload it.

    python scripts/tools/hf_export_splits.py --src OUT/balanced/L2_rotation --splits splits.csv \\
        --config poly_balanced/k05 --repo icimathieu/lego2hero-v4 --tmp /tmp/x

Writes <config>/<level>/{train,val,test}.tar.gz and gnn_meta.json in the repository.
Each archive unpacks to mosaic_<uuid>/. Skipped when the three archives are already
there. A mosaic listed in splits.csv but absent from --src is reported; the export
goes on if fewer than --max-missing are absent, and their names are written to
<level>/missing.txt in the repository.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="level directory holding mosaic_*/")
    ap.add_argument("--splits", required=True, help="CSV: mosaic, config, split")
    ap.add_argument("--config", required=True, help="e.g. poly_balanced/k05")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-missing", type=int, default=15)
    ap.add_argument("--no-upload", action="store_true", help="build the archives in --tmp and stop (tests)")
    a = ap.parse_args()

    src = Path(a.src)
    level = src.name
    dest = f"{a.config}/{level}"
    api = HfApi()
    paths = [f"{dest}/{s}.tar.gz" for s in SPLITS]
    if not a.no_upload:
        api.create_repo(a.repo, repo_type="dataset", exist_ok=True)
    if not a.no_upload and len(api.get_paths_info(a.repo, paths, repo_type="dataset")) == len(paths):
        print(f"[skip] {dest} already on the Hub")
        return

    want = {s: [] for s in SPLITS}
    for r in csv.DictReader(open(a.splits, newline="")):
        if r["config"] == a.config:
            want[r["split"]].append(r["mosaic"])
    missing = [m for s in SPLITS for m in want[s] if not (src / m / "degradation.md").exists()]
    if len(missing) > a.max_missing:
        sys.exit(f"[FAIL] {dest}: {len(missing)} mosaics missing or incomplete (e.g. {missing[:3]})")

    tmp = Path(a.tmp) / dest
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    counts = {}
    for s in SPLITS:
        names = [m for m in want[s] if m not in set(missing)]
        counts[s] = len(names)
        (tmp / f"{s}.list").write_text("\n".join(names) + "\n")
        gnu = "GNU" in subprocess.run(["tar", "--version"], capture_output=True, text=True).stdout
        owner = "--owner=0 --group=0 --numeric-owner" if gnu else ""
        comp = f"pigz -6 -p {a.threads}" if shutil.which("pigz") else "gzip -6"
        cmd = (f"COPYFILE_DISABLE=1 tar {owner} -cf - -C '{src}' --files-from '{tmp / (s + '.list')}' "
               f"| {comp} > '{tmp / (s + '.tar.gz')}'")
        subprocess.run(["bash", "-o", "pipefail", "-c", cmd], check=True)
        (tmp / f"{s}.list").unlink()
    if (src / "gnn_meta.json").exists():
        shutil.copy(src / "gnn_meta.json", tmp / "gnn_meta.json")
    if missing:
        (tmp / "missing.txt").write_text("\n".join(missing) + "\n")
    size = sum(f.stat().st_size for f in tmp.iterdir())
    print(f"[upload] {dest}: {counts}, {size / 1e9:.2f} GB, {len(missing)} missing", flush=True)
    if a.no_upload:
        return
    t0 = time.time()
    api.upload_folder(folder_path=tmp, path_in_repo=dest, repo_id=a.repo, repo_type="dataset",
                      commit_message=f"{dest}: train / val / test")
    remote = {p.path: p.size for p in api.get_paths_info(a.repo, paths, repo_type="dataset")}
    for s in SPLITS:
        if remote.get(f"{dest}/{s}.tar.gz") != (tmp / f"{s}.tar.gz").stat().st_size:
            sys.exit(f"[FAIL] {dest}/{s}.tar.gz: remote size differs")
    shutil.rmtree(tmp)
    print(f"[done] {dest} in {time.time() - t0:.0f} s " + json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()

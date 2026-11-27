#!/usr/bin/env python3
"""Re-pack the published LEGO2HERO archives by split and by access.

Each published archive  <config>/<k>/<level>.tar.gz  (5,000 mosaics) becomes

    <config>/<k>/<level>/{train,val,test}.tar.gz    open mosaics        -> --repo
    <config>/<k>/<level>/{train,val,test}.tar.gz    restricted mosaics  -> --restricted-repo

following splits.csv (columns: mosaic, split, access; see make_splits.py). Archive
members are renamed to start at  mosaic_<uid>/ ; macOS `._*` files are dropped.

    python hf_resplit.py --splits splits.csv --work /data/lego2hero_v3 [--shard 0/2]

Sequential and resumable: download -> re-pack (streamed; pigz if installed, else
gzip) -> check counts -> upload -> check remote sizes -> delete local input and train
archives. The val and test archives are kept under <work>/keep/ for the baselines. A
cell is skipped when <work>/done/<cell>.json exists, or when its three archives are
already in both repositories (several machines can then share the work). Nothing is
deleted on the Hub.

Several shards may run on one machine, but they upload one at a time (a lock file):
on a slow uplink, concurrent uploads time out and are sent again, which wastes most
of the bandwidth.
"""
import argparse
import csv
import fcntl
import json
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download

CONFIGS = ["poly_balanced", "mono_compact"]
KS = ["k02", "k03", "k05", "k10-15"]
LEVELS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]
SPLITS = ["train", "val", "test"]
KEY_FILES = ["source.png", "target.png", "graph_complete.json", "graph_fragments.json", "gt_layout.json"]
PIGZ = shutil.which("pigz")


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


class Out:
    """One output archive: tarfile (stream) -> pigz -> file."""

    def __init__(self, path, threads):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fh = open(path, "wb")
        cmd = [PIGZ, "-6", "-p", str(threads)] if PIGZ else ["gzip", "-6"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self.fh)
        self.tar = tarfile.open(fileobj=self.proc.stdin, mode="w|", format=tarfile.GNU_FORMAT)

    def close(self):
        self.tar.close()
        self.proc.stdin.close()
        rc = self.proc.wait()
        self.fh.close()
        if rc:
            raise RuntimeError(f"compression failed on {self.path} (rc={rc})")


def repack(src, outdir, splits, threads):
    """Stream `src` into outdir/<access>/<split>.tar.gz. Returns the report dict."""
    outs, mosaics, keyfiles, skipped = {}, defaultdict(set), defaultdict(Counter), Counter()
    dec = subprocess.Popen([PIGZ or "gzip", "-dc", str(src)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=dec.stdout, mode="r|") as tin:
        for m in tin:
            parts = PurePosixPath(m.name).parts
            if not parts or parts[-1].startswith("._"):
                skipped["appledouble"] += 1
                continue
            i = next((j for j, p in enumerate(parts) if p.startswith("mosaic_")), None)
            if i is None:
                if m.isfile():
                    skipped["outside_mosaic"] += 1
                continue
            if parts[i] not in splits:
                skipped["unknown_mosaic"] += 1
                continue
            if not (m.isfile() or m.isdir()):
                skipped["not_file_or_dir"] += 1
                continue
            split, access = splits[parts[i]]
            key = (access, split)
            if key not in outs:
                outs[key] = Out(outdir / access / f"{split}.tar.gz", threads)
            m.name = "/".join(parts[i:])
            m.pax_headers = {}
            m.uid = m.gid = 0
            m.uname = m.gname = ""
            outs[key].tar.addfile(m, tin.extractfile(m) if m.isfile() else None)
            mosaics[key].add(parts[i])
            if m.isfile() and len(parts) == i + 2 and parts[-1] in KEY_FILES:
                keyfiles[key][parts[-1]] += 1
    if dec.wait():
        raise RuntimeError(f"decompression failed on {src}")
    for o in outs.values():
        o.close()
    return {
        "mosaics": {f"{a}/{s}": len(v) for (a, s), v in sorted(mosaics.items())},
        "keyfiles": {f"{a}/{s}": dict(v) for (a, s), v in sorted(keyfiles.items())},
        "skipped": dict(skipped),
        "bytes": {f"{a}/{s}": o.path.stat().st_size for (a, s), o in sorted(outs.items())},
    }


def check(report, expected):
    """Every expected mosaic present once, with its key files."""
    errors = []
    for key, n in expected.items():
        got = report["mosaics"].get(key, 0)
        if got != n:
            errors.append(f"{key}: {got} mosaics, expected {n}")
        for f in KEY_FILES:
            if report["keyfiles"].get(key, {}).get(f, 0) != n:
                errors.append(f"{key}: {report['keyfiles'].get(key, {}).get(f, 0)} x {f}, expected {n}")
    if report["skipped"].get("unknown_mosaic"):
        errors.append(f"{report['skipped']['unknown_mosaic']} members of mosaics absent from splits.csv")
    return errors


def on_hub(api, repos, cell):
    """True when train, val and test archives of the cell exist in every repository."""
    paths = [f"{cell}/{s}.tar.gz" for s in SPLITS]
    return all(len(api.get_paths_info(repo, paths, repo_type="dataset")) == len(paths) for repo in repos)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="icimathieu/lego2hero")
    ap.add_argument("--restricted-repo", default="icimathieu/lego2hero-restricted")
    ap.add_argument("--splits", required=True)
    ap.add_argument("--work", required=True, help="outputs, kept val/test archives, done markers")
    ap.add_argument("--in-dir", default=None, help="where inputs are downloaded (default <work>/in)")
    ap.add_argument("--cells", nargs="*", help="e.g. poly_balanced/k02/L0_explode (default: all 40)")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th cell, offset i")
    ap.add_argument("--threads", type=int, default=3, help="pigz threads per output archive")
    ap.add_argument("--no-upload", action="store_true", help="re-pack and check only; keep everything local")
    a = ap.parse_args()

    work = Path(a.work)
    in_dir = Path(a.in_dir) if a.in_dir else work / "in"
    splits = {r["mosaic"]: (r["split"], r["access"]) for r in csv.DictReader(open(a.splits, newline=""))}
    expected = Counter(f"{acc}/{s}" for s, acc in splits.values())
    api = HfApi()

    sizes = {s.rfilename: s.size for s in api.dataset_info(a.repo, files_metadata=True).siblings}
    cells = a.cells or [f"{c}/{k}/{L}" for c in CONFIGS for k in KS for L in LEVELS]
    cells = sorted(cells, key=lambda c: sizes.get(f"{c}.tar.gz", 0))            # small ones first
    i, n = map(int, a.shard.split("/"))
    cells = cells[i::n]
    log(f"{len(cells)} cells, shard {a.shard}; expected per archive: {dict(expected)}")

    failed = []
    for cell in cells:
        marker = work / "done" / (cell.replace("/", "__") + ".json")
        if marker.exists():
            log("skip (done)", cell)
            continue
        try:
            t0 = time.time()
            if not a.no_upload and on_hub(api, (a.repo, a.restricted_repo), cell):
                log("skip (already on the Hub)", cell)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text(json.dumps({"cell": cell, "already_on_hub": True}))
                continue
            if f"{cell}.tar.gz" not in sizes:
                raise RuntimeError("archive absent from the Hub")
            log("download", cell, f"{sizes[f'{cell}.tar.gz'] / 1e9:.2f} GB")
            src = Path(hf_hub_download(a.repo, f"{cell}.tar.gz", repo_type="dataset", local_dir=in_dir))
            meta = Path(hf_hub_download(a.repo, f"{cell}.gnn_meta.json", repo_type="dataset", local_dir=in_dir))
            t1 = time.time()

            outdir = work / "out" / cell
            shutil.rmtree(outdir, ignore_errors=True)
            report = repack(src, outdir, splits, a.threads)
            errors = check(report, expected)
            t2 = time.time()
            log("re-packed", cell, json.dumps(report["mosaics"]), "skipped:", json.dumps(report["skipped"]))
            if errors:
                raise RuntimeError("; ".join(errors))

            if not a.no_upload:
                work.mkdir(parents=True, exist_ok=True)
                lock = open(work / "upload.lock", "w")
                fcntl.flock(lock, fcntl.LOCK_EX)                           # one upload at a time per machine
                t2 = time.time()
                for access, repo in (("open", a.repo), ("restricted", a.restricted_repo)):
                    shutil.copy(meta, outdir / access / "gnn_meta.json")
                    api.upload_folder(folder_path=outdir / access, path_in_repo=cell, repo_id=repo,
                                      repo_type="dataset", commit_message=f"{cell}: train / val / test")
                    remote = {p.path: p.size for p in api.get_paths_info(
                        repo, [f"{cell}/{s}.tar.gz" for s in SPLITS], repo_type="dataset")}
                    for s in SPLITS:
                        local = (outdir / access / f"{s}.tar.gz").stat().st_size
                        if remote.get(f"{cell}/{s}.tar.gz") != local:
                            raise RuntimeError(f"{repo}:{cell}/{s}.tar.gz remote size {remote.get(f'{cell}/{s}.tar.gz')} != {local}")
                    log("uploaded", repo, cell)
                lock.close()
                for access in ("open", "restricted"):                       # keep val + test for the baselines
                    keep = work / "keep" / access / cell
                    keep.mkdir(parents=True, exist_ok=True)
                    for s in ("val", "test"):
                        shutil.move(outdir / access / f"{s}.tar.gz", keep / f"{s}.tar.gz")
                shutil.rmtree(outdir)
                src.unlink()
            report.update(cell=cell, seconds={"download": round(t1 - t0), "upload": round(time.time() - t2)},
                          uploaded=not a.no_upload)
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(report, indent=1))
            log("done", cell, json.dumps(report["seconds"]))
        except Exception as e:                                              # keep going, report at the end
            log("FAILED", cell, repr(e))
            failed.append(cell)
    log("finished;", f"{len(failed)} failed: {failed}" if failed else "0 failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

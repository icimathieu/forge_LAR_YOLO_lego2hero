"""Collect the files of ONE painting across configurations and levels, for the figures.

Sources
  * the published L0 archives  <tars>/<config>/<k>/L0_explode.tar.gz   (all 8 configurations)
  * a local uncompressed sample <sample>/<config>/<k>/<level>/mosaic_NN (levels L1..L4),
    whose folders were renamed mosaic_00..49; <uuid_map.json> gives uuid -> mosaic_NN.

Output  <out>/<config>/<k>/<level>/{target.png, source.png, source_yolo.txt,
        gt_layout.json, graph_complete.json}

Usage : python extract_examples.py <uuid> <tars> <sample> <uuid_map.json> <out>
"""
import json
import shutil
import sys
import tarfile
from pathlib import Path

uuid, tars, sample, uuid_map, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
KEEP = {"target.png", "source.png", "source_yolo.txt", "gt_layout.json", "graph_complete.json"}
CONFIGS = [(c, k) for c in ("poly_balanced", "mono_compact") for k in ("k02", "k03", "k05", "k10-15")]

anon = json.loads(uuid_map.read_text()).get(f"mosaic_{uuid}")
LEVELS = ("L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong")

# 1) poly_balanced: the local sample holds every k and every level (same bytes as the archives)
if anon:
    for k in ("k02", "k03", "k05", "k10-15"):
        for level in LEVELS:
            src = sample / "poly_balanced" / k / level / anon
            dst = out / "poly_balanced" / k / level
            if not src.is_dir():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            for f in KEEP:
                shutil.copy2(src / f, dst / f)
    print(f"poly_balanced: copied from the local sample ({anon})")
else:
    print("uuid not in the local sample: only L0 will be available")

# 2) everything still missing at L0 (all of mono_compact): read it from the published archives
for cfg, k in CONFIGS:
    arc = tars / cfg / k / "L0_explode.tar.gz"
    dst = out / cfg / k / "L0_explode"
    if all((dst / f).exists() for f in KEEP):
        continue
    if not arc.exists():
        print("missing archive", arc)
        continue
    dst.mkdir(parents=True, exist_ok=True)
    found = 0
    with tarfile.open(arc, "r|gz") as tar:
        for m in tar:
            p = Path(m.name)
            if m.isfile() and p.parent.name == f"mosaic_{uuid}" and p.name in KEEP:
                (dst / p.name).write_bytes(tar.extractfile(m).read())
                found += 1
                if found == len(KEEP):
                    break
    print(f"{cfg}/{k}/L0_explode: {found}/{len(KEEP)} files from the archive")

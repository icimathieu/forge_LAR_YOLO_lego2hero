"""Fixed train / val / test split of LEGO2HERO, by painting.

    python scripts/tools/make_splits.py provenance.csv splits.csv [piece_grid_dir]

The split is assigned to the PAINTING, so a mosaic falls in the same split in all
eight configurations and at all five levels: no test painting is seen in training,
whatever the configuration. 80 / 10 / 10, stratified by painter.

Method (deterministic, no random generator): mosaics are sorted by (painter,
sha1(uid)); every tenth one goes to test, every tenth one offset by five to val, the
rest to train. Mosaics made from the same image (same piece grid, found when
`piece_grid_dir` is given) are kept together in train.

`access` is `restricted` for the painters who died after 1955 (less than 70 years
ago), whose works may still be in copyright; these mosaics are distributed
separately, on request. Everything else is `open`.
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

RESTRICTED = {            # painter -> year of death
    "pyotr-konchalovsky": 1956,
    "pablo-picasso": 1973,
    "marc-chagall": 1985,
    "martiros-saryan": 1972,
    "salvador-dali": 1989,
}


def same_image_groups(grid_dir):
    """Groups of mosaic ids whose piece grids are identical (same source image)."""
    groups = defaultdict(list)
    for f in sorted(Path(grid_dir).glob("piece_grid_*.json")):
        d = json.loads(f.read_text())
        key = hashlib.sha1(json.dumps(d.get("pieces", d), sort_keys=True).encode()).hexdigest()
        groups[key].append("mosaic_" + f.stem[len("piece_grid_"):])
    return [g for g in groups.values() if len(g) > 1]


def main():
    prov, out = sys.argv[1], sys.argv[2]
    rows = list(csv.DictReader(open(prov, newline="")))
    rows.sort(key=lambda r: (r["artist"], hashlib.sha1(r["mosaic"].encode()).hexdigest()))
    split = {r["mosaic"]: ("test" if i % 10 == 0 else "val" if i % 10 == 5 else "train")
             for i, r in enumerate(rows)}

    if len(sys.argv) > 3:                       # keep copies of one image together, in train
        order = [r["mosaic"] for r in rows]
        artist = {r["mosaic"]: r["artist"] for r in rows}
        for group in same_image_groups(sys.argv[3]):
            for m in group:
                if split[m] == "train":
                    continue
                i = order.index(m)              # swap with the nearest train mosaic of the same painter
                near = sorted((j for j, o in enumerate(order)
                               if artist[o] == artist[m] and split[o] == "train" and o not in group),
                              key=lambda j: abs(j - i))
                split[order[near[0]]], split[m] = split[m], "train"

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mosaic", "split", "access"])
        for r in sorted(rows, key=lambda r: int(r["wikiart_index"])):
            w.writerow([r["mosaic"], split[r["mosaic"]],
                        "restricted" if r["artist"] in RESTRICTED else "open"])

    n = Counter((split[r["mosaic"]], "restricted" if r["artist"] in RESTRICTED else "open") for r in rows)
    for s in ("train", "val", "test"):
        print(f"{s:5s}  open {n[(s, 'open')]:5d}   restricted {n[(s, 'restricted')]:4d}   "
              f"total {n[(s, 'open')] + n[(s, 'restricted')]:5d}")


if __name__ == "__main__":
    main()

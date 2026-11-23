#!/usr/bin/env python3
"""Échantillonne ~1 % de chaque dataset publié sur le Hub, **sans télécharger les tars**.

Un `.tar.gz` n'est pas seekable : on ne peut pas atteindre un membre au milieu
sans décompresser tout ce qui précède. On lit donc le flux HTTP au fil de l'eau
(`tarfile` mode `r|gz`) et on **coupe la connexion** dès que N dossiers
`mosaic_<uuid>/` ont été vus → on ne transfère que ~N/5000 des octets.

⚠️ Biais assumé : l'échantillon est un *préfixe* de l'archive. Les noms étant des
uuid4, il est non biaisé vis-à-vis du **contenu** des peintures, mais il suit
l'ordre de création des dossiers (donc l'ordre de génération).

Les crops `fragments/*.png` sont ignorés (inutiles à la revue visuelle, ~la
moitié du volume disque).
"""
import argparse
import concurrent.futures as cf
import io
import json
import tarfile
from pathlib import Path

import requests
from huggingface_hub import get_token, hf_hub_url

REPO = "icimathieu/lego2hero-100mosaics"
DATASETS = [f"{g}/{k}" for g in ("poly_balanced", "mono_compact")
            for k in ("k02", "k03", "k05", "k10-15")]
PALIERS = ["L0_explode", "L1_translation", "L2_rotation", "L3_light", "L4_strong"]
KEEP = {"target.png", "source.png", "source_yolo.txt", "graph_fragments.json",
        "graph_complete.json", "gt_layout.json", "degradation.md", "gnn_ready.npz"}


def sample_one(ds, palier, n, out_root, repo):
    """Extrait les `n` premières mosaïques de `<ds>/<palier>.tar.gz`. → (dl_bytes, uuids)"""
    url = hf_hub_url(repo, f"{ds}/{palier}.tar.gz", repo_type="dataset")
    tok = get_token()
    hdr = {"Authorization": f"Bearer {tok}"} if tok else {}
    dest = Path(out_root) / ds / palier
    dest.mkdir(parents=True, exist_ok=True)

    seen, done = [], False
    with requests.get(url, headers=hdr, stream=True, timeout=120) as r:
        r.raise_for_status()
        raw = r.raw  # urllib3, décompression gzip faite par tarfile
        counted = _Counter(raw)
        try:
            with tarfile.open(fileobj=counted, mode="r|gz") as tf:
                for m in tf:
                    parts = m.name.split("/")
                    # `tar` sous macOS embarque des AppleDouble `._x` (xattrs) : à jeter.
                    # Et l'archive liste d'abord les 5000 répertoires, PUIS les fichiers
                    # groupés par mosaïque → on compte les uuid sur les fichiers utiles.
                    if any(c.startswith("._") for c in parts):
                        continue
                    if len(parts) != 3 or not m.isfile() or parts[-1] not in KEEP:
                        continue
                    uid = parts[1]
                    if uid not in seen:
                        if len(seen) >= n:      # on entre dans la (n+1)-ème → stop
                            done = True
                            break
                        seen.append(uid)
                    tgt = dest / uid / parts[-1]
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    tgt.write_bytes(tf.extractfile(m).read())
        except (tarfile.ReadError, OSError) as e:
            if not done:
                raise RuntimeError(f"{ds}/{palier}: {e}") from e
    return counted.n, seen


class _Counter(io.RawIOBase):
    """Wrapper qui compte les octets réellement transférés."""

    def __init__(self, raw):
        self.raw, self.n = raw, 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.n += len(b)
        return b

    def readable(self):
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50, help="mosaïques par palier (1%% de 5000)")
    p.add_argument("--out", default="output/qa_sample")
    p.add_argument("--repo-id", default=REPO)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()

    jobs = [(ds, L) for ds in DATASETS for L in PALIERS]
    manifest, total = {}, 0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(sample_one, ds, L, a.n, a.out, a.repo_id): (ds, L)
                for ds, L in jobs}
        for i, f in enumerate(cf.as_completed(futs), 1):
            ds, L = futs[f]
            try:
                nb, uids = f.result()
            except Exception as e:                      # noqa: BLE001 — on veut la suite
                print(f"[{i:2d}/40] ✗ {ds}/{L} : {e}", flush=True)
                continue
            total += nb
            manifest[f"{ds}/{L}"] = uids
            print(f"[{i:2d}/40] ✓ {ds}/{L} : {len(uids)} mosaïques, {nb/1e6:.0f} Mo",
                  flush=True)

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"\nTotal transféré : {total/1e9:.2f} Go → {a.out}")


if __name__ == "__main__":
    main()

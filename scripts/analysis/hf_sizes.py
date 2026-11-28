"""Sizes of the published archives, read from the Hub metadata -> output/stats/hf_sizes.json

Usage: python hf_sizes.py [repo_id]
"""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

repo = sys.argv[1] if len(sys.argv) > 1 else "icimathieu/lego2hero-v4"
info = HfApi().dataset_info(repo, files_metadata=True)
sizes = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".tar.gz")}
per_config = {}
for f, n in sizes.items():
    cfg = "/".join(f.split("/")[:-1])
    per_config[cfg] = per_config.get(cfg, 0) + n
out = {
    "repo": info.id, "sha": info.sha, "last_modified": str(info.last_modified),
    "archives": sizes, "per_config_bytes": per_config,
    "total_bytes_release": sum(n for f, n in sizes.items() if not f.startswith("LEGACY")),
    "total_bytes_legacy": sum(n for f, n in sizes.items() if f.startswith("LEGACY")),
    "n_archives_release": sum(1 for f in sizes if not f.startswith("LEGACY")),
}
p = Path(__file__).resolve().parents[2] / "output" / "stats" / "hf_sizes.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "archives"}, indent=1))

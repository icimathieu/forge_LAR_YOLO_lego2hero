#!/bin/bash
# LEGO2HERO v4 -- public-domain paintings, different ones in each configuration.
#   8 configurations x PER_CONFIG paintings x 5 levels, split train / val / test,
#   uploaded to the Hub configuration by configuration.
#
#   bash scripts/tools/v4_matrix.sh            (from the repository root)
#
# Sequential and idempotent: every stage skips what is already done, so the same
# command resumes after an interruption. Environment (all optional):
#   WORK=~/lego2hero_v4/work  REPO=icimathieu/lego2hero-v4  PER_CONFIG=3000  JOBS=12
#   ARTISTS=scripts/tools/v4_artists_pd.json   PY=.venv/bin/python
set -u -o pipefail
cd "$(dirname "$0")/../.."
WORK=${WORK:-$HOME/lego2hero_v4/work}
REPO=${REPO:-icimathieu/lego2hero-v4}
PER_CONFIG=${PER_CONFIG:-3000}
JOBS=${JOBS:-12}
ARTISTS=${ARTISTS:-scripts/tools/v4_artists_pd.json}
PY=${PY:-.venv/bin/python}
MIN_FREE_GB=${MIN_FREE_GB:-120}
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$WORK"
say() { echo "$(date '+%d/%m %H:%M:%S') $*"; echo "$(date '+%d/%m %H:%M:%S') $*" > "$WORK/status.txt"; }
free_gb() { df -BG --output=avail "$WORK" | tail -1 | tr -dc '0-9'; }

say "[0] checks"
WHO=$($PY -c 'from huggingface_hub import HfApi; print(HfApi().whoami()["name"])' 2>/dev/null)
[ "$WHO" = "icimathieu" ] || { say "ABORT: not logged in to the Hub ('$WHO')"; exit 2; }

# --- 1. which paintings: manifest of public-domain candidates, then selection
if [ ! -f "$WORK/manifest.csv" ]; then
  say "[1] manifest of public-domain candidates"
  nice -n 10 $PY scripts/tools/v4_inputs.py manifest --artists "$ARTISTS" --work "$WORK" --jobs "$JOBS" || { say "FAIL manifest"; exit 1; }
fi
if [ ! -f "$WORK/splits.csv" ]; then
  say "[1] selection: $PER_CONFIG paintings per configuration"
  $PY scripts/tools/v4_inputs.py select --work "$WORK" --per-config "$PER_CONFIG" || { say "FAIL select"; exit 1; }
  $PY - "$WORK" "$REPO" <<'EOF'
import sys
from huggingface_hub import HfApi
work, repo = sys.argv[1:3]
api = HfApi(); api.create_repo(repo, repo_type="dataset", exist_ok=True)
for f in ("splits.csv", "provenance.csv", "selection.json"):
    api.upload_file(path_or_fileobj=f"{work}/{f}", path_in_repo=f, repo_id=repo, repo_type="dataset", commit_message=f)
EOF
fi

# --- 2. mosaics of every configuration
if [ ! -f "$WORK/inputs.done" ]; then
  say "[2] mosaics"
  nice -n 10 $PY scripts/tools/v4_inputs.py forge --work "$WORK" --jobs "$JOBS" || { say "FAIL forge of mosaics"; exit 1; }
  touch "$WORK/inputs.done"
fi

# --- 3. fragments, arrays, archives, upload: one configuration at a time
#        name : growth : k min : k max      (most useful first)
CONFIGS=(
  "poly_balanced/k10-15:balanced:10:15"
  "mono_compact/k10-15:ultracompact:10:15"
  "poly_balanced/k05:balanced:5:5"
  "mono_compact/k05:ultracompact:5:5"
  "poly_balanced/k03:balanced:3:3"
  "mono_compact/k03:ultracompact:3:3"
  "poly_balanced/k02:balanced:2:2"
  "mono_compact/k02:ultracompact:2:2"
)
LEVELS="L0_explode L1_translation L2_rotation L3_light L4_strong"
for SPEC in "${CONFIGS[@]}"; do
  IFS=':' read -r NAME DIST KMIN KMAX <<< "$SPEC"
  OUT=$WORK/out/$NAME
  if [ -f "$WORK/done/${NAME//\//__}" ]; then echo "[$NAME] done, skipped"; continue; fi
  if [ ! -d "$OUT" ] && [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then say "ABORT: less than $MIN_FREE_GB GB free"; exit 3; fi

  say "[$NAME] fragments (5 levels, $JOBS processes)"
  nice -n 10 $PY scripts/mosaic2fragments/curriculum.py --inputs-glob "$WORK/inputs/$NAME/canvas_mosaic_*.png" \
      --out "$OUT" --frag-distribution "$DIST" --n-frag-min "$KMIN" --n-frag-max "$KMAX" \
      --max-area-loss 0.01 --seed-mode uid --jobs "$JOBS" > "$WORK/logs/curriculum_${NAME//\//__}.log" 2>&1 \
      || { say "FAIL curriculum $NAME"; exit 1; }
  NFAIL=$(grep -c "^FAIL" "$WORK/logs/curriculum_${NAME//\//__}.log" || true)
  [ "$NFAIL" = "0" ] || say "[$NAME] $NFAIL instances failed (see the log)"

  for L in $LEVELS; do
    say "[$NAME] $L: arrays, archives, upload"
    nice -n 10 $PY scripts/features/collate.py --dataset "$OUT/$DIST/$L" > /dev/null || { say "FAIL collate $NAME $L"; exit 1; }
    nice -n 10 $PY scripts/tools/hf_export_splits.py --src "$OUT/$DIST/$L" --splits "$WORK/splits.csv" \
        --config "$NAME" --repo "$REPO" --tmp "$WORK/tmp" || { say "FAIL export $NAME $L"; exit 1; }
  done
  mkdir -p "$WORK/done" && touch "$WORK/done/${NAME//\//__}"
  rm -rf "$OUT"
  say "[$NAME] uploaded and cleaned"
done
say "V4 FINISHED"

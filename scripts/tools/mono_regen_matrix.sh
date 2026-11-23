#!/bin/zsh
# ================================================================
# RÉGÉNÉRATION des 4 datasets mono_compact — correctif du seed (27/07/2026)
#
# POURQUOI : les tars `mono_compact/*` publiés les 24-26/07 sont géométriquement
# dégénérés — `curriculum.py` utilisait un seed CONSTANT (0) pour toutes les
# mosaïques ; en mono (tuiles 1×1) la grille d'adjacence ne dépend pas de
# l'image, donc les 5000 mosaïques d'un dataset partageaient UNE SEULE découpe,
# les mêmes poses et les mêmes rotations (seules les couleurs changeaient).
# Vérifié par hash sur un échantillon de 1 % et reproduit hors échantillon.
# `curriculum.py --seed-mode uid` (défaut désormais) tire seed = crc32(uuid).
# `poly_balanced/*` n'est PAS concerné (découpe pilotée par les joints de
# tuiles variables, donc déjà variée) et n'est pas retouché ici.
#
# CE QUE FAIT CE SCRIPT, dataset par dataset (strictement séquentiel) :
#   forge 25 000 instances → collate → tar+upload en ÉCRASANT le tar en ligne
#   → vérification → suppression locale → dataset suivant.
#
# Lancement (détaché, via le babysitter — recommandé) :
#   nohup caffeinate -i zsh scripts/tools/mono_regen_babysitter.sh >/dev/null 2>&1 & disown
# Arrêt manuel : pkill -f mono_regen_babysitter ; pkill -f mono_regen_matrix
#
# RESUME TOTAL : la forge saute les instances déjà complètes, l'upload écrase,
# la suppression locale n'a lieu qu'après vérification sur le repo.
# ================================================================
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python3
REPO=icimathieu/lego2hero-100mosaics
export HF_HUB_ENABLE_HF_TRANSFER=1
MIN_FREE_GB=55
LOG_TAG="mono-regen"

DATASETS=(
  "mono_compact/k10-15:ultracompact:10:15"
  "mono_compact/k05:ultracompact:5:5"
  "mono_compact/k03:ultracompact:3:3"
  "mono_compact/k02:ultracompact:2:2"
)
GLOB='output/wikiart_inputs_mono/canvas_mosaic_*.png'

free_gb() { df -g / | tail -1 | awk '{print $4}' }

echo "=== [0] prérequis ($(date '+%d/%m %H:%M'))"
WHO=$($PY -c 'from huggingface_hub import HfApi
try: print(HfApi().whoami()["name"])
except Exception as e: print(f"ERREUR:{e}")')
if [[ "$WHO" != "icimathieu" ]]; then
  echo "ABORT : HF non connecté ('$WHO'). Fais 'hf auth login' puis relance."; exit 1
fi
NIN=$(ls ${~GLOB} 2>/dev/null | wc -l | tr -d ' ')   # ${~..} : zsh expanse le glob stocké en variable
if [[ "$NIN" != "5000" ]]; then
  echo "ABORT : $NIN entrées mono trouvées (5000 attendues) — relancer remono.py."; exit 1
fi
echo "HF ok ($WHO) · $NIN entrées mono · disque libre : $(free_gb) Go"

# --- purge UNIQUE des restes générés avec l'ancien seed (sinon le resume de la
#     forge les conserverait). Le marqueur empêche de re-purger à chaque relance
#     du babysitter, ce qui détruirait le travail en cours.
if [[ ! -f output/.mono_seedfix_purged ]]; then
  echo "--- purge des sorties mono locales pré-correctif"
  rm -rf output/wk/mono_compact
  touch output/.mono_seedfix_purged
fi

# --- carte du repo (mise à jour : mention du correctif de seed)
cat > output/hf_card.md <<'CARD'
# lego2hero — mosaïques LEGO fragmentées (matrice complète, reco-B ε=1 %)

8 datasets sur les mêmes 5000 peintures wikiart, hiérarchie
`<grille_croissance>/<k>/<palier>` :

```
poly_balanced/   tuiles variables + BFS équilibré (voie principale)
mono_compact/    tuiles 1×1 + croissance compacte (« ultracompact », peu de sommets)
  └─ k02 | k03 | k05 | k10-15      nombre de fragments (DAFNE A)
       └─ L0_explode … L4_strong   1 tar.gz + 1 gnn_meta.json par palier
LEGACY_DO_NOT_USE/                 ancien `balanced/` pré-correctif — NE PAS UTILISER
```

Paliers : L0 vue éclatée · L1 translation · L2 +rotation · L3 dégradation légère ·
L4 forte. `missing` plafonné à ~15 % de k (DAFNE C). Pour une mosaïque donnée, la
découpe et les arêtes sont IDENTIQUES d'un palier à l'autre (design apparié) :
seule la difficulté de l'input change.

Chaque palier = `<dataset>/L*.tar.gz` (+ `L*.gnn_meta.json` browsable).
Par mosaïque : `target.png`, `source.png` + `source_yolo.txt` (GT YOLO-Seg),
`graph_fragments.json` (entrée GNN) / `graph_complete.json` (cible),
`gt_layout.json` (GT de pose), `fragments/*.png` (VLM), `gnn_ready.npz`
(**2 contrats** : dense pad-n_max+masque ET ragged `verts_flat`+`node_offsets`).

Encodage géométrique : reco-B — budget de **perte d'aire** ε=1 %
(Visvalingam-Whyatt restreint aux convexes), invariant `polygon_n ⊆ polygon_raw`.

⚠️ **`source.png` est de taille variable** (le canvas s'agrandit tant que les
fragments ne tiennent pas sans chevauchement) : jusqu'à 16128×16128 en L0, et
4096×H (H ≤ ~12000) en L1-L4. Les polygones YOLO sont normalisés par la taille
FINALE, donc corrects — mais prévoyez `PIL.Image.MAX_IMAGE_PIXELS = None` et un
redimensionnement à échelle constante plutôt qu'un letterbox de l'image entière.
`canvas_size` est donné dans chaque `gt_layout.json`.

⚠️ **`LEGACY_DO_NOT_USE/`** (ex-`balanced/`) = données d'avant le correctif reco-B
(perte d'aire médiane 21 %) — archive, ne pas entraîner dessus.

⚠️ **`mono_compact/*` régénéré le 27/07/2026** : la version publiée les 24-26/07
avait un seed constant qui rendait la MÊME découpe et les MÊMES poses pour les
5000 mosaïques (seules les couleurs variaient) — inutilisable pour entraîner.
Le seed dérive désormais de l'uuid de la mosaïque. `poly_balanced/*` n'a jamais
été concerné.

⚠️ **Diversité de découpe en `mono_compact`** (mesurée le 28/07/2026 sur 300
mosaïques du palier L0) : `k10-15` 300/300 · `k05` 268/300 · `k03` 135/300
(433 découpes distinctes sur les 5000, la plus fréquente partagée par 288
mosaïques). Sur une grille 1×1 régulière, découper en peu de blocs compacts ne
laisse qu'un petit nombre de partitions atteignables : à **k ≤ 3**, des mosaïques
différentes reçoivent la même découpe. Ce n'est pas un défaut de génération mais
la nature de la config. ⇒ **pour un split train/test, groupez les mosaïques
partageant une découpe du même côté**, sinon la géométrie fuit d'un split à
l'autre. `poly_balanced/*` ne présente pas ce phénomène (découpe pilotée par les
joints de tuiles variables, qui dépendent de l'image).

⚠️ `mono_compact/k02` et `k03` restent des configs volontairement dégénérées
(fragments ~rectangulaires, peu de sommets) — incluses pour l'ablation, pas pour
entraîner un modèle utile.

Généré par https://github.com/icimathieu/forge_LAR_YOLO_lego2hero (MIT).
CARD

FIRST_EXPORT=1
for SPEC in "${DATASETS[@]}"; do
  IFS=':' read -r NAME DIST KMIN KMAX <<< "$SPEC"
  OUT=output/wk/$NAME
  SRC=$OUT/$DIST
  # marqueur de dataset terminé : permet le resume SANS re-forger un dataset
  # déjà régénéré+uploadé (dont le local a été supprimé). On ne peut pas se fier
  # à la présence du tar sur le repo : ici on ÉCRASE des tars qui existent déjà.
  DONE=output/.mono_regen_done_${NAME//\//_}
  if [[ -f $DONE ]]; then
    echo "=== [$NAME] déjà régénéré + uploadé — SAUTÉ"; continue
  fi
  echo "=== [$NAME] début ($(date '+%d/%m %H:%M')) · libre $(free_gb) Go"
  if [[ ! -d $OUT ]] && (( $(free_gb) < MIN_FREE_GB )); then
    echo "ABORT : moins de $MIN_FREE_GB Go libres pour un dataset neuf — nettoyer avant de relancer."; exit 1
  fi

  echo "--- forge (25 000 instances, seed = crc32(uuid), resume)"
  $PY scripts/mosaic2fragments/curriculum.py \
      --inputs-glob "$GLOB" --out $OUT --frag-distribution $DIST \
      --n-frag-min $KMIN --n-frag-max $KMAX --max-area-loss 0.01 \
      --seed-mode uid --jobs 6

  echo "--- collate (pad + ragged)"
  for L in $SRC/L*_*; do
    $PY scripts/features/collate.py --dataset "$L" || { echo "collate FAIL $L"; exit 1; }
  done

  echo "--- garde-fou : la découpe doit VARIER d'une mosaïque à l'autre"
  # Le garde-fou vise LE BUG (seed constant ⇒ 1 seule découpe pour 5000), pas la
  # diversité en soi : à petit k, sur une grille mono régulière, l'espace des
  # partitions atteignables est intrinsèquement petit (mesuré le 28/07/2026,
  # 300 mosaïques : k10-15 300/300, k05 268/300, k03 135/300). Seuil DUR bas
  # (≥10 découpes) + avertissement informatif au-delà.
  $PY - "$SRC" <<'CHK'
import json, sys, hashlib, pathlib, collections
src = pathlib.Path(sys.argv[1])
L = sorted(d for d in src.iterdir() if d.is_dir() and d.name.startswith("L"))[0]
mos = sorted(d for d in L.iterdir() if d.is_dir())[:200]
c = collections.Counter()
for m in mos:
    fr = json.loads((m / "gt_layout.json").read_text())["fragments"]
    c[hashlib.sha1(json.dumps([f["polygon_raw"] for f in fr]).encode()).hexdigest()] += 1
print(f"[check] {len(c)} découpes distinctes sur {len(mos)} mosaïques "
      f"(la plus fréquente : {c.most_common(1)[0][1]}×)")
if len(c) < 10:
    sys.exit(f"ABORT : géométrie dégénérée ({len(c)}/{len(mos)}) — le seed ne varie pas.")
if len(c) < 0.9 * len(mos):
    print(f"[check] AVERTISSEMENT : diversité faible ({len(c)}/{len(mos)}) — "
          f"attendu à petit k ; grouper les découpes identiques dans le split.")
CHK

  echo "--- export HF → $NAME/ (ÉCRASE les tars en ligne)"
  CARDARG=""
  if (( FIRST_EXPORT )); then CARDARG="--card output/hf_card.md"; FIRST_EXPORT=0; fi
  $PY scripts/tools/hf_export_tars.py --src $SRC --repo-id $REPO \
      --path-in-repo $NAME --overwrite ${=CARDARG}

  echo "--- vérification repo puis NETTOYAGE local"
  OK=$($PY -c 'import sys
from huggingface_hub import HfApi
api = HfApi(); name = sys.argv[1]
ls = ["L0_explode","L1_translation","L2_rotation","L3_light","L4_strong"]
print("OK" if all(api.file_exists("icimathieu/lego2hero-100mosaics",
      f"{name}/{L}.tar.gz", repo_type="dataset") for L in ls) else "MANQUE")' "$NAME")
  if [[ "$OK" == "OK" ]]; then
    rm -rf $OUT
    touch $DONE
    echo "--- $NAME : uploadé (écrasé) + supprimé en local ✓ ($(date '+%d/%m %H:%M'))"
  else
    echo "ABORT : tars manquants sur le repo pour $NAME — rien supprimé."; exit 1
  fi
done

echo "=== MONO REGEN TERMINÉ ($(date '+%d/%m %H:%M')) → https://huggingface.co/datasets/$REPO"

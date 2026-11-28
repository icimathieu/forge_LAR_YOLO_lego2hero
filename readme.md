# LEGO2HERO

**[English](#english) · [Français](#français)**

---

## English

Code that generates **LEGO2HERO**, a synthetic dataset for the reassembly of
fragmented heritage objects. 24,000 public-domain paintings are turned into brick mosaics, cut
into fragments and scattered, under 8 configurations × 5 levels of difficulty: 120,000
instances. Every label (fragment masks, adjacency between fragments, pose) is derived
from the brick grid, not annotated.

| | |
|---|---|
| Dataset | <https://huggingface.co/datasets/icimathieu/lego2hero-v4> (painters who died before 1956, different paintings in each configuration, fixed train / val / test split) |
| Earlier release | [`lego2hero-v3-legacy`](https://huggingface.co/datasets/icimathieu/lego2hero-v3-legacy), superseded: see [`DATASET.md`](DATASET.md), section 11 |
| Dataset reference | [`DATASET.md`](DATASET.md): files, fields, arrays, numbers, split, evaluation, known issues |
| Paper | *From LEGO to HERO: A Difficulty-Controlled Synthetic Dataset for Reassembling Fragmented Heritage* (proposal, DH2027) |

### Repository layout

```
.
├── readme.md                     this file
├── DATASET.md                    file-level reference of the dataset
├── LICENSE                       MIT
├── pyproject.toml · uv.lock      Python 3.13 environment (uv)
├── requirements.txt              pinned dependencies for pip
└── scripts/
    ├── forge_LAR_2mosaic/        1. painting → brick mosaic
    │   ├── wikiart.py            reads huggan/wikiart as a stream, writes the mosaics
    │   ├── mosaic.py             colour quantisation → tile packing → rendering
    │   ├── palette.py            the 82 brick colours
    │   ├── remono.py             re-renders a mosaic in 1×1 tiles, same identifier
    │   └── cli.py · batch.py     one image · one folder
    ├── mosaic2fragments/         2. mosaic → fragments and ground truth
    │   ├── forge_dataset.py      cut, placement, wear and labels for one mosaic
    │   ├── curriculum.py         the five levels L0–L4 for a set of mosaics
    │   └── batch.py · visualize.py
    ├── features/                 3. fragment mask → node features (also runs on real fragments)
    │   ├── fragment_features.py  outline encoding, canonical frame, per-side features
    │   └── collate.py            gnn_ready.npz, padded and ragged arrays
    ├── evaluation/               4. scoring
    │   ├── evaluate.py           adjacency F1, share of fragments placed, share of mosaics solved
    │   ├── baselines.py          references without learning (all pairs, greedy assembler)
    │   ├── run_baselines.py      every cell of the test split → table of scores
    │   └── seg_baseline.py       segmentation baseline (YOLO11n-seg): prep, train, eval
    ├── analysis/                 statistics and figure of the paper
    │   ├── stats_dataset.py · peek_archive.py · hf_sizes.py    measures on the published archives
    │   ├── stats_repair.py       the same measures on real fragments (RePAIR)
    │   ├── recover_provenance.py mosaic → WikiArt source image
    │   ├── shape_descriptors.py · make_tables.py
    │   └── extract_examples.py · make_fig_instance.py
    └── tools/                    publication and quality control
        ├── v4_inputs.py · v4_artists_pd.json                   selection of the paintings, configurations, split
        ├── v4_matrix.sh · hf_export_splits.py                  the whole generation, archives per split
        ├── hf_upload.py · hf_export_tars.py                    upload to the HuggingFace Hub
        ├── make_splits.py · hf_resplit.py                      earlier release (v3): split, archives per split
        ├── weekend_full_matrix.sh · mono_regen_matrix.sh       earlier release (v3): the generation runs
        └── qa_sample_hf.py · qa_contact_sheets.py · qa_overlays.py   visual checks
```

Generated data go to `output/`, which is not versioned.

### Dataset layout

```
icimathieu/lego2hero-v4                     on the HuggingFace Hub
├── README.md                               dataset card
├── splits.csv                              mosaic → configuration, train / val / test
├── provenance.csv                          mosaic → configuration, WikiArt source image
├── selection.json                          counts of the selection of paintings
├── poly_balanced/                          cut pattern: variable tiles, fragments of equal size
│   ├── k02/                                fragments per mosaic: 2
│   │   ├── L0_explode/                     level 0: exploded view
│   │   │   ├── train.tar.gz · val.tar.gz · test.tar.gz     2,400 · 300 · 300 mosaics
│   │   │   └── gnn_meta.json               array sizes for that level
│   │   ├── L1_translation/                 level 1: random placement
│   │   ├── L2_rotation/                    level 2: + rotation
│   │   ├── L3_light/                       level 3: + light wear
│   │   └── L4_strong/                      level 4: + strong wear, missing fragments
│   ├── k03/ · k05/ · k10-15/               same content, other paintings
└── mono_compact/                           cut pattern: 1×1 tiles, band-shaped fragments
    └── k02/ · k03/ · k05/ · k10-15/        same content, other paintings

one archive → mosaic_<uuid>/                the same <uuid> at the five levels of a configuration
    ├── target.png                          the assembled mosaic (ground truth)
    ├── source.png                          the scattered fragments (input)
    ├── source_yolo.txt                     one polygon per fragment
    ├── fragments/frag_XX.png               one crop per fragment
    ├── graph_fragments.json                input: nodes only
    ├── graph_complete.json                 ground truth: nodes and adjacency edges
    ├── gt_layout.json                      ground truth: footprint and pose of each fragment
    ├── gnn_ready.npz                       the nodes as arrays
    └── degradation.md                      wear report
```

Fields, array shapes, the split, the evaluation protocol and known issues are in
[`DATASET.md`](DATASET.md).

### Quick start

```bash
uv sync        # or: pip install -r requirements.txt

# 1. paintings → mosaics
uv run python scripts/forge_LAR_2mosaic/wikiart.py --n 10 --out-dir output/demo_inputs --grid 96 --mode tile

# 2. mosaics → fragments, five levels
uv run python scripts/mosaic2fragments/curriculum.py --inputs-glob 'output/demo_inputs/canvas_mosaic_*.png' \
    --frag-distribution balanced --n-frag-min 10 --n-frag-max 15 --out output/demo --jobs 4

# 3. arrays, one level at a time
for L in output/demo/balanced/L*_*; do uv run python scripts/features/collate.py --dataset "$L"; done

# 4. score predictions (here a baseline) against the ground truth
uv run python scripts/evaluation/baselines.py --data output/demo/balanced/L1_translation --method greedy --out pred.jsonl
uv run python scripts/evaluation/evaluate.py --gt output/demo/balanced/L1_translation --pred pred.jsonl
```

### Licence and credits

- Code: MIT licence, see [`LICENSE`](LICENSE).
- Dataset: non-commercial research only (CC BY-NC 4.0), as it derives from WikiArt
  images. All painters died before 1956; `provenance.csv` gives the source painting of
  every mosaic.
- Authors: Mathias Garnier, Charles Planque, Marisol de Nazelle, Manon Remot and
  Mathieu Rivière, École nationale des chartes – PSL University.
- LEGO® is a trademark of the LEGO Group, which does not sponsor, authorise or
  endorse this project.

---

## Français

Code qui génère **LEGO2HERO**, un jeu de données synthétique pour le réassemblage
d'objets patrimoniaux fragmentés. 24 000 peintures du domaine public sont converties en
mosaïques de briques, découpées en fragments puis dispersées, selon 8 configurations ×
5 niveaux de difficulté : 120 000 instances. Toutes les étiquettes (masques des fragments, adjacence
entre fragments, pose) sont déduites de la grille de briques, sans annotation manuelle.

| | |
|---|---|
| Jeu de données | <https://huggingface.co/datasets/icimathieu/lego2hero-v4> (peintres morts avant 1956, peintures différentes dans chaque configuration, découpage train / val / test fixe) |
| Version précédente | [`lego2hero-v3-legacy`](https://huggingface.co/datasets/icimathieu/lego2hero-v3-legacy), remplacée : voir [`DATASET.md`](DATASET.md), section 11 |
| Référence du jeu de données | [`DATASET.md`](DATASET.md) (en anglais) : fichiers, champs, tableaux, chiffres, découpage, évaluation, problèmes connus |
| Article | *From LEGO to HERO: A Difficulty-Controlled Synthetic Dataset for Reassembling Fragmented Heritage* (proposition, DH2027) |

### Structure du dépôt

```
.
├── readme.md                     ce fichier
├── DATASET.md                    référence détaillée du jeu de données (en anglais)
├── LICENSE                       MIT
├── pyproject.toml · uv.lock      environnement Python 3.13 (uv)
├── requirements.txt              dépendances figées pour pip
└── scripts/
    ├── forge_LAR_2mosaic/        1. peinture → mosaïque de briques
    │   ├── wikiart.py            lit huggan/wikiart en flux, écrit les mosaïques
    │   ├── mosaic.py             quantification des couleurs → pavage → rendu
    │   ├── palette.py            les 82 couleurs de briques
    │   ├── remono.py             refait une mosaïque en tuiles 1×1, même identifiant
    │   └── cli.py · batch.py     une image · un dossier
    ├── mosaic2fragments/         2. mosaïque → fragments et vérité terrain
    │   ├── forge_dataset.py      découpe, placement, usure et étiquettes d'une mosaïque
    │   ├── curriculum.py         les cinq niveaux L0–L4 pour un lot de mosaïques
    │   └── batch.py · visualize.py
    ├── features/                 3. masque de fragment → descripteurs de nœud (vaut aussi pour des fragments réels)
    │   ├── fragment_features.py  encodage du contour, repère canonique, descripteurs par côté
    │   └── collate.py            gnn_ready.npz, tableaux complétés et tableaux à longueur variable
    ├── evaluation/               4. évaluation
    │   ├── evaluate.py           F1 d'adjacence, part des fragments placés, part des mosaïques résolues
    │   ├── baselines.py          références sans apprentissage (toutes les paires, assemblage glouton)
    │   ├── run_baselines.py      toutes les cases du split de test → tableau des scores
    │   └── seg_baseline.py       baseline de segmentation (YOLO11n-seg) : prep, train, eval
    ├── analysis/                 statistiques et figure de l'article
    │   ├── stats_dataset.py · peek_archive.py · hf_sizes.py    mesures sur les archives publiées
    │   ├── stats_repair.py       les mêmes mesures sur des fragments réels (RePAIR)
    │   ├── recover_provenance.py mosaïque → image WikiArt d'origine
    │   ├── shape_descriptors.py · make_tables.py
    │   └── extract_examples.py · make_fig_instance.py
    └── tools/                    publication et contrôle qualité
        ├── v4_inputs.py · v4_artists_pd.json                   choix des peintures, configurations, découpage
        ├── v4_matrix.sh · hf_export_splits.py                  la génération complète, archives par sous-ensemble
        ├── hf_upload.py · hf_export_tars.py                    envoi sur le HuggingFace Hub
        ├── make_splits.py · hf_resplit.py                      version précédente (v3) : découpage, archives par sous-ensemble
        ├── weekend_full_matrix.sh · mono_regen_matrix.sh       version précédente (v3) : les générations
        └── qa_sample_hf.py · qa_contact_sheets.py · qa_overlays.py   contrôles visuels
```

Les données générées vont dans `output/`, qui n'est pas versionné.

### Structure du jeu de données

```
icimathieu/lego2hero-v4                     sur le HuggingFace Hub
├── README.md                               carte du jeu de données
├── splits.csv                              mosaïque → configuration, train / val / test
├── provenance.csv                          mosaïque → configuration, image WikiArt d'origine
├── selection.json                          décompte de la sélection des peintures
├── poly_balanced/                          motif de découpe : tuiles variables, fragments de taille égale
│   ├── k02/                                fragments par mosaïque : 2
│   │   ├── L0_explode/                     niveau 0 : vue éclatée
│   │   │   ├── train.tar.gz · val.tar.gz · test.tar.gz     2 400 · 300 · 300 mosaïques
│   │   │   └── gnn_meta.json               tailles des tableaux de ce niveau
│   │   ├── L1_translation/                 niveau 1 : placement aléatoire
│   │   ├── L2_rotation/                    niveau 2 : + rotation
│   │   ├── L3_light/                       niveau 3 : + usure légère
│   │   └── L4_strong/                      niveau 4 : + usure forte, fragments manquants
│   ├── k03/ · k05/ · k10-15/               même contenu, autres peintures
└── mono_compact/                           motif de découpe : tuiles 1×1, fragments en bandes
    └── k02/ · k03/ · k05/ · k10-15/        même contenu, autres peintures

une archive → mosaic_<uuid>/                le même <uuid> aux cinq niveaux d'une configuration
    ├── target.png                          la mosaïque assemblée (vérité terrain)
    ├── source.png                          les fragments dispersés (entrée)
    ├── source_yolo.txt                     un polygone par fragment
    ├── fragments/frag_XX.png               une vignette par fragment
    ├── graph_fragments.json                entrée : nœuds seuls
    ├── graph_complete.json                 vérité terrain : nœuds et arêtes d'adjacence
    ├── gt_layout.json                      vérité terrain : emprise et pose de chaque fragment
    ├── gnn_ready.npz                       les nœuds sous forme de tableaux
    └── degradation.md                      rapport d'usure
```

Les champs, les dimensions des tableaux, le découpage, le protocole d'évaluation et les
problèmes connus sont dans [`DATASET.md`](DATASET.md).

### Démarrage rapide

```bash
uv sync        # ou : pip install -r requirements.txt

# 1. peintures → mosaïques
uv run python scripts/forge_LAR_2mosaic/wikiart.py --n 10 --out-dir output/demo_inputs --grid 96 --mode tile

# 2. mosaïques → fragments, cinq niveaux
uv run python scripts/mosaic2fragments/curriculum.py --inputs-glob 'output/demo_inputs/canvas_mosaic_*.png' \
    --frag-distribution balanced --n-frag-min 10 --n-frag-max 15 --out output/demo --jobs 4

# 3. tableaux, un niveau à la fois
for L in output/demo/balanced/L*_*; do uv run python scripts/features/collate.py --dataset "$L"; done

# 4. évaluer des prédictions (ici une référence sans apprentissage) contre la vérité terrain
uv run python scripts/evaluation/baselines.py --data output/demo/balanced/L1_translation --method greedy --out pred.jsonl
uv run python scripts/evaluation/evaluate.py --gt output/demo/balanced/L1_translation --pred pred.jsonl
```

### Licence et crédits

- Code : licence MIT, voir [`LICENSE`](LICENSE).
- Données : recherche non commerciale uniquement (CC BY-NC 4.0), car elles dérivent
  d'images WikiArt. Tous les peintres sont morts avant 1956 ; `provenance.csv` donne la
  peinture d'origine de chaque mosaïque.
- Auteurs : Mathias Garnier, Charles Planque, Marisol de Nazelle, Manon Remot et
  Mathieu Rivière, École nationale des chartes – PSL University.
- LEGO® est une marque du groupe LEGO, qui ne parraine, n'autorise ni n'approuve ce
  projet.

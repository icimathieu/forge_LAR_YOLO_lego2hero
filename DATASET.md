# LEGO2HERO — dataset reference

File-level documentation of the dataset described in *From LEGO to HERO: A
Difficulty-Controlled Synthetic Dataset for Reassembling Fragmented Heritage*
(DH2027 proposal). The paper gives the design; this page gives the structure. Numbers
were measured on 28 November 2026 on the published archives of release v4.

Dataset: <https://huggingface.co/datasets/icimathieu/lego2hero-v4>

- [1. Layout](#1-layout)
- [2. One instance](#2-one-instance)
- [3. Graph files](#3-graph-files)
- [4. Arrays](#4-arrays-gnn_readynpz)
- [5. Outline encoding](#5-outline-encoding)
- [6. Axes](#6-axes)
- [7. Numbers](#7-numbers)
- [8. Evaluation](#8-evaluation)
- [9. Known issues](#9-known-issues)
- [10. Regenerating](#10-regenerating)
- [11. Earlier release (v3)](#11-earlier-release-v3)

## 1. Layout

```
<cut pattern>/<k>/<level>/train.tar.gz    120 archives (40 cells x 3 splits), 133 GB
<cut pattern>/<k>/<level>/val.tar.gz
<cut pattern>/<k>/<level>/test.tar.gz
<cut pattern>/<k>/<level>/gnn_meta.json   array sizes for that level
splits.csv                                mosaic, config, split (train | val | test)
provenance.csv                            mosaic, config, wikiart_index, artist, genre, style
selection.json                            counts of the selection of paintings

cut pattern   poly_balanced | mono_compact
k             k02 | k03 | k05 | k10-15
level         L0_explode | L1_translation | L2_rotation | L3_light | L4_strong
```

A configuration is a cut pattern with a number of fragments (`poly_balanced/k05`); a
cell is a configuration at one level. An archive unpacks to `mosaic_<uuid>/` folders.
The `<uuid>` is derived from the index of the painting in `huggan/wikiart`; it is the
same at the five levels of a configuration and occurs in one configuration only.

**Sources.** The paintings are the images of `huggan/wikiart` whose painter is named
and died before 1956 (years of death taken from Wikidata,
`scripts/tools/v4_artists_pd.json`): 33,622 images by 111 painters. 5,367 were rejected
because one colour covers more than 55 % of the mosaic; 28,243 distinct mosaics
remained, of which 24,000 were drawn, at most 527 per painter (39 for the least
represented).

**Configurations and split.** The 24,000 paintings are dealt into the eight
configurations, 3,000 each, so that every painter appears in each; no painting is in two
configurations. Inside a configuration the paintings are split once, 2,400 train / 300
val / 300 test, stratified by painter (`scripts/tools/v4_inputs.py select`). A painting
keeps its split at the five levels.

| | train | val | test | paintings | instances |
|---|---|---|---|---|---|
| one configuration (five levels) | 2,400 | 300 | 300 | 3,000 | 15,000 |
| eight configurations | 19,200 | 2,400 | 2,400 | 24,000 | 120,000 |

## 2. One instance

| File | Role | Content |
|---|---|---|
| `target.png` | ground truth | the assembled mosaic, 3840 × 3840 px (96 × 96 studs of 40 px, grey joints of 3 px) |
| `source.png` | input | the fragments on a white ground. Variable size, see [9](#9-known-issues), item 4 |
| `source_yolo.txt` | ground truth | one line per fragment present in `source.png`: `0 x1 y1 … xn yn`, coordinates normalised by the canvas size (YOLO segmentation format) |
| `fragments/frag_XX.png` | input | one RGBA crop per fragment, unrotated; `XX` is the `node_id` |
| `graph_fragments.json` | input | nodes only: no edge, no pose, missing fragments removed |
| `graph_complete.json` | ground truth | all nodes, their `target_info`, and the adjacency edges |
| `gt_layout.json` | ground truth | footprint and pose of every fragment, in `target.png` and in `source.png` |
| `gnn_ready.npz` | input | the nodes of `graph_fragments.json` as arrays |
| `degradation.md` | report | wear drawn for each fragment (in French) |

Never give a model `graph_complete.json` or `gt_layout.json` as input.

## 3. Graph files

A node is a fragment. `node_id` runs from 0 to N−1 and is stable across the files of
an instance.

| Node field | Size | Meaning |
|---|---|---|
| `gnn_input` | 7 | `[area, perimeter, R, G, B, bbox_w, bbox_h]`, in pixels and 0–255. Nothing brick-specific |
| `n_sides` | 1 | number of vertices of the encoded outline (varies per node) |
| `polygon_n_canonical` | `n_sides` × 2 | encoded outline, centred, in the fragment's own frame (principal axis of its mask on x, sign fixed by the skewness): invariant to rotation, ambiguous for near-symmetric shapes |
| `side_features` | `n_sides` × 5 | per side: `[length, angle, R, G, B]`, colour sampled just inside the side |
| `missing` | 1 | `graph_complete.json` only: the fragment is absent from the input (L4) |
| `target_info` | – | `graph_complete.json` only: `centroid`, `pca_angle_deg`, `polygon_n_absolute`, `polygon_raw` (exact footprint), `mean_color`, `n_pieces` (number of tiles) |

| Edge field (`graph_complete.json`) | Meaning |
|---|---|
| `src`, `dst` | `node_id` of two fragments that share a boundary in the intact mosaic |
| `features` | `[shared_length, mean_angle, n_segments]` of the shared boundary, in pixels and radians |
| `src_side_idx`, `dst_side_idx` | sides of each encoded outline that face the other fragment |
| `polyline_raw` | the shared boundary as grid segments |

Edges are a **label read from the intact brick grid**. They are not recomputed from
worn outlines, on which neighbours no longer touch.

`gt_layout.json`, per fragment: `polygon_raw` (exact footprint in `target.png`),
`polygon_raw_degraded` (what the input shows), `degradation_lost_frac` (area fraction
lost to wear), `polygon_n` (encoded outline, target frame), `centroid`,
`bbox_target`, `area`, `missing`, and `source_placement` = `{x, y, w, h,
rotation_deg}` in `source.png` (`null` for a missing fragment). At the top:
`target_size`, `canvas_size`, `mean_degradation_lost_frac`.

## 4. Arrays (`gnn_ready.npz`)

The same nodes, in two forms.

| Array | Shape | |
|---|---|---|
| `gnn_input` | (N, 7) | |
| `node_id` | (N,) | |
| `polygon_n_canonical` | (N, n_max, 2) | **padded**, zeros beyond `n_sides` |
| `side_features` | (N, n_max, 5) | padded |
| `valid_mask` | (N, n_max) | 1 for real vertices |
| `verts_flat` | (Σn, 2) | **ragged**: all vertices concatenated |
| `sides_flat` | (Σn, 5) | ragged |
| `node_offsets` | (N+1,) | node *i* owns rows `offsets[i]:offsets[i+1]` |

`n_max` is the largest `n_sides` of the archive and is given in its `gnn_meta.json`.
It differs between archives (from 173 to 544), so padded arrays of two archives cannot
be stacked as they are; the ragged form has no such limit.

## 5. Outline encoding

The outline given to a model is a polygon **inscribed** in the real outline: it never
gains area, so encoded fragments can always be placed without overlap. Vertices are
removed by the Visvalingam–Whyatt rule (smallest triangle first), restricted to convex
vertices since removing a concave one would add area, until 1 % of the area is lost.
The number of vertices is an output, not a setting. Measured loss at L0: median 0.8
to 1.0 % (0 in `mono_compact/k02`, where most fragments are rectangles), 95th percentile
1.0 %, largest 5.3 % (in `mono_compact/k10-15`; at most 1.1 % in the other
configurations).

## 6. Axes

**A. Fragments per mosaic.** 2, 3, 5 or a number drawn between 10 and 15.

**B. Cut pattern.** Cuts always follow tile joints.

- `poly_balanced`: mosaic of variable tiles (1×1 to 2×6 studs, about 2,810 tiles
  on average). Seeds are spread by farthest-point sampling and the smallest fragment
  grows first, giving fragments of equal size whose boundaries depend on the image.
- `mono_compact`: mosaic of 1×1 tiles (9,216 tiles). Each fragment absorbs the tile
  that keeps its bounding box best filled. On a uniform grid this yields vertical
  bands with mostly straight edges, independent of the image.

**C. Level.**

| Level | Placement | Rotation | Erosion | Holes | Missing fragments |
|---|---|---|---|---|---|
| `L0_explode` | each fragment pushed away from the centre, relative positions kept | – | – | – | – |
| `L1_translation` | random, without overlap | – | – | – | – |
| `L2_rotation` | random | 0, 90, 180 or 270° plus a jitter within ±5° | – | – | – |
| `L3_light` | random | idem | disc of 1–2 px | 0–1 | – |
| `L4_strong` | random | idem | disc of 2–6 px | 1–3, at most 10 % of the area in total | 0 to round(0.15 × k) |

Wear is drawn per fragment. For one mosaic and one configuration, the partition and
the edges are the same at the five levels; placement, rotation and wear are redrawn.

## 7. Numbers

Level L0, all 3,000 mosaics of each configuration.

| Configuration | Fragments | Edges per mosaic | Vertices: median · 95th pct · max | Solidity | Size inequality | Distinct cuts | 5 levels |
|---|---|---|---|---|---|---|---|
| `poly_balanced/k02` | 6,000 | 1.0 | 71 · 113 · 193 | 0.90 | 0.05 | 3,000 | 13 GB |
| `poly_balanced/k03` | 9,000 | 2.9 | 88 · 164 · 308 | 0.86 | 0.10 | 3,000 | 14 GB |
| `poly_balanced/k05` | 15,000 | 7.5 | 84 · 161 · 310 | 0.85 | 0.15 | 3,000 | 14 GB |
| `poly_balanced/k10-15` | 37,334 | 25.6 | 75 · 123 · 240 | 0.81 | 0.22 | 3,000 | 17 GB |
| `mono_compact/k02` | 6,000 | 1.0 | 4 · 124 · 215 | 1.00 | 0.00 | 13 | 17 GB |
| `mono_compact/k03` | 9,000 | 2.4 | 28 · 215 · 272 | 0.98 | 0.13 | 357 | 18 GB |
| `mono_compact/k05` | 15,000 | 5.0 | 34 · 194 · 474 | 0.92 | 0.27 | 1,990 | 19 GB |
| `mono_compact/k10-15` | 37,444 | 19.8 | 32 · 122 · 544 | 0.82 | 0.22 | 3,000 | 21 GB |
| RePAIR 2D, real fragments | 864 | – | 196 · 274 · 554 | 0.92 | 0.67 | – | – |

In total 134,778 distinct fragments and 195,802 adjacency edges, each rendered at the
five levels. In the `k10-15` configurations the number of fragments varies from 10 to 15
(mean 12.4 in `poly_balanced`, 12.5 in `mono_compact`).

Solidity is area over convex-hull area; size inequality is the coefficient of variation
of fragment areas within one object. The last row passes the 864 usable fragment
images of the public RePAIR 2D release (Zenodo, 10.5281/zenodo.13993089) through the
same outline encoding: real outlines need two to three times as many vertices as those
of `poly_balanced`, are more convex, and break into far more unequal pieces.

Wear, measured on the test split of the `k10-15` configurations: mean area lost per
fragment 3.6 % at `L3_light` and 6.8 % at `L4_strong` in `poly_balanced`, 5.2 % and
9.6 % in `mono_compact`.

## 8. Evaluation

Scores are reported on the test split; the validation split is for model selection.

| Task | Input | Reference | Measure |
|---|---|---|---|
| Segmentation | `source.png` | `source_yolo.txt` | mask mAP50–95 |
| Adjacency | fragments (crops, or nodes of `graph_fragments.json`) | edges of `graph_complete.json` | precision, recall, F1 on edges, pooled over mosaics |
| Pose | fragments in `source.png` | `gt_layout.json` | share of fragments **placed**, share of mosaics **solved** |

- A pose is the rigid motion that takes a fragment from `source.png` to the assembly:
  `p_assembly = R(rot_deg) · p_source + (tx, ty)`, in pixels, `rot_deg`
  counter-clockwise on screen. The assembly frame is free: the predicted layout is
  aligned on the ground truth on one of its fragments, the one that places the most
  others, so that one misplaced fragment does not spoil the rest.
- A fragment is **placed** when its centre is then within 1 stud (40 px, about 1 % of
  the side) of its true position and its rotation within 2°; a fragment that agrees
  with no other one is not placed. A mosaic is **solved** when all its fragments are
  placed.
- Fragments missing from the input (L4) and the edges that involve them are left out.
- Predicting every pair as adjacent already scores a high F1 when k is small (1.00 at
  k = 2): always compare an adjacency score with this *all-pairs* reference.

```bash
# predictions: one JSON object per line
#   {"mosaic": "mosaic_<uuid>", "edges": [[0, 3], [1, 2]], "poses": {"0": [rot_deg, tx, ty], ...}}
python scripts/evaluation/evaluate.py --gt poly_balanced/k10-15/L2_rotation/test.tar.gz --pred pred.jsonl

# baselines without learning (on an unpacked archive)
python scripts/evaluation/baselines.py --data test/ --method all_pairs --out pred.jsonl
python scripts/evaluation/baselines.py --data test/ --method greedy --rotations --out pred.jsonl

# the baseline table of the paper: every cell of the test split (300 paintings per cell)
python scripts/evaluation/run_baselines.py --work output/eval --out output/stats/baselines.json

# segmentation baseline (YOLO11n-seg): prepare a cell, train, score on the test split of another cell
uv run --with ultralytics python scripts/evaluation/seg_baseline.py prep  --cell poly_balanced/k10-15/L0_explode --out ds
uv run --with ultralytics python scripts/evaluation/seg_baseline.py train --data ds/poly_balanced__k10-15__L0_explode/data.yaml --name L0
uv run --with ultralytics python scripts/evaluation/seg_baseline.py eval  --weights runs/segment/L0/weights/best.pt \
    --data ds/poly_balanced__k10-15__L2_rotation/data.yaml --tag L0-to-L2 --out seg.json
```

The greedy assembler works on the stud grid (40 px studs, 96-stud frame, rotations
close to quarter turns) and reads the reference masks: it is a reference point for the
dataset, not a method for real fragments.

## 9. Known issues

1. **Configurations hold different paintings.** Training on one configuration and
   testing on another never reuses an image; in exchange, a difference between two
   configurations compares two samples of paintings. With 300 test paintings per cell,
   a difference of a few points is within sampling variation. Levels are paired: inside
   a configuration the five levels share the paintings, the cuts and the edges.
2. **`mono_compact` has few distinct cuts when k is small**: 13 at `k02`, 357 at
   `k03`, 1,990 at `k05` (3,000 mosaics each). The split is by painting, so in `k02` and
   `k03` the same cut recurs across splits. `k02` and `k03` are lower bounds, not
   training sets.
3. **With two fragments, adjacency prediction is trivial.** Only pose can be scored.
4. **`source.png` is large.** L0: 6,912 to 16,128 px square (most `mono_compact/k10-15`
   canvases are 16,128 px). L1–L4, measured on the test splits: 4,096 to 8,256 px wide,
   4,096 to about 19,200 px high. The L0 canvas is larger because the exploded view
   dilates the layout by at least 1.8. Read `canvas_size` in `gt_layout.json`, and with
   Pillow set `Image.MAX_IMAGE_PIXELS = None`.
5. **The node features are computed on the exact masks**, in the assembled frame, then
   made rotation-invariant. They are not recomputed from `source.png`: masks produced
   by a detector will be noisier.
6. **The paintings come from 111 painters**, with at most 527 paintings each, and four
   styles hold two thirds of them (Impressionism 6,514, Realism 4,613, Romanticism
   2,529, Post-Impressionism 2,137).
7. **Notes inside the JSON files and `degradation.md` are in French.**

## 10. Regenerating

```bash
# 1. which paintings, which configuration, which split; then the mosaics
python scripts/tools/v4_inputs.py manifest --artists scripts/tools/v4_artists_pd.json --work W --jobs 12
python scripts/tools/v4_inputs.py select   --work W --per-config 3000      # -> W/splits.csv, W/provenance.csv
python scripts/tools/v4_inputs.py forge    --work W --jobs 12              # -> W/inputs/<config>/canvas_mosaic_<id>.png

# 2. mosaics -> fragments, five levels (one call per configuration)
python scripts/mosaic2fragments/curriculum.py --inputs-glob 'W/inputs/poly_balanced/k10-15/canvas_mosaic_*.png' \
    --frag-distribution balanced --n-frag-min 10 --n-frag-max 15 --out W/out/poly_balanced/k10-15 --jobs 12

# 3. arrays, one level at a time
for L in W/out/poly_balanced/k10-15/balanced/L*_*; do python scripts/features/collate.py --dataset "$L"; done

# 4. archives by split, uploaded to the Hub
python scripts/tools/hf_export_splits.py --src W/out/poly_balanced/k10-15/balanced/L2_rotation --splits W/splits.csv \
    --config poly_balanced/k10-15 --repo <your repository> --tmp /tmp/x
```

The whole chain is scripted in `scripts/tools/v4_matrix.sh`; it resumes where it
stopped.

`poly_balanced` = mosaics of variable tiles with `--frag-distribution balanced`;
`mono_compact` = 1×1 mosaics with `--frag-distribution ultracompact`. Every random draw
is seeded by the mosaic identifier (`curriculum.py --seed-mode uid`, the default).

The numbers of section 7 were produced by `scripts/analysis/stats_dataset.py` on the
published archives.

## 11. Earlier release (v3)

[`icimathieu/lego2hero-v3-legacy`](https://huggingface.co/datasets/icimathieu/lego2hero-v3-legacy)
holds the previous release, kept for the record: same generator, same file format, same
layout of archives. It differs from v4 on three points.

- The **same 5,000 paintings** recur in the eight configurations (200,000 instances),
  with one split by painting, 4,000 / 500 / 500, valid for all configurations
  (`scripts/tools/make_splits.py`, `scripts/tools/hf_resplit.py`).
- 954 of these paintings are by five painters who died after 1955 and may still be in
  copyright. They are not in the repository (4,046 paintings, 161,840 instances remain);
  they are kept in a private repository and are available from the authors on request,
  for non-commercial research.
- `poly_balanced` was generated with **one random seed for all mosaics**: `k10-15`
  always has 13 fragments, missing fragments at L4 number 0 or 2, and rotations follow
  a handful of sequences.

`scripts/tools/weekend_full_matrix.sh`, `scripts/tools/mono_regen_matrix.sh` and
`scripts/analysis/recover_provenance.py` belong to that release.

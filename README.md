# A Curated Multi-Source Bottle Dataset and Benchmark for Single-View 3D Reconstruction Models

<p align="center">
  <img src="readmeassets/figure1.png" alt="Bottle Benchmark overview" width="100%">
</p>

Code for building and evaluating this paper's bottle-focused 3D reconstruction benchmark. The repository contains the data acquisition, filtering, rendering, model-adapter, inference, and metric scripts used in the paper's methodology.

The pipeline constructs a curated set of bottle-shaped 3D assets from public 3D repositories, standardizes them to GLB, removes non-bottles and duplicates, normalizes geometry, creates train/validation/test splits, renders multi-view supervision, adapts the data to baseline model formats, and evaluates predicted meshes against the cleaned ground truth.

## Repository Layout

```text
01_download/        Source-specific crawlers and manifest merge script
02_preprocessing/   Standardization, filtering, deduplication, QC, splits, rendering
03_model/           Dataset converters for model-specific training layouts
04_evaluation/      Baseline inference wrappers, mesh cleanup, metrics, reports
env/                Conda environment files used for each stage
```

Generated artifacts are intentionally kept out of the source tree. By convention, scripts write to:

```text
data/raw/           Downloaded source assets and per-source manifests
data/standardized/  Canonical GLB files
data/filtered/      Category-filtered / duplicate-filtered symlinks
data/normalized/    Oriented and scale-normalized GLBs
data/cleaned/       Final benchmark GLBs after QC
data/lrm/           32-view 512x512 renders with camera metadata
data/eval/          Predicted meshes, metric CSVs, and report tables
metadata/           Stage manifests, split files, review CSVs, report inputs
models/             External baseline repositories and checkpoints
```

## Environment Setup

The pipeline uses separate Conda environments because preprocessing and each reconstruction baseline have different dependency constraints.

```bash
conda env create -f env/data.yml
conda env create -f env/openlrm.yml
conda env create -f env/pixelnerf.yml
conda env create -f env/splatter.yml
```

Use `bottle-data` for data acquisition, preprocessing, rendering, conversion scripts, and metric aggregation unless a baseline-specific script says otherwise.

Some stages require external tools:

- Blender, available as `blender` or passed with `--blender_bin`.
- CUDA-capable PyTorch for CLIP scoring, rendering-heavy stages, and baseline inference.
- API tokens in `.env` for Sketchfab and Thingiverse:

```bash
SKETCHFAB_TOKEN=...
THINGIVERSE_TOKEN=...
```

## Data Acquisition

Run from the repository root after activating `bottle-data`.

```bash
conda activate bottle-data

python 01_download/01_objaverse.py
python 01_download/02_abo.py
python 01_download/03_gso.py
python 01_download/04_sketchfab.py
python 01_download/05_thingiverse.py
python 01_download/06_merge_manifest.py
```

The source scripts record license, attribution, original format, SHA-256 hash, download URL, and local path in per-source manifests. `06_merge_manifest.py` combines these into `data/raw/manifest.csv` and removes byte-identical duplicates by SHA-256.

Check each upstream dataset's license before redistributing raw or processed assets. The scripts preserve license metadata to support downstream filtering.

## Preprocessing Pipeline

The preprocessing scripts are numbered in execution order. Most stages are resumable and write a CSV manifest under `metadata/`.

```bash
# 1. Convert raw assets to canonical GLB files.
python 02_preprocessing/01_standardize.py \
  --raw_dir data/raw \
  --out_dir data/standardized \
  --report metadata/01_standardization.csv \
  --workers 8

# 2. CLIP-assisted bottle verification and manual review.
python 02_preprocessing/02a_clip_score.py \
  --manifest metadata/01_standardization.csv \
  --std_dir data/standardized \
  --out_scores metadata/02_clip_scores.csv \
  --preview_dir /tmp/bottle_preview \
  --batch_size 64 \
  --resume

python 02_preprocessing/02b_apply_thresholds.py \
  --scores metadata/02_clip_scores.csv \
  --out_manifest metadata/02_category_verification.csv \
  --std_dir data/standardized \
  --filtered_dir data/filtered

# Optional manual review helpers:
python 02_preprocessing/02c_review_html.py --help
python 02_preprocessing/02d_build_manual_reviewer.py --help
python 02_preprocessing/02e_apply_manual.py --help
python 02_preprocessing/02f_review_rejected.py --help
```

Continue with duplicate removal, multi-object/component handling, normalization, QC, shape classification, split creation, and rendering:

```bash
python 02_preprocessing/03a_find_duplicates.py --help
python 02_preprocessing/03b_confirm_duplicates.py --help
python 02_preprocessing/03c_review_duplicates.py --help
python 02_preprocessing/03d_apply_dup_review.py --help

python 02_preprocessing/04a_detect_multiobject.py --help
python 02_preprocessing/04b_split_score.py --help
python 02_preprocessing/04c_review_components.py --help
python 02_preprocessing/04d_apply_components.py --help

python 02_preprocessing/05a_normalize.py --help
python 02_preprocessing/05_finalize.py --help
python 02_preprocessing/05e_redup.py --help
python 02_preprocessing/05e_review_pairs.py --help
python 02_preprocessing/05e_apply.py --help

python 02_preprocessing/06a_score_and_render.py --help
python 02_preprocessing/06b_review.py --help
python 02_preprocessing/06_finalize.py --help

python 02_preprocessing/07_classify_shape.py --help
python 02_preprocessing/07_validate_sample.py --help
python 02_preprocessing/07_validate_apply.py --help

python 02_preprocessing/08_split_train_eval.py \
  --classification metadata/07_classification.csv \
  --out_csv metadata/08_splits.csv \
  --seed 42

python 02_preprocessing/08_render_lrm.py \
  --splits metadata/08_splits.csv \
  --cleaned_dir data/cleaned \
  --out_dir data/lrm \
  --batch_size 20 \
  --device GPU
```

To inspect the funnel after each stage:

```bash
python 02_preprocessing/progress.py --root .
```

## Dataset Formats for Baselines

The canonical rendered dataset is stored in `data/lrm/{source}/{model_id}/` with:

```text
000.png ... 031.png
cameras.json
meta.json
```

Convert it to baseline-specific layouts with:

```bash
# OpenLRM layout: rgba/*.png, pose/*.npy, intrinsics.npy
python 03_model/OpenLRM/01_convert_renders_to_openlrm.py \
  --src_root data/lrm \
  --dst_root data/lrm_openlrm

python 03_model/OpenLRM/02_build_uid_jsons.py \
  --csv metadata/08_splits.csv \
  --out_dir metadata/openlrm

# Splatter Image / SRN-style layout.
python 03_model/SplatterImage/01_convert_renders_to_srn.py \
  --src_root data/lrm \
  --dst_root data/srn_bottle \
  --category bottle
```

PixelNeRF uses the SRN-style layout as input for evaluation scripts.

## Evaluation

Baseline wrappers write predicted meshes as:

```text
data/eval/<model_name>/<source>/<model_id>__vNNN.obj
```

Example OpenLRM inference:

```bash
conda activate openlrm

python 04_evaluation/OpenLRM/01_infer_openlrm.py \
  --checkpoint models/OpenLRM/exps/checkpoints/lrm-bottle/small-ft/<step>/ \
  --test_splits metadata/openlrm/test_uids.json \
  --classification metadata/07_classification.csv \
  --renders_root data/lrm_openlrm \
  --output_root data/eval/openlrm \
  --n_views 4 \
  --seed 42 \
  --grid_size 384 \
  --mesh_thres 3.0
```

Run the common metrics script on any baseline output directory:

```bash
conda activate bottle-data

python 04_evaluation/02_run_metrics.py \
  --pred_root data/eval/openlrm \
  --gt_root data/cleaned \
  --classification metadata/07_classification.csv \
  --out_csv data/eval/openlrm/metrics.csv \
  --workers 6 \
  --task_timeout 120

python 04_evaluation/03_make_report.py \
  --metrics_csv data/eval/openlrm/metrics.csv \
  --model_name OpenLRM
```

Reported metrics:

- IoU
- Chamfer-L1
- Normal consistency

`03_make_report.py` creates per-object aggregate tables, per-view secondary tables, class-stratified summaries, failure logs, and a Markdown summary suitable for inclusion in the paper or appendix.

## Reproducibility Notes

- The default train/validation/test split is stratified by shape class with seed `42`.
- OpenLRM inference samples input views with seed `42` by default.
- Rendering uses 32 views at `512x512` for model training/adaptation and 8-view previews for manual QC.
- CLIP category verification renders untextured gray geometry for cross-source consistency.
- Several review stages intentionally separate expensive scoring from thresholding/manual decisions, so thresholds can be revised without recomputing features.

## External Baselines

This repository contains wrappers and converters, not vendored copies of baseline model repositories. Place external repos/checkpoints under `models/` or pass explicit paths:

- `models/OpenLRM/` for OpenLRM inference and training artifacts.
- A PixelNeRF checkpoint and HOCON config for `04_evaluation/PixelNeRF/01_infer_pixelnerf.py`.
- A Splatter Image repository path for `04_evaluation/SplatterImage/01_infer_splatter_image.py`.

Use the corresponding environment file in `env/` for each baseline.

# CHANGELOG — neuro_project3 (MERFISH Spot-to-Cell Segmentation)

## Task Overview

**Competition:** MERFISH Spot-to-Cell Segmentation (Kaggle)
**Metric:** Adjusted Rand Index (ARI), averaged across 4 test FOVs (A–D)
**Input:** DAPI + polyT fluorescence images (2048×2048 px, `.dax` format)
**Output:** `submission.csv` — each spot assigned to a cell ID or `background`

---

## [2026-04-15] — Initial Setup

### Project Structure Created
```
neuro_project3/
├── CHANGELOG.md
├── data_utils.py               # Shared utilities (all methods)
├── cellpose_seg/               # Method 1: Cellpose fine-tuning
│   ├── train.py
│   ├── submit.py
│   ├── cellpose_seg.sbatch
│   └── logs/
├── stardist_seg/               # Method 2: StarDist fine-tuning
│   ├── train.py
│   ├── submit.py
│   ├── stardist_seg.sbatch
│   └── logs/
└── watershed_seg/              # Method 3: Watershed parameter search
    ├── train.py
    ├── submit.py
    ├── watershed_seg.sbatch
    └── logs/
```

### Shared `data_utils.py`
- `.dax` file loading: reads 27-frame binary stacks (uint16), extracts DAPI
  frames [6,11,16,21,26] and polyT frames [5,10,15,20,25] via z-max projection
- Coordinate transform: `fov_x, fov_y` from `fov_metadata.csv` are the
  bottom-left origin; `image_col = (boundaryX − fov_y) / pixel_size`,
  `image_row = 2048 − (boundaryY − fov_x) / pixel_size`
- GT mask creation: rasterises cell boundary polygons from
  `cell_boundaries_train.csv` + `counts_train.h5ad` per FOV (40 train FOVs)
- `build_submission()`: spot → mask lookup → cluster_id CSV
- `compute_local_ari()`: local ARI evaluation against GT masks (dev only)

---

## Proposed Methods

### Method 1 — `cellpose_seg` (Primary)

**Approach:** Fine-tune Cellpose `cyto2` pre-trained model on 40 training FOVs
using DAPI (nucleus) + polyT (cytoplasm) as a 2-channel input.

**Why promising:**
- Cellpose is the state-of-the-art for fluorescence microscopy segmentation
- `cyto2` was trained on diverse cell types; fine-tuning adapts it to MERFISH
- 2-channel mode (polyT=cytoplasm + DAPI=nucleus) gives full cell boundaries
  rather than nucleus-only boundaries

**train.py:** Fine-tunes `CellposeModel` via `cellpose.train.train_seg()` for
~10 epochs; validates on 5 held-out train FOVs; logs ARI to wandb; saves
`cellpose_merfish/` model dir + `config.json`.

**submit.py:** Loads fine-tuned model (or falls back to pre-trained `cyto2`),
runs `model.eval()` on each test FOV, saves masks + `submission.csv`.

**SBATCH:** GPU (h200|l40s), 8 CPUs, 128 GB, 8h. Logs → `logs/cellpose_%j.*`.

---

### Method 2 — `stardist_seg` (Secondary)

**Approach:** Fine-tune StarDist `2D_versatile_fluo` on DAPI channel.

**Why promising:**
- StarDist uses star-convex polygon representation — very effective for the
  compact, roughly convex cell nuclei common in MERFISH tissue
- `2D_versatile_fluo` is pre-trained on fluorescence microscopy data
- Optimises detection thresholds on validation data automatically

**train.py:** Copies `2D_versatile_fluo` weights into a new model, fine-tunes
for 50 epochs with patch-based training (256×256 patches), optimises
probability + NMS thresholds on validation; saves `stardist_model/` +
`config.json`.

**submit.py:** Loads fine-tuned model (or pre-trained fallback), runs
`model.predict_instances()` per FOV, saves `submission.csv`.

**SBATCH:** GPU (h200|l40s), 8 CPUs, 128 GB, 6h. Logs → `logs/stardist_%j.*`.

---

### Method 3 — `watershed_seg` (Baseline)

**Approach:** Classical multi-stage watershed with random hyperparameter search.

**Pipeline:**
1. Gaussian smoothing of DAPI (nucleus detection)
2. Otsu thresholding → nucleus foreground mask
3. Distance transform + local maxima → cell seeds
4. polyT Gaussian smoothing → cell body foreground
5. Watershed over inverted DAPI gradient, seeded from step 3
6. Small-object removal

**Why useful:**
- No training data or GPU required (CPU-only sbatch)
- Fast iteration; reveals lower bound for learned methods
- Parameter search (30 random configs) finds the best `sigma`, `min_dist`,
  `min_size` for MERFISH-specific cell sizes

**train.py:** Random search over 30 parameter configs evaluated on 10 train
FOVs; tracks best ARI; saves `config.json` with `best_params`.

**submit.py:** Loads `best_params` from `config.json`, runs pipeline on test
FOVs, saves `submission.csv`.

**SBATCH:** CPU-only, 16 CPUs, 64 GB, 4h. Logs → `logs/watershed_%j.*`.

---

---

## [2026-04-15] — Bug Fixes (post first-run)

### Bug 1 — GT mask coordinate convention was flipped (`data_utils.py`)

**Symptom:** `load_cell_mask_for_fov` drew 0 cells for nearly every FOV.

**Root cause:** `boundary_xy_to_pixels` and the FOV-membership centroid check both
assumed `boundaryX = global_y` (column direction). Empirical debugging showed the
opposite: `boundaryX = global_x` (row direction), `boundaryY = global_y` (column
direction) — matching the standard X=horizontal, Y=vertical convention.

**Fix:** Swapped the axis assignment in `boundary_xy_to_pixels`:
```python
# Before (wrong)
cols = (bx_vals - fov_y) / PIXEL_SIZE
rows = IMAGE_SIZE - (by_vals - fov_x) / PIXEL_SIZE

# After (correct)
rows = IMAGE_SIZE - (bx_vals - fov_x) / PIXEL_SIZE
cols = (by_vals - fov_y) / PIXEL_SIZE
```
Correspondingly fixed the `fov_x_max / fov_y_max` bounds check in
`load_cell_mask_for_fov`. Also removed the h5ad cell-ID join (h5ad uses 39-char
UUIDs; boundary CSV uses 36-char UUIDs — they don't match). FOV membership is now
determined purely by whether the boundary centroid falls within the FOV's spatial
bounds, which is more robust.

**Affects:** all three methods (they all call `load_cell_mask_for_fov` /
`compute_local_ari` from `data_utils.py`).

---

### Bug 2 — Cellpose v4 API change (`cellpose_seg/train.py`)

**Symptom:** `TypeError: train_seg() got an unexpected keyword argument 'channels'`

**Fix:** Removed `channels=cp_channels` from the `cp_train.train_seg()` call.
Cellpose v4 dropped that kwarg; channel layout is now inferred from the image
array shape.

---

### Bug 3 — Watershed killed by scheduler due to excessive disk I/O (`watershed_seg/train.py`)

**Symptom:** Job killed via SIGTERM after ~5 min before printing a single metric.

**Root cause:** `eval_params` called `get_dapi_image` + `get_polyt_image` for
every trial × every FOV, re-opening the 226 MB `.dax` file twice per FOV per
trial. 31 evals × 10 FOVs × 2 reads × 226 MB ≈ 140 GB of disk I/O, all blocking
before any output appeared.

**Fix:** Added `preload_images()` to load each FOV's `.dax` file exactly once
before the search loop and pass an `image_cache` dict into `eval_params`.
Disk I/O drops to ~4.5 GB (20 FOVs × 226 MB, read once).

---

### Bug 5 — `sklearn` not installed + Cellpose v4 `channels` in `eval()` (`cellpose_seg/`)

**Symptom:** `ModuleNotFoundError: No module named 'sklearn'` during validation ARI.
Training itself completed successfully and the model was saved.

**Fix 1:** `pip install scikit-learn` (needed by `compute_local_ari` in `data_utils.py`).

**Fix 2:** Removed `channels=` from `model.eval()` calls in `cellpose_seg/train.py`
and `cellpose_seg/submit.py` — deprecated in Cellpose v4 alongside `train_seg`.

---

### Bug 6 — StarDist `train()` does not accept `callbacks` kwarg (`stardist_seg/train.py`)

**Symptom:** `TypeError: StarDist2D.train() got an unexpected keyword argument 'callbacks'`

**Fix:** Removed `callbacks=callbacks` from `model.train()` call. StarDist's training
loop is fixed Keras and doesn't expose a callbacks hook. Removed `make_wandb_callback`
entirely; wandb only logs final val ARI and summary metrics.

---

### Bug 4 — StarDist `Config2D` import + optional `imgaug` (`stardist_seg/train.py`)

**Fix 1:** `from stardist import Config2D` → `from stardist.models import StarDist2D, Config2D`
(moved in recent stardist versions).

**Fix 2:** `get_augmenter()` wrapped in a try/except so training continues without
augmentation if `imgaug` is not installed, rather than crashing at startup.

---

---

## [2026-04-15] — StarDist Training Complete

StarDist `2D_versatile_fluo` fine-tuned for 50 epochs on 35 training FOVs (DAPI channel).

**Val mean ARI: 0.6584** — beats cellpose run1 (0.6120) on the held-out validation set.

Config: lr=3e-4, patch=256, steps=100, val_fovs=5 (same seed-42 split as cellpose)

Model saved to `stardist_seg/stardist_model/stardist_merfish/`
W&B run: `stardist_dapi_lr3e-04_ep50_patch256` in project `neuro-p3`

**Kaggle public ARI: 0.7640** — new best (previous best: cellpose run1 0.7245, +0.04 improvement).

Assignment rate ~35% vs cellpose's ~30%; StarDist finds slightly more cells per FOV (143/136/120/111 vs 128/130/111/112).

Submission: `stardist_seg/submission_stardist_run1.csv`

---

## [2026-04-15] — Kaggle Submissions

| Run | Config | Kaggle ARI |
|-----|--------|----------:|
| run1 | diam=60, ep=10, cellprob=0.0 | **0.7245** ← best |
| run2 | diam=100, ep=50, cellprob=-1.0 | worse (val 0.39, not submitted) |
| run3 cp-1 | run1 model, cellprob=-1.0 | 0.6232 |
| run3 cp-2 | run1 model, cellprob=-2.0 | 0.5500 |

**Key findings:** diam=60 is the correct cell size; cellprob=0.0 is optimal (lower
values add false-positive assignments and hurt ARI). The ~30% spot assignment rate
is biologically correct, not a segmentation failure.

See [RESULTS.md](RESULTS.md) for full run log and leaderboard.

---

## Notes

- All sbatch scripts use the singularity environment:
  `/scratch/ml8347/neuroinformatics/neuro_overlay.ext3` (read-only)
  `/scratch/ml8347/container_volune/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif`
  `conda activate neuroinformatics`
- W&B project: `neuro-p3`
- Coordinate system verified against `spots_train.csv` (pixel ↔ global µm)
- Test FOVs: A, B, C, D (letter used in filenames);
  Train FOVs: FOV_001 – FOV_040 (3-digit number used in filenames)

# Results — MERFISH Spot-to-Cell Segmentation

Metric: **Adjusted Rand Index (ARI)**, mean across 4 test FOVs (A–D).
Val ARI is computed on 5 held-out training FOVs (seed=42 split).

---

## Leaderboard

| # | Method | Val ARI | Kaggle ARI | Epochs | LR | Diam | cellprob | Notes |
|---|--------|--------:|----------:|-------:|----|-----:|---------:|-------|
| 1 | cellpose_seg | 0.6120 | **0.7245** | 10 | 1e-4 | 60 | 0.0 | cyto2, fine-tuned 35 FOVs ← best |
| 2 | cellpose_seg | 0.3904 | — | 50 | 1e-4 | 100 | -1.0 | diam too large, under-segmented |
| 3 | cellpose_seg (run1 model) | — | 0.6232 | — | — | 60 | -1.0 | cellprob sweep on run1 model |
| 4 | cellpose_seg (run1 model) | — | 0.5500 | — | — | 60 | -2.0 | cellprob too low, too many FP |
| 5 | stardist_seg | 0.6584 | **0.7640** | 50 | 3e-4 | — | — | 2D_versatile_fluo fine-tuned, DAPI only, patch=256 ← new best |

---

## Run Details

### [2026-04-15] cellpose_seg — run 1

**Command:**
```bash
python train.py \
    --epochs 10 \
    --lr 0.0001 \
    --diam 60 \
    --model cyto2 \
    --channel both \
    --val-fovs 5
python submit.py --save-masks
```

**Per-FOV val ARI:**
| FOV | ARI |
|-----|-----|
| FOV_010 | 0.7596 |
| FOV_037 | 0.7781 |
| FOV_011 | 0.5899 |
| FOV_004 | 0.5766 |
| FOV_026 | 0.3558 |
| **Mean** | **0.6120** |

**Test FOV assignment rate:**
| FOV | Spots | Cells | Assigned |
|-----|------:|------:|---------:|
| FOV_A | 50,689 | 128 | 15,814 (31.2%) |
| FOV_B | 61,070 | 130 | 19,651 (32.2%) |
| FOV_C | 58,224 | 111 | 16,632 (28.6%) |
| FOV_D | 54,512 | 112 | 16,119 (29.6%) |

**Kaggle public ARI: 0.7245**

**Checkpoint:** `cellpose_seg/cellpose_merfish/models/cellpose_merfish`
**Submission:** `cellpose_seg/submission.csv`

---

### [2026-04-15] cellpose_seg — run 2 (diam=100, 50 epochs) ← worse

**Kaggle ARI: not submitted** (val ARI 0.3904 → abandoned)
Larger diameter caused under-segmentation: ~80 cells/FOV vs 128 in run 1.

---

### [2026-04-15] cellpose_seg — run 3 (cellprob sweep on run 1 model)

Re-submitting run 1 checkpoint with lower `cellprob_threshold` — no retraining.

| cellprob_thresh | Assigned % | Kaggle ARI |
|----------------:|-----------:|-----------:|
| 0.0 (run 1) | 30.4% | **0.7245** |
| -1.0 | ~40% | 0.6232 |
| -2.0 | ~50% | 0.5500 |

**Conclusion:** lower threshold assigns more spots but they are false positives — ARI
decreases monotonically. The 30% assignment rate in run 1 is correct; the remaining
70% are genuinely extracellular or belong to uncaptured cells. `cellprob=0.0` is optimal.

**Next:** run4 — restore diam=60, increase epochs to 50.

---

### [2026-04-15] stardist_seg — run 1

**Command:**
```bash
python train.py \
    --epochs 50 \
    --lr 3e-4 \
    --patch 256 \
    --steps 100 \
    --channel dapi \
    --val-fovs 5 \
    --wandb
python submit.py --save-masks --output submission_stardist_run1.csv
```

**Val mean ARI: 0.6584** (better than cellpose run1 0.6120)

**Test FOV assignment rate:**
| FOV | Spots | Cells | Assigned |
|-----|------:|------:|---------:|
| FOV_A | 50,689 | 143 | 18,823 (37.1%) |
| FOV_B | 61,070 | 136 | 22,181 (36.3%) |
| FOV_C | 58,224 | 120 | 19,327 (33.2%) |
| FOV_D | 54,512 | 111 | 17,923 (32.9%) |

**Kaggle public ARI: 0.7640** ← new best (cellpose best was 0.7245)

**Checkpoint:** `stardist_seg/stardist_model/stardist_merfish/weights_best.h5`
**Submission:** `stardist_seg/submission_stardist_run1.csv`

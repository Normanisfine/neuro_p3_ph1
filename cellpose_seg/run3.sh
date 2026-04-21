cd /scratch/ml8347/neuro_project3/cellpose_seg

# Run 3: re-submit run 1 model with lower cellprob thresholds (no retraining)
#
# Motivation:
#   - The run 1 model is already trained; only the decision boundary changes
#   - cellprob_thresh controls how confident Cellpose must be to call a pixel a cell
#   - Lower threshold → larger cells → more spots assigned
#   - Quick experiment: find the best threshold before committing to a full retrain

# Try cellprob=-1.0
python submit.py \
    --cellprob-thresh -1.0 \
    --save-masks \
    --output submission_run1_cp-1.csv

# Try cellprob=-2.0  (more aggressive)
python submit.py \
    --cellprob-thresh -2.0 \
    --save-masks \
    --output submission_run1_cp-2.csv

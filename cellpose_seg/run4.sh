cd /scratch/ml8347/neuro_project3/cellpose_seg

# Run 4: restore diam=60 (proven sweet spot) + more epochs + lower cellprob at submit
#
# Lessons from previous runs:
#   - diam=60 (run1): 128 cells/FOV, val ARI=0.6120, Kaggle=0.7245  ← best
#   - diam=100 (run2): 80 cells/FOV, val ARI=0.3904  ← worse (under-segmented)
#   - diam=60 is correct; the larger value over-smoothed cell boundaries
#
# Changes vs run1:
#   - epochs 10 → 50  (still ~8 min; more fine-tuning from the pre-trained weights)
#   - cellprob_thresh 0.0 → -1.0 at submit (expand cell boundaries slightly,
#     may push assignment rate above 30% without hurting ARI)
#   - save model to run4/ so it doesn't overwrite future experiments

python train.py \
    --epochs 50 \
    --lr 0.0001 \
    --diam 60 \
    --model cyto2 \
    --channel both \
    --val-fovs 5

python submit.py \
    --cellprob-thresh -1.0 \
    --save-masks \
    --output submission_run4.csv

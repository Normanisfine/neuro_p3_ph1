cd /scratch/ml8347/neuro_project3/cellpose_seg

# Run 2: larger diameter + more epochs
#
# Motivation:
#   - Run 1 only assigned 30% of spots → cells detected are too small
#   - diam=60px = 6.5 µm; cortical neuron soma are ~10-20 µm = 90-180px
#   - 10 epochs was fast (1.6 min), 50 epochs still ~8 min
#   - cellprob_thresh=-1.0 at submit time → more permissive, assigns more spots
#     (no retraining needed to test this; change only affects inference)

python train.py \
    --epochs 50 \
    --lr 0.0001 \
    --diam 100 \
    --model cyto2 \
    --channel both \
    --val-fovs 5

python submit.py \
    --cellprob-thresh -1.0 \
    --save-masks \
    --output submission_run2.csv

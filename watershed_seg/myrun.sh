cd /scratch/ml8347/neuro_project3/stardist_seg

python train.py \
    --epochs 50 \
    --lr 3e-4 \
    --patch 256 \
    --steps 100 \
    --channel dapi \
    --val-fovs 5 \
    --wandb

python submit.py \
    --output watershed_1.csv \
    --save-masks
#wrong

cd /scratch/ml8347/neuro_project3/watershed_seg

echo '=== Parameter search (random search over 30 configs) ==='
python train.py \
    --trials 30 \
    --val-fovs 5 \
    --channel both \
    --n-workers 8 \
    --wandb

echo ''
echo '=== Inference on test FOVs (best params) ==='
python submit.py \
    --output submission.csv \
    --save-masks
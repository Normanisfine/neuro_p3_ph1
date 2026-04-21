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
        --output stardist_1.csv \
        --save-masks
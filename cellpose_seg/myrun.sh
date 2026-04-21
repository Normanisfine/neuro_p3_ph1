cd /scratch/ml8347/neuro_project3/cellpose_seg

python train.py \
    --epochs 10 \
    --lr 0.0001 \
    --diam 60 \
    --model cyto2 \
    --channel both \
    --val-fovs 5

python submit.py --save-masks

# this one gives 0.
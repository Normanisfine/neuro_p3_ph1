#!/bin/bash
#SBATCH --account=torch_pr_38_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=08:00:00
#SBATCH --job-name=cellpose_seg
#SBATCH --output=/scratch/ml8347/neuro_project3/cellpose_seg/logs/cellpose_%j.out
#SBATCH --error=/scratch/ml8347/neuro_project3/cellpose_seg/logs/cellpose_%j.err

START_TIME=$(date +%s)
echo "=== cellpose_seg started at: $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"
echo ""

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT=neuro-p3

# Ensure log directory exists
mkdir -p /scratch/ml8347/neuro_project3/cellpose_seg/logs

singularity exec --nv \
    --overlay /scratch/ml8347/neuroinformatics/neuro_overlay.ext3:ro \
    /scratch/ml8347/container_volune/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
    source /ext3/env.sh
    conda activate neuroinformatics

    cd /scratch/ml8347/neuro_project3/cellpose_seg

    echo '=== Training (fine-tuning Cellpose cyto2) ==='
    python train.py \
        --epochs 10 \
        --lr 0.0001 \
        --diam 60 \
        --model cyto2 \
        --channel both \
        --val-fovs 5 \
        --wandb

    echo ''
    echo '=== Inference on test FOVs ==='
    python submit.py \
        --output submission.csv \
        --save-masks
"

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))
echo ""
echo "=== Finished at: $(date) ==="
echo "=== Total time: ${ELAPSED} minutes ==="

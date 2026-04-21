#!/bin/bash
#SBATCH --account=torch_pr_38_tandon_advanced
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --time=06:00:00
#SBATCH --job-name=stardist_seg
#SBATCH --output=/scratch/ml8347/neuro_project3/stardist_seg/logs/stardist_%j.out
#SBATCH --error=/scratch/ml8347/neuro_project3/stardist_seg/logs/stardist_%j.err

START_TIME=$(date +%s)
echo "=== stardist_seg started at: $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"
echo ""

export CUDA_VISIBLE_DEVICES=0
export WANDB_PROJECT=neuro-p3

# Ensure log directory exists
mkdir -p /scratch/ml8347/neuro_project3/stardist_seg/logs

singularity exec --nv \
    --overlay /scratch/ml8347/neuroinformatics/neuro_overlay.ext3:ro \
    /scratch/ml8347/container_volune/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
    source /ext3/env.sh
    conda activate neuroinformatics

    cd /scratch/ml8347/neuro_project3/stardist_seg

    echo '=== Training (fine-tuning StarDist 2D_versatile_fluo) ==='
    python train.py \
        --epochs 50 \
        --lr 3e-4 \
        --patch 256 \
        --steps 100 \
        --channel dapi \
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

#!/bin/bash
#SBATCH --account=torch_pr_38_tandon_advanced
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=04:00:00
#SBATCH --job-name=watershed_seg
#SBATCH --output=/scratch/ml8347/neuro_project3/watershed_seg/logs/watershed_%j.out
#SBATCH --error=/scratch/ml8347/neuro_project3/watershed_seg/logs/watershed_%j.err

START_TIME=$(date +%s)
echo "=== watershed_seg started at: $(date) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURM_NODELIST"
echo ""

export WANDB_PROJECT=neuro-p3

# Ensure log directory exists
mkdir -p /scratch/ml8347/neuro_project3/watershed_seg/logs

singularity exec \
    --overlay /scratch/ml8347/neuroinformatics/neuro_overlay.ext3:ro \
    /scratch/ml8347/container_volune/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    /bin/bash -c "
    source /ext3/env.sh
    conda activate neuroinformatics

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
        --output watershed_1.csv \
        --save-masks
"

END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))
echo ""
echo "=== Finished at: $(date) ==="
echo "=== Total time: ${ELAPSED} minutes ==="

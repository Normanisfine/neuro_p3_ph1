"""
Cellpose-based cell segmentation — fine-tuning on MERFISH training data.

Uses the pre-trained cyto2 model as initialisation and fine-tunes on the 40
training FOVs (DAPI + polyT channels) with ground-truth cell boundary masks.

Usage:
    python train.py [--epochs 10] [--lr 0.0001] [--diam 60] [--wandb] [--quick]

Outputs:
    cellpose_merfish/   Cellpose model directory (saved by Cellpose's train API)
    config.json         Training configuration and best validation ARI
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

# Ensure parent directory is on path so data_utils is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_train_fovs, get_two_channel_image, load_cell_mask_for_fov,
    compute_local_ari, COMPETITION_DIR,
)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Fine-tune Cellpose on MERFISH data')
    p.add_argument('--epochs',    type=int,   default=10,     help='Training epochs')
    p.add_argument('--lr',        type=float, default=0.0001, help='Learning rate')
    p.add_argument('--diam',      type=float, default=60.0,   help='Expected cell diameter (px)')
    p.add_argument('--model',     type=str,   default='cyto2',
                   help='Cellpose base model (cyto2, cyto3, nuclei)')
    p.add_argument('--channel',   type=str,   default='both',
                   choices=['dapi', 'polyt', 'both'],
                   help='Image channel(s) to use for segmentation')
    p.add_argument('--val-fovs',  type=int,   default=5,
                   help='Number of training FOVs to hold out for validation')
    p.add_argument('--wandb',     action='store_true', help='Log to Weights & Biases')
    p.add_argument('--quick',     action='store_true',
                   help='Sanity-check mode: 3 train FOVs, 1 val FOV, 2 epochs')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_training_data(fov_ids, channel):
    """
    Load images and GT masks for a list of FOVs.

    Returns
    -------
    images : list of np.ndarray  each (H, W) or (2, H, W) float32
    masks  : list of np.ndarray  each (H, W) int32
    """
    images, masks = [], []
    for fov_id in fov_ids:
        print(f'  Loading {fov_id}...', end=' ')
        t0 = time.time()

        if channel == 'dapi':
            from data_utils import get_dapi_image
            img = get_dapi_image(fov_id)        # (H, W)
        elif channel == 'polyt':
            from data_utils import get_polyt_image
            img = get_polyt_image(fov_id)       # (H, W)
        else:
            img = get_two_channel_image(fov_id)  # (2, H, W): ch0=polyT, ch1=DAPI

        msk = load_cell_mask_for_fov(fov_id)    # (H, W) int32

        images.append(img)
        masks.append(msk)
        print(f'{time.time()-t0:.1f}s  | cells: {int(msk.max())}')

    return images, masks


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(model, val_fovs, channel, diam):
    """
    Run Cellpose inference on validation FOVs and compute mean ARI vs GT.
    """
    import pandas as pd

    ari_scores = []
    for fov_id in val_fovs:
        if channel == 'dapi':
            from data_utils import get_dapi_image
            img = get_dapi_image(fov_id)
        elif channel == 'polyt':
            from data_utils import get_polyt_image
            img = get_polyt_image(fov_id)
        else:
            img = get_two_channel_image(fov_id)

        # channels kwarg deprecated in Cellpose v4; channel layout inferred from array shape
        masks_pred, _, _ = model.eval(
            [img], diameter=diam,
            flow_threshold=0.4, cellprob_threshold=0.0
        )
        pred_mask = masks_pred[0]
        ari = compute_local_ari(pred_mask, fov_id)
        ari_scores.append(ari)
        print(f'    {fov_id}: ARI = {ari:.4f}')

    return float(np.nanmean(ari_scores))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    all_fovs = get_train_fovs()
    random.seed(42)
    random.shuffle(all_fovs)

    if args.quick:
        args.epochs  = 2
        args.val_fovs = 1
        all_fovs = all_fovs[:4]

    val_fovs   = all_fovs[:args.val_fovs]
    train_fovs = all_fovs[args.val_fovs:]
    print(f'Train FOVs: {len(train_fovs)}   Val FOVs: {len(val_fovs)}')

    # -----------------------------------------------------------------------
    # W&B init
    # -----------------------------------------------------------------------
    if args.wandb:
        import wandb
        run_name = (
            f'cellpose_{args.model}_diam{int(args.diam)}'
            f'_lr{args.lr:.0e}_ep{args.epochs}_{args.channel}'
        )
        wandb.init(
            project='neuro-p3',
            name=run_name,
            config=vars(args),
        )

    # -----------------------------------------------------------------------
    # Load training images and masks
    # -----------------------------------------------------------------------
    print('\nLoading training data...')
    train_images, train_masks = load_training_data(train_fovs, args.channel)

    # Cellpose channels: [cytoplasm_channel, nucleus_channel] (1-indexed, 0=grey)
    if args.channel == 'both':
        cp_channels = [1, 2]   # ch1=polyT (cyto), ch2=DAPI (nucleus)
    else:
        cp_channels = [0, 0]   # single-channel greyscale

    # -----------------------------------------------------------------------
    # Load model and train
    # -----------------------------------------------------------------------
    from cellpose import models, train as cp_train

    print(f'\nLoading Cellpose model: {args.model}')
    model = models.CellposeModel(model_type=args.model, gpu=True)

    # Work directory for saving the model
    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cellpose_merfish')
    os.makedirs(model_dir, exist_ok=True)

    print(f'\nFine-tuning for {args.epochs} epoch(s)...')
    t_start = time.time()

    # Cellpose v4 removed the 'channels' kwarg from train_seg.
    # Channel layout is implicit in the image array shape.
    model_path, _, _ = cp_train.train_seg(
        model.net,
        train_data=train_images,
        train_labels=train_masks,
        normalize=True,
        weight_decay=1e-5,
        SGD=True,
        learning_rate=args.lr,
        n_epochs=args.epochs,
        model_name='cellpose_merfish',
        save_path=model_dir,
    )
    print(f'Model saved to: {model_path}')
    t_train = time.time() - t_start

    # -----------------------------------------------------------------------
    # Validation
    # -----------------------------------------------------------------------
    print('\nValidating...')
    val_model = models.CellposeModel(pretrained_model=model_path, gpu=True)
    val_ari   = validate(val_model, val_fovs, args.channel, args.diam)
    print(f'Val mean ARI: {val_ari:.4f}  |  training time: {t_train/60:.1f} min')

    if args.wandb:
        import wandb
        wandb.log({'val/mean_ari': val_ari, 'train_time_min': t_train / 60})
        wandb.summary.update({'val_mean_ari': val_ari})
        wandb.finish()

    # -----------------------------------------------------------------------
    # Save config
    # -----------------------------------------------------------------------
    cfg = {
        'model':       args.model,
        'channel':     args.channel,
        'epochs':      args.epochs,
        'lr':          args.lr,
        'diam':        args.diam,
        'val_fovs':    val_fovs,
        'train_fovs':  train_fovs,
        'val_mean_ari': val_ari,
        'model_path':  str(model_path),
    }
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f'Config saved to {cfg_path}')


if __name__ == '__main__':
    main()

"""
StarDist-based cell segmentation — fine-tuning on MERFISH training data.

Uses the pre-trained 2D_versatile_fluo model as initialisation and fine-tunes
on the 40 training FOVs using DAPI (nuclei) with ground-truth cell masks.

Usage:
    python train.py [--epochs 50] [--lr 3e-4] [--wandb] [--quick]

Outputs:
    stardist_model/   StarDist model directory (weights + thresholds)
    config.json       Training configuration and best validation ARI
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_train_fovs, get_dapi_image, get_polyt_image, get_two_channel_image,
    load_cell_mask_for_fov, compute_local_ari,
)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Fine-tune StarDist on MERFISH data')
    p.add_argument('--epochs',   type=int,   default=50,    help='Training epochs')
    p.add_argument('--lr',       type=float, default=3e-4,  help='Learning rate')
    p.add_argument('--patch',    type=int,   default=256,   help='Training patch size')
    p.add_argument('--steps',    type=int,   default=100,   help='Steps per epoch')
    p.add_argument('--channel',  type=str,   default='dapi',
                   choices=['dapi', 'polyt'],
                   help='Input channel (DAPI for nuclei, polyT for cytoplasm)')
    p.add_argument('--val-fovs', type=int,   default=5,
                   help='Number of training FOVs held out for validation')
    p.add_argument('--wandb',    action='store_true', help='Log to Weights & Biases')
    p.add_argument('--quick',    action='store_true',
                   help='Sanity-check mode: 3 train FOVs, 1 val FOV, 3 epochs')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def normalize_for_stardist(img: np.ndarray) -> np.ndarray:
    """Normalize to [0,1] using StarDist's recommended percentile approach."""
    from csbdeep.utils import normalize as sd_norm
    return sd_norm(img, 1, 99.8, axis=(0, 1)).astype(np.float32)


def load_training_data(fov_ids, channel):
    """
    Load images and GT masks for a list of FOVs.

    Returns
    -------
    X : list of np.ndarray  each (H, W) float32, normalised
    Y : list of np.ndarray  each (H, W) int32
    """
    X, Y = [], []
    for fov_id in fov_ids:
        print(f'  Loading {fov_id}...', end=' ')
        t0 = time.time()

        img = get_dapi_image(fov_id) if channel == 'dapi' else get_polyt_image(fov_id)
        img = normalize_for_stardist(img)

        msk = load_cell_mask_for_fov(fov_id)
        msk = msk.astype(np.int32)

        X.append(img)
        Y.append(msk)
        print(f'{time.time()-t0:.1f}s  | cells: {int(msk.max())}')

    return X, Y


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def get_augmenter():
    """Simple random flips + rotations for StarDist training. Returns None if imgaug not available."""
    try:
        from imgaug import augmenters as iaa
        return iaa.Sequential([
            iaa.Fliplr(0.5),
            iaa.Flipud(0.5),
            iaa.Rot90(k=(0, 1, 2, 3)),
        ])
    except ImportError:
        print('  imgaug not found — training without augmentation.')
        return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(model, val_fovs, channel):
    """
    Run StarDist inference on validation FOVs and compute mean ARI vs GT.
    """
    ari_scores = []
    for fov_id in val_fovs:
        img = get_dapi_image(fov_id) if channel == 'dapi' else get_polyt_image(fov_id)
        img = normalize_for_stardist(img)

        labels, _ = model.predict_instances(img)
        ari = compute_local_ari(labels.astype(np.int32), fov_id)
        ari_scores.append(ari)
        print(f'    {fov_id}: cells={int(labels.max())}  ARI={ari:.4f}')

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
        args.epochs = 3
        args.steps  = 10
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
            f'stardist_{args.channel}_lr{args.lr:.0e}'
            f'_ep{args.epochs}_patch{args.patch}'
        )
        wandb.init(
            project='neuro-p3',
            name=run_name,
            config=vars(args),
        )

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    print('\nLoading training data...')
    X_train, Y_train = load_training_data(train_fovs, args.channel)

    print('\nLoading validation data...')
    X_val, Y_val = load_training_data(val_fovs, args.channel)

    # -----------------------------------------------------------------------
    # Load StarDist model and configure for fine-tuning
    # -----------------------------------------------------------------------
    from stardist.models import StarDist2D, Config2D

    model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stardist_model')
    os.makedirs(model_dir, exist_ok=True)

    print('\nLoading pre-trained StarDist model: 2D_versatile_fluo')
    base_model = StarDist2D.from_pretrained('2D_versatile_fluo')

    # Re-create with same config but custom save directory
    conf = Config2D(
        n_rays=base_model.config.n_rays,
        grid=base_model.config.grid,
        n_channel_in=1,
        use_gpu=False,
        train_learning_rate=args.lr,
        train_patch_size=(args.patch, args.patch),
        train_steps_per_epoch=args.steps,
        train_epochs=args.epochs,
    )
    model = StarDist2D(conf, name='stardist_merfish', basedir=model_dir)

    # Copy pre-trained weights
    model.keras_model.set_weights(base_model.keras_model.get_weights())
    print('Pre-trained weights loaded.')

    # -----------------------------------------------------------------------
    # Train
    # -----------------------------------------------------------------------
    print(f'\nFine-tuning for {args.epochs} epoch(s)...')
    t_start = time.time()

    # StarDist.train() does not accept a callbacks kwarg.
    # wandb per-epoch metrics are not available; only final ARI is logged below.
    model.train(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        augmenter=get_augmenter(),
    )
    t_train = time.time() - t_start
    print(f'Training done in {t_train/60:.1f} min')

    # Optimise thresholds on validation data
    print('\nOptimising thresholds...')
    model.optimize_thresholds(X_val, Y_val)

    # -----------------------------------------------------------------------
    # Validation ARI
    # -----------------------------------------------------------------------
    print('\nValidating...')
    val_ari = validate(model, val_fovs, args.channel)
    print(f'Val mean ARI: {val_ari:.4f}')

    if args.wandb:
        import wandb
        wandb.log({'val/mean_ari': val_ari, 'train_time_min': t_train / 60})
        wandb.summary.update({'val_mean_ari': val_ari})
        wandb.finish()

    # -----------------------------------------------------------------------
    # Save config
    # -----------------------------------------------------------------------
    cfg = {
        'channel':     args.channel,
        'epochs':      args.epochs,
        'lr':          args.lr,
        'patch':       args.patch,
        'steps':       args.steps,
        'val_fovs':    val_fovs,
        'train_fovs':  train_fovs,
        'val_mean_ari': val_ari,
        'model_dir':   model_dir,
    }
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f'Config saved to {cfg_path}')


if __name__ == '__main__':
    main()

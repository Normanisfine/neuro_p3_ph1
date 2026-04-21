"""
Enhanced Watershed segmentation — parameter optimisation on MERFISH training data.

Uses DAPI and polyT channels with a multi-stage pipeline:
    1. Gaussian smoothing to reduce noise
    2. Otsu / adaptive thresholding for foreground detection
    3. Distance transform + local maxima for seed detection
    4. Watershed segmentation
    5. Small-object removal

Parameters are optimised via a grid/random search over the training FOVs,
evaluated by ARI against the ground-truth cell boundary masks.

Usage:
    python train.py [--wandb] [--quick] [--trials 30]

Outputs:
    config.json   Best hyperparameter configuration and val ARI
"""

import argparse
import json
import os
import random
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_train_fovs, get_dapi_image, get_polyt_image,
    load_cell_mask_for_fov, compute_local_ari,
)

warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Optimise watershed parameters on MERFISH data')
    p.add_argument('--trials',      type=int,   default=30,
                   help='Number of random parameter configurations to try')
    p.add_argument('--val-fovs',    type=int,   default=5,
                   help='Number of training FOVs held out for validation')
    p.add_argument('--channel',     type=str,   default='both',
                   choices=['dapi', 'polyt', 'both'],
                   help='Which channel(s) to use')
    p.add_argument('--n-workers',   type=int,   default=4,
                   help='Parallel workers for parameter search')
    p.add_argument('--wandb',       action='store_true', help='Log to W&B')
    p.add_argument('--quick',       action='store_true',
                   help='Sanity mode: 2 val FOVs, 5 trials')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Segmentation pipeline
# ---------------------------------------------------------------------------

def segment_watershed(dapi: np.ndarray, polyt: np.ndarray, params: dict) -> np.ndarray:
    """
    Run the full watershed pipeline on one FOV.

    Parameters
    ----------
    dapi, polyt : (H, W) float32 images, values in [0, 1]
    params : dict with keys:
        sigma_nuclei    float  Gaussian sigma for nucleus detection in DAPI
        sigma_expand    float  Gaussian sigma for cell-body signal (polyT)
        thresh_nuclei   float  Threshold for nucleus foreground (0=Otsu)
        thresh_cell     float  Threshold for cell body foreground (0=Otsu)
        min_dist        int    Minimum distance between cell seeds (px)
        min_size        int    Minimum cell area in pixels to keep
        expand_radius   int    Pixels to expand nucleus masks into cell body

    Returns
    -------
    np.ndarray  (H, W) int32  instance mask
    """
    from scipy import ndimage as ndi
    from skimage.filters import gaussian, threshold_otsu, rank
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    from skimage.morphology import remove_small_objects, disk, binary_dilation

    sigma_n  = params['sigma_nuclei']
    sigma_e  = params['sigma_expand']
    thr_n    = params['thresh_nuclei']
    thr_c    = params['thresh_cell']
    min_dist = int(params['min_dist'])
    min_size = int(params['min_size'])
    expand_r = int(params['expand_radius'])

    # --- 1. Nucleus detection from DAPI ------------------------------------
    dapi_smooth = gaussian(dapi, sigma=sigma_n)

    if thr_n <= 0:
        thr_n = threshold_otsu(dapi_smooth)
    nucleus_fg = dapi_smooth > thr_n

    nucleus_fg = remove_small_objects(nucleus_fg, min_size=max(50, min_size // 4))

    # --- 2. Distance transform for seeds -----------------------------------
    dist   = ndi.distance_transform_edt(nucleus_fg)
    coords = peak_local_max(dist, min_distance=min_dist, footprint=np.ones((3, 3)))
    seeds  = np.zeros(dist.shape, dtype=bool)
    seeds[tuple(coords.T)] = True
    markers, n_seeds = ndi.label(seeds)

    if n_seeds == 0:
        return np.zeros(dapi.shape, dtype=np.int32)

    # --- 3. Cell body foreground from polyT --------------------------------
    if polyt is not None and params.get('use_polyt', True):
        polyt_smooth = gaussian(polyt, sigma=sigma_e)
        if thr_c <= 0:
            thr_c = threshold_otsu(polyt_smooth)
        cell_fg = polyt_smooth > thr_c
    else:
        # Expand nucleus mask as proxy for cell body
        cell_fg = binary_dilation(nucleus_fg, disk(expand_r))

    # Combined foreground: nucleus OR expanded cell body
    fg = nucleus_fg | cell_fg

    # --- 4. Watershed -------------------------------------------------------
    # Invert image so high-intensity regions are "low" (basins)
    gradient = -gaussian(dapi_smooth, sigma=1.0)
    mask_ws  = watershed(gradient, markers, mask=fg, compactness=0.0)

    # --- 5. Post-processing -------------------------------------------------
    mask_clean = remove_small_objects(mask_ws > 0, min_size=min_size)
    mask_final = mask_ws * mask_clean
    # Re-label to contiguous IDs
    _, mask_final = np.unique(mask_final, return_inverse=True)
    mask_final = mask_final.reshape(dapi.shape).astype(np.int32)

    return mask_final


# ---------------------------------------------------------------------------
# Image cache  (load each .dax file once, reuse across all trials)
# ---------------------------------------------------------------------------

def preload_images(fov_ids, channel):
    """
    Read each FOV's .dax file exactly once and cache DAPI / polyT arrays.
    Avoids re-opening 226 MB files on every trial × FOV combination.

    Returns
    -------
    dict  {fov_id: {'dapi': np.ndarray, 'polyt': np.ndarray | None}}
    """
    cache = {}
    for fov_id in fov_ids:
        t0 = time.time()
        print(f'  Pre-loading {fov_id}...', end=' ', flush=True)
        dapi  = get_dapi_image(fov_id)
        polyt = get_polyt_image(fov_id) if channel in ('polyt', 'both') else None
        cache[fov_id] = {'dapi': dapi, 'polyt': polyt}
        print(f'{time.time()-t0:.1f}s')
    return cache


# ---------------------------------------------------------------------------
# Parameter evaluation
# ---------------------------------------------------------------------------

def eval_params(params, fov_ids, channel, image_cache=None):
    """Evaluate a parameter set on a list of FOVs. Returns mean ARI."""
    aris = []
    for fov_id in fov_ids:
        if image_cache is not None:
            dapi  = image_cache[fov_id]['dapi']
            polyt = image_cache[fov_id]['polyt']
        else:
            dapi  = get_dapi_image(fov_id)
            polyt = get_polyt_image(fov_id) if channel in ('polyt', 'both') else None

        try:
            mask = segment_watershed(dapi, polyt, params)
            ari  = compute_local_ari(mask, fov_id)
            aris.append(ari)
        except Exception as e:
            print(f'    ERROR on {fov_id}: {e}')
            aris.append(-1.0)

    return float(np.nanmean(aris))


# ---------------------------------------------------------------------------
# Random search
# ---------------------------------------------------------------------------

def random_params(rng) -> dict:
    """Sample a random parameter configuration."""
    return {
        'sigma_nuclei':  rng.choice([1.0, 1.5, 2.0, 3.0]),
        'sigma_expand':  rng.choice([2.0, 3.0, 5.0, 8.0]),
        'thresh_nuclei': rng.choice([0.0, 0.05, 0.10, 0.15, 0.20]),
        'thresh_cell':   rng.choice([0.0, 0.03, 0.05, 0.08, 0.12]),
        'min_dist':      int(rng.choice([15, 20, 25, 30, 40])),
        'min_size':      int(rng.choice([100, 200, 300, 500])),
        'expand_radius': int(rng.choice([5, 10, 15, 20])),
        'use_polyt':     bool(rng.choice([True, False])),
    }


DEFAULT_PARAMS = {
    'sigma_nuclei':  2.0,
    'sigma_expand':  3.0,
    'thresh_nuclei': 0.0,     # 0 = Otsu
    'thresh_cell':   0.0,
    'min_dist':      25,
    'min_size':      200,
    'expand_radius': 10,
    'use_polyt':     True,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    all_fovs = get_train_fovs()
    random.seed(42)
    random.shuffle(all_fovs)

    if args.quick:
        args.trials   = 5
        args.val_fovs = 2
        all_fovs      = all_fovs[:5]

    val_fovs   = all_fovs[:args.val_fovs]
    train_fovs = all_fovs[args.val_fovs:]
    # Use a subset of train FOVs for fast search
    search_fovs = train_fovs[:min(10, len(train_fovs))]
    print(f'Search FOVs: {len(search_fovs)}   Val FOVs: {len(val_fovs)}')

    # -----------------------------------------------------------------------
    # W&B init
    # -----------------------------------------------------------------------
    if args.wandb:
        import wandb
        wandb.init(
            project='neuro-p3',
            name=f'watershed_{args.channel}_trials{args.trials}',
            config=vars(args),
        )

    # -----------------------------------------------------------------------
    # Pre-load images once (avoids re-reading 226 MB .dax files per trial)
    # -----------------------------------------------------------------------
    print('\nPre-loading search FOV images...')
    search_cache = preload_images(search_fovs, args.channel)
    print(f'Cached {len(search_cache)} FOVs.\n')

    # -----------------------------------------------------------------------
    # Evaluate default params first
    # -----------------------------------------------------------------------
    print('Evaluating default parameters...')
    best_ari    = eval_params(DEFAULT_PARAMS, search_fovs, args.channel, search_cache)
    best_params = dict(DEFAULT_PARAMS)
    print(f'  Default params → ARI = {best_ari:.4f}')

    if args.wandb:
        import wandb
        wandb.log({'trial': 0, 'search/ari': best_ari, 'search/best_ari': best_ari})

    # -----------------------------------------------------------------------
    # Random search
    # -----------------------------------------------------------------------
    rng = np.random.default_rng(seed=42)
    print(f'\nRunning {args.trials} random trials...')

    for trial in range(1, args.trials + 1):
        params = random_params(rng)
        ari    = eval_params(params, search_fovs, args.channel, search_cache)

        improved = ari > best_ari
        if improved:
            best_ari    = ari
            best_params = dict(params)

        mark = ' *** NEW BEST ***' if improved else ''
        print(f'  Trial {trial:3d}/{args.trials}: ARI={ari:.4f}  best={best_ari:.4f}{mark}')
        print(f'    params: {params}')

        if args.wandb:
            import wandb
            wandb.log({
                'trial':          trial,
                'search/ari':     ari,
                'search/best_ari': best_ari,
                **{f'params/{k}': v for k, v in params.items()},
            })

    # -----------------------------------------------------------------------
    # Final validation with best params
    # -----------------------------------------------------------------------
    print('\nPre-loading val FOV images...')
    val_cache = preload_images(val_fovs, args.channel)

    print('Final validation with best parameters...')
    val_ari = eval_params(best_params, val_fovs, args.channel, val_cache)
    print(f'Best params: {best_params}')
    print(f'Val mean ARI: {val_ari:.4f}')

    if args.wandb:
        import wandb
        wandb.log({'val/mean_ari': val_ari})
        wandb.summary.update({'val_mean_ari': val_ari, 'best_params': best_params})
        wandb.finish()

    # -----------------------------------------------------------------------
    # Save config
    # -----------------------------------------------------------------------
    cfg = {
        'channel':     args.channel,
        'trials':      args.trials,
        'best_params': best_params,
        'search_ari':  best_ari,
        'val_mean_ari': val_ari,
        'val_fovs':    val_fovs,
        'train_fovs':  train_fovs,
    }
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f'Config saved to {cfg_path}')


if __name__ == '__main__':
    main()

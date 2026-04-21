"""
Watershed segmentation — inference on test FOVs → submission.csv.

Reads best hyperparameters from config.json (saved by train.py), then runs the
full watershed pipeline on each of the 4 test FOVs.

Usage:
    python submit.py [--output submission.csv]
    python submit.py --default-params          # ignore config, use hard-coded defaults
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_test_fovs, get_dapi_image, get_polyt_image,
    load_test_spots, build_submission,
)


# ---------------------------------------------------------------------------
# Re-use the segmentation function from train.py
# ---------------------------------------------------------------------------

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import segment_watershed, DEFAULT_PARAMS


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Run watershed inference on test FOVs')
    p.add_argument('--config', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'),
                   help='config.json from train.py (contains best_params)')
    p.add_argument('--default-params', action='store_true',
                   help='Use hard-coded default parameters instead of config.json')
    p.add_argument('--output', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submission.csv'),
                   help='Output submission CSV path')
    p.add_argument('--save-masks', action='store_true',
                   help='Save individual FOV masks as .npy files')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Load params
    if args.default_params:
        params  = dict(DEFAULT_PARAMS)
        channel = 'both'
        print('Using default parameters.')
    elif os.path.exists(args.config):
        with open(args.config) as f:
            config = json.load(f)
        params  = config.get('best_params', DEFAULT_PARAMS)
        channel = config.get('channel', 'both')
        print(f'Loaded params from {args.config}')
        print(f'Val ARI from training: {config.get("val_mean_ari", "N/A")}')
    else:
        print(f'config.json not found at {args.config} — using defaults.')
        params  = dict(DEFAULT_PARAMS)
        channel = 'both'

    print(f'Channel: {channel}')
    print(f'Params: {params}')

    # -----------------------------------------------------------------------
    # Segment each test FOV
    # -----------------------------------------------------------------------
    test_fovs = get_test_fovs()
    masks     = {}

    print(f'\nSegmenting {len(test_fovs)} test FOVs...')
    for fov_id in test_fovs:
        t0    = time.time()
        print(f'  {fov_id}...', end=' ', flush=True)

        dapi  = get_dapi_image(fov_id)
        polyt = get_polyt_image(fov_id) if channel in ('polyt', 'both') else None

        mask = segment_watershed(dapi, polyt, params)
        masks[fov_id] = mask

        print(f'{time.time()-t0:.1f}s | cells: {int(mask.max())}')

        if args.save_masks:
            mask_path = os.path.join(
                os.path.dirname(args.output), f'{fov_id}_mask.npy'
            )
            np.save(mask_path, mask)

    # -----------------------------------------------------------------------
    # Build and write submission
    # -----------------------------------------------------------------------
    print('\nBuilding submission...')
    test_spots = load_test_spots()
    submission = build_submission(masks, test_spots)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    submission.to_csv(args.output, index=False)

    n_assigned = (submission['cluster_id'] != 'background').sum()
    print(f'\nSubmission written to {args.output}')
    print(f'  Total spots    : {len(submission):,}')
    print(f'  Assigned spots : {n_assigned:,} ({100*n_assigned/len(submission):.1f}%)')
    print(f'  Unique clusters: {submission["cluster_id"].nunique():,}')


if __name__ == '__main__':
    main()

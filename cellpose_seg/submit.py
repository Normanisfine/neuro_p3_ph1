"""
Cellpose segmentation — inference on test FOVs → submission.csv.

Usage:
    python submit.py [--model-path cellpose_merfish/...] [--diam 60] [--output submission.csv]
    python submit.py --pretrained cyto2 --diam 60          # use original pre-trained model

The script runs Cellpose on each of the 4 test FOVs, generates a 2048×2048
instance mask, and converts spot positions to cell IDs.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_test_fovs, get_two_channel_image, get_dapi_image, get_polyt_image,
    load_test_spots, build_submission, COMPETITION_DIR,
)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Run Cellpose inference on test FOVs')

    model_grp = p.add_mutually_exclusive_group()
    model_grp.add_argument('--model-path', type=str, default=None,
                           help='Path to fine-tuned Cellpose model file')
    model_grp.add_argument('--pretrained', type=str, default=None,
                           help='Use Cellpose pre-trained model (e.g. cyto2, cyto3)')

    p.add_argument('--config', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'),
                   help='Path to config.json saved by train.py')
    p.add_argument('--diam',             type=float, default=None,
                   help='Cell diameter override in pixels (default: from config.json)')
    p.add_argument('--flow-thresh',      type=float, default=0.4,
                   help='Cellpose flow_threshold')
    p.add_argument('--cellprob-thresh',  type=float, default=0.0,
                   help='Cellpose cellprob_threshold')
    p.add_argument('--output', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submission.csv'),
                   help='Output submission CSV path')
    p.add_argument('--save-masks', action='store_true',
                   help='Also save individual FOV masks as .npy files')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(args, config):
    """Load Cellpose model from fine-tuned path or pre-trained name."""
    from cellpose import models

    if args.model_path:
        print(f'Loading fine-tuned model from: {args.model_path}')
        model = models.CellposeModel(pretrained_model=args.model_path, gpu=True)
    elif args.pretrained:
        print(f'Loading pre-trained model: {args.pretrained}')
        model = models.CellposeModel(model_type=args.pretrained, gpu=True)
    else:
        # Try to read model path from config
        model_path = config.get('model_path')
        if model_path and os.path.exists(model_path):
            print(f'Loading model from config: {model_path}')
            model = models.CellposeModel(pretrained_model=model_path, gpu=True)
        else:
            print('No model specified and config.json has no model_path. '
                  'Falling back to pre-trained cyto2.')
            model = models.CellposeModel(model_type='cyto2', gpu=True)

    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def segment_fov(model, fov_id, channel, diam, flow_thresh, cellprob_thresh):
    """
    Run Cellpose on a single FOV and return a (2048, 2048) int32 mask.
    """
    if channel == 'dapi':
        img = get_dapi_image(fov_id)
    elif channel == 'polyt':
        img = get_polyt_image(fov_id)
    else:
        img = get_two_channel_image(fov_id)   # (2, H, W): ch0=polyT, ch1=DAPI

    # channels kwarg deprecated in Cellpose v4; channel layout inferred from array shape
    masks_pred, _, _ = model.eval(
        [img],
        diameter=diam,
        flow_threshold=flow_thresh,
        cellprob_threshold=cellprob_thresh,
    )
    return masks_pred[0].astype(np.int32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    # Load config
    config = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            config = json.load(f)
        print(f'Loaded config from {args.config}')

    channel    = config.get('channel', 'both')
    diam       = args.diam if args.diam is not None else config.get('diam', 60.0)
    flow_thr   = args.flow_thresh
    cellp_thr  = args.cellprob_thresh

    print(f'Channel: {channel} | Diameter: {diam}px | '
          f'flow_thresh: {flow_thr} | cellprob_thresh: {cellp_thr}')

    model = load_model(args, config)

    # -----------------------------------------------------------------------
    # Segment each test FOV
    # -----------------------------------------------------------------------
    test_fovs = get_test_fovs()
    masks     = {}

    print(f'\nSegmenting {len(test_fovs)} test FOVs...')
    for fov_id in test_fovs:
        t0 = time.time()
        print(f'  {fov_id}...', end=' ', flush=True)
        mask = segment_fov(model, fov_id, channel, diam, flow_thr, cellp_thr)
        masks[fov_id] = mask
        print(f'{time.time()-t0:.1f}s | cells detected: {int(mask.max())}')

        if args.save_masks:
            mask_path = os.path.join(
                os.path.dirname(args.output), f'{fov_id}_mask.npy'
            )
            np.save(mask_path, mask)
            print(f'    Mask saved: {mask_path}')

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
    print(f'  Total spots   : {len(submission):,}')
    print(f'  Assigned spots: {n_assigned:,} ({100*n_assigned/len(submission):.1f}%)')
    print(f'  Unique clusters: {submission["cluster_id"].nunique():,}')


if __name__ == '__main__':
    main()

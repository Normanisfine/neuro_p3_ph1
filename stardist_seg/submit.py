"""
StarDist segmentation — inference on test FOVs → submission.csv.

Usage:
    python submit.py [--model-dir stardist_model/stardist_merfish] [--output submission.csv]
    python submit.py --pretrained                  # use pre-trained 2D_versatile_fluo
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
# Arguments
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Run StarDist inference on test FOVs')

    model_grp = p.add_mutually_exclusive_group()
    model_grp.add_argument('--model-dir',  type=str, default=None,
                           help='Path to fine-tuned StarDist model directory')
    model_grp.add_argument('--pretrained', action='store_true',
                           help='Use pre-trained 2D_versatile_fluo model')

    p.add_argument('--config', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.json'),
                   help='config.json from train.py')
    p.add_argument('--prob-thresh',  type=float, default=None,
                   help='StarDist prob_thresh override (default: from model)')
    p.add_argument('--nms-thresh',   type=float, default=None,
                   help='StarDist nms_thresh override (default: from model)')
    p.add_argument('--output', type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'submission.csv'),
                   help='Output submission CSV path')
    p.add_argument('--save-masks', action='store_true',
                   help='Save individual FOV masks as .npy files')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Normalisation (same as train.py)
# ---------------------------------------------------------------------------

def normalize_for_stardist(img: np.ndarray) -> np.ndarray:
    from csbdeep.utils import normalize as sd_norm
    return sd_norm(img, 1, 99.8, axis=(0, 1)).astype(np.float32)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(args, config):
    from stardist.models import StarDist2D

    if args.pretrained:
        print('Loading pre-trained model: 2D_versatile_fluo')
        return StarDist2D.from_pretrained('2D_versatile_fluo')

    if args.model_dir:
        model_dir = args.model_dir
    else:
        model_dir = config.get('model_dir', '')

    if model_dir and os.path.exists(model_dir):
        # train.py stores the StarDist basedir in config.model_dir.
        # The actual model sits one level deeper: basedir/name/config.json.
        # Handle both: if model_dir itself has config.json it IS the model dir;
        # otherwise scan for subdirectories that contain config.json.
        if os.path.exists(os.path.join(model_dir, 'config.json')):
            parent_dir = os.path.dirname(model_dir)
            model_name = os.path.basename(model_dir)
        else:
            subdirs = [d for d in os.listdir(model_dir)
                       if os.path.isdir(os.path.join(model_dir, d))
                       and os.path.exists(os.path.join(model_dir, d, 'config.json'))]
            if not subdirs:
                print('No fine-tuned model found — using pre-trained 2D_versatile_fluo')
                return StarDist2D.from_pretrained('2D_versatile_fluo')
            model_name = subdirs[0]
            parent_dir = model_dir

        print(f'Loading fine-tuned model: {os.path.join(parent_dir, model_name)}')
        return StarDist2D(None, name=model_name, basedir=parent_dir)

    print('No fine-tuned model found — using pre-trained 2D_versatile_fluo')
    return StarDist2D.from_pretrained('2D_versatile_fluo')


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def segment_fov(model, fov_id, channel, prob_thresh=None, nms_thresh=None):
    """Run StarDist on a single FOV and return a (2048, 2048) int32 mask."""
    img = get_dapi_image(fov_id) if channel == 'dapi' else get_polyt_image(fov_id)
    img = normalize_for_stardist(img)

    predict_kwargs = {}
    if prob_thresh is not None:
        predict_kwargs['prob_thresh'] = prob_thresh
    if nms_thresh is not None:
        predict_kwargs['nms_thresh'] = nms_thresh

    labels, _ = model.predict_instances(img, **predict_kwargs)
    return labels.astype(np.int32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    config = {}
    if os.path.exists(args.config):
        with open(args.config) as f:
            config = json.load(f)
        print(f'Loaded config: {args.config}')

    channel = config.get('channel', 'dapi')
    print(f'Channel: {channel} | prob_thresh: {args.prob_thresh} | nms_thresh: {args.nms_thresh}')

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
        mask = segment_fov(model, fov_id, channel, args.prob_thresh, args.nms_thresh)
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

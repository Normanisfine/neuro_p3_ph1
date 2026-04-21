"""
Visualization of StarDist segmentation results.

Generates a figure for each FOV showing:
  - Left:  raw DAPI image (unmasked)
  - Right: DAPI image with predicted cell mask overlaid (masked)

Saves output to stardist_seg/figures/

Usage:
    python visualize.py [--n-train 4] [--cmap tab20]
    cd /scratch/ml8347/neuro_project3/stardist_seg
python visualize.py --n-train 4

"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_utils import (
    get_train_fovs, get_test_fovs, get_dapi_image, load_cell_mask_for_fov,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def label_to_rgb(label_mask, bg_color=(0, 0, 0), alpha_bg=0.0):
    """
    Convert an integer label mask to an RGBA image with random per-cell colours.
    Background (label == 0) is transparent.
    """
    rng = np.random.default_rng(seed=42)
    n_labels = int(label_mask.max())
    # Random hues, full saturation, varied lightness
    hues = rng.uniform(0, 1, size=n_labels + 1)
    sats = rng.uniform(0.55, 0.85, size=n_labels + 1)
    vals = rng.uniform(0.65, 0.95, size=n_labels + 1)

    rgba = np.zeros((*label_mask.shape, 4), dtype=np.float32)
    for lab in range(1, n_labels + 1):
        mask = label_mask == lab
        r, g, b = mcolors.hsv_to_rgb([hues[lab], sats[lab], vals[lab]])
        rgba[mask, 0] = r
        rgba[mask, 1] = g
        rgba[mask, 2] = b
        rgba[mask, 3] = 0.55   # semi-transparent overlay

    return rgba


def blend_overlay(dapi_img, label_mask):
    """
    Blend DAPI (greyscale) with coloured label overlay.
    Returns (H, W, 3) float32.
    """
    grey = np.stack([dapi_img] * 3, axis=-1)   # (H, W, 3)
    rgba = label_to_rgb(label_mask)

    alpha = rgba[..., 3:4]
    rgb   = rgba[..., :3]
    blended = grey * (1 - alpha) + rgb * alpha
    return np.clip(blended, 0, 1).astype(np.float32)


def plot_fov(dapi_img, label_mask, fov_id, n_cells, out_path):
    """Save a side-by-side unmasked / masked figure for one FOV."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=120)
    fig.suptitle(f'{fov_id}  —  {n_cells} cells detected', fontsize=13, y=1.01)

    axes[0].imshow(dapi_img, cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    axes[0].set_title('DAPI (raw)', fontsize=11)
    axes[0].axis('off')

    overlay = blend_overlay(dapi_img, label_mask)
    axes[1].imshow(overlay, interpolation='nearest')
    axes[1].set_title(f'StarDist segmentation  (n={n_cells})', fontsize=11)
    axes[1].axis('off')

    # Draw cell outlines on overlay panel
    from skimage.segmentation import find_boundaries
    boundary = find_boundaries(label_mask, mode='outer')
    bnd_rgba = np.zeros((*boundary.shape, 4), dtype=np.float32)
    bnd_rgba[boundary, :3] = 1.0   # white outlines
    bnd_rgba[boundary,  3] = 0.9
    axes[1].imshow(bnd_rgba, interpolation='nearest')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--n-train', type=int, default=4,
                   help='Number of training FOVs to visualise (random sample)')
    p.add_argument('--seed',    type=int, default=0,
                   help='Random seed for selecting train FOVs')
    return p.parse_args()


def main():
    args = parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(script_dir, 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Training FOVs — load GT masks from data_utils
    # -----------------------------------------------------------------------
    all_train = get_train_fovs()
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(all_train, size=min(args.n_train, len(all_train)), replace=False)
    chosen = sorted(chosen.tolist())

    print(f'Visualising {len(chosen)} training FOVs: {chosen}')
    for fov_id in chosen:
        print(f'  {fov_id} — loading image + GT mask...')
        dapi = get_dapi_image(fov_id)
        mask = load_cell_mask_for_fov(fov_id).astype(np.int32)
        n_cells = int(mask.max())
        out = os.path.join(fig_dir, f'train_{fov_id}.png')
        plot_fov(dapi, mask, f'{fov_id} (train GT)', n_cells, out)

    # -----------------------------------------------------------------------
    # Test FOVs — load predicted masks saved by submit.py
    # -----------------------------------------------------------------------
    test_fovs = get_test_fovs()
    print(f'\nVisualising {len(test_fovs)} test FOVs (predicted masks)...')
    for fov_id in test_fovs:
        mask_path = os.path.join(script_dir, f'{fov_id}_mask.npy')
        if not os.path.exists(mask_path):
            print(f'  {fov_id} — mask not found at {mask_path}, skipping')
            continue

        print(f'  {fov_id} — loading image + predicted mask...')
        dapi = get_dapi_image(fov_id)
        mask = np.load(mask_path).astype(np.int32)
        n_cells = int(mask.max())
        out = os.path.join(fig_dir, f'test_{fov_id}.png')
        plot_fov(dapi, mask, f'{fov_id} (test — predicted)', n_cells, out)

    print(f'\nAll figures saved to {fig_dir}/')


if __name__ == '__main__':
    main()

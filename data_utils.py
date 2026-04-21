"""
Shared data utilities for MERFISH Spot-to-Cell Segmentation (Project 3).

Coordinate system notes:
    MERFISH uses a local (x, y) system where:
        x = column direction (left→right), stored in image_col
        y = row direction (bottom→top), so image_row = IMAGE_SIZE - y
    In global physical space (µm):
        boundaryX / global_y → image_col = (val - fov_y) / pixel_size
        boundaryY / global_x → image_row = IMAGE_SIZE - (val - fov_x) / pixel_size
    fov_x and fov_y from fov_metadata.csv are the bottom-left FOV origin.
"""

import os
import sys
import json

import numpy as np
import pandas as pd
from skimage.draw import polygon as sk_polygon

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
IMAGE_SIZE = 2048
PIXEL_SIZE = 0.109          # µm per pixel
NUM_FRAMES = 27             # frames in the multichannel .dax file
DAPI_FRAMES = [6, 11, 16, 21, 26]    # DAPI z-planes (0-indexed)
POLYT_FRAMES = [5, 10, 15, 20, 25]   # polyT z-planes (0-indexed)

COMPETITION_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'kaggle', 'competition'
)
TRAIN_DIR = os.path.join(COMPETITION_DIR, 'train')
TEST_DIR  = os.path.join(COMPETITION_DIR, 'test')
GT_DIR    = os.path.join(TRAIN_DIR, 'ground_truth')
REF_DIR   = os.path.join(COMPETITION_DIR, 'reference')

TEST_FOVS  = ['FOV_A', 'FOV_B', 'FOV_C', 'FOV_D']
TRAIN_FOVS = [f'FOV_{i:03d}' for i in range(1, 41)]

# ---------------------------------------------------------------------------
# FOV utilities
# ---------------------------------------------------------------------------

def get_train_fovs():
    """Return sorted list of training FOV IDs."""
    return list(TRAIN_FOVS)


def get_test_fovs():
    """Return list of test FOV IDs."""
    return list(TEST_FOVS)


def _fov_letter(fov_id: str) -> str:
    """FOV_A → A, FOV_001 → 001, etc."""
    return fov_id.split('_')[1]


def _multichannel_dax_path(fov_id: str) -> str:
    """Return path to the Epi-750s5... .dax file for a given FOV."""
    letter = _fov_letter(fov_id)
    fname  = f'Epi-750s5-635s5-545s1-473s5-408s5_{letter}.dax'
    if fov_id in TEST_FOVS:
        return os.path.join(TEST_DIR, fov_id, fname)
    return os.path.join(TRAIN_DIR, fov_id, fname)


# ---------------------------------------------------------------------------
# .dax image loading
# ---------------------------------------------------------------------------

def load_dax_image(path: str, height: int = IMAGE_SIZE, width: int = IMAGE_SIZE) -> np.ndarray:
    """
    Load a .dax binary file (16-bit unsigned integers, little-endian).

    Returns
    -------
    np.ndarray  shape (N_frames, H, W), dtype uint16
    """
    raw = np.fromfile(path, dtype='<u2')
    n_frames = len(raw) // (height * width)
    if n_frames == 0:
        raise ValueError(f"File too small for a {height}x{width} frame: {path}")
    return raw[:n_frames * height * width].reshape(n_frames, height, width)


def get_dapi_image(fov_id: str, proj: str = 'max') -> np.ndarray:
    """
    Load and z-project the DAPI channel for a FOV.

    Parameters
    ----------
    fov_id : str   e.g. 'FOV_A' or 'FOV_001'
    proj   : 'max' | 'mean'

    Returns
    -------
    np.ndarray  (2048, 2048) float32, normalised to [0, 1]
    """
    path = _multichannel_dax_path(fov_id)
    stack = load_dax_image(path)           # (27, H, W)
    dapi  = stack[DAPI_FRAMES].astype(np.float32)   # (5, H, W)
    img   = dapi.max(axis=0) if proj == 'max' else dapi.mean(axis=0)
    return _normalize_image(img)


def get_polyt_image(fov_id: str, proj: str = 'max') -> np.ndarray:
    """
    Load and z-project the polyT channel for a FOV.

    Returns
    -------
    np.ndarray  (2048, 2048) float32, normalised to [0, 1]
    """
    path  = _multichannel_dax_path(fov_id)
    stack = load_dax_image(path)
    polyt = stack[POLYT_FRAMES].astype(np.float32)
    img   = polyt.max(axis=0) if proj == 'max' else polyt.mean(axis=0)
    return _normalize_image(img)


def _normalize_image(img: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.9) -> np.ndarray:
    """Percentile-clip and scale an image to [0, 1] float32."""
    lo, hi = np.percentile(img, [low_pct, high_pct])
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def get_two_channel_image(fov_id: str) -> np.ndarray:
    """
    Return a (2, H, W) float32 array: channel 0 = polyT, channel 1 = DAPI.
    This is the format expected by Cellpose (cyto + nucleus).
    """
    polyt = get_polyt_image(fov_id)
    dapi  = get_dapi_image(fov_id)
    return np.stack([polyt, dapi], axis=0)   # (2, H, W)


# ---------------------------------------------------------------------------
# FOV coordinate transform  (global µm ↔ pixel)
# ---------------------------------------------------------------------------

def _load_fov_metadata() -> pd.DataFrame:
    """Load fov_metadata.csv with fov, fov_x, fov_y, pixel_size columns."""
    path = os.path.join(REF_DIR, 'fov_metadata.csv')
    return pd.read_csv(path).set_index('fov')


_FOV_META_CACHE = None

def get_fov_origin(fov_id: str):
    """
    Return (fov_x, fov_y) — the bottom-left origin of the FOV in global µm.

    Transformation:
        image_col = (global_y - fov_y) / PIXEL_SIZE
        image_row = IMAGE_SIZE - (global_x - fov_x) / PIXEL_SIZE
    """
    global _FOV_META_CACHE
    if _FOV_META_CACHE is None:
        _FOV_META_CACHE = _load_fov_metadata()

    if fov_id not in _FOV_META_CACHE.index:
        raise ValueError(
            f"FOV '{fov_id}' not found in fov_metadata.csv. "
            f"Available: {list(_FOV_META_CACHE.index[:5])} ..."
        )
    row = _FOV_META_CACHE.loc[fov_id]
    return float(row['fov_x']), float(row['fov_y'])


def global_to_pixel(gx: float, gy: float, fov_x: float, fov_y: float):
    """
    Convert global physical coordinates (µm) to image pixel (row, col).

    Parameters
    ----------
    gx : global_x — corresponds to image_row direction
    gy : global_y — corresponds to image_col direction
    """
    col = (gy - fov_y) / PIXEL_SIZE
    row = IMAGE_SIZE - (gx - fov_x) / PIXEL_SIZE
    return row, col


def boundary_xy_to_pixels(bx_vals: np.ndarray, by_vals: np.ndarray,
                            fov_x: float, fov_y: float):
    """
    Convert cell boundary polygon vertices from global µm to pixel coordinates.

    In cell_boundaries_train.csv convention (confirmed empirically):
        boundaryX = global_x  →  image_row = IMAGE_SIZE - (bX - fov_x) / PIXEL_SIZE
        boundaryY = global_y  →  image_col = (bY - fov_y) / PIXEL_SIZE

    Returns
    -------
    rows, cols : np.ndarray  (N,) float arrays
    """
    rows = IMAGE_SIZE - (bx_vals - fov_x) / PIXEL_SIZE
    cols = (by_vals - fov_y) / PIXEL_SIZE
    return rows, cols


# ---------------------------------------------------------------------------
# Ground truth mask creation
# ---------------------------------------------------------------------------

def _parse_boundary_coords(s: str) -> np.ndarray:
    """Parse a comma-separated string of floats into a numpy array."""
    return np.fromstring(str(s), sep=',', dtype=np.float64)


def _load_h5ad_cell_info():
    """
    Return a DataFrame with columns: cell_id, fov, center_x, center_y.
    Reads counts_train.h5ad without requiring anndata.
    """
    import h5py
    path = os.path.join(GT_DIR, 'counts_train.h5ad')
    with h5py.File(path, 'r') as f:
        cell_ids   = [x.decode() for x in f['obs/_index'][:]]
        fov_cats   = [x.decode() for x in f['obs/fov/categories'][:]]
        fov_codes  = f['obs/fov/codes'][:]
        center_x   = f['obs/center_x'][:]
        center_y   = f['obs/center_y'][:]

    fovs = [fov_cats[c] for c in fov_codes]
    return pd.DataFrame({
        'cell_id':  cell_ids,
        'fov':      fovs,
        'center_x': center_x,   # global_x (row direction)
        'center_y': center_y,   # global_y (col direction)
    }).set_index('cell_id')


_CELL_INFO_CACHE = None
_BOUNDARIES_CACHE = None

def _get_cell_info():
    global _CELL_INFO_CACHE
    if _CELL_INFO_CACHE is None:
        _CELL_INFO_CACHE = _load_h5ad_cell_info()
    return _CELL_INFO_CACHE


def _get_boundaries():
    global _BOUNDARIES_CACHE
    if _BOUNDARIES_CACHE is None:
        path = os.path.join(GT_DIR, 'cell_boundaries_train.csv')
        df = pd.read_csv(path)
        df = df.rename(columns={'Unnamed: 0': 'cell_id'})
        df['cell_id'] = df['cell_id'].astype(str)
        _BOUNDARIES_CACHE = df.set_index('cell_id')
    return _BOUNDARIES_CACHE


def load_cell_mask_for_fov(fov_id: str, z_level: int = 2) -> np.ndarray:
    """
    Create a (2048, 2048) int32 instance segmentation mask for a training FOV.

    0 = background; >0 = cell instance index (1-based).

    FOV membership is determined by checking whether the boundary centroid
    falls within the FOV's spatial bounds — this avoids the h5ad cell-ID
    mismatch (h5ad uses 39-char UUIDs, boundaries use 36-char UUIDs).

    Parameters
    ----------
    fov_id  : e.g. 'FOV_001'
    z_level : which z-plane boundary to use (0–4).  Default=2 (middle plane).

    Returns
    -------
    np.ndarray  (2048, 2048) int32
    """
    boundaries = _get_boundaries()
    fov_x, fov_y = get_fov_origin(fov_id)

    # FOV spatial extent in global µm
    # boundaryX = global_x  →  must be in [fov_x, fov_x + IMAGE_SIZE * PIXEL_SIZE]
    # boundaryY = global_y  →  must be in [fov_y, fov_y + IMAGE_SIZE * PIXEL_SIZE]
    fov_x_max = fov_x + IMAGE_SIZE * PIXEL_SIZE
    fov_y_max = fov_y + IMAGE_SIZE * PIXEL_SIZE

    bx_col = f'boundaryX_z{z_level}'
    by_col = f'boundaryY_z{z_level}'

    mask    = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.int32)
    cell_idx = 0
    n_total  = 0

    for _, brow in boundaries.iterrows():
        try:
            bx = _parse_boundary_coords(brow[bx_col])   # global_x
            by = _parse_boundary_coords(brow[by_col])   # global_y
        except Exception:
            continue

        if len(bx) < 3 or len(by) < 3:
            continue

        # Check if cell centroid is within this FOV's bounds
        cx = float(bx.mean())   # global_x
        cy = float(by.mean())   # global_y

        if not (fov_x <= cx <= fov_x_max and fov_y <= cy <= fov_y_max):
            continue

        n_total += 1
        rows, cols = boundary_xy_to_pixels(bx, by, fov_x, fov_y)

        in_bounds = (rows >= 0) & (rows < IMAGE_SIZE) & (cols >= 0) & (cols < IMAGE_SIZE)
        if in_bounds.sum() < 3:
            continue

        try:
            rr, cc = sk_polygon(rows, cols, shape=(IMAGE_SIZE, IMAGE_SIZE))
            cell_idx += 1
            mask[rr, cc] = cell_idx
        except Exception:
            continue

    print(f"  {fov_id}: drew {cell_idx}/{n_total} cells in FOV")
    return mask


# ---------------------------------------------------------------------------
# Spot and submission utilities
# ---------------------------------------------------------------------------

def load_test_spots(competition_dir: str = COMPETITION_DIR) -> pd.DataFrame:
    """Load test_spots.csv."""
    path = os.path.join(competition_dir, 'test_spots.csv')
    return pd.read_csv(path)


def build_submission(masks: dict, test_spots: pd.DataFrame) -> pd.DataFrame:
    """
    Build submission.csv from FOV masks and test_spots DataFrame.

    Parameters
    ----------
    masks      : dict  {'FOV_A': np.ndarray(2048,2048), ...}
    test_spots : pd.DataFrame  with columns spot_id, fov, image_row, image_col

    Returns
    -------
    pd.DataFrame  columns: spot_id, fov, cluster_id
    """
    parts = []
    for fov, mask in masks.items():
        fov_spots = test_spots[test_spots['fov'] == fov].copy()
        if fov_spots.empty:
            continue
        rows = fov_spots['image_row'].values
        cols = fov_spots['image_col'].values
        valid = (rows >= 0) & (rows < IMAGE_SIZE) & (cols >= 0) & (cols < IMAGE_SIZE)

        cluster_ids = np.full(len(fov_spots), 'background', dtype=object)
        mask_vals   = np.zeros(len(fov_spots), dtype=int)
        mask_vals[valid] = mask[rows[valid], cols[valid]]

        assigned = mask_vals > 0
        cluster_ids[assigned] = np.array(
            [f'{fov}_cell_{v}' for v in mask_vals[assigned]]
        )

        n_assigned = assigned.sum()
        n_cells    = int(mask.max())
        print(f"  {fov}: {len(fov_spots):,} spots | {n_cells} cells | "
              f"{n_assigned:,} assigned ({100 * n_assigned / len(fov_spots):.1f}%)")

        parts.append(pd.DataFrame({
            'spot_id':    fov_spots['spot_id'].values,
            'fov':        fov,
            'cluster_id': cluster_ids,
        }))

    combined = pd.concat(parts, ignore_index=True)
    submission = (
        test_spots[['spot_id', 'fov']]
        .merge(combined[['spot_id', 'cluster_id']], on='spot_id', how='left')
    )
    submission['cluster_id'] = submission['cluster_id'].fillna('background')
    return submission[['spot_id', 'fov', 'cluster_id']]


# ---------------------------------------------------------------------------
# Local evaluation
# ---------------------------------------------------------------------------

def compute_local_ari(mask: np.ndarray, fov_id: str,
                       train_spots: pd.DataFrame = None) -> float:
    """
    Estimate ARI on training spots for a given FOV mask vs ground truth.

    Uses spots_train.csv spot positions and cell_boundaries GT masks to
    create a pseudo-ground-truth assignment for comparison.
    Useful for evaluating segmentation quality during development.

    Returns float ARI, or NaN if insufficient data.
    """
    from sklearn.metrics import adjusted_rand_score

    if train_spots is None:
        path = os.path.join(GT_DIR, 'spots_train.csv')
        train_spots = pd.read_csv(path)

    fov_spots = train_spots[train_spots['fov'] == fov_id].copy()
    if fov_spots.empty:
        return float('nan')

    # Ground truth: assign spots using a freshly computed GT mask
    gt_mask = load_cell_mask_for_fov(fov_id)

    rows = fov_spots['image_row'].values
    cols = fov_spots['image_col'].values
    valid = (rows >= 0) & (rows < IMAGE_SIZE) & (cols >= 0) & (cols < IMAGE_SIZE)

    gt_labels   = np.zeros(len(fov_spots), dtype=int)
    pred_labels = np.zeros(len(fov_spots), dtype=int)
    gt_labels[valid]   = gt_mask[rows[valid], cols[valid]]
    pred_labels[valid] = mask[rows[valid], cols[valid]]

    return float(adjusted_rand_score(gt_labels.astype(str), pred_labels.astype(str)))

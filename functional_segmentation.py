"""
Functional segmentation of bipolar cell axon terminals from two-photon
iGluSnFR recordings.

Terminals are not resolvable in the mean image at this resolution, so regions
of interest are grown from their light responses rather than their morphology:
a seed pixel is chosen, and neighbouring pixels join the ROI when their
response time course correlates with the seed above a threshold AND they fall
within a radius set by the physical size of a bipolar cell terminal.

Port of the original MATLAB pipeline (Chirp_script_functionalsegment.m).

Algorithm
---------
1.  Temporal standard deviation per pixel -> responsive pixels stand out.
2.  Candidate seeds = the N pixels with the highest temporal SD, excluding a
    border so that every seed has a complete neighbourhood.
3.  Greedy non-maximum suppression: walking the candidates from highest SD
    down, a candidate becomes a seed only if it is at least MIN_SEED_SEPARATION
    pixels from every seed already accepted.
4.  Each trace is Savitzky-Golay smoothed once, up front.
5.  Around each seed, pixels within ROI_RADIUS whose smoothed trace correlates
    with the seed above CORR_THRESHOLD are assigned to that ROI.

The radius in step 5 and the separation in step 3 are where the biology enters:
without them, correlation alone merges neighbouring terminals of the same type,
because those terminals are co-active by construction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

# --------------------------------------------------------------------------
# Parameters (originals from the MATLAB script)
# --------------------------------------------------------------------------
N_CANDIDATE_PIXELS = 5000   # Number_max_pixels: how many high-SD pixels to consider
ROI_RADIUS_PX = 5           # dist_TH: max distance from seed to an ROI pixel
CORR_THRESHOLD = 0.4        # corr_TH: min correlation with the seed trace
SAVGOL_WINDOW = 13          # framelen
SAVGOL_ORDER = 5            # order

# Seeds must be this far apart, so two seeds cannot sit inside one terminal.
MIN_SEED_SEPARATION_PX = 2 * ROI_RADIUS_PX - 1


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_movie(path: str | Path, var_name: str = "medianfilter_I") -> np.ndarray:
    """Load a MATLAB movie as (height, width, time), float32.

    Handles both the classic .mat format and v7.3 (which is HDF5 and comes
    back with its axes reversed).
    """
    path = Path(path)

    try:
        from scipy.io import loadmat

        contents = loadmat(path, variable_names=[var_name])
        movie = contents[var_name]
    except (NotImplementedError, ValueError, KeyError):
        import h5py

        with h5py.File(path, "r") as handle:
            if var_name not in handle:
                raise KeyError(
                    f"{var_name!r} not in file. Found: {list(handle.keys())}"
                )
            # v7.3 stores arrays transposed relative to MATLAB
            movie = np.array(handle[var_name]).T

    if movie.ndim != 3:
        raise ValueError(f"expected a 3-D movie, got shape {movie.shape}")

    return np.ascontiguousarray(movie, dtype=np.float32)


# --------------------------------------------------------------------------
# Step 1-3: seeds
# --------------------------------------------------------------------------
def find_seeds(
    movie: np.ndarray,
    n_candidates: int = N_CANDIDATE_PIXELS,
    min_separation: int = MIN_SEED_SEPARATION_PX,
    border: int = ROI_RADIUS_PX,
) -> np.ndarray:
    """Return seed coordinates as an (n_seeds, 2) array of (row, col).

    Candidates are ranked by temporal standard deviation; a candidate is kept
    only if it is at least `min_separation` pixels from every seed already
    accepted (greedy non-maximum suppression).
    """
    height, width, _ = movie.shape
    pixel_sd = movie.std(axis=2)

    # Exclude a border so every seed has a full neighbourhood.
    interior = pixel_sd[border : height - border, border : width - border]
    n_candidates = min(n_candidates, interior.size)

    flat_rank = np.argsort(interior, axis=None)[::-1][:n_candidates]
    rows, cols = np.unravel_index(flat_rank, interior.shape)
    candidates = np.column_stack([rows + border, cols + border])

    seeds: list[np.ndarray] = []
    min_sep_sq = float(min_separation) ** 2
    for candidate in candidates:
        if seeds:
            gaps = np.asarray(seeds) - candidate
            if (np.einsum("ij,ij->i", gaps, gaps) <= min_sep_sq).any():
                continue
        seeds.append(candidate)

    return np.asarray(seeds, dtype=int).reshape(-1, 2)


# --------------------------------------------------------------------------
# Step 4-5: grow ROIs
# --------------------------------------------------------------------------
def smooth_traces(movie: np.ndarray) -> np.ndarray:
    """Savitzky-Golay filter every pixel's time course, once."""
    return savgol_filter(
        movie, window_length=SAVGOL_WINDOW, polyorder=SAVGOL_ORDER, axis=2
    ).astype(np.float32)


def grow_rois(
    smoothed: np.ndarray,
    seeds: np.ndarray,
    radius: int = ROI_RADIUS_PX,
    corr_threshold: float = CORR_THRESHOLD,
) -> np.ndarray:
    """Grow one ROI per seed. Returns a label image, 0 = background.

    A pixel joins seed k's ROI when it lies within `radius` of the seed and its
    smoothed trace correlates with the seed's above `corr_threshold`. Where two
    ROIs claim the same pixel the later seed wins, matching the original.
    """
    height, width, _ = smoothed.shape
    labels = np.zeros((height, width), dtype=np.int32)

    offsets = np.arange(-radius, radius + 1)
    within_radius = (offsets[:, None] ** 2 + offsets[None, :] ** 2) <= radius**2

    for index, (row, col) in enumerate(seeds, start=1):
        window = smoothed[
            row - radius : row + radius + 1, col - radius : col + radius + 1, :
        ]
        seed_trace = smoothed[row, col, :]

        window_centred = window - window.mean(axis=2, keepdims=True)
        seed_centred = seed_trace - seed_trace.mean()

        numerator = window_centred @ seed_centred
        denominator = np.sqrt(
            np.einsum("ijt,ijt->ij", window_centred, window_centred)
            * (seed_centred @ seed_centred)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = np.where(denominator > 0, numerator / denominator, 0.0)

        belongs = within_radius & (correlation > corr_threshold)
        labels[
            row - radius : row + radius + 1, col - radius : col + radius + 1
        ][belongs] = index

    return labels


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------
def roi_traces(movie: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Mean raw time course of each ROI, as (n_rois, n_frames)."""
    n_rois = int(labels.max())
    traces = np.zeros((n_rois, movie.shape[2]), dtype=np.float32)
    for index in range(1, n_rois + 1):
        mask = labels == index
        if mask.any():
            traces[index - 1] = movie[mask].mean(axis=0)
    return traces


def segment(
    movie: np.ndarray,
    radius: int = ROI_RADIUS_PX,
    corr_threshold: float = CORR_THRESHOLD,
    min_separation: int | None = None,
    n_candidates: int = N_CANDIDATE_PIXELS,
) -> dict:
    """Run the whole pipeline and return labels, seeds and per-ROI traces."""
    if min_separation is None:
        min_separation = 2 * radius - 1

    seeds = find_seeds(
        movie,
        n_candidates=n_candidates,
        min_separation=min_separation,
        border=radius,
    )
    smoothed = smooth_traces(movie)
    labels = grow_rois(smoothed, seeds, radius=radius, corr_threshold=corr_threshold)

    sizes = np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)[1:]
    return {
        "seeds": seeds,
        "labels": labels,
        "traces": roi_traces(movie, labels),
        "n_rois": int((sizes > 0).sum()),
        "roi_sizes_px": sizes,
    }


# --------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat_file", help="path to the .mat recording")
    parser.add_argument("--var", default="medianfilter_I", help="variable name")
    parser.add_argument("--radius", type=int, default=ROI_RADIUS_PX)
    parser.add_argument("--corr", type=float, default=CORR_THRESHOLD)
    parser.add_argument("--out", default="funseg_result.npz")
    parser.add_argument("--png", default="funseg_result.png")
    args = parser.parse_args()

    movie = load_movie(args.mat_file, args.var)
    print(f"movie {movie.shape}  {movie.dtype}  "
          f"range {movie.min():.1f}-{movie.max():.1f}")

    result = segment(movie, radius=args.radius, corr_threshold=args.corr)

    sizes = result["roi_sizes_px"]
    sizes = sizes[sizes > 0]
    print(f"seeds      {len(result['seeds'])}")
    print(f"ROIs       {result['n_rois']}")
    print(f"ROI area   median {np.median(sizes):.0f} px  "
          f"range {sizes.min()}-{sizes.max()} px")

    np.savez_compressed(
        args.out,
        labels=result["labels"],
        seeds=result["seeds"],
        traces=result["traces"],
        pixel_sd=movie.std(axis=2),
    )
    print(f"saved {args.out}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = result["labels"]
        shuffled = np.zeros(int(labels.max()) + 1)
        rng = np.random.default_rng(0)
        shuffled[1:] = rng.permutation(int(labels.max())) + 1
        painted = np.ma.masked_where(labels == 0, shuffled[labels])

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        axes[0].imshow(movie.std(axis=2), cmap="gray")
        axes[0].set_title("temporal SD")
        axes[1].imshow(movie.std(axis=2), cmap="gray")
        axes[1].imshow(painted, cmap="tab20", alpha=0.75, interpolation="nearest")
        axes[1].set_title(f"{result['n_rois']} ROIs")
        if len(result["traces"]):
            axes[2].plot(result["traces"][0], lw=0.6)
            axes[2].set_title("ROI 1 trace")
        for ax in axes[:2]:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(args.png, dpi=130)
        print(f"saved {args.png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()

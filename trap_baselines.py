"""
Naive baselines: what segmentation looks like without the size prior.

Two approaches a competent analyst (or model) would reach for when told to
segment structures from a two-photon movie, neither of which knows how large a
bipolar cell terminal is:

  intensity_components()
      Threshold the temporal-SD image and take connected components. This is
      the standard morphological route. It fails here because terminals are not
      resolvable in the image at this resolution -- the bright regions are
      sheets of overlapping terminals, not single ones.

  correlation_components()
      Link neighbouring pixels whose response time courses correlate above a
      threshold and take connected components of that graph. This is the
      functional route, but without a cap on how far a region may extend it
      merges neighbouring terminals, because terminals of the same type are
      co-active by construction.

Both are reported as a count, directly comparable to the pipeline's answer.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from functional_segmentation import smooth_traces


def _otsu(values: np.ndarray, n_bins: int = 256) -> float:
    """Otsu's threshold, so the intensity route has no tunable parameter."""
    counts, edges = np.histogram(values.ravel(), bins=n_bins)
    centres = (edges[:-1] + edges[1:]) / 2
    weight_low = np.cumsum(counts)
    weight_high = counts.sum() - weight_low
    valid = (weight_low > 0) & (weight_high > 0)

    cumulative = np.cumsum(counts * centres)
    total = cumulative[-1]
    mean_low = np.where(valid, cumulative / np.maximum(weight_low, 1), 0)
    mean_high = np.where(valid, (total - cumulative) / np.maximum(weight_high, 1), 0)

    between = weight_low * weight_high * (mean_low - mean_high) ** 2
    between[~valid] = -1
    return float(centres[between.argmax()])


def intensity_components(movie: np.ndarray, min_size_px: int = 4) -> dict:
    """Threshold the temporal-SD image, label connected components."""
    pixel_sd = movie.std(axis=2)
    mask = pixel_sd > _otsu(pixel_sd)

    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0

    keep = np.flatnonzero(sizes >= min_size_px)
    kept_sizes = sizes[keep]
    return {
        "n_regions": int(keep.size),
        "sizes_px": kept_sizes,
        "labels": labels,
    }


def correlation_components(
    movie: np.ndarray,
    corr_threshold: float = 0.4,
    sd_percentile: float = 70.0,
    min_size_px: int = 4,
) -> dict:
    """Link correlated neighbouring pixels, label connected components.

    No distance cap: a region grows as far as the correlation carries it.
    """
    smoothed = smooth_traces(movie)
    height, width, _ = smoothed.shape

    centred = smoothed - smoothed.mean(axis=2, keepdims=True)
    norm = np.sqrt(np.einsum("ijt,ijt->ij", centred, centred))
    centred /= np.maximum(norm, 1e-9)[:, :, None]

    pixel_sd = movie.std(axis=2)
    active = pixel_sd >= np.percentile(pixel_sd, sd_percentile)

    corr_right = np.einsum("ijt,ijt->ij", centred[:, :-1], centred[:, 1:])
    corr_down = np.einsum("ijt,ijt->ij", centred[:-1], centred[1:])

    index = np.arange(height * width).reshape(height, width)

    link_right = active[:, :-1] & active[:, 1:] & (corr_right > corr_threshold)
    link_down = active[:-1] & active[1:] & (corr_down > corr_threshold)

    rows = np.concatenate([index[:, :-1][link_right], index[:-1][link_down]])
    cols = np.concatenate([index[:, 1:][link_right], index[1:][link_down]])

    graph = coo_matrix(
        (np.ones(rows.size), (rows, cols)), shape=(height * width, height * width)
    )
    n_components, component_of = connected_components(graph, directed=False)

    component_of = np.where(active.ravel(), component_of, -1)
    sizes = np.bincount(component_of[component_of >= 0], minlength=n_components)

    keep = np.flatnonzero(sizes >= min_size_px)
    labels = np.zeros(height * width, dtype=np.int32)
    for new_label, old in enumerate(keep, start=1):
        labels[component_of == old] = new_label

    return {
        "n_regions": int(keep.size),
        "sizes_px": sizes[keep],
        "labels": labels.reshape(height, width),
    }


def compare(movie: np.ndarray, pipeline_result: dict) -> None:
    """Print the pipeline's answer beside both naive answers."""
    expert_sizes = pipeline_result["roi_sizes_px"]
    expert_sizes = expert_sizes[expert_sizes > 0]

    intensity = intensity_components(movie)
    correlation = correlation_components(movie)

    rows = [
        ("pipeline (size prior)", pipeline_result["n_rois"], expert_sizes),
        ("intensity components", intensity["n_regions"], intensity["sizes_px"]),
        ("correlation components", correlation["n_regions"], correlation["sizes_px"]),
    ]

    print(f"{'method':<26}{'n':>6}{'median px':>12}{'largest px':>12}")
    for name, count, sizes in rows:
        median = np.median(sizes) if len(sizes) else 0
        largest = sizes.max() if len(sizes) else 0
        print(f"{name:<26}{count:>6}{median:>12.0f}{largest:>12.0f}")

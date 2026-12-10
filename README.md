# Functional segmentation of bipolar cell axon terminals

Two-photon iGluSnFR recordings of the mouse inner plexiform layer resolve
glutamate release from individual bipolar cell axon terminals — but the
terminals are not resolvable in the mean image at this resolution. The image
shows overlapping sheets of fluorescence rather than discrete objects. This
pipeline segments them from their light responses instead.

![example](segmentation_example.png)

Left: temporal standard deviation of the recording. Middle: the 61 terminals
recovered by the pipeline. Right: the glutamate response of one terminal to a
chirp stimulus.

## Method

1. Temporal standard deviation per pixel; responsive pixels stand out.
2. Candidate seeds are the 5000 highest-SD pixels, excluding a border so every
   seed has a complete neighbourhood.
3. Greedy non-maximum suppression: walking candidates from highest SD down, a
   candidate becomes a seed only if it is at least 9 px from every seed already
   accepted.
4. Each pixel's time course is Savitzky-Golay smoothed (window 13, order 5).
5. Pixels within 5 px of a seed whose smoothed trace correlates with it above
   0.4 join that seed's ROI.

### Where the biology enters

Bipolar cell terminals are 0.75–4 µm across. At 0.4 µm/pixel that is 2–10
pixels, which sets both the 5 px ROI radius and the 9 px seed separation.

The size constraint is not a convenience. Neighbouring terminals of the same
type are co-active by construction, so correlation alone does not separate
them — a region keeps growing until something stops it. On the example field,
removing the size constraint and taking connected components of the
neighbour-correlation graph yields 17 regions instead of 61, the largest
covering 24% of the field.

## Data

`retina_ipl_chirp.mat`, attached to the
[v1.0 release](https://github.com/cilin6268/retina-terminal-segmentation/releases/tag/v1.0).

One motion-corrected, median-filtered scan field:

| | |
|---|---|
| Array | 94 × 94 × 4323 (height × width × frames) |
| Variable | `medianfilter_I` |
| Pixel size | 0.4 µm (field 37.6 × 37.6 µm) |
| Stimulus | chirp, 3 repeats |
| Preparation | ex vivo mouse retina, inner plexiform layer, AAV-iGluSnFR |

## Usage

```bash
python functional_segmentation.py retina_ipl_chirp.mat
```

Prints the terminal count and ROI size distribution, writes `funseg_result.npz`
(labels, seeds, per-ROI traces) and a three-panel figure.

Or from Python:

```python
from functional_segmentation import load_movie, segment

movie = load_movie("retina_ipl_chirp.mat")
result = segment(movie)
print(result["n_rois"])          # 61
```

`trap_baselines.py` runs two size-prior-free alternatives — Otsu threshold on
the SD image, and connected components of the neighbour-correlation graph —
for comparison:

```python
from trap_baselines import compare
compare(movie, result)
```

## Files

| | |
|---|---|
| `functional_segmentation.py` | the pipeline |
| `trap_baselines.py` | segmentation without the size prior, for comparison |
| `Chirp_script_functionalsegment.m` | the original MATLAB implementation |

Requires numpy, scipy, and matplotlib for the figure.

## Provenance

The pipeline in this repository is my own, written to quantify bipolar cell
axon terminals in two-photon glutamate recordings. `Chirp_script_functionalsegment.m`
is the original MATLAB implementation; `functional_segmentation.py` is a port
of it. The example recording is one scan field from the study below, shared
with the lab's permission.

Soto, F., Lin, C.-I., Jo, A., Chou, S.-Y., Harding, E. G., Ruzycki, P. A.,
Seabold, G. K., Petralia, R. S. & Kerschensteiner, D.
Molecular mechanism establishing the OFF pathway in vision.
*Nature Communications* **16**, 3708 (2025).
https://doi.org/10.1038/s41467-025-59046-0 — I am the second author.

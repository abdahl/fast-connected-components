# qimcc

Exact connected-component labelling and region properties for 3-D volumes. It runs in memory, or blockwise from Zarr to Zarr (OME-Zarr) for volumes larger than memory. One engine runs in both cases. It is restartable after a crash or a cluster walltime limit, and the same passes can run as cluster array jobs.

Version 0.1.0 has been tested on an Apple M1 Max up to 3000³. It has not been run on a cluster yet; those runs may change defaults and the cost model, and the API is not frozen yet.

The method and the test results are described in the technical note: [doi:10.5281/zenodo.25546807](https://doi.org/10.5281/zenodo.25546807).

## Installation

qimcc needs Python 3.10 or newer. The three options below install the same package. The uv options need [uv](https://docs.astral.sh/uv/getting-started/installation/).

### conda

```bash
conda create --name qimcc python=3.13
conda activate qimcc
pip install git+https://github.com/abdahl/fast-connected-components
```

### uv virtual environment

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install git+https://github.com/abdahl/fast-connected-components
```

### uv tool

This puts the `qimcc` command on your PATH with its own environment, so there is nothing to activate. Use one of the other options to import qimcc in Python.

```bash
uv tool install --python 3.13 git+https://github.com/abdahl/fast-connected-components
```

Update with `uv tool upgrade qimcc` and remove with `uv tool uninstall qimcc`. If the shell cannot find `qimcc`, run `uv tool update-shell` and open a new terminal.

### Optional extras and fixed versions

```bash
pip install "qimcc[gpu] @ git+https://github.com/abdahl/fast-connected-components"        # + pyopencl (GPU / hybrid kernel)
pip install "qimcc[parquet] @ git+https://github.com/abdahl/fast-connected-components"    # + pyarrow (tables as .parquet)
pip install git+https://github.com/abdahl/fast-connected-components@v0.1.0                # a fixed version
```

### Development

```bash
git clone https://github.com/abdahl/fast-connected-components
cd fast-connected-components
pip install -e ".[test]"         # + pytest, scikit-image, ome-zarr-models
```

## Use

```python
import qimcc

# in memory: numpy in, numpy labels (uint32) and a pandas table out
labels, table = qimcc.label(mask)                         # 26-connectivity, basic properties
res = qimcc.label(mask)                                   # or keep the result object:
res.labels, res.table, res.n_objects, res.timings

# Zarr / OME-Zarr in, OME-Zarr label image out (level 0 + pyramid), full properties
res = qimcc.label("scan.ome.zarr", "scan.ome.zarr/labels/pores",
                  properties="full", intensity="grey.zarr", threads=32)
res.table.to_csv("pores.csv")

# straight from a grey image or a multi-label segmentation: applied block by block, no mask stored
res = qimcc.label("scan.ome.zarr", "scan.ome.zarr/labels/grains", threshold=120)      # value > 120
res = qimcc.label("scan.ome.zarr", "scan.ome.zarr/labels/pores", threshold=(None, 80)) # value <= 80
res = qimcc.label("segmentation.zarr", "fibres.ome.zarr", label_value=3)               # value == 3

# write a volume as OME-Zarr with a pyramid; every level keeps the data type of the input
qimcc.export_ome_zarr("scan.ome.zarr", volume, chunk_size=256, downsample_rate=2)
qimcc.export_ome_zarr("seg.ome.zarr", segmentation, order=0)                           # nearest: labels stay labels

# properties of an existing label image (any integer ids, gaps allowed)
df = qimcc.regionprops("scan.ome.zarr/labels/pores", intensity="grey.zarr")

# optional with any property set: convex volume, solidity and Feret diameter
labels, table = qimcc.label(mask, hull=True)

# cost before running: labels a few sample blocks, then applies the cost model
qimcc.estimate("mask.zarr", threads=32)

# exactness check between two label images (any numbering)
qimcc.same_partition("a.zarr", "b.zarr")
```

Command line (one JSON line per call):

```bash
qimcc label mask.zarr labels.ome.zarr --properties full --intensity grey.zarr --table props.csv   # or --properties all
qimcc label scan.ome.zarr labels.ome.zarr --threshold 120        # or LO:HI, :80, or --label-value 3
qimcc regionprops labels.ome.zarr --table props.csv --hull
qimcc export volume.zarr scan.ome.zarr --spacing 2 1 1           # --order 0 for segmentations
qimcc estimate mask.zarr
# restartable run, split into cluster array jobs (k elements, then one merge job, then k again)
qimcc run init RUN --src mask.zarr --out labels.zarr --block 256
qimcc run pass1 RUN --part $i/$k --threads 32
qimcc run merge RUN --threads 32
qimcc run pass3 RUN --part $i/$k --threads 32
qimcc run status RUN
```

### What you get

- **Foreground.** Nonzero voxels by default. `threshold=t` selects `data > t`, and `threshold=(low, high)` selects `low < data <= high`; `None` leaves an end open, so `(None, t)` is exactly what `t` leaves out. `label_value=v` selects `data == v`. The rule is applied to each block as it is read. It is stored in the run folder, so cluster jobs use it too, and a rerun with another value is refused. If the grey image is also the `intensity` image, pass 1 reads it once. At 1000³ (1.7 M objects, basic table) labelling with a threshold took 1.0 s, the same as labelling a stored mask, and saves the 1.0 s for writing that mask (median of 3).
- **Labels.** Foreground is labelled at 6-, 18- or 26-connectivity. Objects are numbered 1..n in order of their first block, then their first voxel in that block. That numbering is deterministic for a given block size and doesn't depend on the number of threads or nodes. With a single block it equals `scipy.ndimage.label` exactly.
- **Basic table:** `voxel_count`, `centroid_*`, `bbox_min_*` / `bbox_max_*` (inclusive), `area_bbox`, `extent`, `equivalent_diameter_area` and `centroid_local_*`.
- **Full table:** adds `cov_*` (central second moments), `inertia_tensor-i-j`, `inertia_tensor_eigvals-k`, `axis_major_length`, `axis_minor_length`, `intensity_mean/std/min/max` and `centroid_weighted(_local)_*` (when an intensity image is given), `surface_faces` and `euler_number`.
- **All (`properties="all"`):** the full table plus moments up to total order 3: `moments`, `moments_central`, `moments_normalized`, and the intensity-weighted versions (`moments_weighted…`). The extra sums are computed only when asked for: at 2000³ the full table takes as long as before (9.8 / 14.9 / 25.4 s for blobs / perc / noise, with intensity), and `"all"` takes 2–11 % longer, with 153 columns. The values equal scikit-image's `regionprops_table` columns of the same name (3-D, voxel units). The Euler number comes from the labelling pass at 26-connectivity. At 6-connectivity, use `regionprops` on the label image. scikit-image has no 18-connectivity Euler number, so there is none here either. Column definitions and their skimage equivalents are in `qimcc/table.py`.
- **Convex hull (`hull=True`, any property set):** `convex_volume`, `convex_solidity` (= voxel_count / convex_volume) and `feret_diameter`, all for the convex hull of the object's voxel cubes (voxel units). They are exact across blocks and agree with a brute-force hull of all voxel corners to 3·10⁻¹³. They are *not* scikit-image's definitions: skimage counts the voxels inside a hull (`area_convex`), so its solidity can exceed ours, and it measures `feret_diameter_max` on a marching-cubes surface. On blob-like objects of ≥ 20 voxels, skimage's area_convex is 0.6–1.0 × our convex_volume and its Feret diameter 0.75–1.0 × ours. Cost at 2000³ (basic table, without → with hull): blobs 2.6 → 11.8 s (276 k objects), perc 4.9 → 7.1 s, noise 14.4 → 19.6 s. The cost grows with the number of objects of more than a few voxels. Method: in `qimcc/_hull.py`.
- **OME-Zarr output** (version 0.5, zarr v3). Labels go into a label image group with level 0 at `out/0`, uint32. A nearest-neighbour pyramid matches the parent image's levels when written to `<image>/labels/<name>`. The voxel size is read from the input's `scale`. The output passes `ome_zarr_models` validation, both as a standalone label image and inside an image group.

### OME-Zarr export

`qimcc.export_ome_zarr` takes the arguments of `qim3d.io.export_ome_zarr` [@qim3d] in the same order with the same defaults, plus `spacing`, `threads` and `name`. It needs neither qim3d nor dask. `data` can be a numpy array, memory map, Zarr, dask or h5py array, or a path to a Zarr.

- **Data type:** every level has the type of the input, with integer means rounded to nearest.
- **`order=0`** always means nearest neighbour. Use it for segmentations and label images.
- **`downsample_rate`** is used by every method and must be an integer.
- **Level shapes** are rounded up, so border voxels are kept.
- **`replace=True`** writes the new image before it removes the old one, so it needs space for both. It refuses to delete a folder that is not a Zarr.
- **Level names** are `0`, `1`, …

At 1000³ in memory: uint8 2.8 s, uint16 3.9 s (mean of 2).

### How it works

1. **Pass 1** labels each block with a compiled numba kernel, using threads with Python's lock released. It stores per-object partial sums and the block's boundary faces.
2. **The merge** walks every internal block boundary in strips and joins touching provisional objects with one union-find. Memory grows with the number of objects, not the volume.
3. **Pass 3** labels each block again, or reads stored labels, and writes the global labels.

Every file is written under a temporary name and then renamed. A killed run therefore leaves nothing half-written, and a rerun with the same `run_dir` resumes.

### Measured on the Mac (Apple M1 Max, 10 threads, 26-connectivity)

The test volumes were blobs, a percolating network and 30 % noise.

| 2000³, 256³ blocks | blobs | perc | noise |
|---|---|---|---|
| table only [s] | 2.5 | 5.0 | 14.6 |
| Zarr → Zarr labels [s] | 12.3 | 15.5 | 33.9 |

- **OME-Zarr pyramid:** with a 4-level pyramid (written by pass 3), Zarr → OME-Zarr took 17.5 / 21.2 / 44.1 s.
- **Larger volumes:** at 3000³ the cost model predicted run times to within 3 %.
- **Small blocks:** with 32 768 blocks of 64³ at 2000³, the merge took 5–11 % of the total.
- **GPU** (`kernel="hybrid"`): about 1.85× faster on noise-like volumes, and within 2–10 % of the CPU kernel elsewhere.
- **Cluster:** not measured yet.

## Tests

```bash
pytest                   # about 110 tests in under a minute: scipy, scikit-image, numpy references, OME-Zarr, export, restart, CLI parts, GPU
```

## Citing

To cite the software, use [doi:10.5281/zenodo.25547020](https://doi.org/10.5281/zenodo.25547020) (all versions; the Zenodo page lists the DOI of each version) or `CITATION.cff`. To cite the method and results, use the technical note: A. B. Dahl, *qimcc: exact, blockwise connected-component labelling and region properties for large 3D volumes*, 2026, [doi:10.5281/zenodo.25546807](https://doi.org/10.5281/zenodo.25546807).

Results obtained with qimcc depend on the methods and libraries below; cite them as appropriate. Keys refer to `refs.bib`, where each entry records how it was checked.

- Two-pass union-find labelling [@rosenfeld1966sequential]. The neighbour-skipping decision tree follows the idea of decision-tree methods [@wu2009optimizing; @sochting2021heuristic3d]; the tree itself is hand-written.
- numba [@lam2015numba], NumPy [@harris2020numpy], Zarr [@zarr], OME-Zarr [@moore2023omezarr].
- The Euler lookup tables were solved from scikit-image's `euler_number` [@vanderwalt2014skimage]. The tests use SciPy [@virtanen2020scipy] and scikit-image.
- The GPU kernel follows union-find GPU labelling with atomic-min unions [@playne2018gpuccl] and uses PyOpenCL [@pyopencl].
- The convex hull uses Andrew's monotone chain in 2-D [@andrew1979hull] and, for objects with many candidate points, Qhull [@barber1996qhull] through SciPy [@virtanen2020scipy].
- The OME-Zarr output is validated in the tests with ome-zarr-models [@omezarrmodels].

## Licence

qimcc is released under the MIT licence, see `LICENSE.txt`.

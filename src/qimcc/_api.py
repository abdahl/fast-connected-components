"""Public functions: label, regionprops, estimate."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import zarr

from . import _pipeline as R
from . import omezarr
from . import table as T
from ._core import block_grid

_WARM = False


def _warm():
    global _WARM
    if not _WARM:
        R.warm()
        _WARM = True


def _zarr_path(a):
    root = getattr(a.store, "root", None)          # LocalStore
    if root is None:
        return None
    return str(Path(root) / a.path) if a.path else str(root)


def _source(data):
    """-> (pipeline key, scale or None, in_memory)."""
    if isinstance(data, (str, os.PathLike)):
        p, scale, _ = omezarr.resolve(data)
        return str(p), scale, False
    if isinstance(data, zarr.Array):
        p = _zarr_path(data)
        return (p, None, False) if p else (R.register(data), None, True)
    a = data if (hasattr(data, "shape") and hasattr(data, "__getitem__") and hasattr(data, "dtype")) else np.asarray(data)
    return R.register(a), None, True


def _array(x):
    """Array-like for reading: numpy / zarr as given, paths opened (OME-Zarr groups resolved to level 0)."""
    if isinstance(x, (str, os.PathLike)):
        return zarr.open_array(omezarr.resolve(x)[0], mode="r")
    return x


def _check(a, name):
    if len(a.shape) != 3:
        raise ValueError(f"{name} must be 3-D, got shape {tuple(a.shape)}")


@dataclass
class LabelResult:
    """labels: numpy array (in memory), Zarr array (written to `out`) or None; table: pandas DataFrame or
    None; raw_table: the raw per-object sums (see qimcc.table); timings: seconds per pass and counts.

    Unpacks into (labels, table):  labels, table = qimcc.label(mask)"""
    labels: object
    table: object
    raw_table: np.ndarray
    n_objects: int
    timings: dict = field(default_factory=dict)
    out: str | None = None
    run_dir: str | None = None

    def __iter__(self):
        return iter((self.labels, self.table))


@R.releases_arrays
def label(data, out=None, *, connectivity=26, block=256, properties="basic", intensity=None, threads=None,
          run_dir=None, keep_run=None, kernel=None, ome=True, name=None, return_labels=None, spacing=None,
          pyramid=True, hull=False, threshold=None, label_value=None):
    """Exact connected-component labelling of a 3-D volume, in memory or blockwise from Zarr to Zarr.

    data          3-D array (numpy, Zarr) or path to a Zarr array / OME-Zarr image. Nonzero voxels are
                  foreground unless threshold or label_value is given; both are applied block by block as
                  the data is read, so no mask is stored
    threshold     a number t: foreground = data > t. A pair (low, high): low < data <= high; None leaves an
                  end open, so (None, t) selects the dark phase, exactly the voxels that t leaves out (NaN
                  is never foreground)
    label_value   foreground = data == label_value, one label of a multi-label segmentation. Its connected
                  components are the objects
    out           None, or a path: the labels are written there as an OME-Zarr label image (ome=True,
                  level 0 at out/0, uint32, chunks of min(block, 256)^3, nearest-neighbour pyramid) or as
                  a plain Zarr array (ome=False)
    connectivity  6, 18 or 26
    block         block edge in voxels (256 is a good default; memory grows with threads x block^3)
    properties    "basic" (count, centroid, bounding box, bounding-box area, extent, equivalent diameter,
                  local centroid), "full" (also covariance, inertia tensor and eigenvalues, axis lengths,
                  intensity statistics and weighted centroids with `intensity`, surface faces, Euler number
                  for 26-connectivity), "all" (full + moments up to order 3: raw, central and normalized,
                  intensity-weighted too; 2-11 % slower than full at 2000^3) or None
    hull          also convex_volume, convex_solidity and feret_diameter per object (convex hull of the
                  object's voxel cubes; see qimcc._hull for how they differ from scikit-image). Optional
                  because the final hulls take extra time (one hull per object)
    intensity     optional intensity image of the same shape (any numeric type), for properties="full"/"all";
                  may be `data` itself (with threshold), which is then read only once
    threads       worker threads (default: all cores)
    run_dir       folder for the restartable run (block files, faces, merge). Given: kept, and a rerun with
                  the same arguments resumes where it stopped. Default: a temporary folder (next to `out`
                  when given), deleted at the end unless keep_run=True
    kernel        None (compiled CPU kernel), "gpu" or "hybrid" (needs pyopencl; identical output)
    return_labels default True for in-memory input without `out`; False skips writing labels (table only)
    spacing       voxel size (z, y, x) for physical columns; read from OME-Zarr input when not given
    Labels are numbered 1..n in the order of each object's first block (blocks in raster order), then of
    its first voxel in that block. The numbering is deterministic for a given block size, independent of
    the number of threads or cluster nodes; runs with different block sizes give the same objects with
    different numbers (compare with qimcc.same_partition). At most 2^32 - 1 objects.
    """
    if connectivity not in (6, 18, 26):
        raise ValueError("connectivity must be 6, 18 or 26")
    if properties not in ("basic", "full", "all", None):
        raise ValueError("properties must be 'basic', 'full', 'all' or None")
    if hull and properties is None:
        raise ValueError("hull=True needs a property table (properties='basic', 'full' or 'all')")
    if intensity is not None and properties not in ("full", "all"):
        raise ValueError("an intensity image is only used with properties='full' or 'all'")
    fg = R.foreground(threshold, label_value)
    threads = threads or os.cpu_count()
    src, scale, mem = _source(data)
    shape = tuple(R._open(src).shape)
    _check(R._open(src), "data")
    grey = None
    if intensity is not None:
        grey = _source(intensity)[0]
        if tuple(R._open(grey).shape) != shape:
            raise ValueError("intensity must have the same shape as data")
    spacing = spacing if spacing is not None else scale
    if return_labels is None:
        return_labels = out is not None or mem
    own = run_dir is None
    if own:
        base = Path(out).parent if out is not None else None
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
        run_dir = tempfile.mkdtemp(prefix="qimcc_run_", dir=base)
    run_dir = Path(run_dir)
    resuming = (run_dir / "meta.json").exists()
    out_key = None; out_arr = None; pyr = None; post_pyramid = False
    if return_labels:
        if out is not None:
            chunks = (min(block, 256),) * 3
            if ome:
                lvl0 = Path(out) / "0"
                if not (resuming and lvl0.exists()):
                    lvl0 = omezarr.create_label_image(out, shape, chunks, scale=spacing, name=name)
                    if pyramid:
                        plan = omezarr.plan_levels(out, shape, block, spacing)
                        if plan is None:
                            post_pyramid = True
                        elif plan:
                            pyr = omezarr.create_levels(out, plan, block)
                elif pyramid:
                    import json as _j
                    meta = _j.loads((run_dir / "meta.json").read_text())
                    pyr = meta.get("pyramid")
                    post_pyramid = pyr is None      # levels were to be built after pass 3
            else:
                lvl0 = Path(out)
                if not (resuming and lvl0.exists()):
                    zarr.create_array(lvl0, shape=shape, chunks=chunks, dtype=np.uint32, fill_value=0, overwrite=True,
                                      compressors=zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"))
            out_key = str(lvl0)
        else:
            out_arr = np.zeros(shape, np.uint32)
            out_key = R.register(out_arr)
    _warm()
    if kernel in ("gpu", "hybrid"):
        from . import gpu
        gpu.warm()
    t0 = time.perf_counter()
    run = R.init(run_dir, src, block, connectivity, properties if properties in ("full", "all") else "basic", grey, out_key,
                 None, True, kernel, pyr, hull, fg)
    timings = R.run_all(run, threads)
    raw = R.load_table(run)
    hull_tab = np.load(Path(run_dir) / "merge" / "hull.npy") if hull else None
    if out_key is not None and out is not None and ome and pyramid:
        if post_pyramid:            # parent image levels that pass 3 cannot write directly
            t = time.perf_counter()
            timings["pyramid_levels"] = omezarr.build_pyramid(out, threads=threads)
            timings["pyramid_s"] = round(time.perf_counter() - t, 3)
        else:
            timings["pyramid_levels"] = len(pyr or [])
    if out is not None and out_key is not None and ome:
        from . import __version__
        omezarr.write_table_attr(out, {"qimcc": __version__, "connectivity": connectivity, "block": block,
                                       "n_objects": int(len(raw)), **({"foreground": fg} if fg else {})})
    timings["total_s"] = round(time.perf_counter() - t0, 3)
    df = T.to_frame(raw, spacing, moments=properties == "all") if properties is not None else None
    if hull_tab is not None:
        _add_hull(df, hull_tab)
    if (own and not keep_run) or keep_run is False:
        shutil.rmtree(run_dir, ignore_errors=True)
        kept = None
    else:
        kept = str(run_dir)
    labels = out_arr if out is None else (zarr.open_array(out_key, mode="r") if out_key else None)
    return LabelResult(labels, df, raw, int(len(raw)), timings, str(out) if out is not None else None, kept)


def _add_hull(df, h):
    df["convex_volume"] = h[:, 0]
    df["convex_solidity"] = df["voxel_count"].to_numpy() / h[:, 0]
    df["feret_diameter"] = h[:, 1]


@R.releases_arrays
def regionprops(labels, intensity=None, *, properties="full", connectivity=26, block=256, threads=None,
                run_dir=None, spacing=None, raw=False, hull=False):
    """Region properties from a label image (numpy, Zarr array, or path to a Zarr / OME-Zarr label image),
    computed blockwise and combined exactly. Labels need not be consecutive (ids that do not occur get
    voxel_count 0 rows and are dropped). properties: "basic", "full" or "all" (as in label). connectivity only
    affects the Euler number (6 or 26; NaN for 18). hull=True adds convex_volume, convex_solidity and
    feret_diameter (as in label). Returns a pandas DataFrame (or the raw table with raw=True)."""
    if properties not in ("basic", "full", "all"):
        raise ValueError("properties must be 'basic', 'full' or 'all'")
    key, scale, _ = _source(labels)
    _check(R._open(key), "labels")
    grey = _source(intensity)[0] if intensity is not None else None
    threads = threads or os.cpu_count()
    own = run_dir is None
    d = Path(tempfile.mkdtemp(prefix="qimcc_props_")) if own else Path(run_dir)
    _warm()
    try:
        tab, info = R.regionprops(d, key, grey, connectivity, block, threads, columns=properties, hull=hull)
    finally:
        if own:
            shutil.rmtree(d, ignore_errors=True)
    if properties == "basic":
        tab = tab[:, :10]
    if raw:
        return tab
    df = T.to_frame(tab, spacing if spacing is not None else scale, moments=properties == "all")
    if hull:
        _add_hull(df, info["hull"])
    return df[df.voxel_count > 0].reset_index(drop=True)


# ----------------------------------------------------------------------------- estimate

# Constants fitted on an Apple M1 Max (10 threads, local SSD) in experiment C1 (500-2000^3, checked at
# 3000^3); to be refitted on the cluster in E8. Per-voxel label times are measured on sample blocks.
_C1 = {"thread_eff": 0.72,             # E2: 6.9-7.5x on 10 cores
       "merge_per_face_voxel": 1.8e-9, "merge_per_provisional": 1.44e-6,
       "write_per_voxel_1thread": 8.5e-9,
       "mem_base_gib": 0.3, "mem_per_provisional_gib": 1.1e-6}


@R.releases_arrays
def estimate(data, *, connectivity=26, block=256, threads=None, labels=True, properties="basic", sample=8, seed=0,
             threshold=None, label_value=None):
    """Predict time, peak memory and disk of label() from a few sample blocks (labelled here) and the cost
    model of experiment C1. threshold, label_value: as in label. Returns a dict; times in seconds, sizes in GB (memory in GiB). The constants
    come from one machine (see qimcc._api._C1); treat results as estimates to within a factor of about 2
    on other machines until the model is refitted there."""
    from numcodecs import Blosc
    from ._core import label_block
    threads = threads or os.cpu_count()
    fg = R.foreground(threshold, label_value)
    key, _, _ = _source(data)
    a = R._open(key); shape = tuple(a.shape)
    blocks = block_grid(shape, block)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(blocks), size=min(sample, len(blocks)), replace=False)
    _warm()
    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    t_read = t_lab = 0.0; nvox = prov = 0; lbytes = 0
    for i in pick:
        sl = blocks[i]
        t = time.perf_counter(); m = R._mask(a[sl], fg); t_read += time.perf_counter() - t
        t = time.perf_counter(); lab, n, _, _ = label_block(m, connectivity, [s.start for s in sl]); t_lab += time.perf_counter() - t
        nvox += m.size; prov += n; lbytes += len(codec.encode(lab))
    N = float(np.prod(shape)); grid = [-(-s // block) for s in shape]
    F = float(sum((grid[k] - 1) * int(np.prod([shape[j] for j in range(3) if j != k])) for k in range(3)))
    P = prov / nvox * N
    par = threads * _C1["thread_eff"]
    pass1 = N * (t_read + t_lab) / nvox / par
    merge = _C1["merge_per_face_voxel"] * F + _C1["merge_per_provisional"] * P
    pass3 = (pass1 + N * _C1["write_per_voxel_1thread"] / par) if labels else 0.0
    ncol = 51 if properties in ("full", "all") else 10
    return {"shape": list(shape), "n_blocks": len(blocks), "sampled_blocks": int(len(pick)),
            "provisional_objects": int(P), "time_s": round(pass1 + merge + pass3, 1),
            "pass1_s": round(pass1, 1), "merge_s": round(merge, 1), "pass3_s": round(pass3, 1),
            "peak_memory_gib": round(_C1["mem_base_gib"] + threads * block ** 3 * 16 / 2 ** 30
                                     + _C1["mem_per_provisional_gib"] * P, 2),
            "run_dir_gb": round((8.0 * F + (8 * ncol + 40) * P) / 1e9, 2),
            "labels_gb": round(N * lbytes / nvox / 1e9, 2) if labels else 0.0,
            "basis": "label time measured on sample blocks; merge, write and memory constants from C1 (Apple M1 Max)"}

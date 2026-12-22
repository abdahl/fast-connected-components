"""OME-Zarr export of 3-D volumes: same arguments as qim3d.io.export_ome_zarr, but every pyramid level
keeps the data type of the input. Needs neither qim3d nor dask (dask arrays are accepted)."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import zarr

from . import omezarr

METHODS = ("scaleZYXdask_coarsen", "scaleZYXdask", "scaleZYX", "scaleZYXdask_legacy")


# Kernels: out[i] = mean of a over the voxels i*r + w0 .. i*r + w1 (inclusive) along each axis, cut off at
# the end of the array. Integers are rounded to nearest (ties to even).

@nb.njit(nogil=True, cache=True)
def _mean_int(a, r, w0, w1, out):
    """Integer types up to 32 bits: exact int64 sums."""
    Z, Y, X = a.shape
    for i in range(out.shape[0]):
        z0 = min(i * r + w0, Z - 1); z1 = min(i * r + w1, Z - 1) + 1
        for j in range(out.shape[1]):
            y0 = min(j * r + w0, Y - 1); y1 = min(j * r + w1, Y - 1) + 1
            for k in range(out.shape[2]):
                x0 = min(k * r + w0, X - 1); x1 = min(k * r + w1, X - 1) + 1
                s = np.int64(0)
                for z in range(z0, z1):
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            s += np.int64(a[z, y, x])
                n = (z1 - z0) * (y1 - y0) * (x1 - x0)
                q = s // n; t = 2 * (s - q * n)
                if t > n or (t == n and q & 1):
                    q += 1
                out[i, j, k] = q


@nb.njit(nogil=True, cache=True)
def _mean_u64(a, r, w0, w1, out):
    """uint64: quotients and remainders are summed separately, so nothing overflows or loses digits."""
    Z, Y, X = a.shape
    one = np.uint64(1)
    for i in range(out.shape[0]):
        z0 = min(i * r + w0, Z - 1); z1 = min(i * r + w1, Z - 1) + 1
        for j in range(out.shape[1]):
            y0 = min(j * r + w0, Y - 1); y1 = min(j * r + w1, Y - 1) + 1
            for k in range(out.shape[2]):
                x0 = min(k * r + w0, X - 1); x1 = min(k * r + w1, X - 1) + 1
                n = np.uint64((z1 - z0) * (y1 - y0) * (x1 - x0))
                q = np.uint64(0); s = np.uint64(0)
                for z in range(z0, z1):
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            v = a[z, y, x]
                            q += v // n; s += v % n
                q += s // n; t = (s % n) << one
                if t > n or (t == n and (q & one) == one):
                    q += one
                out[i, j, k] = q


@nb.njit(nogil=True, cache=True)
def _mean_float(a, r, w0, w1, out):
    Z, Y, X = a.shape
    for i in range(out.shape[0]):
        z0 = min(i * r + w0, Z - 1); z1 = min(i * r + w1, Z - 1) + 1
        for j in range(out.shape[1]):
            y0 = min(j * r + w0, Y - 1); y1 = min(j * r + w1, Y - 1) + 1
            for k in range(out.shape[2]):
                x0 = min(k * r + w0, X - 1); x1 = min(k * r + w1, X - 1) + 1
                s = 0.0
                for z in range(z0, z1):
                    for y in range(y0, y1):
                        for x in range(x0, x1):
                            s += np.float64(a[z, y, x])
                out[i, j, k] = s / ((z1 - z0) * (y1 - y0) * (x1 - x0))


def downsample(a, r, mode):
    """Block a reduced by the integer factor r, same dtype, shape ceil(shape / r). mode: "nearest" (first
    voxel of each r^3 window), "mean" (window mean) or "linear" (value at the window centre)."""
    if mode == "nearest":
        return a[::r, ::r, ::r]
    w0, w1 = (0, r - 1) if mode == "mean" else ((r - 1) // 2, r // 2)
    dt = a.dtype
    out_shape = tuple(-(-s // r) for s in a.shape)
    if dt.kind in "iu" and dt.itemsize == 8:
        flip = np.uint64(1 << 63) if dt.kind == "i" else np.uint64(0)     # int64 -> uint64, order kept
        out = np.empty(out_shape, np.uint64)
        _mean_u64(np.ascontiguousarray(a).view(np.uint64) ^ flip, r, w0, w1, out)
        return (out ^ flip).view(dt)
    work = {"b": np.uint8, "f": np.float32 if dt == np.float16 else dt}.get(dt.kind, dt)
    out = np.empty(out_shape, work)
    kern = _mean_float if dt.kind == "f" else _mean_int
    kern(np.ascontiguousarray(a, work), r, w0, w1, out)
    return out.astype(dt, copy=False)


class _Progress:
    def __init__(self, total, every, label):
        self.n = 0; self.total = total; self.every = every; self.label = label
        self.t0 = self.last = time.perf_counter(); self.lock = threading.Lock()

    def step(self):
        with self.lock:
            self.n += 1
            t = time.perf_counter()
            if t - self.last >= self.every or self.n == self.total:
                self.last = t
                print(f"\r{self.label}: {self.n}/{self.total} chunks ({100 * self.n // self.total} %), "
                      f"{t - self.t0:.0f} s", end="\n" if self.n == self.total else "", file=sys.stderr, flush=True)


def _grid(shape, c):
    return [tuple(slice(o, min(o + c, s)) for o, s in zip((z, y, x), shape))
            for z in range(0, shape[0], c) for y in range(0, shape[1], c) for x in range(0, shape[2], c)]


def export_ome_zarr(path, data, chunk_size=256, downsample_rate=2, order=1, replace=False,
                    method="scaleZYXdask_coarsen", progress_bar=True, progress_bar_repeat_time="auto", *,
                    spacing=None, threads=None, name=None):
    """Write a 3-D volume as an OME-Zarr image (zarr v3, OME-Zarr 0.5) with a multi-resolution pyramid.

    Takes the arguments of qim3d.io.export_ome_zarr, in the same order. Every level has the data type of
    the input; integer averages are rounded to nearest. Works chunk by chunk, so the volume need not fit in
    memory when `data` is a Zarr array, a memory map or a dask array.

    path            folder to create (e.g. "scan.ome.zarr")
    data            3-D array (numpy, memory map, Zarr, dask, h5py) or path to a Zarr array / OME-Zarr image
    chunk_size      edge of the cubic chunks
    downsample_rate integer reduction factor between levels (>= 2). Levels are added until the longest axis
                    fits in one chunk; level shapes are rounded up, so no voxels are left out at the border
    order           0: nearest neighbour, whatever the method; use this for segmentations and label images,
                    because averaging label numbers makes new ones. 1: averaging / linear
    replace         True overwrites an existing Zarr at `path`. The new image is written next to it first, so
                    both need space for a while and the old one is kept if the export fails
    method          with order=1: "scaleZYXdask_coarsen" averages each block of downsample_rate^3 voxels;
                    "scaleZYXdask", "scaleZYX" and "scaleZYXdask_legacy" interpolate linearly at the block
                    centre (at rate 2 this is the same as averaging). dask is not used
    progress_bar    show progress on stderr; progress_bar_repeat_time: seconds between updates ("auto": 1)
    spacing         voxel size (z, y, x) for the metadata; taken from OME-Zarr input when not given
    threads         worker threads (default: all cores)
    name            image name in the metadata (default: the folder name)
    """
    path = Path(path)
    if path.exists():
        if not replace:
            raise ValueError(f"Directory {path} already exists. Use replace=True to overwrite.")
        if not any((path / f).exists() for f in ("zarr.json", ".zgroup", ".zarray", ".zattrs")) and (
                not path.is_dir() or any(path.iterdir())):
            raise ValueError(f"{path} exists and is not a Zarr; it is not overwritten")
    if downsample_rate <= 1:
        raise ValueError("Downsample rate must be greater than 1.")
    if int(downsample_rate) != downsample_rate:
        raise ValueError("downsample_rate must be an integer")
    if int(chunk_size) != chunk_size or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    if order not in (0, 1):
        raise ValueError("order must be 0 (nearest) or 1 (averaging / linear)")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    r, c = int(downsample_rate), int(chunk_size)
    mode = "nearest" if order == 0 else "mean" if method == "scaleZYXdask_coarsen" else "linear"
    if isinstance(data, (str, os.PathLike)):
        p, scale, _ = omezarr.resolve(data)
        spacing = spacing if spacing is not None else scale
        data = zarr.open_array(p, mode="r")
    elif not all(hasattr(data, k) for k in ("shape", "dtype", "__getitem__")):
        data = np.asarray(data)
    if len(data.shape) != 3 or 0 in data.shape:
        raise ValueError(f"data must be a non-empty 3-D volume, got shape {tuple(data.shape)}")
    dt = np.dtype(data.dtype).newbyteorder("=")
    if dt.kind not in "biuf" or dt.itemsize > 8:
        raise TypeError(f"data type {data.dtype} is not supported (bool, integer or float up to 64 bits)")
    s0 = [float(v) for v in spacing] if spacing is not None else [1.0, 1.0, 1.0]
    if len(s0) != 3:
        raise ValueError("spacing must have three values (z, y, x)")
    threads = threads or os.cpu_count()

    shapes = [tuple(int(s) for s in data.shape)]
    while max(shapes[-1]) > c:
        shapes.append(tuple(-(-s // r) for s in shapes[-1]))
    grids = [_grid(s, c) for s in shapes]
    bar = None
    if progress_bar:
        every = 1.0 if progress_bar_repeat_time == "auto" else float(progress_bar_repeat_time)
        bar = _Progress(sum(map(len, grids)), every, path.name)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{path.name}.", suffix=".partial", dir=path.parent))
    try:
        os.chmod(tmp, 0o777 & ~_umask())             # mkdtemp folders are private; the result should not be
        g = zarr.open_group(tmp, mode="w")
        comp = zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
        arrays = [g.create_array(str(k), shape=s, chunks=(c, c, c), dtype=dt, compressors=comp, fill_value=0,
                                 dimension_names=("z", "y", "x")) for k, s in enumerate(shapes)]

        def level0(sl):
            arrays[0][sl] = np.asarray(data[sl]).astype(dt, copy=False)
            if bar:
                bar.step()

        def lower(k, sl):
            """One chunk of level k, from level k-1 in pieces of at most one chunk (bounded memory)."""
            src = arrays[k - 1]; m = max(1, c // r)
            res = np.empty(tuple(s.stop - s.start for s in sl), dt)
            for q in _grid(res.shape, m):
                res[q] = downsample(src[tuple(slice((s.start + t.start) * r, min((s.start + t.stop) * r, n))
                                              for s, t, n in zip(sl, q, src.shape))], r, mode)
            arrays[k][sl] = res
            if bar:
                bar.step()

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(level0, grids[0]))
            for k in range(1, len(shapes)):
                list(ex.map(lambda sl, k=k: lower(k, sl), grids[k]))

        ds = []
        for k in range(len(shapes)):
            f = r ** k                               # averaged voxels sit at the centre of their window
            shift = 0.0 if mode == "nearest" else (f - 1) / 2
            ds.append({"path": str(k), "coordinateTransformations": [
                {"type": "scale", "scale": [v * f for v in s0]},
                {"type": "translation", "translation": [v * shift for v in s0]}]})
        g.attrs["ome"] = {"version": omezarr.VERSION, "multiscales": [
            {"name": name or path.name, "axes": [{"name": a, "type": "space"} for a in "zyx"], "datasets": ds}]}
        if path.exists():
            shutil.rmtree(path)
        os.replace(tmp, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _umask():
    m = os.umask(0); os.umask(m)
    return m

"""Restartable, disk-backed blockwise labelling with a streamed, parallel merge.

A run lives in a directory:
  meta.json                 shape, block, conn, props, source / grey / output paths
  blocks/<i>.blk            pass 1 output of block i: n and partial sums (flat file, read with pread)
  faces/a<axis>_p<plane>_<side>_r<row>.u32   raw face strips (see FaceStore), written with pwrite
  merge/final.npy, offs.npy provisional id -> final id; first provisional id of each block
  merge/table.npy           property table [n_objects, columns]
  merge/done                marker
  pass3/<i>.done            label chunk(s) of block i written
Every file is written under a temporary name and renamed, so a killed run leaves no half-written file
that looks complete; a restarted pass skips blocks whose output exists.

Merge: every internal boundary plane is one task (threads). A plane is walked in strips one block row
high, each with a one-voxel halo from the strips above and below, so memory per task is O(plane width x
block), not O(plane area). Pass A (provisional ids) returns the touching pairs of the plane; one global
union-find joins them. Pass B (final ids, props='full' only) adds surface faces and Euler windows that
lie on internal boundaries.

Command line: see qimcc.cli (qimcc run init|pass1|merge|pass3|status), the same code as local threads
or as one LSF array element per block range:
  qimcc run init  <run> --src S [--grey G] [--out O] [--block 256] [--conn 26] [--props basic|full|all]
                     [--store-local L] [--no-compress]
  qimcc run pass1 <run> [--blocks i:j | --part i/k] [--threads 10]
  qimcc run merge <run> [--threads 10]
  qimcc run pass3 <run> [--blocks i:j | --part i/k] [--threads 10]
  qimcc run all   <run> [--threads 10]
  qimcc run status <run>
"""
# Copied from the tested pilot module pilot/qimcc_run.py; only module references were rewritten.
from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import zarr

from . import _core as E
from . import _props as P6
from . import _hull as H
from ._core import KERNEL, _edges, _map, block_grid

nbcc = E   # pilot name of the kernel module

FACE = {("lo", 0): "lo0", ("hi", 0): "hi0", ("lo", 1): "lo1", ("hi", 1): "hi1", ("lo", 2): "lo2", ("hi", 2): "hi2"}
BASIC_KIND = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], np.int64)          # 0 sum, 1 min, 2 max
FULL_KIND = np.zeros(P6.NC, np.int64)
FULL_KIND[P6.MIN_COLS] = 1
FULL_KIND[P6.MAX_COLS] = 2


# ----------------------------------------------------------------------------- small helpers

def _atomic_save_npz(path, compress, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    (np.savez_compressed if compress else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


SECTIONS = ["lo0", "hi0", "lo1", "hi1", "lo2", "hi2", "st", "ids"]
_DT = {"st": np.float64, "ids": np.int64}
_BLOSC = None


def _codec():
    global _BLOSC
    if _BLOSC is None:
        from numcodecs import Blosc
        _BLOSC = Blosc(cname="zstd", clevel=1, shuffle=Blosc.BITSHUFFLE)
    return _BLOSC


def save_block(path, n, compress, shapes_ok=True, **arrays):
    """Flat block file: int64 header [n, compress, 8 sections x (offset, nbytes, d0, d1)], then sections.
    Sections absent from arrays are stored empty. Written under a temporary name and renamed."""
    head = np.zeros(2 + 4 * len(SECTIONS), np.int64)
    head[0] = n; head[1] = int(compress)
    parts = []; pos = head.nbytes
    for k, name in enumerate(SECTIONS):
        a = arrays.get(name)
        if a is None:
            a = np.zeros((0, 0), _DT.get(name, np.uint32))
        a = np.ascontiguousarray(a, dtype=_DT.get(name, np.uint32))
        shp = a.shape if a.ndim == 2 else (a.shape[0], 1)
        b = _codec().encode(a) if compress else a.tobytes()
        head[2 + 4 * k: 6 + 4 * k] = (pos, len(b), shp[0], shp[1])
        parts.append(b); pos += len(b)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(head.tobytes())
        for b in parts:
            f.write(b)
    os.replace(tmp, path)


def read_header(path):
    with open(path, "rb") as f:
        return np.frombuffer(f.read(8 * (2 + 4 * len(SECTIONS))), np.int64)


def read_section(path, name, head=None):
    head = read_header(path) if head is None else head
    k = SECTIONS.index(name)
    off, nb_, d0, d1 = head[2 + 4 * k: 6 + 4 * k]
    fd = os.open(path, os.O_RDONLY)
    try:
        b = os.pread(fd, int(nb_), int(off))
    finally:
        os.close(fd)
    dt = _DT.get(name, np.uint32)
    if head[1]:
        b = _codec().decode(b)
    a = np.frombuffer(b, dt)
    return a.reshape(int(d0), int(d1)) if name != "ids" else a


def _atomic_save_npy(path, a):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, a)
    os.replace(tmp, path)


def _touch(path):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(b"")
    os.replace(tmp, path)


_MEM = {}   # "mem:<n>" -> array-like (numpy, zarr, dask-free) for runs inside one process


_MEM_NO = itertools.count()
_SCOPE = threading.local()


def register(a):
    """Make an in-memory array usable as src / grey / out of a run in this process. It is held until the
    enclosing releases_arrays call returns (outside one: until the process ends)."""
    key = f"mem:{next(_MEM_NO)}:{id(a)}"
    _MEM[key] = a
    keys = getattr(_SCOPE, "keys", None)
    if keys is not None:
        keys.append(key)
    return key


def releases_arrays(fn):
    """Decorator: arrays registered by this call (in the calling thread) are released when it returns or
    fails, so the caller's input and labels are freed as soon as the caller drops them."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        outer = getattr(_SCOPE, "keys", None)
        _SCOPE.keys = keys = []
        try:
            return fn(*args, **kwargs)
        finally:
            _SCOPE.keys = outer
            for k in keys:
                _MEM.pop(k, None)
    return wrapper


def _is_mem(path):
    return isinstance(path, str) and path.startswith("mem:")


def _open(path):
    if not path:
        return None
    return _MEM[path] if _is_mem(path) else zarr.open_array(path, mode="r")


def _open_rw(path):
    return _MEM[path] if _is_mem(path) else zarr.open_array(path, mode="r+")


def _grey(x):
    """Intensity block for the property kernel: integer types as they are (converted to float64 per value),
    floating types widened to float64, bool as uint8."""
    a = np.asarray(x)
    if a.dtype == np.bool_:
        a = a.view(np.uint8)
    if a.dtype.kind not in "uif":
        raise TypeError(f"intensity must be numeric, got {a.dtype}")
    if a.dtype.kind == "f" and a.dtype != np.float64:
        a = a.astype(np.float64)          # the kernel squares values in the input's own float type
    return np.ascontiguousarray(a)


def foreground(threshold=None, label_value=None):
    """Checked foreground rule for meta.json: None (nonzero voxels), {"threshold": [lo, hi]} for
    lo < value <= hi (None = open end), or {"label": v} for value == v."""
    if threshold is not None and label_value is not None:
        raise ValueError("give either threshold or label_value, not both")

    def number(v, what):
        if isinstance(v, (str, bytes)) or np.ndim(v) != 0:
            raise ValueError(f"{what} must be a number, got {v!r}")
        v = v.item() if hasattr(v, "item") else v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{what} must be a finite number, got {v!r}")
        return v

    if label_value is not None:
        return {"label": number(label_value, "label_value")}
    if threshold is None:
        return None
    if np.ndim(threshold) == 0 and not isinstance(threshold, (str, bytes)):
        return {"threshold": [number(threshold, "threshold"), None]}
    if isinstance(threshold, (str, bytes)) or len(threshold) != 2:
        raise ValueError("threshold must be a number or a pair (low, high)")
    lo, hi = (None if v is None else number(v, "threshold") for v in threshold)
    if lo is None and hi is None:
        raise ValueError("threshold needs at least one limit")
    if lo is not None and hi is not None and lo >= hi:
        raise ValueError("threshold: low must be smaller than high")
    return {"threshold": [lo, hi]}


def _mask(x, fg=None):
    """Block of the source as a C-contiguous uint8 mask. fg: rule from foreground(); None: any nonzero
    value is foreground."""
    a = np.asarray(x)
    if fg is not None:
        if "label" in fg:
            m = a == fg["label"]
        else:
            lo, hi = fg["threshold"]
            if a.dtype.kind in "biu":                # same result as with the fraction, compared as integers
                lo, hi = (None if v is None else math.floor(v) for v in (lo, hi))
            if lo is None:
                m = a <= hi
            else:
                m = a > lo
                if hi is not None:
                    m &= a <= hi
        return np.ascontiguousarray(m).view(np.uint8)
    if a.dtype == np.uint8:
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(a != 0).view(np.uint8)


class FaceStore:
    """Boundary faces of all blocks in raw strip files: faces/a<axis>_p<plane>_<side>_r<row>.u32 holds the
    faces of one block row (along the first in-plane axis) of one side of one internal plane, tile by tile
    (tile c = the face of the block in column c, h x w, at element offset stride(h) * c, where the stride is
    h b rounded up to whole 4 KiB pages, so no two blocks ever write into the same page; this keeps
    writes from different cluster nodes safe on file systems that cache whole pages). Pass 1 writes each face
    with one pwrite at a fixed offset (blocks never overlap, so threads and separate processes may write
    concurrently); the merge reads a strip with one read and reorders the tiles in compiled code.
    side 0 = hi faces of blocks below the plane, 1 = lo faces of blocks above."""
    def __init__(self, d, shape, block, compress=False):
        self.d = Path(d) / "faces"; self.d.mkdir(parents=True, exist_ok=True)
        self.shape = shape; self.b = block
        self.grid = tuple(-(-s // block) for s in shape)

    def stride(self, h):
        return -(-h * self.b // 1024) * 1024          # uint32 elements; 1024 elements = one 4 KiB page

    def path(self, axis, plane, side, r):
        return self.d / f"a{axis}_p{plane}_{side}_r{r}.u32"

    def _put(self, axis, plane, side, r, c, h, face):
        fd = os.open(self.path(axis, plane, side, r), os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            os.pwrite(fd, np.ascontiguousarray(face, np.uint32).tobytes(), 4 * self.stride(h) * c)
        finally:
            os.close(fd)

    def write(self, sl, faces):
        """faces: dict ('lo'|'hi', axis) -> 2-D face of the block at slices sl."""
        for axis in range(3):
            o0, o1 = [a for a in range(3) if a != axis]
            g = sl[axis].start // self.b
            r = sl[o0].start // self.b; c = sl[o1].start // self.b
            h = sl[o0].stop - sl[o0].start
            if g >= 1:
                self._put(axis, g, 1, r, c, h, faces[("lo", axis)])
            if g <= self.grid[axis] - 2:
                self._put(axis, g + 1, 0, r, c, h, faces[("hi", axis)])

    def strip(self, axis, g, side, r0, r1):
        """Raw tiles of strip rows r0:r1 (one block row) of plane g; reorder with _fill_tiles."""
        o0, o1 = [a for a in range(3) if a != axis]
        h = r1 - r0; W = self.shape[o1]
        S = self.stride(h); nc = -(-W // self.b)
        need = S * (nc - 1) + h * (W - (nc - 1) * self.b)
        a = np.fromfile(self.path(axis, g, 0 if side == "hi" else 1, r0 // self.b), np.uint32)
        if a.size < need:                               # trailing tiles never written: treat as background
            a = np.concatenate([a, np.zeros(need - a.size, np.uint32)])
        return a


class Run:
    def __init__(self, d):
        self.d = Path(d)
        self.meta = json.loads((self.d / "meta.json").read_text())
        m = self.meta
        self.shape = tuple(m["shape"])
        self.blocks = block_grid(self.shape, m["block"])
        self.grid = tuple(-(-s // m["block"]) for s in self.shape)

    def faces(self):
        return FaceStore(self.d, self.shape, self.meta["block"], self.meta.get("compress", True))

    def bfile(self, i):
        return self.d / "blocks" / f"{i}.blk"

    def index(self, g):
        return (g[0] * self.grid[1] + g[1]) * self.grid[2] + g[2]


def init(d, src, block=256, conn=26, props="basic", grey=None, out=None, store_local=None, compress=True,
         kernel=None, pyramid=None, hull=False, fg=None):
    d = Path(d)
    (d / "blocks").mkdir(parents=True, exist_ok=True)
    (d / "merge").mkdir(exist_ok=True)
    (d / "pass3").mkdir(exist_ok=True)
    s = _open(str(src))
    meta = {"shape": list(s.shape), "block": block, "conn": conn, "props": props, "src": str(src),
            "grey": str(grey) if grey else None, "out": str(out) if out else None,
            "store_local": str(store_local) if store_local else None, "compress": compress,
            "kernel": kernel or KERNEL[conn]}
    if fg:                                           # threshold or label selection (see foreground)
        meta["foreground"] = fg
    if hull:                                         # convex hull, solidity, Feret diameter (see _hull)
        meta["hull"] = True
        (d / "hull").mkdir(exist_ok=True)
    if pyramid:
        # [[path, factor], ...]: pass 3 also writes every factor-th voxel of each block to these arrays
        # (factor divides the block, level chunks are block/factor, so each block writes whole chunks)
        if any(block % f for _, f in pyramid):
            raise ValueError("pyramid factors must divide the block size")
        meta["pyramid"] = [[str(p), int(f)] for p, f in pyramid]
    if (d / "meta.json").exists():
        old = json.loads((d / "meta.json").read_text())
        if old != meta:
            raise ValueError(f"run directory {d} exists with different settings")
        return Run(d)
    for key, dt in (("out", np.uint32), ("store_local", np.uint32)):
        if meta[key] and not _is_mem(meta[key]) and not Path(meta[key]).exists():
            zarr.create_array(meta[key], shape=s.shape, chunks=(min(block, 256),) * 3, dtype=dt,
                              compressors=zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"))
    FaceStore(d, tuple(s.shape), block, compress)
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    os.replace(tmp, d / "meta.json")
    return Run(d)


# ----------------------------------------------------------------------------- pass 1

def label_block(msk, conn, off, kernel):
    """Block kernel dispatch: numba kernels (nb1 / nb2 / nb4), the OpenCL GPU kernel ('gpu'), or 'hybrid'
    (GPU when the device is free, otherwise the numba kernel on the calling thread)."""
    if kernel == "gpu":
        from . import gpu as gpucc
        return gpucc.label_block(msk, conn, off)
    if kernel == "hybrid":
        from . import gpu as gpucc
        return gpucc.label_block_hybrid(msk, conn, off, KERNEL[conn])
    return nbcc.label_block(msk, conn, off, kernel)

def pass1(run, blocks=None, threads=10):
    m = run.meta
    src = _open(m["src"]); grey = _open(m["grey"]); loc_store = _open(m["store_local"]) if False else None
    if m["store_local"]:
        loc_store = _open_rw(m["store_local"])
    full = m["props"] in ("full", "all"); moments = m["props"] == "all"
    hull = bool(m.get("hull")); fg = m.get("foreground")
    same = grey is not None and (grey is src or m["grey"] == m["src"])      # one image for both: read once
    conn = m["conn"]
    todo = [i for i in (blocks if blocks is not None else range(len(run.blocks))) if not run.bfile(i).exists()]
    store = run.faces()

    def task(i):
        sl = run.blocks[i]
        raw = np.asarray(src[sl])
        msk = _mask(raw, fg)
        if not same:
            raw = None
        off = [s.start for s in sl]
        lab, n, st, faces = label_block(msk, conn, off, m["kernel"])
        if full:
            g = lab if grey is None else _grey(raw if same else grey[sl])
            lo, hi = _edges(sl, run.shape)
            st = P6.props_block2(lab, n, g, grey is not None, off[0], off[1], off[2], lo, hi, conn == 26, P6.LUT[26], True,
                                 moments)
        if loc_store is not None:
            loc_store[sl] = lab
        if hull:
            hid, hp = H.block_points(lab, n, off)
            _atomic_save_npz(run.d / "hull" / f"{i}.npz", False, ids=hid, pts=hp)
        store.write(sl, faces)                       # faces first: the block file is the completion marker
        save_block(run.bfile(i), n, False, st=st)
        return 0

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(task, todo))
    return len(todo)


# ----------------------------------------------------------------------------- merge kernels

@nb.njit(nogil=True, cache=True)
def _fill(dst, r0, c0, face, off, lut, use_lut):
    """dst[r0:r0+h, c0:c0+w] = global id of face (0 stays 0): face + off, then lut[] if use_lut."""
    h, w = face.shape
    for i in range(h):
        for j in range(w):
            v = face[i, j]
            if v == 0:
                dst[r0 + i, c0 + j] = 0
            else:
                g = np.int64(v) + off
                dst[r0 + i, c0 + j] = lut[g] if use_lut else g


@nb.njit(nogil=True, cache=True)
def _fill_tiles(dst, buf, col_offs, b, stride, lut, use_lut):
    """dst[h, W] = global ids from a strip file buffer stored tile by tile (tile c: h x w_c at stride*c)."""
    h, W = dst.shape
    nc = (W + b - 1) // b
    for c in range(nc):
        w = min(b, W - c * b); base = stride * c; off = col_offs[c]
        for i in range(h):
            for j in range(w):
                v = buf[base + i * w + j]
                if v == 0:
                    dst[i, c * b + j] = 0
                else:
                    g = np.int64(v) + off
                    dst[i, c * b + j] = lut[g] if use_lut else g


@nb.njit(nogil=True, cache=True)
def _fill_strip(dst, face, col_offs, b, lut, use_lut):
    """dst = global id of a face strip (0 stays 0): face + offset of the block owning the column, then lut."""
    h, w = face.shape
    for i in range(h):
        for j in range(w):
            v = face[i, j]
            if v == 0:
                dst[i, j] = 0
            else:
                g = np.int64(v) + col_offs[j // b]
                dst[i, j] = lut[g] if use_lut else g


@nb.njit(nogil=True, cache=True)
def _strip_pairs(A, B, h, sh, out, m):
    """Pairs (a, b): a = A[i, j] for strip rows i in 1..h, b = B[i+dy, j+dx]. Appends to out[m:]."""
    W = A.shape[1]
    la = -1; lb = -1
    for i in range(1, h + 1):
        for j in range(W):
            a = A[i, j]
            if a == 0:
                continue
            for s in range(sh.shape[0]):
                dy = sh[s, 0]; dx = sh[s, 1]
                jj = j + dx
                if jj < 0 or jj >= W:
                    continue
                b = B[i + dy, jj]
                if b == 0 or (a == la and b == lb):
                    continue
                la = a; lb = b
                if m == out.shape[0]:
                    o2 = np.empty((2 * m, 2), np.int64); o2[:m] = out; out = o2
                out[m, 0] = a; out[m, 1] = b; m += 1
    return out, m


@nb.njit(nogil=True, cache=True)
def _dedup(p, nmax):
    if p.shape[0] == 0:
        return p
    key = p[:, 0] * nmax + p[:, 1]
    o = np.argsort(key)
    keep = np.ones(p.shape[0], np.bool_)
    for k in range(1, p.shape[0]):
        if key[o[k]] == key[o[k - 1]]:
            keep[k] = False
    return p[o[keep]]


@nb.njit(nogil=True, cache=True)
def _strip_boundary(A, B, h, first, row0, surf, eul, do_euler, lut, bm, skip_row, skip_col):
    """Surface (rows 1..h) and Euler windows anchored at strip rows (0 if first else 1)..h, final ids.
    row0: global row of strip row 1. skip_row / skip_col indexed by global anchor + 1."""
    W = A.shape[1]
    for i in range(1, h + 1):
        for j in range(W):
            a = A[i, j]; b = B[i, j]
            if a > 0 and b == 0:
                surf[a - 1] += 1
            elif b > 0 and a == 0:
                surf[b - 1] += 1
    if not do_euler:
        return 0
    labs = np.zeros(8, np.int64)
    P = eul.reshape(-1, 1)
    for i in range(0 if first else 1, h + 1):
        gi = row0 - 1 + i                          # global anchor row
        if skip_row[gi + 1]:
            continue
        for j in range(-1, W):
            if skip_col[j + 1]:
                continue
            any_fg = False
            for d0 in range(2):
                for d1 in range(2):
                    jj = j + d1
                    inside = jj >= 0 and jj < W
                    va = A[i + d0, jj] if inside else 0
                    vb = B[i + d0, jj] if inside else 0
                    labs[bm[0, d0, d1]] = va
                    labs[bm[1, d0, d1]] = vb
                    if va != 0 or vb != 0:
                        any_fg = True
            if any_fg:
                P6._euler_window(labs, P, 0, lut, 1)
    return 0


@nb.njit(nogil=True, cache=True)
def _uf_pairs(par, p):
    for k in range(p.shape[0]):
        a = E._find(par, p[k, 0]); b = E._find(par, p[k, 1])
        if a != b:
            if a < b:
                par[b] = a
            else:
                par[a] = b
    return 0


@nb.njit(nogil=True, cache=True)
def _number(par):
    """Flatten par and number components 1.. in order of their smallest provisional id."""
    final = np.zeros(par.shape[0], np.int64)
    k = 0
    for i in range(1, par.shape[0]):
        r = E._find(par, i)
        par[i] = r
        if r == i:
            k += 1
            final[i] = k
        else:
            final[i] = final[r]
    return final, k


@nb.njit(nogil=True, cache=True)
def _accumulate(out, rows, ids, kind):
    for r in range(rows.shape[0]):
        j = ids[r] - 1
        for c in range(rows.shape[1]):
            v = rows[r, c]
            if kind[c] == 0:
                out[j, c] += v
            elif kind[c] == 1:
                if v < out[j, c]:
                    out[j, c] = v
            else:
                if v > out[j, c]:
                    out[j, c] = v
    return 0


# ----------------------------------------------------------------------------- merge driver

class Faces:
    """The run's face store plus the per-block provisional offset added to local ids."""
    def __init__(self, run, offs):
        self.run = run; self.offs = offs; self.store = run.faces()


def _planes(run):
    return [(axis, g) for axis in range(3) for g in range(1, run.grid[axis])]


def _walk_plane(run, faces, axis, g, lut, use_lut, fn):
    """Call fn(A_ext, B_ext, h, r, row0) for each strip r of plane (axis, g); A = low side (hi faces of
    blocks at grid index g-1), B = high side (lo faces of blocks at g). Ext arrays have one halo row."""
    o0, o1 = [a for a in range(3) if a != axis]
    b = run.meta["block"]
    H, W = run.shape[o0], run.shape[o1]
    nr, nc = run.grid[o0], run.grid[o1]

    def strip(r, side):
        h = min(b, H - r * b)
        col_offs = np.empty(nc, np.int64)
        for c in range(nc):
            gg = [0, 0, 0]; gg[axis] = g - 1 if side == "hi" else g; gg[o0] = r; gg[o1] = c
            col_offs[c] = faces.offs[run.index(gg)]
        f = faces.store.strip(axis, g, side, r * b, r * b + h)
        s = np.empty((h, W), np.int64)
        _fill_tiles(s, f, col_offs, b, faces.store.stride(h), lut, use_lut)
        return s

    prevA = prevB = None
    curA, curB = strip(0, "hi"), strip(0, "lo")
    for r in range(nr):
        nxtA, nxtB = (strip(r + 1, "hi"), strip(r + 1, "lo")) if r + 1 < nr else (None, None)
        h = curA.shape[0]
        A = np.zeros((h + 2, W), np.int64); B = np.zeros((h + 2, W), np.int64)
        A[1:h + 1] = curA; B[1:h + 1] = curB
        if prevA is not None:
            A[0] = prevA[-1]; B[0] = prevB[-1]
        if nxtA is not None:
            A[h + 1] = nxtA[0]; B[h + 1] = nxtB[0]
        fn(A, B, h, r, r * b)
        prevA, prevB, curA, curB = curA, curB, nxtA, nxtB


def merge(run, threads=10):
    st = status(run)
    if st["pass1_done"] < st["blocks"]:
        raise RuntimeError(f"pass 1 incomplete: {st['pass1_done']} of {st['blocks']} blocks")
    if (run.d / "merge" / "done").exists():
        return json.loads((run.d / "merge" / "info.json").read_text()) | {"skipped": True}
    t0 = time.perf_counter()
    m = run.meta
    nblk = len(run.blocks)
    counts = np.zeros(nblk, np.int64)
    with ThreadPoolExecutor(threads) as ex:
        heads = list(ex.map(lambda i: read_header(run.bfile(i)), range(nblk)))
    for i in range(nblk):
        counts[i] = heads[i][0]
    offs = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    n_prov = int(counts.sum())
    faces = Faces(run, offs)
    sh = E.SH[m["conn"]]
    dummy = np.zeros(1, np.int64)
    nmax = np.int64(n_prov + 1)
    T = {"n_provisional": n_prov, "read_counts_s": round(time.perf_counter() - t0, 3)}

    def pairs_task(pg):
        axis, g = pg
        acc = {"out": np.empty((1024, 2), np.int64), "m": 0}

        def fn(A, B, h, r, row0):
            acc["out"], acc["m"] = _strip_pairs(A, B, h, sh, acc["out"], acc["m"])
        _walk_plane(run, faces, axis, g, dummy, False, fn)
        return _dedup(acc["out"][:acc["m"]], nmax)

    t = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        plist = list(ex.map(pairs_task, _planes(run)))
    T["pairs_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    par = np.arange(n_prov + 1, dtype=np.int64)
    n_pairs = 0
    for p in plist:
        _uf_pairs(par, p); n_pairs += len(p)
    del plist
    final, n_obj = _number(par)
    del par
    T["n_pairs"] = n_pairs; T["uf_s"] = round(time.perf_counter() - t, 3)

    # property table
    t = time.perf_counter()
    full = m["props"] in ("full", "all"); moments = m["props"] == "all"
    kind = FULL_KIND if full else BASIC_KIND
    table = np.zeros((n_obj, len(kind)))
    table[:, kind == 1] = 1e18 if full else np.inf
    table[:, kind == 2] = -1e18 if full else -np.inf

    def read_st(i):
        if counts[i] == 0:
            return i, None
        return i, read_section(run.bfile(i), "st", heads[i])

    with ThreadPoolExecutor(threads) as ex:
        if full:                                     # moment columns 22-50: see _props.shift_rows
            ref = np.zeros((n_obj, 3)); seen = np.zeros(n_obj, np.bool_)
        for i, st in ex.map(read_st, range(nblk)):
            if st is not None:
                ids = final[offs[i] + 1: offs[i] + counts[i] + 1]
                if full:
                    st = np.array(st)
                    o = [sl.start for sl in run.blocks[i]]
                    P6.shift_rows(st, ids, o[0], o[1], o[2], ref, seen, moments)
                _accumulate(table, st, ids, kind)
    if full:
        P6.to_bbox(table, ref, moments)
        if not moments:
            table[:, P6.MOMENT_ONLY_COLS] = np.nan
    T["table_s"] = round(time.perf_counter() - t, 3)

    if full:
        t = time.perf_counter()
        conn = m["conn"]; do_euler = conn == 26
        _boundary(run, faces, final, True, n_obj, do_euler, P6.LUT[26], table, threads)
        if not do_euler:
            table[:, 21] = np.nan
        if not m["grey"]:
            table[:, P6.GREY_COLS] = np.nan
        T["boundary_s"] = round(time.perf_counter() - t, 3)

    _atomic_save_npy(run.d / "merge" / "final.npy", final)
    _atomic_save_npy(run.d / "merge" / "offs.npy", offs)
    _atomic_save_npy(run.d / "merge" / "counts.npy", counts)
    _atomic_save_npy(run.d / "merge" / "table.npy", table)
    T["merge_s"] = round(time.perf_counter() - t0, 3)
    T["n_objects"] = int(n_obj)
    if m.get("hull"):                                # after merge_s: timed on its own
        t = time.perf_counter()

        def read_hull(i):
            z = np.load(run.d / "hull" / f"{i}.npz")
            return final[offs[i] + z["ids"]], z["pts"]
        with ThreadPoolExecutor(threads) as ex:
            hp = list(ex.map(read_hull, range(nblk)))
        hv, hf = H.finish(np.concatenate([a for a, _ in hp]), np.concatenate([b for _, b in hp]), n_obj, threads)
        del hp
        _atomic_save_npy(run.d / "merge" / "hull.npy", np.stack([hv, hf], 1))
        T["hull_s"] = round(time.perf_counter() - t, 3)
    tmp = run.d / "merge" / "info.json.tmp"; tmp.write_text(json.dumps(T)); os.replace(tmp, run.d / "merge" / "info.json")
    _touch(run.d / "merge" / "done")
    return T


def _boundary(run, faces, lut, use_lut, n_obj, do_euler, lut_e, table, threads):
    """Add surface faces and Euler windows on internal block boundaries to table columns 20 and 21."""
    starts = [set(range(run.meta["block"], n, run.meta["block"])) for n in run.shape]

    def bnd_task(pg):
        axis, g = pg
        o0, o1 = [a for a in range(3) if a != axis]
        H, W = run.shape[o0], run.shape[o1]
        skip_row = np.array([(o0 < axis) and ((i + 1) in starts[o0]) for i in range(-1, H)], np.bool_)
        skip_col = np.array([(o1 < axis) and ((j + 1) in starts[o1]) for j in range(-1, W)], np.bool_)
        bm = P6._bitmap(axis)
        surf = np.zeros(n_obj); eul = np.zeros(n_obj)

        def fn(A, B, h, r, row0):
            _strip_boundary(A, B, h, r == 0, row0, surf, eul, do_euler, lut_e, bm, skip_row, skip_col)
        _walk_plane(run, faces, axis, g, lut, use_lut, fn)
        return surf, eul

    # per-plane arrays are summed as they arrive (n_obj floats each; per-thread sums would be leaner)
    with ThreadPoolExecutor(threads) as ex:
        for surf, eul in ex.map(bnd_task, _planes(run)):
            table[:, 20] += surf
            table[:, 21] += eul


# ----------------------------------------------------------------------------- properties from a label Zarr

def regionprops(d, labels, grey=None, conn=26, block=256, threads=10, columns="full", hull=False):
    """Full property table from a label Zarr (global ids). Restartable like a labelling run: blocks/<i>.blk
    holds the block's global ids, partial rows and faces (global ids). Euler number for conn 6 and 26.
    columns="basic": count, centroid sums, extents and moments only (no surface, Euler or boundary pass);
    "all": "full" plus the third-order and weighted higher-order sums."""
    moments = columns == "all"
    columns = "full" if columns == "all" else columns
    d = Path(d)
    (d / "blocks").mkdir(parents=True, exist_ok=True)
    lab_a = _open(str(labels)); grey_a = _open(str(grey) if grey is not None else None)
    meta = {"shape": list(lab_a.shape), "block": block, "conn": conn, "props": "full", "labels": str(labels),
            "grey": str(grey) if grey else None}
    if hull:
        meta["hull"] = True
        (d / "hull").mkdir(exist_ok=True)
    if not (d / "meta.json").exists():
        FaceStore(d, tuple(lab_a.shape), block, True)
        (d / "meta.json").write_text(json.dumps(meta))
    run = Run(d)
    store = run.faces()
    do_euler = conn in (6, 26) and columns == "full"
    lut_e = P6.LUT.get(conn, P6.LUT[26])
    T = {}
    t0 = time.perf_counter()

    def task(i):
        if run.bfile(i).exists():
            return 0
        sl = run.blocks[i]
        L = np.ascontiguousarray(np.asarray(lab_a[sl]))
        g = _grey(grey_a[sl]) if grey_a is not None else None
        loc, ids = P6.relabel_block(L)
        lo, hi = _edges(sl, run.shape)
        off = [s.start for s in sl]
        st = P6.props_block2(loc, len(ids), g if g is not None else loc, g is not None, off[0], off[1], off[2],
                             lo, hi, do_euler, lut_e, conn == 26, moments)
        if hull:
            hid, hp = H.block_points(loc, len(ids), off, ids)
            _atomic_save_npz(d / "hull" / f"{i}.npz", False, ids=hid, pts=hp)
        store.write(sl, {("lo", 0): L[0], ("hi", 0): L[-1], ("lo", 1): L[:, 0], ("hi", 1): L[:, -1],
                         ("lo", 2): L[:, :, 0], ("hi", 2): L[:, :, -1]})
        save_block(run.bfile(i), len(ids), False, ids=ids, st=st)
        return 0

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(task, range(len(run.blocks))))
    T["blocks_s"] = round(time.perf_counter() - t0, 3)
    t = time.perf_counter()

    def read(i):
        h = read_header(run.bfile(i))
        return read_section(run.bfile(i), "ids", h), read_section(run.bfile(i), "st", h)
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(read, range(len(run.blocks))))
    n_obj = int(max((int(p[0].max()) for p in parts if len(p[0])), default=0))
    table = np.zeros((n_obj, P6.NC))
    table[:, FULL_KIND == 1] = 1e18; table[:, FULL_KIND == 2] = -1e18
    ref = np.zeros((n_obj, 3)); seen = np.zeros(n_obj, np.bool_)
    for i, (ids, st) in enumerate(parts):          # block order: see _props.shift_rows
        if len(ids):
            st = np.array(st)
            o = [sl.start for sl in run.blocks[i]]
            P6.shift_rows(st, ids, o[0], o[1], o[2], ref, seen, moments)
            _accumulate(table, st, ids, FULL_KIND)
    P6.to_bbox(table, ref, moments)
    if not moments:
        table[:, P6.MOMENT_ONLY_COLS] = np.nan
    del parts
    T["table_s"] = round(time.perf_counter() - t, 3)
    t = time.perf_counter()
    if columns == "full":
        faces = Faces(run, np.zeros(len(run.blocks), np.int64))
        _boundary(run, faces, np.zeros(1, np.int64), False, n_obj, do_euler, lut_e, table, threads)
    else:
        table[:, 20] = np.nan
    if not do_euler:
        table[:, 21] = np.nan
    if grey is None:
        table[:, P6.GREY_COLS] = np.nan
    T["boundary_s"] = round(time.perf_counter() - t, 3)
    if hull:                                         # T["hull"]: [n_obj, 2] convex volume, Feret diameter
        t = time.perf_counter()
        hp = [np.load(d / "hull" / f"{i}.npz") for i in range(len(run.blocks))]
        hv, hf = H.finish(np.concatenate([z["ids"] for z in hp]), np.concatenate([z["pts"] for z in hp]),
                          n_obj, threads)
        T["hull"] = np.stack([hv, hf], 1)
        T["hull_s"] = round(time.perf_counter() - t, 3)
    T["total_s"] = round(time.perf_counter() - t0, 3)
    T["n_objects"] = n_obj
    return table, T


# ----------------------------------------------------------------------------- pass 3

def pass3(run, blocks=None, threads=10):
    m = run.meta
    if not (run.d / "merge" / "done").exists():
        raise RuntimeError("merge not done")
    final = np.load(run.d / "merge" / "final.npy", mmap_mode="r")
    offs = np.load(run.d / "merge" / "offs.npy"); counts = np.load(run.d / "merge" / "counts.npy")
    src = _open(m["src"]); loc_store = _open(m["store_local"])
    out = _open_rw(m["out"])
    pyr = [(_open_rw(p), f) for p, f in m.get("pyramid", [])]
    todo = [i for i in (blocks if blocks is not None else range(len(run.blocks)))
            if not (run.d / "pass3" / f"{i}.done").exists()]

    def task(i):
        sl = run.blocks[i]
        n = int(counts[i])
        lut = np.zeros(n + 1, np.int64)
        lut[1:] = final[offs[i] + 1: offs[i] + n + 1]
        if loc_store is not None:
            lab = np.asarray(loc_store[sl])
        else:
            msk = _mask(src[sl], m.get("foreground"))
            lab = label_block(msk, m["conn"], [s.start for s in sl], m["kernel"])[0]
        res = _map(lab, lut, np.empty(lab.shape, np.uint32))
        out[sl] = res
        for arr, f in pyr:
            arr[tuple(slice(s.start // f, s.start // f + -(-(s.stop - s.start) // f)) for s in sl)] = res[::f, ::f, ::f]
        _touch(run.d / "pass3" / f"{i}.done")
        return 0

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(task, todo))
    return len(todo)


def status(run):
    nb_ = len(run.blocks)
    p1 = sum(1 for _ in (run.d / "blocks").glob("[0-9]*.blk"))
    p3 = sum(1 for _ in (run.d / "pass3").glob("*.done"))
    return {"blocks": nb_, "pass1_done": p1, "merge_done": (run.d / "merge" / "done").exists(),
            "pass3_done": p3 if run.meta["out"] else None}


def load_table(run):
    return np.load(run.d / "merge" / "table.npy")


def warm():
    E.warm(); P6.warm(); H.warm()
    s = np.zeros((4, 4), np.int64); f = np.zeros((2, 2), np.uint32)
    _fill(s, 0, 0, f, 0, np.zeros(1, np.int64), False)
    _fill_strip(s, f, np.zeros(1, np.int64), 2, np.zeros(1, np.int64), False)
    _fill_tiles(s, np.zeros(16, np.uint32), np.zeros(2, np.int64), 2, 4, np.zeros(1, np.int64), False)
    o, k = _strip_pairs(s, s, 2, E.SH[26], np.empty((4, 2), np.int64), 0)
    _dedup(o[:k], np.int64(10))
    _strip_boundary(s, s, 2, True, 0, np.zeros(1), np.zeros(1), True, P6.LUT[26], P6._bitmap(0),
                    np.zeros(8, np.bool_), np.zeros(8, np.bool_))
    par = np.arange(3, dtype=np.int64)
    _uf_pairs(par, np.zeros((0, 2), np.int64)); _number(par)
    _accumulate(np.zeros((1, 10)), np.zeros((0, 10)), np.zeros(0, np.int64), BASIC_KIND)
    _map(np.zeros((2, 2, 2), np.uint32), np.zeros(1, np.int64), np.zeros((2, 2, 2), np.uint32))


def run_all(run, threads=10):
    T = {}
    t = time.perf_counter(); pass1(run, threads=threads); T["pass1_s"] = round(time.perf_counter() - t, 3)
    T.update(merge(run, threads=threads))
    if run.meta["out"]:
        t = time.perf_counter(); pass3(run, threads=threads); T["pass3_s"] = round(time.perf_counter() - t, 3)
    return T


def _part(s, n):
    i, k = (int(v) for v in s.split("/"))
    return range(i * n // k, (i + 1) * n // k)


def _range(s, n):
    if s is None:
        return None
    a, b = s.split(":")
    return range(int(a or 0), min(int(b or n), n))

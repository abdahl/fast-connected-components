"""Exactness checks between label images.

same_partition(a, b): do two label images describe the same objects (same foreground, and a one-to-one
map between their ids)? Chunk-parallel and compiled, so it runs on volumes far larger than memory. The
kernels are copied from the tested pilot oracle (pilot/verify_fast.py).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

MULT = np.int64(-7046029254386353131)


@nb.njit(nogil=True, cache=True)
def chunk_pairs(a, b, nb1):
    """-> (pairs [k, 2], foreground count, foreground masks equal)."""
    fa = a.reshape(-1); fb = b.reshape(-1)
    cap = 1 << 12
    keys = np.full(cap, -1, np.int64)
    out = np.empty((256, 2), np.int64)
    k = 0; fg = 0; last = np.int64(-1)
    for i in range(fa.shape[0]):
        x = np.int64(fa[i]); y = np.int64(fb[i])
        if (x == 0) != (y == 0):
            return out[:0], fg, False
        if x == 0:
            continue
        fg += 1
        key = x * nb1 + y
        if key == last:
            continue
        last = key
        h = (key * MULT) & (cap - 1)
        while keys[h] != -1 and keys[h] != key:
            h = (h + 1) & (cap - 1)
        if keys[h] == key:
            continue
        keys[h] = key
        if k == out.shape[0]:
            o2 = np.empty((2 * k, 2), np.int64); o2[:k] = out; out = o2
        out[k, 0] = x; out[k, 1] = y; k += 1
        if 2 * k > cap:
            cap *= 2
            keys = np.full(cap, -1, np.int64)
            for j in range(k):
                kk = out[j, 0] * nb1 + out[j, 1]
                hh = (kk * MULT) & (cap - 1)
                while keys[hh] != -1:
                    hh = (hh + 1) & (cap - 1)
                keys[hh] = kk
    return out[:k], fg, True


@nb.njit(cache=True)
def one_to_one(pairs, na, nb_):
    ab = np.zeros(na + 1, np.int64); ba = np.zeros(nb_ + 1, np.int64)
    for k in range(pairs.shape[0]):
        x = pairs[k, 0]; y = pairs[k, 1]
        if x > na or y > nb_:
            return False, ab
        if (ab[x] != 0 and ab[x] != y) or (ba[y] != 0 and ba[y] != x):
            return False, ab
        ab[x] = y; ba[y] = x
    for x in range(1, na + 1):
        if ab[x] == 0:
            return False, ab
    return True, ab


def _open(x):
    from . import _api
    return _api._array(x)


def same_partition(a, b, *, chunk=256, threads=None, return_map=False):
    """True if a and b label the same objects (any numbering). a, b: numpy arrays, Zarr arrays or paths.
    Returns a dict: same, n_a, n_b, foreground_voxels, n_pairs (and map: a-id -> b-id with return_map)."""
    import os
    A, B = _open(a), _open(b)
    if A.shape != B.shape:
        return {"same": False, "reason": "shapes differ"}
    sh = A.shape
    idx = [(z, y, x) for z in range(0, sh[0], chunk) for y in range(0, sh[1], chunk) for x in range(0, sh[2], chunk)]
    na = nb_ = 0
    res = []

    def task(i):
        sl = tuple(slice(v, min(v + chunk, s)) for v, s in zip(i, sh))
        ca = np.ascontiguousarray(np.asarray(A[sl])); cb = np.ascontiguousarray(np.asarray(B[sl]))
        ma, mb = int(ca.max(initial=0)), int(cb.max(initial=0))
        return chunk_pairs(ca, cb, np.int64(mb + 1)), ma, mb
    with ThreadPoolExecutor(threads or os.cpu_count()) as ex:
        for (p, fg, eq), ma, mb in ex.map(task, idx):
            res.append((p, fg, eq)); na = max(na, ma); nb_ = max(nb_, mb)
    fg = sum(r[1] for r in res)
    out = {"n_a": na, "n_b": nb_, "foreground_voxels": int(fg)}
    if not all(r[2] for r in res):
        return out | {"same": False, "reason": "foreground differs"}
    pairs = np.concatenate([r[0] for r in res]) if res else np.empty((0, 2), np.int64)
    pairs = np.unique(pairs, axis=0) if len(pairs) else pairs
    # ids that never occur (gaps in the numbering) are allowed: check the map only over ids that occur
    ok, ab = one_to_one_present(pairs, na, nb_)
    out |= {"same": bool(ok), "n_pairs": int(len(pairs))}
    if return_map:
        out["map"] = ab
    return out


@nb.njit(cache=True)
def one_to_one_present(pairs, na, nb_):
    """Like one_to_one, but ids absent from both images are not required to map."""
    ab = np.zeros(na + 1, np.int64); ba = np.zeros(nb_ + 1, np.int64)
    for k in range(pairs.shape[0]):
        x = pairs[k, 0]; y = pairs[k, 1]
        if (ab[x] != 0 and ab[x] != y) or (ba[y] != 0 and ba[y] != x):
            return False, ab
        ab[x] = y; ba[y] = x
    return True, ab

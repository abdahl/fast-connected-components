"""Optional GPU block labelling on the GPU with OpenCL (pyopencl); runs on Apple and NVIDIA OpenCL devices.

Union-find on voxel indices (int32; a block may hold up to 2^31 - 1 voxels):
  init     par[i] = i for foreground, -1 for background
  unite    every foreground voxel joins each already-scanned foreground neighbour (3 / 9 / 13 offsets for
           6 / 18 / 26-connectivity; at 26 only (z-1, y, x) when that one is foreground, since all the other
           earlier neighbours touch it); a union links the larger root under the smaller one with atomic_min
           and retries until both voxels share a root. Every root is therefore the smallest voxel index
           (first voxel in raster order) of its component.
  flatten  par[i] = root of i
  number   one work item per x-row counts the roots in its row; the host takes an exclusive prefix sum of
           the row counts; a second pass gives the roots consecutive labels in raster order, so local labels
           are numbered by first voxel, like scipy and the CPU kernels.
  relabel  lab[i] = label of par[i]
The device has 32-bit atomics only, so the per-label statistics (count, coordinate sums, extents) are
computed on the CPU from the pulled labels by a compiled pass; faces are sliced on the CPU.
"""
from __future__ import annotations

import threading

import numba as nb
import numpy as np
import pyopencl as cl

SRC = r"""
#define IDX(z, y, x) ((((z) * Y) + (y)) * X + (x))

inline int find_root(__global volatile int *p, int x) {
    int n = p[x];
    while (n != x) { x = n; n = p[x]; }
    return x;
}

__kernel void init(__global const uchar *m, __global int *p) {
    int i = get_global_id(0);
    p[i] = m[i] ? i : -1;
}

__kernel void unite(__global const uchar *m, __global volatile int *p, const int Z, const int Y, const int X,
                    __constant int *off, const int noff, const int conn26) {
    int i = get_global_id(0);
    if (!m[i]) return;
    int x = i % X; int t = i / X; int y = t % Y; int z = t / Y;
    int k0 = 0, k1 = noff;
    /* 26-connectivity: every earlier neighbour touches (z-1, y, x); if it is foreground one union is enough.
       The offsets are ordered so that (-1, 0, 0) is entry 4 (see _offsets). */
    if (conn26 && z > 0 && m[i - Y * X]) { k0 = 4; k1 = 5; }
    for (int k = k0; k < k1; k++) {
        int zz = z + off[3 * k], yy = y + off[3 * k + 1], xx = x + off[3 * k + 2];
        if (zz < 0 || yy < 0 || xx < 0 || zz >= Z || yy >= Y || xx >= X) continue;
        int j = IDX(zz, yy, xx);
        if (!m[j]) continue;
        int a = i, b = j;
        while (1) {
            a = find_root(p, a); b = find_root(p, b);
            if (a == b) break;
            if (a > b) { int s = a; a = b; b = s; }
            int old = atomic_min(&p[b], a);
            if (old == b) break;
            b = old;
        }
    }
}

__kernel void flatten(__global volatile int *p) {
    int i = get_global_id(0);
    if (p[i] >= 0) p[i] = find_root(p, i);
}

__kernel void row_count(__global const int *p, __global int *cnt, const int X) {
    int r = get_global_id(0);
    int base = r * X, c = 0;
    for (int x = 0; x < X; x++) c += (p[base + x] == base + x);
    cnt[r] = c;
}

__kernel void row_number(__global const int *p, __global const int *start, __global uint *lab, const int X) {
    int r = get_global_id(0);
    int base = r * X, k = start[r];
    for (int x = 0; x < X; x++) {
        int i = base + x;
        if (p[i] == i) lab[i] = (uint)(++k);
    }
}

__kernel void relabel(__global const int *p, __global uint *lab) {
    int i = get_global_id(0);
    int r = p[i];
    if (r < 0) lab[i] = 0;
    else if (r != i) lab[i] = lab[r];
}
"""


def _offsets(conn):
    out = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dz, dy, dx) >= (0, 0, 0):          # keep the 13 'earlier' neighbours only
                    continue
                k = abs(dz) + abs(dy) + abs(dx)
                if (conn == 6 and k == 1) or (conn == 18 and k <= 2) or conn == 26:
                    out.append((dz, dy, dx))
    return np.array(out, np.int32).reshape(-1)


class GPULabeler:
    """One OpenCL context and queue; buffers cached per block shape. label() is serialised by a lock so
    several CPU threads can share the device (they overlap reading, statistics and writing with it)."""

    def __init__(self, device_index=0):
        plat = cl.get_platforms()[0]
        self.dev = plat.get_devices(device_type=cl.device_type.GPU)[device_index]
        self.ctx = cl.Context([self.dev])
        self.q = cl.CommandQueue(self.ctx)
        self.prg = cl.Program(self.ctx, SRC).build()
        self.k = {n: getattr(self.prg, n) for n in ("init", "unite", "flatten", "row_count", "row_number", "relabel")}
        self.offs = {c: cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=_offsets(c))
                     for c in (6, 18, 26)}
        self.bufs = {}
        self.lock = threading.Lock()
        self.t = {"push": 0.0, "kernels": 0.0, "pull": 0.0}

    def _buffers(self, shape):
        if shape not in self.bufs:
            n = int(np.prod(shape)); rows = shape[0] * shape[1]
            mf = cl.mem_flags
            self.bufs[shape] = (cl.Buffer(self.ctx, mf.READ_ONLY, n), cl.Buffer(self.ctx, mf.READ_WRITE, 4 * n),
                                cl.Buffer(self.ctx, mf.READ_WRITE, 4 * n), cl.Buffer(self.ctx, mf.READ_WRITE, 4 * rows),
                                cl.Buffer(self.ctx, mf.READ_ONLY, 4 * rows))
        return self.bufs[shape]

    def try_label(self, m, conn):
        """Label on the device if it is free right now; otherwise return None (caller uses the CPU)."""
        if not self.lock.acquire(blocking=False):
            return None
        self.lock.release()
        return self.label(m, conn)

    def label(self, m, conn):
        """m: uint8 C-contiguous block. Returns (labels uint32, n)."""
        import time
        Z, Y, X = m.shape
        n = m.size; rows = Z * Y
        assert n < 2**31
        lab = np.empty(m.shape, np.uint32)
        cnt = np.empty(rows, np.int32)
        with self.lock:
            bm, bp, bl, bc, bs = self._buffers(m.shape)
            t0 = time.perf_counter()
            cl.enqueue_copy(self.q, bm, np.ascontiguousarray(m, np.uint8)).wait()
            t1 = time.perf_counter()
            self.k["init"](self.q, (n,), None, bm, bp)
            noff = len(_offsets(conn)) // 3
            self.k["unite"](self.q, (n,), None, bm, bp, np.int32(Z), np.int32(Y), np.int32(X), self.offs[conn], np.int32(noff),
                            np.int32(conn == 26))
            self.k["flatten"](self.q, (n,), None, bp)
            self.k["row_count"](self.q, (rows,), None, bp, bc, np.int32(X))
            cl.enqueue_copy(self.q, cnt, bc).wait()
            start = np.zeros(rows, np.int32)
            np.cumsum(cnt[:-1], out=start[1:])
            total = int(start[-1] + cnt[-1]) if rows else 0
            cl.enqueue_copy(self.q, bs, start)
            self.k["row_number"](self.q, (rows,), None, bp, bs, bl, np.int32(X))
            self.k["relabel"](self.q, (n,), None, bp, bl)
            self.q.finish()
            t2 = time.perf_counter()
            cl.enqueue_copy(self.q, lab, bl).wait()
            t3 = time.perf_counter()
            self.t["push"] += t1 - t0; self.t["kernels"] += t2 - t1; self.t["pull"] += t3 - t2
        return lab, total


@nb.njit(nogil=True, cache=True)
def basic_stats(lab, n, oz, oy, ox):
    """count, sum z/y/x, min z/y/x, max z/y/x per local label 1..n (global coordinates)."""
    P = np.zeros((n, 10))
    for j in range(n):
        P[j, 4] = P[j, 5] = P[j, 6] = 1e18
        P[j, 7] = P[j, 8] = P[j, 9] = -1e18
    Z, Y, X = lab.shape
    for z in range(Z):
        for y in range(Y):
            for x in range(X):
                l = lab[z, y, x]
                if l == 0:
                    continue
                j = l - 1
                gz = z + oz; gy = y + oy; gx = x + ox
                P[j, 0] += 1; P[j, 1] += gz; P[j, 2] += gy; P[j, 3] += gx
                if gz < P[j, 4]: P[j, 4] = gz
                if gy < P[j, 5]: P[j, 5] = gy
                if gx < P[j, 6]: P[j, 6] = gx
                if gz > P[j, 7]: P[j, 7] = gz
                if gy > P[j, 8]: P[j, 8] = gy
                if gx > P[j, 9]: P[j, 9] = gx
    return P


_G = None


def labeler():
    global _G
    if _G is None:
        _G = GPULabeler()
    return _G


def label_block(m, conn, off):
    """Same outputs as qimcc._core.label_block: (labels, n, stats [n, 10], faces)."""
    from ._core import _faces
    lab, n = labeler().label(m, conn)
    st = basic_stats(lab, n, off[0], off[1], off[2])
    return lab, n, st, _faces(lab)


_HYB = {"gpu": 0, "cpu": 0}
_EST = {"gpu": None, "cpu": None, "waiting": 0}
_EST_LOCK = threading.Lock()


def _update(key, dt):
    with _EST_LOCK:
        e = _EST[key]
        _EST[key] = dt if e is None else 0.8 * e + 0.2 * dt


def label_block_hybrid(m, conn, off, cpu_kernel):
    """GPU or the CPU kernel on this thread, whichever is expected to finish the block sooner: queue for
    the device when (threads already waiting + 1) x GPU time per block < CPU time per block (running
    averages, per voxel); until both are known, try the device if free. Identical outputs either way."""
    import time
    from . import _core as nbcc
    from ._core import _faces
    G = labeler()
    nvox = m.size
    with _EST_LOCK:
        tg, tc, w = _EST["gpu"], _EST["cpu"], _EST["waiting"]
        use_gpu = None
        if tg is not None and tc is not None:
            use_gpu = (w + 1) * tg < tc
            if use_gpu:
                _EST["waiting"] += 1
    if use_gpu is None:
        t = time.perf_counter()
        r = G.try_label(m, conn)
        if r is not None:
            _update("gpu", (time.perf_counter() - t) / nvox)
    elif use_gpu:
        t = time.perf_counter()
        try:
            r = G.label(m, conn)                       # waits for the device
        finally:
            with _EST_LOCK:
                _EST["waiting"] -= 1
        # service time only (excluding the wait) would be better; total includes queueing, which keeps
        # the estimate conservative
        _update("gpu", (time.perf_counter() - t) / nvox / max(1, w + 1))
    else:
        r = None
    if r is None:
        t = time.perf_counter()
        out = nbcc.label_block(m, conn, off, cpu_kernel)
        _update("cpu", (time.perf_counter() - t) / nvox)
        _HYB["cpu"] += 1
        return out
    _HYB["gpu"] += 1
    lab, n = r
    return lab, n, basic_stats(lab, n, off[0], off[1], off[2]), _faces(lab)


def warm():
    m = np.zeros((4, 5, 6), np.uint8); m[1, 1, 1] = m[2, 2, 2] = 1
    for c in (6, 18, 26):
        label_block(m, c, [0, 0, 0])

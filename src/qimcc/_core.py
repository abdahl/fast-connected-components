"""Block labelling kernels and small compiled helpers.

The labeller is a single raster scan over a padded block with a decision tree over the already-visited
neighbours (26- and 18-connectivity) or a plain neighbour scan (6-connectivity), union-find on provisional
labels, then a pass that flattens the trees, numbers components 1..n in order of their first voxel and
collects 10 statistics per component (count, coordinate sums, extents, in global coordinates).
The compiled functions are copied verbatim from the tested pilot modules (pilot/nbcc.py, e2e3.py,
fcc_proto.py, qimcc_proto.py); only module references were rewritten.
"""
from __future__ import annotations

import numba as nb
import numpy as np

def _backward(conn):
    off = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dz, dy, dx) >= (0, 0, 0):
                    continue  # keep only neighbours earlier in raster order
                d = abs(dz) + abs(dy) + abs(dx)
                if conn == 6 and d > 1 or conn == 18 and d > 2:
                    continue
                off.append((dz, dy, dx))
    return np.array(off, np.int64)


BACK = {c: _backward(c) for c in (6, 18, 26)}


@nb.njit(nogil=True, cache=True, inline="always")
def _find(par, a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


def _shifts(conn):
    if conn == 6:
        return [(0, 0)]
    if conn == 18:
        return [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
    return [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


SH = {c: np.array(_shifts(c), np.int64) for c in (6, 18, 26)}



@nb.njit(nogil=True, cache=True, inline="always")
def _find32(par, a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


@nb.njit(nogil=True, cache=True, inline="always")
def _union32(par, a, b):
    ra = _find32(par, a); rb = _find32(par, b)
    if ra < rb:
        par[rb] = ra
        return ra
    if rb < ra:
        par[ra] = rb
        return rb
    return ra


@nb.njit(nogil=True, cache=True)
def _flatten_stats(lab, par, nxt, oz, oy, ox):
    """Consecutive ids in order of creation; relabel the (unpadded) volume; per-voxel stats."""
    Z, Y, X = lab.shape
    fin = np.zeros(nxt, np.uint32)
    n = 0
    for i in range(1, nxt):
        r = _find32(par, i)
        if r == i:
            n += 1
            fin[i] = n
        else:
            fin[i] = fin[r]
    st = np.zeros((n, 10))
    for j in range(n):
        st[j, 4] = st[j, 5] = st[j, 6] = 1e18
        st[j, 7] = st[j, 8] = st[j, 9] = -1e18
    for z in range(Z):
        gz = z + oz
        for y in range(Y):
            gy = y + oy
            for x in range(X):
                l = lab[z, y, x]
                if l == 0:
                    continue
                f = fin[l]
                lab[z, y, x] = f
                j = f - 1
                gx = x + ox
                st[j, 0] += 1; st[j, 1] += gz; st[j, 2] += gy; st[j, 3] += gx
                if gz < st[j, 4]: st[j, 4] = gz
                if gy < st[j, 5]: st[j, 5] = gy
                if gx < st[j, 6]: st[j, 6] = gx
                if gz > st[j, 7]: st[j, 7] = gz
                if gy > st[j, 8]: st[j, 8] = gy
                if gx > st[j, 9]: st[j, 9] = gx
    return n, st


def _pad(m):
    """Zero border: one plane before z, one row before and after y, one column before and after x."""
    Z, Y, X = m.shape
    p = np.zeros((Z + 1, Y + 2, X + 2), np.uint8)
    p[1:, 1:-1, 1:-1] = m
    return p


@nb.njit(nogil=True, cache=True)
def _scan_padded(p, back, mode):
    """First pass on a padded block. mode 0: generic; 1: (z-1,y,x) shortcut; 2: decision tree.
    Shortcut modes are only valid for 26-connectivity. Returns padded labels, par, nxt."""
    Zp, Yp, Xp = p.shape
    L = np.zeros((Zp, Yp, Xp), np.uint32)
    cap = 1024
    par = np.empty(cap, np.uint32)
    par[0] = 0
    nxt = 1
    nbk = back.shape[0]
    for z in range(1, Zp):
        for y in range(1, Yp - 1):
            prev = np.uint32(0)  # label of (z, y, x-1)
            for x in range(1, Xp - 1):
                if p[z, y, x] == 0:
                    prev = np.uint32(0)
                    continue
                cur = np.uint32(0)
                if mode == 1 or mode == 2:  # 26-connectivity only
                    a = L[z - 1, y, x]
                    if a != 0:
                        L[z, y, x] = a; prev = a
                        continue
                if mode == 2:
                    if prev != 0:
                        # (z,y,x-1) covers every earlier neighbour except the 4 at x+1
                        cur = prev
                        b = L[z - 1, y, x + 1]
                        if b != 0:  # touches (z-1,y-1,x+1), (z-1,y+1,x+1), (z,y-1,x+1)
                            if b != cur: cur = _union32(par, cur, b)
                        else:
                            b = L[z, y - 1, x + 1]
                            if b != 0:  # touches (z-1,y-1,x+1)
                                if b != cur: cur = _union32(par, cur, b)
                            else:
                                b = L[z - 1, y - 1, x + 1]
                                if b != 0 and b != cur: cur = _union32(par, cur, b)
                            b = L[z - 1, y + 1, x + 1]
                            if b != 0 and b != cur: cur = _union32(par, cur, b)
                        L[z, y, x] = cur; prev = cur
                        continue
                    b = L[z, y - 1, x]
                    if b != 0:
                        # (z,y-1,x) covers every earlier neighbour except the 3 at (z-1,y+1,.)
                        cur = b
                        c = L[z - 1, y + 1, x]
                        if c != 0:
                            if c != cur: cur = _union32(par, cur, c)
                        else:
                            c = L[z - 1, y + 1, x - 1]
                            if c != 0 and c != cur: cur = _union32(par, cur, c)
                            c = L[z - 1, y + 1, x + 1]
                            if c != 0 and c != cur: cur = _union32(par, cur, c)
                        L[z, y, x] = cur; prev = cur
                        continue
                if mode == 3:  # 18-connectivity tree (see the nb3 notes below)
                    if prev != 0:
                        cur = prev
                        b = L[z - 1, y, x + 1]
                        if b != 0:
                            if b != cur: cur = _union32(par, cur, b)
                        else:
                            b = L[z, y - 1, x + 1]
                            if b != 0:
                                if b != cur: cur = _union32(par, cur, b)
                            else:
                                b = L[z - 1, y - 1, x]
                                if b != 0 and b != cur: cur = _union32(par, cur, b)
                            b = L[z - 1, y + 1, x]
                            if b != 0 and b != cur: cur = _union32(par, cur, b)
                        L[z, y, x] = cur; prev = cur
                        continue
                    a = L[z - 1, y, x]
                    if a != 0:
                        cur = a
                        if L[z, y - 1, x] == 0:
                            b = L[z, y - 1, x - 1]
                            if b != 0 and b != cur: cur = _union32(par, cur, b)
                            b = L[z, y - 1, x + 1]
                            if b != 0 and b != cur: cur = _union32(par, cur, b)
                        L[z, y, x] = cur; prev = cur
                        continue
                for k in range(nbk):
                    l = L[z + back[k, 0], y + back[k, 1], x + back[k, 2]]
                    if l == 0:
                        continue
                    if cur == 0:
                        cur = l
                    elif l != cur:
                        cur = _union32(par, cur, l)
                if cur == 0:
                    if nxt == cap:
                        p2 = np.empty(cap * 2, np.uint32); p2[:cap] = par; par = p2; cap *= 2
                    par[nxt] = nxt
                    cur = np.uint32(nxt)
                    nxt += 1
                L[z, y, x] = cur; prev = cur
    return L, par, nxt



def block_grid(shape, b):
    return [(slice(i, min(i + b, shape[0])), slice(j, min(j + b, shape[1])), slice(k, min(k + b, shape[2])))
            for i in range(0, shape[0], b) for j in range(0, shape[1], b) for k in range(0, shape[2], b)]


def _faces(lab):
    return {("lo", 0): lab[0].copy(), ("hi", 0): lab[-1].copy(),
            ("lo", 1): lab[:, 0].copy(), ("hi", 1): lab[:, -1].copy(),
            ("lo", 2): lab[:, :, 0].copy(), ("hi", 2): lab[:, :, -1].copy()}



@nb.njit(nogil=True, cache=True)
def _map(lab, lut, out):
    """out = lut[lab] (lut[0] = 0), compiled so it runs without Python's lock."""
    a = lab.reshape(-1); o = out.reshape(-1)
    for i in range(a.shape[0]):
        o[i] = lut[a[i]]
    return out


def _edges(sl, shape):
    lo = np.array([s.start == 0 for s in sl], np.bool_)
    hi = np.array([s.stop == n for s, n in zip(sl, shape)], np.bool_)
    return lo, hi



# kernel names kept from the experiments (stored in run metadata): nb2 = decision tree for 26-connectivity,
# nb4 = decision tree for 18-connectivity, nb1 = plain scan (used for 6-connectivity)
KERNEL = {26: "nb2", 18: "nb4", 6: "nb1"}
_MODE = {26: 2, 18: 3, 6: 0}


def label_block(m, conn, off, method=None):
    """Label one block. m: uint8 C-contiguous mask; off: global offset of the block (z, y, x).
    Returns (local labels uint32, n, stats float64 [n, 10], faces dict)."""
    p = _pad(m)
    L, par, nxt = _scan_padded(p, BACK[conn], _MODE[conn])
    lab = np.ascontiguousarray(L[1:, 1:-1, 1:-1])
    n, st = _flatten_stats(lab, par, nxt, off[0], off[1], off[2])
    return lab, n, st, _faces(lab)


def warm():
    """Compile the kernels (cached on disk by numba after the first run)."""
    m = (np.random.default_rng(1).random((6, 7, 8)) > 0.5).astype(np.uint8)
    for c in (6, 18, 26):
        label_block(m, c, (0, 0, 0))
    _map(np.zeros((2, 2, 2), np.uint32), np.zeros(1, np.int64), np.zeros((2, 2, 2), np.uint32))

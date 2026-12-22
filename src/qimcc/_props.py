"""Per-block region properties, combined exactly across blocks.

Columns of a property row (per object):
   0 count | 1-3 sum z,y,x | 4-6 min z,y,x | 7-9 max z,y,x | 10-15 sum zz,yy,xx,zy,zx,yx
  16 sum I | 17 sum I^2 | 18 min I | 19 max I | 20 surface (voxel faces) | 21 Euler number
  22-31 third-order sums z^a y^b x^c for (a,b,c) in THIRD | 32-34 sum I*z, I*y, I*x
  35-40 sum I*(zz,yy,xx,zy,zx,yx) | 41-50 sum I * third-order terms (same order as 22-31)
Columns 1-15 use global voxel indices. Columns 22-50 are kept relative to a nearby point, so that the
sums stay accurate for small objects far from the volume origin (third-order sums about the origin
would lose about four digits at 10000^3): props_block writes them relative to the block origin,
shift_rows moves each row to its object's reference (the origin of the first block in which the
object was seen) before rows are summed, and to_bbox moves the combined rows to the bounding-box
corner (columns 4-6), which is what the final table holds.

Rules that make the blockwise result exact:
- moments, intensity sums, extents: per block, summed / min / max by object.
- surface = faces between an object voxel and a background voxel or the outside of the volume. Two
  foreground voxels that share a face are always in the same object (at any connectivity), so a face
  counts if and only if the voxel on the other side is background. Faces inside a block and on the
  volume border are counted per block; faces on internal block boundaries are counted at merge time
  from the stored block faces.
- Euler number = sum over all 2x2x2 windows of the zero-padded object of LUT[pattern] (_euler_lut.py).
  A window belongs to the block that holds its anchor (lowest corner) unless it straddles an internal
  block boundary; then it belongs to the first straddled axis (z, then y, then x) and is evaluated at
  merge time from the two global planes on either side of that boundary.
  With 26-connectivity all foreground voxels of a window are one object, so the per-block local labels
  are enough and the Euler number can be fused into pass 1. With 6-connectivity two diagonal voxels of
  a window may be different local labels of the same object, so the Euler number needs global labels:
  it is computed from the label Zarr only. skimage has no 18-connectivity Euler number, so none here.

The compiled functions are copied verbatim from the tested pilot module pilot/e6props.py; only module
references were rewritten.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from . import _core as E
from ._euler_lut import LUT

NC = 51

THIRD = [(3, 0, 0), (0, 3, 0), (0, 0, 3), (2, 1, 0), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2), (0, 1, 2), (1, 1, 1)]
SECOND = [(2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
# raw column of each moment sum z^a y^b x^c (total order <= 3), unweighted and intensity-weighted
MOMENT_COL = {(0, 0, 0): 0, (1, 0, 0): 1, (0, 1, 0): 2, (0, 0, 1): 3,
              **{e: 10 + k for k, e in enumerate(SECOND)}, **{e: 22 + k for k, e in enumerate(THIRD)}}
WMOMENT_COL = {(0, 0, 0): 16, (1, 0, 0): 32, (0, 1, 0): 33, (0, 0, 1): 34,
               **{e: 35 + k for k, e in enumerate(SECOND)}, **{e: 41 + k for k, e in enumerate(THIRD)}}
GREY_COLS = list(range(16, 20)) + list(range(32, 51))
MOMENT_ONLY_COLS = list(range(22, 32)) + list(range(35, 51))     # computed only with properties='all'


SUM_COLS = [0, 1, 2, 3, 10, 11, 12, 13, 14, 15, 16, 17, 20, 21] + list(range(22, 51))


MIN_COLS = [4, 5, 6, 18]


MAX_COLS = [7, 8, 9, 19]


@nb.njit(nogil=True, cache=True)
def props_block(loc, n, grey, use_grey, oz, oy, ox, lo, hi, do_euler, lut, moments):
    """loc: local labels 1..n (uint32). lo/hi: bool[3], block touches the volume's low/high edge.
    moments: also the third-order and the weighted second- and third-order sums (properties='all')."""
    Z, Y, X = loc.shape
    P = np.zeros((n, NC))
    for j in range(n):
        P[j, 4] = P[j, 5] = P[j, 6] = P[j, 18] = 1e18
        P[j, 7] = P[j, 8] = P[j, 9] = P[j, 19] = -1e18
    for z in range(Z):
        gz = z + oz
        for y in range(Y):
            gy = y + oy
            for x in range(X):
                l = loc[z, y, x]
                if l == 0:
                    continue
                j = l - 1
                gx = x + ox
                P[j, 0] += 1; P[j, 1] += gz; P[j, 2] += gy; P[j, 3] += gx
                if gz < P[j, 4]: P[j, 4] = gz
                if gy < P[j, 5]: P[j, 5] = gy
                if gx < P[j, 6]: P[j, 6] = gx
                if gz > P[j, 7]: P[j, 7] = gz
                if gy > P[j, 8]: P[j, 8] = gy
                if gx > P[j, 9]: P[j, 9] = gx
                P[j, 10] += gz * gz; P[j, 11] += gy * gy; P[j, 12] += gx * gx
                P[j, 13] += gz * gy; P[j, 14] += gz * gx; P[j, 15] += gy * gx
                fz = float(z); fy = float(y); fx = float(x)          # block-local: see shift_rows
                if moments:
                    zz = fz * fz; yy = fy * fy; xx = fx * fx; zy = fz * fy; zx = fz * fx; yx = fy * fx
                    t0 = zz * fz; t1 = yy * fy; t2 = xx * fx; t3 = zz * fy; t4 = zz * fx
                    t5 = yy * fz; t6 = yy * fx; t7 = xx * fz; t8 = xx * fy; t9 = zy * fx
                    P[j, 22] += t0; P[j, 23] += t1; P[j, 24] += t2; P[j, 25] += t3; P[j, 26] += t4
                    P[j, 27] += t5; P[j, 28] += t6; P[j, 29] += t7; P[j, 30] += t8; P[j, 31] += t9
                if use_grey:
                    v = float(grey[z, y, x])
                    P[j, 16] += v; P[j, 17] += v * v
                    if v < P[j, 18]: P[j, 18] = v
                    if v > P[j, 19]: P[j, 19] = v
                    P[j, 32] += v * fz; P[j, 33] += v * fy; P[j, 34] += v * fx
                    if moments:
                        P[j, 35] += v * zz; P[j, 36] += v * yy; P[j, 37] += v * xx
                        P[j, 38] += v * zy; P[j, 39] += v * zx; P[j, 40] += v * yx
                        P[j, 41] += v * t0; P[j, 42] += v * t1; P[j, 43] += v * t2; P[j, 44] += v * t3
                        P[j, 45] += v * t4; P[j, 46] += v * t5; P[j, 47] += v * t6; P[j, 48] += v * t7
                        P[j, 49] += v * t8; P[j, 50] += v * t9
                # surface: 6 faces
                s = 0
                if z > 0:
                    if loc[z - 1, y, x] == 0: s += 1
                elif lo[0]: s += 1
                if z < Z - 1:
                    if loc[z + 1, y, x] == 0: s += 1
                elif hi[0]: s += 1
                if y > 0:
                    if loc[z, y - 1, x] == 0: s += 1
                elif lo[1]: s += 1
                if y < Y - 1:
                    if loc[z, y + 1, x] == 0: s += 1
                elif hi[1]: s += 1
                if x > 0:
                    if loc[z, y, x - 1] == 0: s += 1
                elif lo[2]: s += 1
                if x < X - 1:
                    if loc[z, y, x + 1] == 0: s += 1
                elif hi[2]: s += 1
                P[j, 20] += s
    if do_euler:
        z0 = -1 if lo[0] else 0; z1 = Z - 1 if hi[0] else Z - 2
        y0 = -1 if lo[1] else 0; y1 = Y - 1 if hi[1] else Y - 2
        x0 = -1 if lo[2] else 0; x1 = X - 1 if hi[2] else X - 2
        labs = np.zeros(8, np.int64)
        for z in range(z0, z1 + 1):
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    any_fg = False
                    for b in range(8):
                        zz = z + (b >> 2); yy = y + ((b >> 1) & 1); xx = x + (b & 1)
                        if zz < 0 or yy < 0 or xx < 0 or zz >= Z or yy >= Y or xx >= X:
                            labs[b] = 0
                        else:
                            labs[b] = loc[zz, yy, xx]
                            if labs[b] != 0:
                                any_fg = True
                    if not any_fg:
                        continue
                    _euler_window(labs, P, 21, lut, 1)
    return P


@nb.njit(nogil=True, cache=True, inline="always")
def _euler_window(labs, P, col, lut, base):
    """Add LUT[pattern of label L] to P[L - base, col] for each distinct nonzero label L in the window."""
    for b in range(8):
        L = labs[b]
        if L == 0:
            continue
        first = True
        for c in range(b):
            if labs[c] == L:
                first = False
                break
        if not first:
            continue
        pat = 0
        for c in range(b, 8):
            if labs[c] == L:
                pat |= 1 << c
        P[L - base, col] += lut[pat]


# ---- moment shifts (columns 22-50 between reference points) ------------------------------------
_E = np.array([(a, b, c) for a in range(4) for b in range(4) for c in range(4) if a + b + c <= 3], np.int64)
_UC = np.array([MOMENT_COL[tuple(e)] for e in _E], np.int64)     # unweighted raw column per exponent
_WC = np.array([WMOMENT_COL[tuple(e)] for e in _E], np.int64)    # weighted raw column per exponent
_BIN = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [1, 2, 1, 0], [1, 3, 3, 1]], np.float64)
_IDX = np.full((4, 4, 4), -1, np.int64)
for _k, _e in enumerate(_E):
    _IDX[_e[0], _e[1], _e[2]] = _k


@nb.njit(nogil=True, cache=True)
def _binshift(M, dz, dy, dx, out):
    """out[e] = sum over the points of (c + d)^e given M[e] = sum of c^e (all e of total order <= 3)."""
    pz = np.empty(4); py = np.empty(4); px = np.empty(4)
    pz[0] = py[0] = px[0] = 1.0
    for q in range(1, 4):
        pz[q] = pz[q - 1] * dz; py[q] = py[q - 1] * dy; px[q] = px[q - 1] * dx
    for k in range(_E.shape[0]):
        a = _E[k, 0]; b = _E[k, 1]; c = _E[k, 2]
        s = 0.0
        for i in range(a + 1):
            for j in range(b + 1):
                for l in range(c + 1):
                    s += _BIN[a, i] * _BIN[b, j] * _BIN[c, l] * pz[a - i] * py[b - j] * px[c - l] * M[_IDX[i, j, l]]
        out[k] = s


@nb.njit(nogil=True, cache=True)
def _move(row, az, ay, ax, bz, by, bx, M, R, moments):
    """Columns 22-50 of row: relative to point A -> relative to point B. Orders 0-2 of the unweighted sums
    come from the global columns 0-15 (exact integers within one block row). Without moments only the
    weighted first-order sums (32-34) are held, and moved."""
    if az == bz and ay == by and ax == bx:
        return
    if not moments:
        row[32] += (az - bz) * row[16]; row[33] += (ay - by) * row[16]; row[34] += (ax - bx) * row[16]
        return
    for k in range(_E.shape[0]):
        M[k] = row[_UC[k]] if _E[k, 0] + _E[k, 1] + _E[k, 2] <= 2 else 0.0
    _binshift(M, -az, -ay, -ax, R)                     # orders <= 2 relative to A
    for k in range(_E.shape[0]):
        if _E[k, 0] + _E[k, 1] + _E[k, 2] == 3:
            R[k] = row[_UC[k]]                         # stored third order, relative to A
    _binshift(R, az - bz, ay - by, ax - bx, M)
    for k in range(_E.shape[0]):
        if _E[k, 0] + _E[k, 1] + _E[k, 2] == 3:
            row[_UC[k]] = M[k]
    for k in range(_E.shape[0]):
        R[k] = row[_WC[k]]
    _binshift(R, az - bz, ay - by, ax - bx, M)
    for k in range(_E.shape[0]):
        if _E[k, 0] + _E[k, 1] + _E[k, 2] >= 1:
            row[_WC[k]] = M[k]


@nb.njit(nogil=True, cache=True)
def shift_rows(rows, ids, oz, oy, ox, ref, seen, moments):
    """rows of one block (columns 22-50 relative to the block origin o): move each to its object's
    reference ref[id-1], set to o when the object is seen first. Call in block order before summing."""
    M = np.zeros(_E.shape[0]); R = np.zeros(_E.shape[0])
    for r in range(rows.shape[0]):
        j = ids[r] - 1
        if not seen[j]:
            seen[j] = True
            ref[j, 0] = oz; ref[j, 1] = oy; ref[j, 2] = ox
        _move(rows[r], oz, oy, ox, ref[j, 0], ref[j, 1], ref[j, 2], M, R, moments)
    return 0


@nb.njit(nogil=True, cache=True)
def to_bbox(table, ref, moments):
    """Combined rows: columns 22-50 relative to ref -> relative to the bounding-box corner (columns 4-6)."""
    M = np.zeros(_E.shape[0]); R = np.zeros(_E.shape[0])
    for j in range(table.shape[0]):
        if table[j, 0] > 0:
            _move(table[j], ref[j, 0], ref[j, 1], ref[j, 2], table[j, 4], table[j, 5], table[j, 6], M, R, moments)
    return 0


def combine(ids, rows, n_obj):
    """ids: object id (1..n_obj) per row; rows: [k, NC]. Returns [n_obj, NC]."""
    out = np.zeros((n_obj, NC))
    out[:, MIN_COLS] = 1e18; out[:, MAX_COLS] = -1e18
    j = ids - 1
    for c in SUM_COLS:
        out[:, c] = np.bincount(j, rows[:, c], minlength=n_obj)
    for c in MIN_COLS:
        np.minimum.at(out[:, c], j, rows[:, c])
    for c in MAX_COLS:
        np.maximum.at(out[:, c], j, rows[:, c])
    return out


def _bitmap(axis):
    """bit index for (d_axis, d_row, d_col) in a plane pair of this axis; bit = dz*4 + dy*2 + dx."""
    o0, o1 = [a for a in range(3) if a != axis]
    m = np.zeros((2, 2, 2), np.int64)
    for da in (0, 1):
        for d0 in (0, 1):
            for d1 in (0, 1):
                d = [0, 0, 0]; d[axis] = da; d[o0] = d0; d[o1] = d1
                m[da, d0, d1] = d[0] * 4 + d[1] * 2 + d[2]
    return m


@nb.njit(nogil=True, cache=True)
def relabel_block(L):
    """Global ids -> local ids 1..k in order of first appearance (open-addressing hash, last-id cache).
    Returns (loc uint32, ids int64[k]) with ids[j-1] = global id of local id j."""
    flat = L.reshape(-1)
    loc = np.empty(flat.shape[0], np.uint32)
    cap = 1 << 12
    keys = np.zeros(cap, np.int64); vals = np.zeros(cap, np.uint32)
    ids = np.empty(1024, np.int64)
    k = 0
    last = np.int64(0); lastv = np.uint32(0)
    for i in range(flat.shape[0]):
        g = np.int64(flat[i])
        if g == 0:
            loc[i] = 0
            continue
        if g == last:
            loc[i] = lastv
            continue
        h = (g * np.int64(-7046029254386353131)) & (cap - 1)
        while keys[h] != 0 and keys[h] != g:
            h = (h + 1) & (cap - 1)
        if keys[h] == 0:
            k += 1
            if k > ids.shape[0]:
                i2 = np.empty(2 * ids.shape[0], np.int64); i2[:k - 1] = ids[:k - 1]; ids = i2
            ids[k - 1] = g
            keys[h] = g; vals[h] = k
            if 2 * k > cap:                       # grow and rehash
                cap *= 2
                keys = np.zeros(cap, np.int64); vals = np.zeros(cap, np.uint32)
                for j in range(k):
                    hh = (ids[j] * np.int64(-7046029254386353131)) & (cap - 1)
                    while keys[hh] != 0:
                        hh = (hh + 1) & (cap - 1)
                    keys[hh] = ids[j]; vals[hh] = j + 1
                h = (g * np.int64(-7046029254386353131)) & (cap - 1)
                while keys[h] != g:
                    h = (h + 1) & (cap - 1)
        last = g; lastv = vals[h]
        loc[i] = lastv
    return loc.reshape(L.shape), ids[:k]


@nb.njit(nogil=True, cache=True, inline="always")
def _at(loc, z, y, x, Z, Y, X):
    if z < 0 or y < 0 or x < 0 or z >= Z or y >= Y or x >= X:
        return np.int64(0)
    return np.int64(loc[z, y, x])


@nb.njit(nogil=True, cache=True)
def euler_block(loc, P, col, lo, hi, lut):
    """Euler windows of a block (same ownership as props_block), sliding along x: 4 new voxels per window;
    windows that are all background, or all one label with LUT[255] == 0, are skipped."""
    Z, Y, X = loc.shape
    z0 = -1 if lo[0] else 0; z1 = Z - 1 if hi[0] else Z - 2
    y0 = -1 if lo[1] else 0; y1 = Y - 1 if hi[1] else Y - 2
    x0 = -1 if lo[2] else 0; x1 = X - 1 if hi[2] else X - 2
    skip_full = lut[255] == 0
    labs = np.zeros(8, np.int64)
    for z in range(z0, z1 + 1):
        for y in range(y0, y1 + 1):
            a0 = _at(loc, z, y, x0, Z, Y, X); a1 = _at(loc, z, y + 1, x0, Z, Y, X)
            a2 = _at(loc, z + 1, y, x0, Z, Y, X); a3 = _at(loc, z + 1, y + 1, x0, Z, Y, X)
            for x in range(x0, x1 + 1):
                b0 = _at(loc, z, y, x + 1, Z, Y, X); b1 = _at(loc, z, y + 1, x + 1, Z, Y, X)
                b2 = _at(loc, z + 1, y, x + 1, Z, Y, X); b3 = _at(loc, z + 1, y + 1, x + 1, Z, Y, X)
                if (a0 | a1 | a2 | a3 | b0 | b1 | b2 | b3) != 0:
                    # one label in the window (always so at 26-connectivity): pattern straight from the bits
                    L = max(max(max(a0, a1), max(a2, a3)), max(max(b0, b1), max(b2, b3)))
                    if (a0 == 0 or a0 == L) and (a1 == 0 or a1 == L) and (a2 == 0 or a2 == L) and \
                       (a3 == 0 or a3 == L) and (b0 == 0 or b0 == L) and (b1 == 0 or b1 == L) and \
                       (b2 == 0 or b2 == L) and (b3 == 0 or b3 == L):
                        pat = ((a0 != 0) * 1 + (b0 != 0) * 2 + (a1 != 0) * 4 + (b1 != 0) * 8 +
                               (a2 != 0) * 16 + (b2 != 0) * 32 + (a3 != 0) * 64 + (b3 != 0) * 128)
                        if not (skip_full and pat == 255):
                            P[L - 1, col] += lut[pat]
                    else:
                        labs[0] = a0; labs[1] = b0; labs[2] = a1; labs[3] = b1
                        labs[4] = a2; labs[5] = b2; labs[6] = a3; labs[7] = b3
                        _euler_window(labs, P, col, lut, 1)
                a0 = b0; a1 = b1; a2 = b2; a3 = b3
    return 0


@nb.njit(nogil=True, cache=True)
def euler_block3(loc, P, col, lo, hi, lut, single):
    """As euler_block. Interior windows run without bounds checks or branches: E[L] += lut[pattern], with
    L the largest label in the window (E[0] absorbs empty windows, lut[0] = 0). With single=True
    (26-connectivity: a window never holds two objects) no check is needed; otherwise windows with two
    labels take the general path."""
    Z, Y, X = loc.shape
    n = P.shape[0]
    Eu = np.zeros(n + 1)
    z0 = -1 if lo[0] else 0; z1 = Z - 1 if hi[0] else Z - 2
    y0 = -1 if lo[1] else 0; y1 = Y - 1 if hi[1] else Y - 2
    x0 = -1 if lo[2] else 0; x1 = X - 1 if hi[2] else X - 2
    labs = np.zeros(8, np.int64)
    Pv = Eu.reshape(-1, 1)
    for z in range(z0, z1 + 1):
        for y in range(y0, y1 + 1):
            fast_row = z >= 0 and y >= 0 and z <= Z - 2 and y <= Y - 2
            xa = x0; xb = x1
            if fast_row:
                # interior x: 0 .. X-2
                r0 = loc[z, y]; r1 = loc[z, y + 1]; r2 = loc[z + 1, y]; r3 = loc[z + 1, y + 1]
                a0 = np.int64(r0[0]); a1 = np.int64(r1[0]); a2 = np.int64(r2[0]); a3 = np.int64(r3[0])
                for x in range(0, X - 1):
                    b0 = np.int64(r0[x + 1]); b1 = np.int64(r1[x + 1]); b2 = np.int64(r2[x + 1]); b3 = np.int64(r3[x + 1])
                    L = max(max(max(a0, a1), max(a2, a3)), max(max(b0, b1), max(b2, b3)))
                    pat = ((a0 != 0) * 1 + (b0 != 0) * 2 + (a1 != 0) * 4 + (b1 != 0) * 8 +
                           (a2 != 0) * 16 + (b2 != 0) * 32 + (a3 != 0) * 64 + (b3 != 0) * 128)
                    if single or ((a0 == 0 or a0 == L) and (a1 == 0 or a1 == L) and (a2 == 0 or a2 == L) and
                                  (a3 == 0 or a3 == L) and (b0 == 0 or b0 == L) and (b1 == 0 or b1 == L) and
                                  (b2 == 0 or b2 == L) and (b3 == 0 or b3 == L)):
                        Eu[L] += lut[pat]
                    else:
                        labs[0] = a0; labs[1] = b0; labs[2] = a1; labs[3] = b1
                        labs[4] = a2; labs[5] = b2; labs[6] = a3; labs[7] = b3
                        _euler_window(labs, Pv, 0, lut, 0)
                    a0 = b0; a1 = b1; a2 = b2; a3 = b3
            for x in range(xa, xb + 1):
                if fast_row and x >= 0 and x <= X - 2:   # done above; only anchors -1 and X-1 remain
                    continue
                any_fg = False
                for b in range(8):
                    zz = z + (b >> 2); yy = y + ((b >> 1) & 1); xx = x + (b & 1)
                    if zz < 0 or yy < 0 or xx < 0 or zz >= Z or yy >= Y or xx >= X:
                        labs[b] = 0
                    else:
                        labs[b] = loc[zz, yy, xx]
                        if labs[b] != 0:
                            any_fg = True
                if any_fg:
                    _euler_window(labs, Pv, 0, lut, 0)
    for j in range(n):
        P[j, col] += Eu[j + 1]
    return 0


def props_block2(loc, n, grey, use_grey, oz, oy, ox, lo, hi, do_euler, lut, single=False, moments=False):
    """props_block with the branch-free Euler kernel (single=True for 26-connectivity); same values."""
    P = props_block(loc, n, grey, use_grey, oz, oy, ox, lo, hi, False, lut, moments)
    if do_euler:
        euler_block3(loc, P, 21, lo, hi, lut, single)
    return P


def finish(P):
    """Property table (dict of arrays) from combined rows."""
    n = P[:, 0]
    c = P[:, 1:4] / n[:, None]
    cov = np.empty((len(n), 6))
    for k, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        cov[:, k] = P[:, 10 + k] / n - c[:, a] * c[:, b]
    mean = P[:, 16] / n
    return {"count": n, "centroid": c, "bbox_min": P[:, 4:7], "bbox_max": P[:, 7:10], "cov": cov,
            "intensity_mean": mean, "intensity_std": np.sqrt(np.maximum(P[:, 17] / n - mean ** 2, 0)),
            "intensity_min": P[:, 18], "intensity_max": P[:, 19], "surface_faces": P[:, 20], "euler": P[:, 21]}



def warm():
    loc = np.zeros((3, 3, 3), np.uint32); loc[1, 1, 1] = 1
    g = np.zeros((3, 3, 3), np.uint8)
    lohi = np.ones(3, np.bool_)
    for c in (6, 26):
        for mo in (True, False):
            props_block(loc, 1, g, True, 0, 0, 0, lohi, lohi, True, LUT[c], mo)
            for sg in (True, False):
                props_block2(loc, 1, g, True, 0, 0, 0, lohi, lohi, True, LUT[c], sg, mo)
    relabel_block(np.zeros((3, 3, 3), np.uint32)); relabel_block(np.zeros((3, 3, 3), np.uint64))

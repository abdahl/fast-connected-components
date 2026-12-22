"""Convex hull volume, solidity and Feret diameter of every object, computed blockwise in one pass.

Ported from the pilot experiment E7 (pilot/bench_e7.py, method B), which showed that it is exact and
needs no size limit: the convex hull of a union equals the hull of the union of the parts' hulls, so each
block keeps only a few candidate points per object and the final hull is taken over the kept points.

Definition (differs from E7 and from scikit-image, see below): an object is the union of its voxel cubes
(unit cubes centred on the voxel indices). Its convex hull is K + C, with K = hull(voxel centres) and C
the unit cube, so
  convex_volume    volume of K + C (voxel units^3), always >= voxel_count
  convex_solidity  voxel_count / convex_volume, in (0, 1]
  feret_diameter   largest distance between two points of the object (corner to corner), voxel units
E7 took the hull of the voxel centres only; that hull has zero volume for flat objects, and its
"solidity" exceeded 1 for most small objects. scikit-image's area_convex counts the voxels inside a hull,
its solidity = area / area_convex, and feret_diameter_max is measured on a marching-cubes surface of the
convex image; these are close to, but not equal to, the values here (see tests/test_label.py).

How (exact integer arithmetic except the final sums):
  * C is the sum of three unit segments, so vol(K + C) = vol(K) + A_z + A_y + A_x + w_z + w_y + w_x + 1,
    where A_i is the area of K projected along axis i and w_i the extent of K along axis i.
  * Feret: max over pairs of vertices of K of |(|dz| + 1, |dy| + 1, |dx| + 1)|.
  * Candidate points: in each image row only the first and last voxel of an object can be a vertex of K;
    a vertex of K is also a vertex of the 2D hull of its z-slice (and y-, x-slice), so slice hulls
    remove most candidates. Done per block in pass 1 and again per object at the end.
  * vol(K) by an incremental 3D hull with exact integer orientation tests (numba, threads run in
    parallel); objects with more than BIG candidates left use scipy's Qhull instead.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np

M = 1 << 20            # coordinate bound for sort keys (volumes up to 1 048 575 voxels per axis)
BIG = 3000             # objects with more candidates than this use Qhull for vol(K)


@nb.njit(nogil=True, cache=True)
def _row_extremes(loc, n):
    """(ids, points [k, 3] int64, block coordinates): first and last voxel of each label in each x row."""
    Z, Y, X = loc.shape
    first = np.full(n + 1, -1, np.int64); last = np.zeros(n + 1, np.int64)
    touched = np.empty(X, np.int64)
    cnt = 0
    for z in range(Z):
        for y in range(Y):
            k = 0
            for x in range(X):
                l = loc[z, y, x]
                if l != 0:
                    if first[l] < 0:
                        first[l] = x; touched[k] = l; k += 1
                    last[l] = x
            for t in range(k):
                l = touched[t]
                cnt += 1 if last[l] == first[l] else 2
                first[l] = -1
    ids = np.empty(cnt, np.int64); pts = np.empty((cnt, 3), np.int64)
    c = 0
    for z in range(Z):
        for y in range(Y):
            k = 0
            for x in range(X):
                l = loc[z, y, x]
                if l != 0:
                    if first[l] < 0:
                        first[l] = x; touched[k] = l; k += 1
                    last[l] = x
            for t in range(k):
                l = touched[t]
                ids[c] = l; pts[c, 0] = z; pts[c, 1] = y; pts[c, 2] = first[l]; c += 1
                if last[l] != first[l]:
                    ids[c] = l; pts[c, 0] = z; pts[c, 1] = y; pts[c, 2] = last[l]; c += 1
                first[l] = -1
    return ids, pts


@nb.njit(nogil=True, cache=True)
def _cross(p, o, a, b, u, v):
    return (p[a, u] - p[o, u]) * (p[b, v] - p[o, v]) - (p[a, v] - p[o, v]) * (p[b, u] - p[o, u])


@nb.njit(nogil=True, cache=True)
def _slice_filter(p, s, u, v):
    """Points of p that are vertices of the 2D hull (coordinates u, v) of their slice (equal p[:, s])."""
    n = p.shape[0]
    if n <= 4:
        return p
    key = p[:, s] * (M * M) + p[:, u] * M + p[:, v]
    o = np.argsort(key)
    keep = np.zeros(n, np.bool_)
    st = np.empty(n, np.int64)
    i = 0
    while i < n:
        j = i
        sv = p[o[i], s]
        while j < n and p[o[j], s] == sv:
            j += 1
        if j - i <= 2:
            for k in range(i, j):
                keep[o[k]] = True
        else:
            for rev in range(2):                 # lower then upper chain, collinear points dropped
                h = 0
                for kk in range(i, j):
                    q = o[kk] if rev == 0 else o[i + j - 1 - kk]
                    while h >= 2 and _cross(p, st[h - 2], st[h - 1], q, u, v) <= 0:
                        h -= 1
                    st[h] = q; h += 1
                for t in range(h):
                    keep[st[t]] = True
        i = j
    return p[keep]


@nb.njit(nogil=True, cache=True)
def _reduce(p):
    return _slice_filter(_slice_filter(_slice_filter(p, 0, 1, 2), 1, 0, 2), 2, 0, 1)


@nb.njit(nogil=True, cache=True)
def _area2(p, u, v):
    """Twice the area of the 2D hull of the points projected onto (u, v)."""
    n = p.shape[0]
    if n < 3:
        return 0
    o = np.argsort(p[:, u] * M + p[:, v])
    st = np.empty(2 * n + 1, np.int64)
    h = 0
    for kk in range(n):                          # Andrew's monotone chain, full hull
        q = o[kk]
        while h >= 2 and _cross(p, st[h - 2], st[h - 1], q, u, v) <= 0:
            h -= 1
        st[h] = q; h += 1
    lo = h + 1
    for kk in range(n - 2, -1, -1):
        q = o[kk]
        while h >= lo and _cross(p, st[h - 2], st[h - 1], q, u, v) <= 0:
            h -= 1
        st[h] = q; h += 1
    a = 0
    for t in range(h - 1):
        a += p[st[t], u] * p[st[t + 1], v] - p[st[t + 1], u] * p[st[t], v]
    return abs(a)


@nb.njit(nogil=True, cache=True)
def _orient(p, a, b, c, d):
    bx = p[b, 0] - p[a, 0]; by = p[b, 1] - p[a, 1]; bz = p[b, 2] - p[a, 2]
    cx = p[c, 0] - p[a, 0]; cy = p[c, 1] - p[a, 1]; cz = p[c, 2] - p[a, 2]
    dx = p[d, 0] - p[a, 0]; dy = p[d, 1] - p[a, 1]; dz = p[d, 2] - p[a, 2]
    return bx * (cy * dz - cz * dy) - by * (cx * dz - cz * dx) + bz * (cx * dy - cy * dx)


@nb.njit(nogil=True, cache=True)
def _hull3(p):
    """Exact 3D hull of integer points. Returns (6 * volume, vertex mask); (0, all True) if flat."""
    n = p.shape[0]
    allv = np.ones(n, np.bool_)
    if n < 4:
        return 0, allv
    i0 = 0; i1 = 0; best = 0
    for k in range(n):
        d = (p[k, 0] - p[0, 0]) ** 2 + (p[k, 1] - p[0, 1]) ** 2 + (p[k, 2] - p[0, 2]) ** 2
        if d > best:
            best = d; i1 = k
    if best == 0:
        return 0, allv
    i2 = 0; best = 0
    ux = p[i1, 0] - p[i0, 0]; uy = p[i1, 1] - p[i0, 1]; uz = p[i1, 2] - p[i0, 2]
    for k in range(n):
        vx = p[k, 0] - p[i0, 0]; vy = p[k, 1] - p[i0, 1]; vz = p[k, 2] - p[i0, 2]
        d = (uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2
        if d > best:
            best = d; i2 = k
    if best == 0:
        return 0, allv
    i3 = 0; best = 0
    for k in range(n):
        d = abs(_orient(p, i0, i1, i2, k))
        if d > best:
            best = d; i3 = k
    if best == 0:
        return 0, allv
    cap = 64 + 8 * n
    F = np.empty((cap, 3), np.int64); alive = np.zeros(cap, np.bool_)
    nf = 0
    tet = np.array([i0, i1, i2, i3])
    for f in range(4):                           # faces of the start tetrahedron, outward
        a = tet[(f + 1) % 4]; b = tet[(f + 2) % 4]; c = tet[(f + 3) % 4]
        if _orient(p, a, b, c, tet[f]) > 0:
            a, b = b, a
        F[nf, 0] = a; F[nf, 1] = b; F[nf, 2] = c; alive[nf] = True; nf += 1
    vis = np.empty(cap, np.int64); keys = np.empty(3 * cap, np.int64)
    ed = np.empty((3 * cap, 2), np.int64)
    order = np.argsort((np.arange(n) * 2654435761) % 4294967296)    # fixed scrambled insertion order
    for kk in range(n):
        q = order[kk]
        if q == i0 or q == i1 or q == i2 or q == i3:
            continue
        nv = 0
        for f in range(nf):
            if alive[f] and _orient(p, F[f, 0], F[f, 1], F[f, 2], q) > 0:
                vis[nv] = f; nv += 1
        if nv == 0:
            continue
        m = 0
        for t in range(nv):
            f = vis[t]
            for e in range(3):
                ed[m, 0] = F[f, e]; ed[m, 1] = F[f, (e + 1) % 3]
                keys[m] = F[f, e] * n + F[f, (e + 1) % 3]; m += 1
            alive[f] = False
        sk = np.sort(keys[:m])
        nh = 0
        for t in range(m):                       # horizon: edges whose reverse is not visible
            r = ed[t, 1] * n + ed[t, 0]
            j = np.searchsorted(sk, r)
            if not (j < m and sk[j] == r):
                ed[nh, 0] = ed[t, 0]; ed[nh, 1] = ed[t, 1]; nh += 1
        if nf + nh > cap:                        # compact, then grow if needed
            w = 0
            for f in range(nf):
                if alive[f]:
                    F[w, 0] = F[f, 0]; F[w, 1] = F[f, 1]; F[w, 2] = F[f, 2]; alive[w] = True; w += 1
            alive[w:nf] = False; nf = w
            if nf + nh > cap:
                cap2 = 2 * (nf + nh) + 64
                F2 = np.empty((cap2, 3), np.int64); F2[:nf] = F[:nf]; F = F2
                a2 = np.zeros(cap2, np.bool_); a2[:nf] = True; alive = a2
                vis = np.empty(cap2, np.int64); keys = np.empty(3 * cap2, np.int64)
                ed2 = np.empty((3 * cap2, 2), np.int64); ed2[:nh] = ed[:nh]; ed = ed2
                cap = cap2
        for t in range(nh):
            F[nf, 0] = ed[t, 0]; F[nf, 1] = ed[t, 1]; F[nf, 2] = q; alive[nf] = True; nf += 1
    six = 0
    mask = np.zeros(n, np.bool_)
    for f in range(nf):
        if alive[f]:
            six -= _orient(p, F[f, 0], F[f, 1], F[f, 2], i0)
            mask[F[f, 0]] = True; mask[F[f, 1]] = True; mask[F[f, 2]] = True
    return six, mask


@nb.njit(nogil=True, cache=True)
def _feret(p):
    """Largest corner-to-corner distance of the voxel cubes centred on p (p contains the hull vertices)."""
    best = 0
    for i in range(p.shape[0]):
        for j in range(i, p.shape[0]):
            d = 0
            for k in range(3):
                t = abs(p[i, k] - p[j, k]) + 1
                d += t * t
            if d > best:
                best = d
    return np.sqrt(best)


@nb.njit(nogil=True, cache=True)
def _minkowski(p):
    """2 * (vol(K + C) - vol(K)) = 2 * (sum of projected hull areas + sum of extents + 1)."""
    s = _area2(p, 1, 2) + _area2(p, 0, 2) + _area2(p, 0, 1)
    for k in range(3):
        s += 2 * (p[:, k].max() - p[:, k].min())
    return s + 2


@nb.njit(nogil=True, cache=True)
def _measure_range(pts, start, cnt, lo, hi, vol, fer, big):
    for g in range(lo, hi):
        p = _reduce(pts[start[g]:start[g] + cnt[g]])
        if p.shape[0] > BIG:
            big[g] = True
            continue
        six, mask = _hull3(p)
        vol[g] = six / 6.0 + _minkowski(p) / 2.0
        fer[g] = _feret(p[mask])


@nb.njit(nogil=True, cache=True)
def _reduce_groups(pts, start, cnt):
    """Per object (rows start[g]:start[g]+cnt[g] of pts): keep z- and y-slice hull vertices.
    Returns (kept points, number kept per object)."""
    out = np.empty_like(pts); kept = np.zeros(len(start), np.int64)
    w = 0
    for g in range(len(start)):
        p = pts[start[g]:start[g] + cnt[g]]
        if p.shape[0] > 8:
            p = _slice_filter(_slice_filter(p, 0, 1, 2), 1, 0, 2)
        out[w:w + p.shape[0]] = p; w += p.shape[0]; kept[g] = p.shape[0]
    return out[:w], kept


@nb.njit(nogil=True, cache=True)
def _group(ids, pts, n_obj):
    """Counting sort of points by object id (1..n_obj): (sorted points, start, count per id)."""
    cnt = np.zeros(n_obj + 1, np.int64)
    for i in range(len(ids)):
        cnt[ids[i]] += 1
    start = np.zeros(n_obj + 1, np.int64)
    for g in range(1, n_obj + 1):
        start[g] = start[g - 1] + cnt[g - 1]
    pos = start.copy()
    out = np.empty((len(ids), 3), np.int64)
    for i in range(len(ids)):
        k = pos[ids[i]]; pos[ids[i]] += 1
        out[k, 0] = pts[i, 0]; out[k, 1] = pts[i, 1]; out[k, 2] = pts[i, 2]
    return out, start[1:], cnt[1:]


def block_points(loc, n, off, ids_map=None):
    """Candidate hull points of the objects in one block. loc: local labels 1..n; off: block origin.
    ids_map: global id of each local label (array, local l -> ids_map[l - 1]); None keeps local ids.
    Returns (ids int64 [k], points int32 [k, 3] in global voxel coordinates)."""
    ids, pts = _row_extremes(loc, n)
    if len(ids) == 0:
        return ids, pts.astype(np.int32)
    o = np.argsort(ids, kind="stable"); ids = ids[o]; pts = pts[o]
    u, start, cnt = np.unique(ids, return_index=True, return_counts=True)
    pts, kept = _reduce_groups(pts, start, cnt)
    ids = np.repeat(u, kept)
    pts = pts + np.asarray(off, np.int64)
    if ids_map is not None:
        ids = np.asarray(ids_map, np.int64)[ids - 1]
    return ids, pts.astype(np.int32)


def _measure_big(p):
    from scipy.spatial import ConvexHull, QhullError
    p = _reduce(np.ascontiguousarray(p, np.int64))
    try:
        h = ConvexHull(p.astype(np.float64))
        vk, v = h.volume, p[h.vertices]
    except (QhullError, ValueError):             # flat: vol(K) = 0
        vk, v = 0.0, p
    return vk + _minkowski(p) / 2.0, _feret(np.ascontiguousarray(v))


def finish(ids, pts, n_obj, threads=8):
    """Per object (ids 1..n_obj): convex volume and Feret diameter from the kept points of all blocks.
    Objects without points get NaN. Returns (convex_volume [n_obj], feret_diameter [n_obj])."""
    vol = np.full(n_obj, np.nan); fer = np.full(n_obj, np.nan)
    if len(ids) == 0:
        return vol, fer
    pts, start, cnt = _group(np.asarray(ids, np.int64), pts, n_obj)
    u = np.nonzero(cnt)[0]; start = start[u]; cnt = cnt[u]; u = u + 1
    gv = np.full(len(u), np.nan); gf = np.full(len(u), np.nan); big = np.zeros(len(u), np.bool_)
    cum = np.cumsum(cnt)                         # chunks of about equal point counts, several per thread
    nch = max(1, min(len(u), threads * 16))
    cuts = np.unique(np.concatenate([[0], np.searchsorted(cum, np.linspace(0, cum[-1], nch + 1)[1:-1]),
                                     [len(u)]]))
    with ThreadPoolExecutor(max(1, threads)) as ex:
        list(ex.map(lambda k: _measure_range(pts, start, cnt, cuts[k], cuts[k + 1], gv, gf, big),
                    range(len(cuts) - 1)))
    for g in np.nonzero(big)[0]:
        gv[g], gf[g] = _measure_big(pts[start[g]:start[g] + cnt[g]])
    vol[u - 1] = gv; fer[u - 1] = gf
    return vol, fer


def warm():
    loc = np.zeros((3, 3, 3), np.uint32); loc[1, 1, :] = 1; loc[1, 2, 0] = 1; loc[2, 1, 1] = 1
    for l in (loc, loc.astype(np.uint64)):
        i, p = block_points(l, 1, (0, 0, 0))
    finish(i, p, 1, 1)
    _measure_big(p.astype(np.int64))

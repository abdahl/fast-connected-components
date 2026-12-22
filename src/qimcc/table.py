"""Property tables: raw per-object sums (what the blockwise passes combine) and the derived table.

Raw columns (sums are over the voxels of the object, coordinates are voxel indices z, y, x):
  basic: count, sum_z, sum_y, sum_x, min_z, min_y, min_x, max_z, max_y, max_x
  full:  basic + sum_zz, sum_yy, sum_xx, sum_zy, sum_zx, sum_yx, sum_i, sum_i2, min_i, max_i,
         surface_faces, euler, then (about the bounding-box corner, see _props) the 10 third-order sums,
         and the intensity-weighted sums of order 1, 2 and 3 (51 columns)
Derived table (pandas DataFrame, one row per object, label = row number + 1):
  label, voxel_count, centroid_z/y/x, bbox_min_z/y/x, bbox_max_z/y/x (inclusive), area_bbox, extent,
        equivalent_diameter_area, centroid_local_z/y/x
  full: cov_zz, cov_yy, cov_xx, cov_zy, cov_zx, cov_yx (central second moments / voxel_count),
        inertia_tensor-i-j, inertia_tensor_eigvals-k, axis_major_length, axis_minor_length,
        intensity_mean, intensity_std, intensity_min, intensity_max, centroid_weighted_z/y/x and
        centroid_weighted_local_z/y/x (with an intensity image),
        surface_faces (voxel faces between the object and background or the volume border),
        euler_number (6- and 26-connectivity; for 6 only from regionprops on a label image)
  all (moments=True): full + moments-a-b-c, moments_central-a-b-c, moments_normalized-a-b-c and the
        same three for moments_weighted (with an intensity image), for total order a+b+c <= 3
        (central and normalized: orders 2 and 3)
Equivalents in skimage.measure.regionprops_table (3-D, voxel units): area = voxel_count, centroid-k =
centroid_*, bbox-k = bbox_min_*, bbox-(k+3) = bbox_max_* + 1; area_bbox, extent, equivalent_diameter_area,
centroid_local, centroid_weighted(_local), inertia_tensor(_eigvals), axis_major/minor_length and the
intensity columns as in skimage (axis index 0, 1, 2 = z, y, x). skimage's moment arrays are 4x4x4 (each
exponent up to 3); here only the entries of total order <= 3 are given. All compared in tests/.
With hull=True, label() and regionprops() add convex_volume, convex_solidity and feret_diameter
(convex hull of the voxel cubes; computed in _hull, not from the raw table; not skimage's definitions).
"""
import numpy as np

RAW_BASIC = ["count", "sum_z", "sum_y", "sum_x", "min_z", "min_y", "min_x", "max_z", "max_y", "max_x"]
_T = ["zzz", "yyy", "xxx", "zzy", "zzx", "zyy", "yyx", "zxx", "yxx", "zyx"]          # order of _props.THIRD
RAW_FULL = (RAW_BASIC + ["sum_zz", "sum_yy", "sum_xx", "sum_zy", "sum_zx", "sum_yx",
                         "sum_i", "sum_i2", "min_i", "max_i", "surface_faces", "euler"]
            + [f"sum_{t}" for t in _T] + ["sum_iz", "sum_iy", "sum_ix"]
            + [f"sum_i{t}" for t in ["zz", "yy", "xx", "zy", "zx", "yx"]] + [f"sum_i{t}" for t in _T])
ORDERS = [(a, b, c) for a in range(4) for b in range(4) for c in range(4) if a + b + c <= 3]
AX = "zyx"


def to_frame(raw, spacing=None, moments=False):
    """Derived DataFrame from a raw table (10 or 51 columns). Columns that are all NaN are dropped.
    spacing: voxel size (z, y, x); adds volume and centroid_*_phys columns.
    moments: also the moment columns (raw, central, normalized; weighted with intensity), full table only."""
    import pandas as pd
    with np.errstate(divide="ignore", invalid="ignore"):     # absent ids (count 0) give NaN, dropped by callers
        return _frame(pd, np.asarray(raw, np.float64), spacing, moments)


def _shift(S, o):
    """Moment sums about the origin -> about the points o [n, 3]: dict (a,b,c) -> sum (z-oz)^a (y-oy)^b (x-ox)^c."""
    from math import comb
    out = {}
    for (a, b, c) in ORDERS:
        acc = np.zeros(len(o))
        for i in range(a + 1):
            for j in range(b + 1):
                for k in range(c + 1):
                    acc = acc + (comb(a, i) * comb(b, j) * comb(c, k) * (-o[:, 0]) ** (a - i)
                                 * (-o[:, 1]) ** (b - j) * (-o[:, 2]) ** (c - k)) * S[(i, j, k)]
        out[(a, b, c)] = acc
    return out


def _moment_cols(d, raw, cols, lo, prefix, weighted):
    """Add <prefix>-a-b-c (about the bounding-box corner, as skimage's moments on the object crop),
    <prefix>_central-a-b-c and <prefix>_normalized-a-b-c (orders 2 and 3) to d.
    Raw columns 22-50 already hold sums about the bounding-box corner (see _props); the unweighted
    orders 0-2 are global sums and are moved to the corner here."""
    if weighted:
        m = {e: raw[:, c] for e, c in cols.items()}
    else:
        g = {e: (raw[:, c] if sum(e) <= 2 else np.zeros(len(raw))) for e, c in cols.items()}
        m = _shift(g, lo)
        for e, c in cols.items():
            if sum(e) == 3:
                m[e] = raw[:, c]
    S = m
    for e in ORDERS:
        d[f"{prefix}-{e[0]}-{e[1]}-{e[2]}"] = m[e]
    m0 = S[(0, 0, 0)]
    cen = np.stack([S[(1, 0, 0)], S[(0, 1, 0)], S[(0, 0, 1)]], 1) / m0[:, None]      # about the corner
    mu = _shift(S, cen)
    for e in ORDERS:
        if sum(e) >= 2:
            d[f"{prefix}_central-{e[0]}-{e[1]}-{e[2]}"] = mu[e]
    for e in ORDERS:
        if sum(e) >= 2:
            d[f"{prefix}_normalized-{e[0]}-{e[1]}-{e[2]}"] = mu[e] / m0 ** (sum(e) / 3 + 1)


def _frame(pd, raw, spacing, moments=False):
    n = raw[:, 0]
    d = {"label": np.arange(1, len(n) + 1, dtype=np.int64), "voxel_count": n.astype(np.int64)}
    c = raw[:, 1:4] / n[:, None] if len(n) else np.zeros((0, 3))
    for k in range(3):
        d[f"centroid_{AX[k]}"] = c[:, k]
    for k in range(3):
        d[f"bbox_min_{AX[k]}"] = raw[:, 4 + k].astype(np.int64)
    for k in range(3):
        d[f"bbox_max_{AX[k]}"] = raw[:, 7 + k].astype(np.int64)
    lo = raw[:, 4:7]
    d["area_bbox"] = np.prod(raw[:, 7:10] - lo + 1, axis=1).astype(np.int64)
    d["extent"] = n / d["area_bbox"]
    d["equivalent_diameter_area"] = np.cbrt(6 * n / np.pi)
    for k in range(3):
        d[f"centroid_local_{AX[k]}"] = c[:, k] - lo[:, k]
    if raw.shape[1] == len(RAW_FULL):
        from ._props import MOMENT_COL, WMOMENT_COL
        cov = np.zeros((len(n), 3, 3))
        for j, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
            v = raw[:, 10 + j] / n - c[:, a] * c[:, b]
            d[f"cov_{AX[a]}{AX[b]}"] = v
            cov[:, a, b] = cov[:, b, a] = v
        # inertia tensor and its eigenvalues as skimage.measure.regionprops (3-D, voxel units)
        T = -cov
        tr = np.trace(cov, axis1=1, axis2=2)
        for k in range(3):
            T[:, k, k] = tr - cov[:, k, k]
        for a in range(3):
            for b in range(3):
                d[f"inertia_tensor-{a}-{b}"] = T[:, a, b]
        ev = np.zeros((len(n), 3))
        ok = np.isfinite(T).all(axis=(1, 2))
        if ok.any():
            ev[ok] = np.clip(np.linalg.eigvalsh(T[ok])[:, ::-1], 0, None)
        ev[~ok] = np.nan
        for k in range(3):
            d[f"inertia_tensor_eigvals-{k}"] = ev[:, k]
        d["axis_major_length"] = np.sqrt(10 * np.maximum(ev[:, 0] + ev[:, 1] - ev[:, 2], 0))
        d["axis_minor_length"] = np.sqrt(10 * np.maximum(-ev[:, 0] + ev[:, 1] + ev[:, 2], 0))
        if not np.all(np.isnan(raw[:, 16])):
            mean = raw[:, 16] / n
            d["intensity_mean"] = mean
            d["intensity_std"] = np.sqrt(np.maximum(raw[:, 17] / n - mean ** 2, 0))
            d["intensity_min"] = raw[:, 18]
            d["intensity_max"] = raw[:, 19]
            for k in range(3):                     # columns 32-34 are sums about the bounding-box corner
                d[f"centroid_weighted_{AX[k]}"] = raw[:, 32 + k] / raw[:, 16] + lo[:, k]
            for k in range(3):
                d[f"centroid_weighted_local_{AX[k]}"] = raw[:, 32 + k] / raw[:, 16]
        if not np.all(np.isnan(raw[:, 20])):
            d["surface_faces"] = raw[:, 20].astype(np.int64)
        if not np.all(np.isnan(raw[:, 21])):
            d["euler_number"] = np.rint(raw[:, 21]).astype(np.int64)
        if moments:
            _moment_cols(d, raw, MOMENT_COL, lo, "moments", False)
            if not np.all(np.isnan(raw[:, 16])):
                _moment_cols(d, raw, WMOMENT_COL, lo, "moments_weighted", True)
    if spacing is not None:
        s = np.asarray(spacing, float)
        d["volume"] = n * float(np.prod(s))
        for k in range(3):
            d[f"centroid_{AX[k]}_phys"] = c[:, k] * s[k]
    return pd.DataFrame(d)


def save(df, path):
    """Write a table: .parquet (needs pyarrow), .csv, or .npy-free formats by suffix."""
    p = str(path)
    if p.endswith(".parquet"):
        df.to_parquet(p, index=False)
    elif p.endswith(".csv"):
        df.to_csv(p, index=False)
    else:
        raise ValueError("table path must end in .parquet or .csv")

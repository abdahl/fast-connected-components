"""Euler-number lookup tables over 2x2x2 windows (6- and 26-connectivity).

chi(object) = sum over all 2x2x2 windows of the zero-padded object mask of LUT[pattern], with pattern bit
b = dz*4 + dy*2 + dx. The tables were not copied from scikit-image: they were solved by least squares
from skimage.measure.euler_number on 3000 random small volumes, rounded to multiples of 1/8, and checked
exactly on 500 held-out volumes (pilot/euler_lut.py). derive() repeats that procedure; the test suite
checks that it reproduces the stored tables. skimage supports only connectivity 1 (6) and 3 (26) in 3D.
"""
import numpy as np

_LUT8 = {
    6: [0, 1, 1, 0, 1, 0, 2, -1, 1, 2, 0, -1, 0, -1, -1, 0, 1, 0, 2, -1, 2, -1, 3, -2, 2, 1, 1, -2, 1, -2, 0, -1, 1, 2, 0, -1, 2, 1, 1, -2, 2, 3, -1, -2, 1, 0, -2, -1, 0, -1, -1, 0, 1, -2, 0, -1, 1, 0, -2, -1, 0, -3, -3, 0, 1, 2, 2, 1, 0, -1, 1, -2, 2, 3, 1, 0, -1, -2, -2, -1, 0, -1, 1, -2, -1, 0, 0, -1, 1, 0, 0, -3, -2, -1, -3, 0, 2, 3, 1, 0, 1, 0, 0, -3, 3, 4, 0, -1, 0, -1, -3, -2, -1, -2, -2, -1, -2, -1, -3, 0, 0, -1, -3, -2, -3, -2, -6, 1, 1, 2, 2, 1, 2, 1, 3, 0, 0, 1, -1, -2, -1, -2, -2, -1, 2, 1, 3, 0, 3, 0, 4, -1, 1, 0, 0, -3, 0, -3, -1, -2, 0, 1, -1, -2, 1, 0, 0, -3, -1, 0, 0, -1, -2, -3, -1, 0, -1, -2, -2, -1, 0, -3, -1, -2, -2, -3, -1, 0, -3, -6, -2, 1, 0, 1, 1, 0, -1, -2, 0, -3, -1, 0, -2, -3, 0, -1, -1, 0, -1, -2, 0, -3, -2, -1, -1, -2, -2, -3, -3, -6, -1, 0, -2, 1, -1, 0, -2, -3, -2, -3, -3, -6, -2, -1, -1, -2, -1, -2, 0, 1, 0, -1, -1, 0, -1, 0, -2, 1, -1, -2, 0, 1, 0, 1, 1, 0],
    26: [0, 1, 1, 0, 1, 0, -2, -1, 1, -2, 0, -1, 0, -1, -1, 0, 1, 0, -2, -1, -2, -1, -1, -2, -6, -3, -3, -2, -3, -2, 0, -1, 1, -2, 0, -1, -6, -3, -3, -2, -2, -1, -1, -2, -3, 0, -2, -1, 0, -1, -1, 0, -3, -2, 0, -1, -3, 0, -2, -1, 0, 1, 1, 0, 1, -2, -6, -3, 0, -1, -3, -2, -2, -1, -3, 0, -1, -2, -2, -1, 0, -1, -3, -2, -1, 0, 0, -1, -3, 0, 0, 1, -2, -1, 1, 0, -2, -1, -3, 0, -3, 0, 0, 1, -1, 4, 0, 3, 0, 3, 1, 2, -1, -2, -2, -1, -2, -1, 1, 0, 0, 3, 1, 2, 1, 2, 2, 1, 1, -6, -2, -3, -2, -3, -1, 0, 0, -3, -1, -2, -1, -2, -2, -1, -2, -3, -1, 0, -1, 0, 4, 3, -3, 0, 0, 1, 0, 1, 3, 2, 0, -3, -1, -2, -3, 0, 0, 1, -1, 0, 0, -1, -2, 1, -1, 0, -1, -2, -2, -1, 0, 1, 3, 2, -2, 1, -1, 0, 1, 2, 2, 1, 0, -3, -3, 0, -1, -2, 0, 1, -1, 0, -2, 1, 0, -1, -1, 0, -1, -2, 0, 1, -2, -1, 3, 2, -2, 1, 1, 2, -1, 0, 2, 1, -1, 0, -2, 1, -2, 1, 1, 2, -2, 3, -1, 2, -1, 2, 0, 1, 0, -1, -1, 0, -1, 0, 2, 1, -1, 2, 0, 1, 0, 1, 1, 0],
}
LUT = {c: np.array(v, np.float64) / 8 for c, v in _LUT8.items()}


def window_counts(m):
    """Histogram of 2x2x2 patterns over all windows of the zero-padded mask."""
    p = np.pad(m.astype(np.uint8), 1)
    code = np.zeros(tuple(s - 1 for s in p.shape), np.int64)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                code += p[dz:dz + code.shape[0], dy:dy + code.shape[1], dx:dx + code.shape[2]].astype(np.int64) << (dz * 4 + dy * 2 + dx)
    return np.bincount(code.ravel(), minlength=256)


def derive(conn, n_train=3000, n_test=500, seed=0):
    """Solve the table from scikit-image (needs scikit-image). Returns (lut, max train error, max test error)."""
    from skimage.measure import euler_number
    sk = {6: 1, 26: 3}[conn]
    rng = np.random.default_rng(seed)

    def sample(k):
        X, y = [], []
        for _ in range(k):
            shp = tuple(int(v) for v in rng.integers(2, 7, 3))
            m = rng.random(shp) < rng.uniform(0.1, 0.9)
            X.append(window_counts(m)); y.append(euler_number(m, connectivity=sk))
        return np.array(X, float), np.array(y, float)
    X, y = sample(n_train)
    lut, *_ = np.linalg.lstsq(X, y, rcond=None)
    lut8 = np.round(lut * 8) / 8
    lut8[0] = 0.0
    Xt, yt = sample(n_test)
    return lut8, float(np.abs(X @ lut8 - y).max()), float(np.abs(Xt @ lut8 - yt).max())

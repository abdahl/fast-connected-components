"""threshold / label_value: the same result as labelling a stored mask."""
import json
import subprocess
import sys

import numpy as np
import pytest
import zarr
from scipy import ndimage as ndi

import qimcc
from conftest import STRUCT, blobs


def grey(dtype, seed=5, shape=(45, 50, 41)):
    f = ndi.gaussian_filter(np.random.default_rng(seed).standard_normal(shape), 1.5)
    f = (f - f.min()) / (f.max() - f.min())
    return (f * 200 - (100 if np.dtype(dtype).kind != "u" else 0)).astype(dtype)


def same(r, mask, **kw):
    ref = qimcc.label(mask, **kw)
    assert ref.n_objects > 0
    assert np.array_equal(r.labels[:], ref.labels) and np.array_equal(r.raw_table, ref.raw_table, equal_nan=True)


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint16", "uint64", "float32", "float64"])
def test_threshold_equals_mask(dtype):
    g = grey(dtype); t = float(np.quantile(g, 0.8)) + 0.25; lo = float(np.quantile(g, 0.4))
    kw = dict(block=16, properties="full")
    same(qimcc.label(g, threshold=t, **kw), g > t, **kw)
    same(qimcc.label(g, threshold=np.float64(t), **kw), g > t, **kw)
    same(qimcc.label(g, threshold=(None, lo), **kw), g <= lo, **kw)
    same(qimcc.label(g, threshold=(lo, t), **kw), (g > lo) & (g <= t), **kw)


def test_threshold_limits_and_nan():
    a = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
    n = lambda t: int(qimcc.label(a, threshold=t).table.voxel_count.sum())
    assert n(3) == 4 and n((None, 3)) == 4 and n((2, 5)) == 3 and n(-1) == 8 and n(300) == 0 and n((None, 300)) == 8
    big = np.full((2, 2, 2), 2 ** 63 + 1, np.uint64); big[0, 0, 0] -= 1            # not equal as float64
    assert qimcc.label(big, threshold=2 ** 63).table.voxel_count.tolist() == [7]
    f = np.ones((3, 3, 3), np.float32); f[1, 1, 1] = np.nan
    assert qimcc.label(f, threshold=0).table.voxel_count.tolist() == [26]
    assert qimcc.label(f, threshold=(None, 2)).table.voxel_count.tolist() == [26]


@pytest.mark.parametrize("conn", [6, 26])
def test_label_value_from_segmentation(conn):
    seg = np.digitize(grey("float64"), [-20, 10]).astype(np.uint16) * 7                 # labels 0, 7, 14
    for v in (0, 7, 14):
        r = qimcc.label(seg, label_value=v, connectivity=conn, block=16)
        same(r, seg == v, connectivity=conn, block=16)
        assert r.n_objects == ndi.label(seg == v, STRUCT[conn])[1]
    assert qimcc.label(seg, label_value=3).n_objects == 0


def test_bad_arguments():
    a = np.zeros((4, 4, 4), np.uint8)
    for kw in (dict(threshold=1, label_value=1), dict(threshold=(5, 5)), dict(threshold=(None, None)),
               dict(threshold=float("nan")), dict(threshold="5"), dict(threshold=(1, 2, 3)), dict(label_value=(1, 2))):
        with pytest.raises(ValueError):
            qimcc.label(a, **kw)


def test_ome_zarr_grey_input_no_mask_and_restart(tmp_path):
    g = grey("uint16")
    qimcc.export_ome_zarr(tmp_path / "g.ome.zarr", g, chunk_size=16, progress_bar=False, spacing=(2, 1, 1))
    src = tmp_path / "g.ome.zarr"; out = src / "labels" / "bright"
    kw = dict(properties="all", block=16, hull=True)
    r = qimcc.label(src, out, threshold=120, intensity=src, run_dir=tmp_path / "run", **kw)
    ref = qimcc.label(g > 120, intensity=g, spacing=(2, 1, 1), **kw)
    assert np.array_equal(r.labels[:], ref.labels) and r.table.equals(ref.table)
    assert zarr.open_group(out).attrs["qimcc"]["foreground"] == {"threshold": [120, None]}
    lv = zarr.open_group(out)
    assert [lv[str(k)].shape for k in range(3)] == [zarr.open_group(src)[str(k)].shape for k in range(3)]
    # a run folder made with another threshold is refused, not silently reused
    with pytest.raises(ValueError, match="different settings"):
        qimcc.label(src, out, threshold=121, intensity=src, run_dir=tmp_path / "run", **kw)


def test_cli_foreground(tmp_path):
    g = grey("int16"); qimcc.export_ome_zarr(tmp_path / "g.zarr", g, 16, progress_bar=False)

    def q(*a):
        return json.loads(subprocess.run([sys.executable, "-m", "qimcc", *map(str, a)], capture_output=True, text=True,
                                         check=True).stdout.strip().splitlines()[-1])
    src = tmp_path / "g.zarr"
    n = lambda m: qimcc.label(m, block=16).n_objects
    assert q("label", src, tmp_path / "a.zarr", "--block", 16, "--threshold", 20)["n_objects"] == n(g > 20)
    assert q("label", src, tmp_path / "b.zarr", "--block", 16, "--threshold=-20:3.5")["n_objects"] == n((g > -20) & (g <= 3.5))
    assert q("label", src, tmp_path / "c.zarr", "--block", 16, "--label-value", 5)["n_objects"] == n(g == 5)
    q("estimate", src, "--block", 16, "--threshold", ":0")
    run = tmp_path / "run"
    q("run", "init", run, "--src", src, "--grey", src, "--props", "full", "--block", 16, "--out", tmp_path / "o.zarr", "--threshold", ":-10")
    assert q("run", "all", run)["n_objects"] == n(g <= -10)
    assert np.array_equal(zarr.open_array(tmp_path / "o.zarr")[:], qimcc.label(g <= -10, block=16).labels)

"""export_ome_zarr: data type kept at every level, values against numpy references."""
import inspect
import json
import subprocess
import sys

import numpy as np
import pytest
import zarr

import qimcc

DTYPES = ["bool", "uint8", "int8", "uint16", "int16", "uint32", "int32", "uint64", "int64", "float16", "float32", "float64"]


def volume(dtype, shape=(37, 50, 71), seed=0):
    rng = np.random.default_rng(seed); dt = np.dtype(dtype)
    if dt.kind == "b":
        return rng.random(shape) < 0.5
    if dt.kind == "f":
        return (rng.standard_normal(shape) * 100).astype(dt)
    i = np.iinfo(dt)
    return rng.integers(i.min, i.max, shape, dtype=dt, endpoint=True)


def reference(a, r, mode):
    """Window by window with Python integers (exact, ties to even)."""
    from fractions import Fraction
    out = np.empty([-(-s // r) for s in a.shape], a.dtype)
    lo, hi = (0, r) if mode == "mean" else ((r - 1) // 2, r // 2 + 1)
    for i in np.ndindex(out.shape):
        w = a[tuple(np.clip(np.arange(k * r + lo, k * r + hi), 0, s - 1).min() if k * r + lo >= s else
                    slice(k * r + lo, min(k * r + hi, s)) for k, s in zip(i, a.shape))]
        w = np.atleast_1d(w).ravel()
        out[i] = w.astype(np.float64).mean() if a.dtype.kind == "f" else round(Fraction(sum(int(v) for v in w), len(w)))
    return out


def levels(p):
    g = zarr.open_group(p, mode="r")
    ds = g.attrs["ome"]["multiscales"][0]["datasets"]
    return [g[d["path"]] for d in ds], ds


@pytest.mark.parametrize("dtype", DTYPES)
def test_dtype_kept_and_values(tmp_path, dtype):
    a = volume(dtype)
    qimcc.export_ome_zarr(tmp_path / "a.zarr", a, chunk_size=16, progress_bar=False)
    lv, _ = levels(tmp_path / "a.zarr")
    assert [v.shape for v in lv] == [(37, 50, 71), (19, 25, 36), (10, 13, 18), (5, 7, 9)]
    assert all(v.dtype == a.dtype and v.chunks == (16,) * 3 for v in lv)
    assert np.array_equal(lv[0][:], a)
    for k in range(1, len(lv)):
        got, ref = lv[k][:], reference(lv[k - 1][:], 2, "mean")
        assert np.allclose(got, ref, rtol=1e-6) if a.dtype.kind == "f" else np.array_equal(got, ref)


@pytest.mark.parametrize("rate", [2, 3, 5])
@pytest.mark.parametrize("order,method", [(0, "scaleZYXdask_coarsen"), (1, "scaleZYXdask_coarsen"), (1, "scaleZYXdask")])
def test_rates_and_methods(tmp_path, rate, order, method):
    a = volume("uint16")
    qimcc.export_ome_zarr(tmp_path / "a.zarr", a, 16, rate, order, method=method, progress_bar=False, threads=3)
    lv, ds = levels(tmp_path / "a.zarr")
    assert max(lv[-1].shape) <= 16 < max(lv[-2].shape)
    for k in range(1, len(lv)):
        p = lv[k - 1][:]
        ref = p[::rate, ::rate, ::rate] if order == 0 else reference(p, rate, "mean" if "coarsen" in method else "linear")
        assert np.array_equal(lv[k][:], ref)
        assert ds[k]["coordinateTransformations"][0]["scale"] == [float(rate ** k)] * 3
        assert ds[k]["coordinateTransformations"][1]["translation"] == [0.0 if order == 0 else (rate ** k - 1) / 2] * 3


def test_inputs_metadata_and_replace(tmp_path):
    a = volume("uint8"); p = tmp_path / "sub" / "a.ome.zarr"
    qimcc.export_ome_zarr(p, a, 32, progress_bar=False, spacing=(3, 1, 0.5))
    with pytest.raises(ValueError, match="already exists"):
        qimcc.export_ome_zarr(p, a, 32, progress_bar=False)
    # from a path (spacing kept), and onto the image it is read from
    qimcc.export_ome_zarr(p, p, 16, replace=True, progress_bar=False)
    lv, ds = levels(p)
    assert np.array_equal(lv[0][:], a) and lv[0].chunks == (16,) * 3
    assert ds[1]["coordinateTransformations"][0]["scale"] == [6.0, 2.0, 1.0]
    # a failing export leaves the old image and no partial folder
    class Bad:
        shape = a.shape; dtype = a.dtype
        def __getitem__(self, i): raise OSError("read error")
    with pytest.raises(OSError):
        qimcc.export_ome_zarr(p, Bad(), 16, replace=True, progress_bar=False)
    assert np.array_equal(levels(p)[0][0][:], a) and [f.name for f in p.parent.iterdir()] == [p.name]
    (tmp_path / "docs").mkdir(); (tmp_path / "docs" / "x.txt").write_text("keep")
    with pytest.raises(ValueError, match="not a Zarr"):
        qimcc.export_ome_zarr(tmp_path / "docs", a, replace=True, progress_bar=False)
    qimcc.export_ome_zarr(tmp_path / "be.zarr", a.astype(">u2"), 64, progress_bar=False)
    assert np.array_equal(levels(tmp_path / "be.zarr")[0][0][:], a)
    try:
        from ome_zarr_models.v05.image import Image
    except ImportError:
        return
    Image.from_zarr(zarr.open_group(p, mode="r"))


def test_dask_input(tmp_path):
    da = pytest.importorskip("dask.array")
    a = volume("int16")
    qimcc.export_ome_zarr(tmp_path / "d.zarr", da.from_array(a, chunks=(20, 50, 30)), 16, progress_bar=False)
    qimcc.export_ome_zarr(tmp_path / "n.zarr", a, 16, progress_bar=False)
    for x, y in zip(levels(tmp_path / "d.zarr")[0], levels(tmp_path / "n.zarr")[0]):
        assert np.array_equal(x[:], y[:])


def test_labels_follow_thin_exported_image(tmp_path):
    a = np.zeros((9, 200, 260), np.uint8); a[2:7, 10:150, 20:240] = 1; a[8, 190:, 250:] = 1
    qimcc.export_ome_zarr(tmp_path / "t.zarr", a, 16, progress_bar=False)
    r = qimcc.label(tmp_path / "t.zarr", tmp_path / "t.zarr" / "labels" / "cc", block=64)
    lab = r.labels[:]; lv, _ = levels(tmp_path / "t.zarr" / "labels" / "cc"); im, _ = levels(tmp_path / "t.zarr")
    assert len(lv) == len(im) == 6
    for k, (v, i) in enumerate(zip(lv, im)):
        f = 2 ** k
        assert v.shape == i.shape and np.array_equal(v[:], lab[::f, ::f, ::f])


def test_same_arguments_as_qim3d():
    q = pytest.importorskip("qim3d")
    a = inspect.signature(q.io.export_ome_zarr).parameters; b = inspect.signature(qimcc.export_ome_zarr).parameters
    assert list(b)[:len(a)] == list(a) and all(a[k].default == b[k].default for k in a)


def test_cli_export(tmp_path):
    a = volume("uint16"); zarr.create_array(tmp_path / "a.zarr", data=a, chunks=(16,) * 3)
    r = subprocess.run([sys.executable, "-m", "qimcc", "export", tmp_path / "a.zarr", tmp_path / "o.zarr", "--chunk-size", "32",
                        "--order", "0", "--spacing", "2", "1", "1"], capture_output=True, text=True, check=True)
    assert json.loads(r.stdout)["cmd"] == "export" and "100 %" in r.stderr
    lv, ds = levels(tmp_path / "o.zarr")
    assert np.array_equal(lv[1][:], a[::2, ::2, ::2]) and ds[0]["coordinateTransformations"][0]["scale"] == [2, 1, 1]

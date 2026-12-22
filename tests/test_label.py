"""qimcc.label / regionprops against scipy, scikit-image and numpy references."""
import numpy as np
import pytest
import zarr
from scipy import ndimage as ndi

import qimcc
from conftest import STRUCT, blobs


def ref_basic(ref, n):
    idx = np.arange(1, n + 1)
    z, y, x = np.indices(ref.shape)
    cnt = ndi.sum_labels(np.ones_like(ref), ref, idx)
    cen = np.stack([ndi.mean(c, ref, idx) for c in (z, y, x)], 1)
    mn = np.stack([ndi.minimum(c, ref, idx) for c in (z, y, x)], 1)
    mx = np.stack([ndi.maximum(c, ref, idx) for c in (z, y, x)], 1)
    return cnt, cen, mn, mx


@pytest.mark.parametrize("conn", [6, 18, 26])
@pytest.mark.parametrize("block", [7, 16, 37])
def test_partition_and_basic_table(volume, conn, block):
    r = qimcc.label(volume, connectivity=conn, block=block, threads=4)
    ref, n = ndi.label(volume, STRUCT[conn])
    sp = qimcc.same_partition(r.labels, ref, chunk=32, return_map=True)
    assert sp["same"] and r.n_objects == n
    # table rows follow qimcc ids; reorder the reference through the id map
    perm = sp["map"][1:] - 1                       # qimcc id k+1 -> scipy id perm[k]+1
    cnt, cen, mn, mx = (a[perm] for a in ref_basic(ref, n))
    t = r.table
    assert np.array_equal(t.voxel_count, cnt)
    assert np.allclose(t[["centroid_z", "centroid_y", "centroid_x"]], cen)
    assert np.array_equal(t[["bbox_min_z", "bbox_min_y", "bbox_min_x"]], mn)
    assert np.array_equal(t[["bbox_max_z", "bbox_max_y", "bbox_max_x"]], mx)


@pytest.mark.parametrize("conn", [6, 18, 26])
def test_single_block_matches_scipy_numbering(volume, conn):
    r = qimcc.label(volume, connectivity=conn, block=max(volume.shape))
    ref, _ = ndi.label(volume, STRUCT[conn])
    assert np.array_equal(r.labels, ref.astype(np.uint32))


def test_threads_do_not_change_output(volume):
    a = qimcc.label(volume, block=16, threads=1, properties="full")
    b = qimcc.label(volume, block=16, threads=6, properties="full")
    assert np.array_equal(a.labels, b.labels)
    assert np.array_equal(a.raw_table, b.raw_table, equal_nan=True)


def test_block_size_changes_numbering_not_objects(volume):
    a = qimcc.label(volume, block=8)
    b = qimcc.label(volume, block=29)
    assert qimcc.same_partition(a.labels, b.labels)["same"]


@pytest.mark.parametrize("conn", [6, 26])
def test_full_properties_against_skimage(conn):
    from skimage.measure import euler_number, regionprops_table
    m = blobs((40, 44, 48), 0.25, 7)
    grey = np.random.default_rng(3).normal(100, 20, m.shape).astype(np.float32)
    r = qimcc.label(m, connectivity=conn, block=13, properties="full", intensity=grey)
    lab = np.asarray(r.labels).astype(np.int64)
    sk = regionprops_table(lab, intensity_image=grey, properties=["label", "area", "centroid", "bbox",
                                                                   "intensity_mean", "intensity_min", "intensity_max"])
    t = r.table
    assert np.array_equal(t.label, sk["label"]) and np.array_equal(t.voxel_count, sk["area"])
    for k, a in enumerate("zyx"):
        assert np.allclose(t[f"centroid_{a}"], sk[f"centroid-{k}"])
        assert np.array_equal(t[f"bbox_min_{a}"], sk[f"bbox-{k}"]) and np.array_equal(t[f"bbox_max_{a}"] + 1, sk[f"bbox-{k + 3}"])
    assert np.allclose(t.intensity_mean, sk["intensity_mean"], rtol=1e-6)
    assert np.array_equal(t.intensity_min, sk["intensity_min"]) and np.array_equal(t.intensity_max, sk["intensity_max"])
    # second moments and intensity std from the voxel lists
    for k in range(len(t)):
        v = np.argwhere(lab == k + 1).astype(float)
        c = np.cov(v.T, bias=True) if len(v) > 1 else np.zeros((3, 3))
        assert np.allclose([t.cov_zz[k], t.cov_yy[k], t.cov_xx[k], t.cov_zy[k], t.cov_zx[k], t.cov_yx[k]],
                           [c[0, 0], c[1, 1], c[2, 2], c[0, 1], c[0, 2], c[1, 2]], atol=1e-6)
        assert np.isclose(t.intensity_std[k], grey[lab == k + 1].astype(float).std(), rtol=1e-5)
    # surface faces: object voxel faces next to background or the border
    p = np.pad(lab, 1)
    for k in range(len(t)):
        obj = p == k + 1
        s = sum(int((obj & ~np.roll(obj, sh, ax)).sum()) for ax in range(3) for sh in (1, -1))
        assert t.surface_faces[k] == s
    # Euler number: in the labelling pass for 26-connectivity, from the label image for 6
    tab = t if conn == 26 else qimcc.regionprops(r.labels, connectivity=6, block=13)
    for k in range(len(tab)):
        assert tab.euler_number[k] == euler_number(lab == k + 1, connectivity={6: 1, 26: 3}[conn])


def test_regionprops_equals_label_table_and_skips_missing_ids():
    m = blobs((50, 40, 30), 0.2, 11)
    r = qimcc.label(m, block=16, properties="full")
    df = qimcc.regionprops(r.labels, block=21)
    assert np.allclose(df.to_numpy(float), r.table.to_numpy(float), equal_nan=True)
    gaps = np.asarray(r.labels).astype(np.uint32) * 3            # ids 3, 6, 9, ...
    dg = qimcc.regionprops(gaps, block=16)
    assert np.array_equal(dg.label, 3 * r.table.label) and np.array_equal(dg.voxel_count, r.table.voxel_count)


def test_nonbinary_input_is_nonzero_foreground():
    m = blobs((30, 30, 30), 0.3, 2)
    v = (m * np.random.default_rng(0).integers(1, 3000, m.shape)).astype(np.uint16)   # values above 255
    assert np.array_equal(qimcc.label(v, block=11).labels, qimcc.label(m, block=11).labels)


def test_empty_and_full_volumes():
    e = qimcc.label(np.zeros((20, 21, 22), bool), block=8)
    assert e.n_objects == 0 and not e.labels.any() and len(e.table) == 0
    f = qimcc.label(np.ones((20, 21, 22), bool), block=8, properties="full")
    assert f.n_objects == 1 and f.table.voxel_count[0] == 20 * 21 * 22 and f.table.euler_number[0] == 1


def test_zarr_to_zarr_plain_and_ome(tmp_path):
    m = blobs((60, 50, 40), 0.2, 5)
    src = zarr.create_array(tmp_path / "m.zarr", shape=m.shape, chunks=(32,) * 3, dtype=np.uint8)
    src[:] = m
    ref = qimcc.label(m, block=32)
    a = qimcc.label(tmp_path / "m.zarr", tmp_path / "plain.zarr", block=32, ome=False)
    b = qimcc.label(str(tmp_path / "m.zarr"), tmp_path / "lab.ome.zarr", block=32)
    assert np.array_equal(a.labels[:], ref.labels) and np.array_equal(b.labels[:], ref.labels)
    assert np.array_equal(zarr.open_array(tmp_path / "lab.ome.zarr" / "0")[:], ref.labels)
    t = qimcc.label(tmp_path / "m.zarr", block=32)                 # on-disk input, no out: table only
    assert t.labels is None and t.n_objects == ref.n_objects
    try:
        from ome_zarr_models.v05.image_label import ImageLabel
    except ImportError:
        return
    ImageLabel.from_zarr(zarr.open_group(tmp_path / "lab.ome.zarr", mode="r"))


def test_restart_resumes(tmp_path):
    from qimcc import _pipeline as R
    m = blobs((48, 48, 48), 0.3, 9)
    src = zarr.create_array(tmp_path / "m.zarr", shape=m.shape, chunks=(16,) * 3, dtype=np.uint8)
    src[:] = m
    fresh = qimcc.label(tmp_path / "m.zarr", tmp_path / "a.zarr", block=16, properties="full", ome=False)
    # a run stopped after part of pass 1, resumed by calling label again with the same run_dir
    rd = tmp_path / "run"
    zarr.create_array(tmp_path / "b.zarr", shape=m.shape, chunks=(16,) * 3, dtype=np.uint32, fill_value=0)
    run = R.init(rd, str(tmp_path / "m.zarr"), 16, 26, "full", None, str(tmp_path / "b.zarr"), None, True, None)
    R.warm(); R.pass1(run, range(0, 11), threads=2)
    again = qimcc.label(tmp_path / "m.zarr", tmp_path / "b.zarr", block=16, properties="full", ome=False, run_dir=rd)
    assert again.run_dir == str(rd)
    assert np.array_equal(again.labels[:], fresh.labels[:])
    assert np.array_equal(again.raw_table, fresh.raw_table, equal_nan=True)


def test_estimate_runs_and_is_plausible():
    m = blobs((64, 64, 64), 0.2, 1)
    e = qimcc.estimate(m, block=32, threads=2)
    assert e["n_blocks"] == 8 and e["time_s"] >= 0 and e["peak_memory_gib"] > 0
    assert 0.3 < e["provisional_objects"] / qimcc.label(m, block=32).timings["n_provisional"] < 3


def test_euler_tables_reproduce_from_skimage():
    from qimcc._euler_lut import LUT, derive
    for c in (6, 26):
        lut, etr, ete = derive(c, n_train=1500, n_test=300)
        assert etr == 0 and ete == 0 and np.array_equal(lut, LUT[c])


def test_pyramid_written_in_pass3_equals_subsampling(tmp_path):
    m = blobs((140, 130, 150), 0.2, 12)
    r = qimcc.label(m, tmp_path / "l.ome.zarr", block=32)
    g = zarr.open_group(tmp_path / "l.ome.zarr", mode="r")
    lv0 = g["0"][:]
    assert r.timings["pyramid_levels"] == 1 and "pyramid_s" not in r.timings
    assert np.array_equal(g["1"][:], lv0[::2, ::2, ::2])
    # inside an image whose levels are not power-of-two subsamplings: built after pass 3
    img = zarr.open_group(tmp_path / "img.ome.zarr", mode="w")
    img.create_array("0", data=m.astype(np.uint8), chunks=(32,) * 3, dimension_names=("z", "y", "x"))
    img.create_array("1", data=m[::3, ::3, ::3].astype(np.uint8), chunks=(32,) * 3, dimension_names=("z", "y", "x"))
    img.attrs["ome"] = {"version": "0.5", "multiscales": [{"axes": [{"name": a, "type": "space"} for a in "zyx"],
                        "datasets": [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": [3.0 ** k] * 3}]} for k in (0, 1)]}]}
    r2 = qimcc.label(tmp_path / "img.ome.zarr", tmp_path / "img.ome.zarr" / "labels" / "cc", block=32)
    l2 = zarr.open_group(tmp_path / "img.ome.zarr" / "labels" / "cc", mode="r")
    assert "pyramid_s" in r2.timings and np.array_equal(l2["1"][:], l2["0"][:][::3, ::3, ::3])
    try:
        from ome_zarr_models.v05.image import Image
        from ome_zarr_models.v05.image_label import ImageLabel
    except ImportError:
        return
    ImageLabel.from_zarr(g); Image.from_zarr(zarr.open_group(tmp_path / "img.ome.zarr", mode="r"))


def test_result_unpacks_into_labels_and_table():
    m = blobs((30, 40, 50), 0.2, 3)
    r = qimcc.label(m, block=16)
    labels, table = qimcc.label(m, block=16)
    assert np.array_equal(labels, r.labels) and table.equals(r.table)


@pytest.mark.parametrize("conn", [6, 26])
def test_new_properties_against_skimage(conn):
    from skimage.measure import regionprops_table
    from qimcc.table import ORDERS
    m = blobs((40, 44, 48), 0.25, 5)
    g = np.random.default_rng(7).random(m.shape).astype(np.float32) * 100 + 1
    r = qimcc.label(m, properties="all", intensity=g, block=16, connectivity=conn)
    lab = np.asarray(r.labels).astype(np.int64)
    t = r.table
    props = ["area_bbox", "extent", "equivalent_diameter_area", "centroid_local", "inertia_tensor",
             "inertia_tensor_eigvals", "axis_major_length", "axis_minor_length", "centroid_weighted",
             "centroid_weighted_local", "moments", "moments_central", "moments_normalized", "moments_weighted",
             "moments_weighted_central", "moments_weighted_normalized"]
    ref = regionprops_table(lab, g.astype(np.float64), properties=["label"] + props)
    assert np.array_equal(ref["label"], t.label.values)
    pairs = {"area_bbox": "area_bbox", "extent": "extent", "equivalent_diameter_area": "equivalent_diameter_area",
             "axis_major_length": "axis_major_length", "axis_minor_length": "axis_minor_length"}
    for k, ax in enumerate("zyx"):
        pairs[f"centroid_local-{k}"] = f"centroid_local_{ax}"
        pairs[f"centroid_weighted-{k}"] = f"centroid_weighted_{ax}"
        pairs[f"centroid_weighted_local-{k}"] = f"centroid_weighted_local_{ax}"
        pairs[f"inertia_tensor_eigvals-{k}"] = f"inertia_tensor_eigvals-{k}"
        for j in range(3):
            pairs[f"inertia_tensor-{k}-{j}"] = f"inertia_tensor-{k}-{j}"
    for e in ORDERS:
        s = f"{e[0]}-{e[1]}-{e[2]}"
        for p in ("moments", "moments_weighted"):
            pairs[f"{p}-{s}"] = f"{p}-{s}"
            if sum(e) >= 2:
                pairs[f"{p}_central-{s}"] = f"{p}_central-{s}"
                pairs[f"{p}_normalized-{s}"] = f"{p}_normalized-{s}"
    for a, b in pairs.items():
        x, y = np.asarray(ref[a], float), t[b].values.astype(float)
        ok = np.isfinite(x)                      # skimage gives NaN for some axis lengths of tiny objects
        scale = max(1.0, np.abs(x[ok]).max(initial=0))
        assert np.allclose(y[ok], x[ok], rtol=1e-7, atol=1e-9 * scale), a
    # "full" has everything except the moment arrays; "basic" the derived columns of the basic set
    full = qimcc.label(m, properties="full", intensity=g, block=16, connectivity=conn).table
    assert not any(c.startswith("moments") for c in full.columns) and "inertia_tensor-0-0" in full
    basic = qimcc.label(m, block=16, connectivity=conn).table
    assert {"area_bbox", "extent", "equivalent_diameter_area", "centroid_local_z"} <= set(basic.columns)
    assert "centroid_weighted_z" not in qimcc.label(m, properties="full", block=16).table


def test_moments_accurate_far_from_origin():
    """A small object split over two blocks near (9000, 8500, 9900) of a 10000^3 volume: the moments must
    match skimage on the same object at the origin (central moments do not depend on the position)."""
    from skimage.measure import regionprops_table
    from qimcc import _props as P6, table as T
    m = blobs((24, 20, 22), 0.5, 11)
    lab = ndi.label(m, STRUCT[26])[0]
    lab = (lab == np.bincount(lab.ravel())[1:].argmax() + 1)           # the largest object
    g = np.random.default_rng(2).random(m.shape) * 50 + 1
    off = np.array([9000, 8500, 9900]); h = 9                           # blocks [0, 9) and [9, 24) in z
    rows, ids, ref, seen = [], [], np.zeros((1, 3)), np.zeros(1, np.bool_)
    lohi = np.zeros(3, np.bool_)
    for z0, z1 in ((0, h), (h, 24)):
        loc = np.ascontiguousarray(lab[z0:z1]).astype(np.uint32)
        if not loc.any():
            continue
        st = P6.props_block(loc, 1, np.ascontiguousarray(g[z0:z1]), True, off[0] + z0, off[1], off[2],
                            lohi, lohi, False, P6.LUT[26], True)
        P6.shift_rows(st, np.array([1]), off[0] + z0, off[1], off[2], ref, seen, True)
        rows.append(st); ids.append(1)
    raw = P6.combine(np.array(ids), np.vstack(rows), 1)
    P6.to_bbox(raw, ref, True)
    raw[:, 20:22] = np.nan
    t = T.to_frame(raw, moments=True)
    names = ["moments", "moments_central", "moments_normalized", "moments_weighted",
             "moments_weighted_central", "moments_weighted_normalized", "inertia_tensor", "centroid_local"]
    ref_t = regionprops_table(lab.astype(np.int64), g, properties=names)
    n = 0
    for e in T.ORDERS:
        s = f"{e[0]}-{e[1]}-{e[2]}"
        for p in ("moments", "moments_weighted") + (("moments_central", "moments_normalized", "moments_weighted_central",
                                                     "moments_weighted_normalized") if sum(e) >= 2 else ()):
            x = float(ref_t[f"{p}-{s}"][0]); y = float(t[f"{p}-{s}"][0])
            assert abs(y - x) <= 1e-9 * max(1.0, abs(x)) + 1e-9, (p, s, x, y); n += 1
    assert n == 104


def _hull_reference(lab, n):
    """Brute force: hull of all corners of all voxels of each object."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    C = np.array([[a, b, c] for a in (-.5, .5) for b in (-.5, .5) for c in (-.5, .5)])
    vol = np.full(n, np.nan); fer = np.full(n, np.nan)
    for i in range(1, n + 1):
        p = np.argwhere(lab == i).astype(float)
        if len(p) == 0:
            continue
        q = (p[:, None, :] + C).reshape(-1, 3)
        h = ConvexHull(q)
        vol[i - 1] = h.volume; fer[i - 1] = pdist(q[h.vertices]).max()
    return vol, fer


@pytest.mark.parametrize("conn", [6, 26])
def test_hull_solidity_feret_exact_across_blocks(conn):
    m = blobs((40, 45, 50), 0.3, 21)
    r = qimcc.label(m, block=16, connectivity=conn, hull=True)
    lab = np.asarray(r.labels)
    vol, fer = _hull_reference(lab, r.n_objects)
    t = r.table
    assert np.allclose(t.convex_volume, vol, rtol=1e-9) and np.allclose(t.feret_diameter, fer, rtol=1e-9)
    assert np.allclose(t.convex_solidity, t.voxel_count / vol) and (t.convex_solidity <= 1 + 1e-12).all()
    assert "convex_volume" not in qimcc.label(m, block=16, connectivity=conn).table
    # from a label image with gaps in the ids, blocks of another size
    gaps = lab.astype(np.uint32) * 3
    df = qimcc.regionprops(gaps, block=13, properties="basic", hull=True)
    assert np.array_equal(df.label.values, np.arange(1, r.n_objects + 1) * 3)
    assert np.allclose(df.convex_volume, vol, rtol=1e-9) and np.allclose(df.feret_diameter, fer, rtol=1e-9)


def test_hull_relation_to_skimage():
    """Not the same definitions (see qimcc._hull): record how far apart they are on blob-like objects."""
    from skimage.measure import regionprops_table
    m = blobs((50, 50, 50), 0.15, 4, sigma=2)
    r = qimcc.label(m, block=20, hull=True)
    t = r.table
    from skimage.measure import regionprops
    a, f = [], []
    for p in regionprops(np.asarray(r.labels).astype(np.int64)):
        if p.area < 20:
            continue
        try:
            fd = p.feret_diameter_max                # fails in skimage for some flat objects
        except ValueError:
            continue
        row = t.iloc[p.label - 1]
        a.append(p.area_convex / row.convex_volume); f.append(fd / row.feret_diameter)
    a, f = np.array(a), np.array(f)
    assert len(a) >= 10 and 0.6 < a.min() and a.max() <= 1.0 and 0.75 < f.min() and f.max() <= 1.0

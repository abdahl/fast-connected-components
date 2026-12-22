"""OME-Zarr input and output (zarr v3, OME-Zarr 0.5).

Input: a path to a plain Zarr array, or to an OME-Zarr image or label group (multiscales: level 0 is used
and its scale is read). Output: a label image group with multiscales metadata, an image-label entry and a
nearest-neighbour pyramid (every second voxel per level). When the output lies in <image>/labels/<name>,
the labels group lists it, as the specification asks.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr

VERSION = "0.5"


def _attrs(g):
    return dict(g.attrs)


def _ome(attrs):
    return attrs.get("ome", attrs)          # 0.5 nests under "ome"; 0.4 stored keys at the top level


def resolve(path):
    """-> (path of the level-0 array, scale [z, y, x] or None, multiscales axes or None)."""
    p = Path(path)
    node = zarr.open(p, mode="r")
    if isinstance(node, zarr.Array):
        return p, None, None
    ms = _ome(_attrs(node)).get("multiscales")
    if not ms:
        raise ValueError(f"{p} is a Zarr group without OME multiscales metadata")
    ds = ms[0]["datasets"][0]
    scale = None
    for t in ds.get("coordinateTransformations", []):
        if t.get("type") == "scale":
            scale = [float(v) for v in t["scale"]][-3:]
    return p / ds["path"], scale, ms[0].get("axes")


def create_label_image(out, shape, chunks, scale=None, name=None, levels=None, compressor=None):
    """Create an empty label image group at `out` with level 0 at out/0 (uint32). Returns its path."""
    out = Path(out)
    g = zarr.open_group(out, mode="w")
    comp = compressor or zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")
    g.create_array("0", shape=shape, chunks=chunks, dtype=np.uint32, compressors=comp, fill_value=0,
                   dimension_names=("z", "y", "x"))
    labels_dir = out.parent
    in_image = labels_dir.name == "labels" and (labels_dir.parent / "zarr.json").exists()
    _write_meta(g, scale, name or out.name, 1, {"source": {"image": "../../"}} if in_image else {})
    if in_image:
        lg = zarr.open_group(labels_dir, mode="a")
        o = dict(lg.attrs.get("ome", {}))
        names = list(o.get("labels", []))
        if out.name not in names:
            names.append(out.name)
        lg.attrs["ome"] = {"version": VERSION, "labels": names}
    return out / "0"


def _write_meta(g, scale, name, nlev, image_label, scales=None):
    s0 = list(scale) if scale else [1.0, 1.0, 1.0]
    scales = scales or [[v * 2 ** k for v in s0] for k in range(nlev)]
    ds = [{"path": str(k), "coordinateTransformations": [{"type": "scale", "scale": list(sc)}]}
          for k, sc in enumerate(scales)]
    ms = {"name": name, "axes": [{"name": a, "type": "space"} for a in "zyx"], "datasets": ds}
    g.attrs["ome"] = {"version": VERSION, "multiscales": [ms], "image-label": image_label}


def _parent_levels(out):
    """Shapes and scales of the parent image's levels when out is <image>/labels/<name>, else None."""
    out = Path(out); img = out.parent.parent
    if out.parent.name != "labels" or not (img / "zarr.json").exists():
        return None
    try:
        ms = _ome(_attrs(zarr.open_group(img, mode="r")))["multiscales"][0]
    except Exception:
        return None
    lv = []
    for d in ms["datasets"]:
        sc = next((t["scale"][-3:] for t in d.get("coordinateTransformations", []) if t.get("type") == "scale"), None)
        lv.append((zarr.open_array(img / d["path"], mode="r").shape[-3:], sc))
    return lv


def _level_factor(shape0, shp, scale0, scale):
    """Integer f with shp = ceil(shape0 / f) on every axis, or None. The metadata scales are tried first:
    on short axes the ratio of the shapes alone is too coarse (70 / 3 for a factor of 32)."""
    k = int(np.argmax(shape0))
    cand = [scale[k] / scale0[k]] if scale and scale0 else []
    for v in cand + [shape0[k] / shp[k]]:
        f = int(round(v))
        if f >= 1 and abs(v - f) <= 0.5 and all(-(-a // f) == b for a, b in zip(shape0, shp)):
            return f
    return None


def build_pyramid(out, levels=None, threads=8, min_size=64):
    """Add levels 1.. to a label image by taking every f-th voxel of level 0 (labels stay labels).
    Inside an image's labels/ folder the levels follow the parent image (same count, shapes and scales,
    as the specification requires). Otherwise f = 2, 4, 8, ... until the smallest axis would drop below
    min_size (at most 6 levels), or `levels` levels."""
    out = Path(out)
    g = zarr.open_group(out, mode="a")
    a0 = g["0"]
    o = _ome(_attrs(g)); ms = o["multiscales"][0]
    s0 = ms["datasets"][0]["coordinateTransformations"][0]["scale"]
    parent = _parent_levels(out)
    if parent is not None:
        shapes = [tuple(p[0]) for p in parent]
        scales = [p[1] or [v * a0.shape[k] / sh[k] for k, v in enumerate(s0)] for p, sh in zip(parent, shapes)]
    else:
        if levels is None:
            levels = 0; s = min(a0.shape)
            while s // 2 >= min_size and levels < 6:
                s //= 2; levels += 1
        shapes = [tuple(-(-v // 2 ** k) for v in a0.shape) for k in range(levels + 1)]
        scales = [[v * 2 ** k for v in s0] for k in range(levels + 1)]
    for k in range(1, len(shapes)):
        shp = shapes[k]
        fi = _level_factor(a0.shape, shp, scales[0], scales[k])
        f = [fi] * 3 if fi else [max(1, round(a0.shape[i] / shp[i])) for i in range(3)]
        ch = tuple(min(c, v) for c, v in zip(a0.chunks, shp))
        a = g.create_array(str(k), shape=shp, chunks=ch, dtype=np.uint32, compressors=a0.compressors,
                           fill_value=0, overwrite=True, dimension_names=("z", "y", "x"))
        idx = [(z, y, x) for z in range(0, shp[0], ch[0]) for y in range(0, shp[1], ch[1]) for x in range(0, shp[2], ch[2])]

        def task(i, a=a, f=f, ch=ch, shp=shp):
            dst = tuple(slice(v, min(v + c, s)) for v, c, s in zip(i, ch, shp))
            src = tuple(slice(d.start * ff, min(d.stop * ff, n), ff) for d, ff, n in zip(dst, f, a0.shape))
            blk = a0[src]
            a[tuple(slice(d.start, d.start + b) for d, b in zip(dst, blk.shape))] = blk
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(task, idx))
    _write_meta(g, s0, ms.get("name"), len(shapes), o.get("image-label", {}), scales)
    return len(shapes) - 1


def plan_levels(out, shape, block, scale=None, min_size=64):
    """Pyramid levels pass 3 can write directly: [(factor, shape, scale), ...] for levels 1.., or None
    when they cannot be (parent image levels that are not power-of-two subsamplings dividing the block).
    Inside <image>/labels/ the levels follow the parent image; otherwise factors 2, 4, ... while the
    smallest axis stays >= min_size (at most 6 levels)."""
    s0 = list(scale) if scale else [1.0, 1.0, 1.0]
    parent = _parent_levels(out)
    if parent is not None:
        lv = []
        for shp, sc in parent[1:]:
            fi = _level_factor(shape, shp, parent[0][1], sc)
            if fi is None or block % fi:
                return None
            lv.append((fi, tuple(shp), list(sc) if sc else [v * fi for v in s0]))
        return lv
    lv = []; f = 2
    while min(shape) // f >= min_size and len(lv) < 6 and block % f == 0:
        lv.append((f, tuple(-(-v // f) for v in shape), [v * f for v in s0])); f *= 2
    return lv


def create_levels(out, plan, block):
    """Create the (empty) arrays of planned levels, chunks block/factor, and write the metadata.
    Returns [[path, factor], ...] for the pipeline."""
    out = Path(out)
    g = zarr.open_group(out, mode="a")
    a0 = g["0"]
    res = []
    for k, (f, shp, _) in enumerate(plan, start=1):
        ch = tuple(min(block // f, v) for v in shp)
        g.create_array(str(k), shape=shp, chunks=ch, dtype=np.uint32, compressors=a0.compressors, fill_value=0,
                       overwrite=True, dimension_names=("z", "y", "x"))
        res.append([str(out / str(k)), f])
    o = _ome(_attrs(g)); ms = o["multiscales"][0]
    s0 = ms["datasets"][0]["coordinateTransformations"][0]["scale"]
    _write_meta(g, s0, ms.get("name"), len(plan) + 1, o.get("image-label", {}), [s0] + [p[2] for p in plan])
    return res


def write_table_attr(out, info):
    """Record how the labels were made (qimcc version, settings) next to the OME metadata."""
    g = zarr.open_group(out, mode="a")
    g.attrs["qimcc"] = json.loads(json.dumps(info))

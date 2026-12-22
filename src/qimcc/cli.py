"""Command line.

  qimcc label SRC OUT [--table T.csv|T.parquet] [--connectivity 26] [--block 256] [--properties basic|full|all]
                      [--intensity GREY] [--threads N] [--run-dir D] [--keep-run] [--no-ome] [--kernel gpu|hybrid]
                      [--threshold T | --threshold LO:HI | --label-value V] [--hull]
  qimcc regionprops LABELS --table T [--intensity GREY] [--properties full|basic|all] [--connectivity 26]
  qimcc estimate SRC [--connectivity 26] [--block 256] [--threads N] [--no-labels]
  qimcc export SRC OUT [--chunk-size 256] [--downsample-rate 2] [--order 1] [--method M] [--replace]
                       [--spacing Z Y X] [--threads N]      OME-Zarr image, same data type at every level
  qimcc run init|pass1|merge|pass3|status RUN ...   one pass of a restartable run, for cluster array jobs:
      qimcc run init RUN --src S [--out O] [--grey G] [--block 256] [--conn 26] [--props basic|full|all]
                         [--threshold T | LO:HI] [--label-value V] [--hull]
      qimcc run pass1 RUN [--part i/k | --blocks i:j] [--threads N]     (likewise pass3)
      qimcc run merge RUN [--threads N];  qimcc run status RUN
SRC / LABELS / GREY: Zarr arrays or OME-Zarr images (level 0 is used). Prints one JSON line.
Foreground: nonzero voxels by default; --threshold T: value > T; --threshold LO:HI: LO < value <= HI, either
end may be empty (":80" = 80 and darker; write --threshold=-5:3 for negative limits); --label-value V: value == V.
"""
import argparse
import json
import os
import sys
import time


def _num(s):
    try:
        return int(s)
    except ValueError:
        return float(s)


def _threshold(s):
    """'T' -> T; 'LO:HI', ':HI', 'LO:' -> (LO, HI) with None for an empty end."""
    if ":" not in s:
        return _num(s)
    lo, hi = s.split(":")
    return (_num(lo) if lo else None, _num(hi) if hi else None)


def _add_foreground(p):
    p.add_argument("--threshold", type=_threshold, metavar="T|LO:HI", help="foreground: value > T, or LO < value <= HI")
    p.add_argument("--label-value", type=_num, metavar="V", help="foreground: value == V")


def _run_cmd(argv):
    from . import _pipeline as R
    ap = argparse.ArgumentParser(prog="qimcc run")
    ap.add_argument("cmd", choices=["init", "pass1", "merge", "pass3", "all", "status"])
    ap.add_argument("run")
    ap.add_argument("--src"); ap.add_argument("--grey"); ap.add_argument("--out")
    ap.add_argument("--block", type=int, default=256); ap.add_argument("--conn", type=int, default=26)
    ap.add_argument("--props", default="basic"); ap.add_argument("--kernel")
    ap.add_argument("--hull", action="store_true")
    _add_foreground(ap)
    ap.add_argument("--blocks"); ap.add_argument("--part"); ap.add_argument("--threads", type=int, default=os.cpu_count())
    a = ap.parse_args(argv)
    if a.cmd == "init":
        from . import omezarr
        import numpy as np
        import zarr
        fg = R.foreground(a.threshold, a.label_value)
        src = str(omezarr.resolve(a.src)[0])
        grey = str(omezarr.resolve(a.grey)[0]) if a.grey else None
        if a.out and not os.path.exists(a.out):
            shape = zarr.open_array(src, mode="r").shape
            zarr.create_array(a.out, shape=shape, chunks=(min(a.block, 256),) * 3, dtype=np.uint32, fill_value=0,
                              compressors=zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle"))
        R.init(a.run, src, a.block, a.conn, a.props, grey, a.out, None, True, a.kernel, None, a.hull, fg)
        print(json.dumps({"cmd": "init", "run": a.run})); return
    run = R.Run(a.run)
    if a.cmd == "status":
        print(json.dumps(R.status(run))); return
    R.warm()
    if run.meta["kernel"] in ("gpu", "hybrid"):
        from . import gpu
        gpu.warm()
    sel = R._part(a.part, len(run.blocks)) if a.part else R._range(a.blocks, len(run.blocks))
    t = time.perf_counter()
    if a.cmd == "pass1":
        r = {"blocks_done": R.pass1(run, sel, a.threads)}
    elif a.cmd == "merge":
        r = R.merge(run, a.threads)
    elif a.cmd == "pass3":
        r = {"blocks_done": R.pass3(run, sel, a.threads)}
    else:
        r = R.run_all(run, a.threads)
    print(json.dumps({"cmd": a.cmd, "time_s": round(time.perf_counter() - t, 3), **r}))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "run":
        return _run_cmd(argv[1:])
    import qimcc
    from . import table as T
    ap = argparse.ArgumentParser(prog="qimcc", description="Exact blockwise connected components (see qimcc run --help)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("label"); pl.add_argument("src"); pl.add_argument("out")
    pr = sub.add_parser("regionprops"); pr.add_argument("labels")
    pe = sub.add_parser("estimate"); pe.add_argument("src")
    px = sub.add_parser("export"); px.add_argument("src"); px.add_argument("out")
    px.add_argument("--chunk-size", type=int, default=256); px.add_argument("--downsample-rate", type=int, default=2)
    px.add_argument("--order", type=int, default=1, help="0 for segmentations (nearest), 1 averages")
    px.add_argument("--method", default="scaleZYXdask_coarsen"); px.add_argument("--replace", action="store_true")
    px.add_argument("--spacing", type=float, nargs=3, metavar=("Z", "Y", "X")); px.add_argument("--threads", type=int)
    _add_foreground(pl); _add_foreground(pe)
    for p in (pl, pr, pe):
        p.add_argument("--connectivity", type=int, default=26); p.add_argument("--block", type=int, default=256)
        p.add_argument("--threads", type=int)
    for p in (pl, pr):
        p.add_argument("--table"); p.add_argument("--intensity")
        p.add_argument("--hull", action="store_true", help="convex volume, solidity and Feret diameter")
    pl.add_argument("--properties", default="basic"); pr.add_argument("--properties", default="full")
    pl.add_argument("--run-dir"); pl.add_argument("--keep-run", action="store_true")
    pl.add_argument("--no-ome", action="store_true"); pl.add_argument("--kernel")
    pe.add_argument("--no-labels", action="store_true"); pe.add_argument("--properties", default="basic")
    a = ap.parse_args(argv)
    if a.cmd == "label":
        r = qimcc.label(a.src, a.out, connectivity=a.connectivity, block=a.block, properties=a.properties,
                        intensity=a.intensity, threads=a.threads, run_dir=a.run_dir, keep_run=a.keep_run or None,
                        kernel=a.kernel, ome=not a.no_ome, hull=a.hull,
                        threshold=a.threshold, label_value=a.label_value)
        if a.table:
            T.save(r.table, a.table)
        print(json.dumps({"cmd": "label", "out": r.out, "n_objects": r.n_objects, **r.timings}))
    elif a.cmd == "regionprops":
        df = qimcc.regionprops(a.labels, a.intensity, properties=a.properties, connectivity=a.connectivity,
                               block=a.block, threads=a.threads, hull=a.hull)
        if a.table:
            T.save(df, a.table)
        print(json.dumps({"cmd": "regionprops", "n_objects": len(df)}))
    elif a.cmd == "export":
        t = time.perf_counter()
        qimcc.export_ome_zarr(a.out, a.src, a.chunk_size, a.downsample_rate, a.order, a.replace, a.method,
                              spacing=a.spacing, threads=a.threads)
        print(json.dumps({"cmd": "export", "out": a.out, "time_s": round(time.perf_counter() - t, 3)}))
    else:
        print(json.dumps(qimcc.estimate(a.src, connectivity=a.connectivity, block=a.block, threads=a.threads,
                                        labels=not a.no_labels, properties=a.properties,
                                        threshold=a.threshold, label_value=a.label_value)))


if __name__ == "__main__":
    main()

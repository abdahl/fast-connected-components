"""Command line, including a run split into parts as cluster array jobs would do it."""
import json
import subprocess
import sys

import numpy as np
import zarr

import qimcc
from conftest import blobs


def q(*args):
    r = subprocess.run([sys.executable, "-m", "qimcc", *map(str, args)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_cli_label_table_estimate(tmp_path):
    m = blobs((50, 40, 45), 0.25, 4)
    zarr.create_array(tmp_path / "m.zarr", shape=m.shape, chunks=(32,) * 3, dtype=np.uint8)[:] = m
    r = q("label", tmp_path / "m.zarr", tmp_path / "l.ome.zarr", "--block", 16, "--properties", "full", "--table", tmp_path / "t.csv")
    ref = qimcc.label(m, block=16, properties="full")
    assert r["n_objects"] == ref.n_objects
    assert np.array_equal(zarr.open_array(tmp_path / "l.ome.zarr" / "0")[:], ref.labels)
    import pandas as pd
    assert np.allclose(pd.read_csv(tmp_path / "t.csv").to_numpy(float), ref.table.to_numpy(float), equal_nan=True)
    assert q("regionprops", tmp_path / "l.ome.zarr", "--table", tmp_path / "p.csv")["n_objects"] == ref.n_objects
    assert q("estimate", tmp_path / "m.zarr", "--block", 16)["n_blocks"] == 36


def test_cli_run_in_parts(tmp_path):
    m = blobs((64, 48, 40), 0.3, 6)
    zarr.create_array(tmp_path / "m.zarr", shape=m.shape, chunks=(16,) * 3, dtype=np.uint8)[:] = m
    run, out = tmp_path / "run", tmp_path / "out.zarr"
    q("run", "init", run, "--src", tmp_path / "m.zarr", "--out", out, "--block", 16)
    procs = [subprocess.Popen([sys.executable, "-m", "qimcc", "run", "pass1", str(run), "--part", f"{i}/3", "--threads", "2"])
             for i in range(3)]
    assert all(p.wait() == 0 for p in procs)
    q("run", "merge", run)
    for i in range(3):
        q("run", "pass3", run, "--part", f"{i}/3", "--threads", "2")
    assert q("run", "status", run) == {"blocks": 36, "pass1_done": 36, "merge_done": True, "pass3_done": 36}
    assert np.array_equal(zarr.open_array(out)[:], qimcc.label(m, block=16).labels)

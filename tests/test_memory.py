"""In-memory arrays are released when a call returns or fails."""
import gc
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import qimcc
from conftest import blobs
from qimcc import _pipeline as R


def test_arrays_released_after_each_call():
    m = blobs((40, 45, 50), 0.2, 3).astype(np.uint8); g = m * np.float32(2)
    refs = [weakref.ref(m), weakref.ref(g)]
    r = qimcc.label(m, intensity=g, properties="full", block=16)
    lab = r.labels; refs.append(weakref.ref(lab))
    assert lab.any() and not R._MEM                      # the result stays usable
    qimcc.regionprops(lab, g, block=16); qimcc.estimate(m, block=16)
    assert not R._MEM
    del m, g, r, lab; gc.collect()
    assert [w() for w in refs] == [None] * 3


def test_arrays_released_after_errors():
    a = np.zeros((8, 8, 8), np.uint8)
    with pytest.raises(ValueError):
        qimcc.label(a, intensity=np.zeros((4, 4, 4)), properties="full")
    with pytest.raises(TypeError):                       # fails inside pass 1
        qimcc.label(a, intensity=a.astype(complex), properties="full")
    assert not R._MEM


def test_parallel_calls_keep_their_own_arrays():
    ms = [blobs((40, 40, 40), 0.2, s) for s in range(6)]
    ref = [qimcc.label(m, block=16).labels for m in ms]
    with ThreadPoolExecutor(6) as ex:
        for _ in range(3):
            for a, b in zip(ex.map(lambda m: qimcc.label(m, block=16, threads=2).labels, ms), ref):
                assert np.array_equal(a, b)
    assert not R._MEM

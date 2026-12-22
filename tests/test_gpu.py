"""GPU and hybrid kernels give the same output as the CPU kernel (skipped without pyopencl / OpenCL)."""
import numpy as np
import pytest

import qimcc
from conftest import blobs

cl = pytest.importorskip("pyopencl")
pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("kernel", ["gpu", "hybrid"])
@pytest.mark.parametrize("conn", [6, 18, 26])
def test_gpu_equals_cpu(kernel, conn):
    try:
        cl.get_platforms()
    except Exception:
        pytest.skip("no OpenCL platform")
    m = blobs((70, 60, 50), 0.3, 8)
    a = qimcc.label(m, connectivity=conn, block=32, properties="full")
    b = qimcc.label(m, connectivity=conn, block=32, properties="full", kernel=kernel)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.raw_table, b.raw_table, equal_nan=True)

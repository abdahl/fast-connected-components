import numpy as np
import pytest
from scipy import ndimage as ndi

STRUCT = {6: ndi.generate_binary_structure(3, 1), 18: ndi.generate_binary_structure(3, 2), 26: np.ones((3, 3, 3), bool)}


def blobs(shape, density, seed, sigma=1.5):
    """Smooth random blobs (objects of a few voxels to large connected regions)."""
    rng = np.random.default_rng(seed)
    f = ndi.gaussian_filter(rng.standard_normal(shape), sigma)
    return f > np.quantile(f, 1 - density)


@pytest.fixture(params=[0, 1, 2])
def volume(request):
    s = request.param
    shapes = [(37, 41, 45), (64, 50, 33), (20, 70, 61)]
    dens = [0.08, 0.3, 0.5]
    if s == 2:   # noise: many tiny objects and diagonal contacts
        return np.random.default_rng(s).random(shapes[s]) < dens[s]
    return blobs(shapes[s], dens[s], s)

"""Compare SciPy and CuPy Euclidean cdist on the same pairs of 3D point clouds."""

import numpy as np
import pytest
import array_api_extra as xpx
from scipy.spatial.distance import cdist as scipy_cdist

try:
    import cupy as cp
    from cupyx.scipy.spatial.distance import cdist as cupy_cdist
    HAVE_CUPY = True
except (ModuleNotFoundError, ImportError):
    HAVE_CUPY = False

try:
   import torch
   torch.set_default_device("cuda")
   HAVE_TORCH = True
except (ModuleNotFoundError, ImportError):
   HAVE_TORCH = False


SIZES = (64, 512, 2048)

BACKENDS = {
    "numpy": np,
    "cupy": cp,
    "torch": torch,
}


# XXX: fold into the `benchmark` fixture
METERS = {
    "numpy": None,
    "cupy": "bx:cupy",
    "torch": "bx:torch-cuda",
}


# NB: cupy_cdist raises RuntimeError unless `cuvs` is importable
dist_funcs = {
    "numpy": scipy_cdist,
    "cupy": cupy_cdist,
    "torch": torch.cdist,
}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("backend", ["numpy", "cupy", "torch"])
def test_cdist_native(benchmark, backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp = BACKENDS[backend]
    dist_func = dist_funcs[backend]   # scipy_backend_for

    benchmark.meter = METERS[backend]  # XXX

    a, b = xp.asarray(a), xp.asarray(b)

    # benchmark
    distances = benchmark(dist_func, a, b)

    # verify
    xpx.testing.assert_close(distances, xp.asarray(baseline), atol=1e-11, rtol=1e-11)

"""Compare SciPy and CuPy Euclidean cdist on the same pairs of 3D point clouds."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist as scipy_cdist

SIZES = (64, 512, 2048)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("backend", ["numpy", "cupy"])
def test_cdist(benchmark, backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)

    if backend == "numpy":
        distances = benchmark(scipy_cdist, a, b)
    else:
        cp = pytest.importorskip("cupy", exc_type=ImportError)
        if not cp.is_available():
            pytest.skip("CuPy needs a CUDA device")
        pytest.importorskip("cuvs", exc_type=ImportError)
        from cupyx.scipy.spatial.distance import cdist as cupy_cdist

        x, y = cp.asarray(a), cp.asarray(b)
        stream = cp.cuda.get_current_stream()
        # Finish the host-to-device copies and first-use initialization before timing.
        cupy_cdist(x, y)
        stream.synchronize()

        if hasattr(benchmark, "meter"):
            benchmark.meter = "bx:cupy"
            result = benchmark(cupy_cdist, x, y)
        else:
            # Native pytest-benchmark has no meter. Wait once inside each call.
            def synchronized_cdist(x, y):
                result = cupy_cdist(x, y)
                stream.synchronize()
                return result

            result = benchmark(synchronized_cdist, x, y)

        assert isinstance(result, cp.ndarray)
        distances = cp.asnumpy(result)
        np.testing.assert_allclose(distances, scipy_cdist(a, b), rtol=1e-11, atol=1e-12)

    assert distances.shape == (size, size)
    assert distances.dtype == np.float64
    np.testing.assert_allclose(
        distances.diagonal(), np.linalg.norm(a - b, axis=1), rtol=1e-11, atol=1e-12
    )

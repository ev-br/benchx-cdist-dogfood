"""Compare SciPy and CuPy Euclidean cdist on the same pairs of 3D point clouds."""

import numpy as np
import pytest
import array_api_extra as xpx
from array_api_compat import (
    array_namespace, device as xp_device,
    is_numpy_namespace as is_numpy, is_torch_namespace as is_torch,
    is_cupy_namespace as is_cupy, is_jax_namespace as is_jax,
)
from scipy.spatial.distance import cdist as scipy_cdist

# XXX move to conftest.py
from benchx.pytest import array_meter_defaults as benchx_meter_defaults


try:
    import cupy as cp
    from cupyx.scipy.spatial.distance import cdist as cupy_cdist
    HAVE_CUPY = True
except (ModuleNotFoundError, ImportError):
    HAVE_CUPY = False

try:
   import torch
#   torch.set_default_device("cuda")
   HAVE_TORCH = True
except (ModuleNotFoundError, ImportError):
   HAVE_TORCH = False

import jax
import jax.numpy as jnp


SIZES = (64, 512, 2048)

BACKENDS = {
    "numpy": np,
    "cupy": cp,
    "torch": torch,
    "jax.numpy": jnp
}

KNOWN_BACKENDS = ("numpy", "cupy", "jax.numpy", "torch")


def xp_device_pair(value):
    """Handle parameter values like "torch" or "torch:cuda"
    """
    if isinstance(value, str):
        if ":" in value:
            xp_name, device_name = value.split(":")
        else:
            xp_name, device_name = value, ""
    else:
        raise NotImplementedError("non-str parametrization is TODO")

    if not xp_name in KNOWN_BACKENDS:
         raise ValueError(f"Unknown {xp_name = }.")

    bare_xp = BACKENDS[xp_name]
    xp = array_namespace(bare_xp.asarray(42))

    if xp_name in ("numpy", "cupy"):
          if device_name:
               raise ValueError(f"{xp_name} does not support {device_name = }.")

    # default device
    sentinel = xp.ones(3)
    device = xp_device(sentinel)

    # non-empty device strings set the device
    if device_name:
        if xp_name == "torch":
             device = device_name
        elif xp_name == "jax.numpy":
             device = jax.device(backend=device_name)[0]

    return xp, device


def scipy_namespace_for(xp):
    if is_numpy(xp):
        return scipy
    elif is_cupy(xp):
        return cupyx.scipy
    elif is_torch(xp):
        return torch
    else:
       raise ValueError(f"{xp = } not understood.")


def get_cdist_func(xp):
    if is_numpy(xp):
       return scipy_cdist
    if is_cupy(xp):
       return cupy_cdist
    if is_torch(xp):
       return torch.cdist
    else:
       raise ValueError(f"No native cdist for {xp = }.")


def cdist_generic(x, y, xp):
   return xp.sqrt(xp.sum(xp.square(x[:, None, :] - y[None, :, :]), axis=-1))


# NB: cupy_cdist raises RuntimeError unless `cuvs` is importable
dist_funcs = {
    "numpy": scipy_cdist,
    "cupy": cupy_cdist,
    "torch": torch.cdist,
}


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("backend", ["numpy", "cupy", "torch:cpu", "torch:cuda"])
def test_cdist_native(backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp, device = xp_device_pair(backend)
    dist_func = get_cdist_func(xp)

    a, b = xp.asarray(a, device=device), xp.asarray(b, device=device)

    # benchmark
###    distances = benchmark(dist_func, a, b)
    distances = dist_func(a, b)

    # verify
    xpx.testing.assert_close(distances, xp.asarray(baseline, device=device), atol=1e-11, rtol=1e-11)




@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("backend", ["numpy", "cupy", "torch:cpu", "torch:cuda", "jax.cpu"])
def test_cdist_generic(backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp, device = xp_device_pair(backend)

    a, b = xp.asarray(a, device=device), xp.asarray(b, device=device)

    distances = cdist_generic(a, b, xp)

    xpx.testing.assert_close(distances, xp.asarray(baseline, device=device), atol=1e-11, rtol=1e-11)

"""Compare SciPy and CuPy Euclidean cdist on the same pairs of 3D point clouds."""

import numpy as np
import pytest
import array_api_extra as xpx
from array_api_compat import (
    array_namespace, device as xp_device,
    is_numpy_namespace as is_numpy, is_torch_namespace as is_torch,
    is_cupy_namespace as is_cupy, is_jax_namespace as is_jax,
)

import torch
import cupy as cp
import jax
import jax.numpy as jnp

from cupyx.scipy.spatial.distance import cdist as cupy_cdist
from scipy.spatial.distance import cdist as scipy_cdist

# jitted and pythran-compiled distance functions
import multi_cdist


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
             device = jax.devices(backend=device_name)[0]

    return xp, device


def get_cdist_func(xp):
    if is_numpy(xp):
       return scipy_cdist
    if is_cupy(xp):
       # NB: raises RuntimeError unless `cuvs` is importable
       return cupy_cdist
    if is_torch(xp):
       return torch.cdist
    else:
       raise ValueError(f"No native cdist for {xp = }.")


def get_cdist_func_jit(xp):
    if is_numpy(xp):
       return multi_cdist.cdist_pythran
    if is_torch(xp):
       return multi_cdist.cdist_dynamo
    if is_jax(xp):
       return multi_cdist.cdist_jaxjit


def get_meter_for(xp, device):
    if is_jax(xp):
        return "bx:jax"
    if is_cupy(xp):
        return "bx:cupy"
    if is_torch(xp):
        return "bx:torch-cuda" if device == "cuda" else None
    return None


SIZES = (64, 512, 2048)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("backend", ["numpy", "cupy", "torch:cpu", "torch:cuda"])
def test_cdist_native(benchmark, backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp, device = xp_device_pair(backend)
    a, b = xp.asarray(a, device=device), xp.asarray(b, device=device)

    # backend-specific distance function
    dist_func = get_cdist_func(xp)

    benchmark.meter = get_meter_for(xp, device)  # XXX

    # benchmark
    distances = benchmark(dist_func, a, b)

    # verify
    xpx.testing.assert_close(distances, xp.asarray(baseline, device=device), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
     "backend",
     ["numpy", "cupy", "torch:cpu", "torch:cuda", "jax.numpy:cpu", "jax.numpy:cuda"]
)
def test_cdist_generic(benchmark, backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp, device = xp_device_pair(backend)
    a, b = xp.asarray(a, device=device), xp.asarray(b, device=device)

    # backend-specific distance function (eager)
    dist_func = multi_cdist.cdist_generic

    benchmark.meter = get_meter_for(xp, device)  # XXX

    # benchmark
    distances = benchmark(dist_func, a, b, xp)

    # verify
    xpx.testing.assert_close(distances, xp.asarray(baseline, device=device), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize(
    "backend",
    ["numpy", "torch:cpu", "torch:cuda", "jax.numpy:cpu", "jax.numpy:cuda"]
)
def test_cdist_jitted(benchmark, backend, size):
    a, b = np.random.default_rng(42).standard_normal((2, size, 3), dtype=np.float64)
    baseline = scipy_cdist(a, b)

    xp, device = xp_device_pair(backend)
    a, b = xp.asarray(a, device=device), xp.asarray(b, device=device)

    # backend-specific distance function (jit / pythran)
    dist_func = get_cdist_func_jit(xp)

    benchmark.meter = get_meter_for(xp, device)   # XXX

    # benchmark
    distances = benchmark(dist_func, a, b, xp)

    # verify
    xpx.testing.assert_close(distances, xp.asarray(baseline, device=device), atol=1e-11, rtol=1e-11)

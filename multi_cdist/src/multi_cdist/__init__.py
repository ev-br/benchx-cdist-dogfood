from ._src import cdist_generic
from ._pythran import cdist_generic as cdist_pythran


# JIT versions
import jax
cdist_jaxjit = jax.jit(cdist_generic, static_argnames=["xp"])

import torch
cdist_dynamo = torch.compile(fullgraph=True, dynamic=True)(cdist_generic)

# cupy.fuse cannot accept the module passed as xp.
# import cupy
# cdist_cupyfuse = cupy.fuse(cdist_generic)

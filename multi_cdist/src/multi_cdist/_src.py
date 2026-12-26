""" 'Generic' cdist implementation.
To be used for JITting and pythran AOT.
"""

#pythran export cdist_generic(float64[:, :], float64[:, :], numpy pkg)
def cdist_generic(x, y, xp):
   return xp.sqrt(xp.sum(xp.square(x[:, None, :] - y[None, :, :]), axis=-1))


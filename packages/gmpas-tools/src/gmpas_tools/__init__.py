"""gmpas tools: remapping to a lat/lon grid and preparing MPAS meshes.

The add-on behind `pip install "gmpas[tools]"`: `gmpas remap`, `scrip`,
`target`, and the `prep` commands that make and change meshes (create-region,
hfun, generate, scale, relocate). The core gmpas package is the viewer; it
reaches these only through gmpas._addons, when one of these commands runs.
"""

#: the gmpas add-on API this package was built for (gmpas._addons.API)
CORE_API = 1


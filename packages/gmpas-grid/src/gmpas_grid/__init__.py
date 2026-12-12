"""gmpas grid: the lat/lon viewer, for netCDF files and Zarr stores on a
regular latitude/longitude grid -- ERA5, CMIP, satellite products, OISST.

An add-on, installed from its branch:
`pip install "git+https://github.com/nmathewa/gmpas-lib@grid#subdirectory=packages/gmpas-grid"`.
The core gmpas package is the
MPAS viewer; it opens a lat/lon file through gmpas._addons, and says how to
install this when it is missing.
"""

from __future__ import annotations

from .viewer import KIND_CAPS, KIND_LABELS, GenericViewer

#: the gmpas add-on API this package was built for (gmpas._addons.API)
CORE_API = 1

__all__ = ["GenericViewer", "KIND_CAPS", "KIND_LABELS"]

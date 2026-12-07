"""gmpas grid: the lat/lon viewer, for netCDF files and Zarr stores on a
regular latitude/longitude grid -- ERA5, CMIP, satellite products, OISST.

The add-on behind `pip install "gmpas[grid]"`. The core gmpas package is the
MPAS viewer; it opens a lat/lon file through gmpas._addons, and says how to
install this when it is missing.
"""

from __future__ import annotations

from .viewer import KIND_CAPS, KIND_LABELS, GenericViewer

__all__ = ["GenericViewer", "KIND_CAPS", "KIND_LABELS"]

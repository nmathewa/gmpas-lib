"""How a lat/lon grid's axes are recognised: latitude, longitude, a vertical
axis, from CF markers first and names last.

Core, because both readers ask it: `data.detect_kind` decides from it whether
a file is a regular lat/lon grid, and the lat/lon viewer (ncvista) opens
the grid with it, so the two cannot disagree.
"""

from __future__ import annotations

import numpy as np

# How each axis is recognised, strongest evidence first. These are the CF
# conventions' own markers, the same ones cf_xarray keys on -- `standard_name`,
# `units`, the `axis` attribute, Unidata's `_CoordinateAxisType` -- with the
# variable's name as the weakest tiebreak rather than the only test. A name
# list alone misses `nav_lat` or a `lat` spelled some other way, and trusts a
# `lat` that is actually metres.


#: normalised by `_norm_units`: lower-case, no spaces or underscores
_LAT_UNITS = {"degreesnorth", "degreenorth", "degreesn", "degreen"}
_LON_UNITS = {"degreeseast", "degreeeast", "degreese", "degreee"}
_PRESSURE_UNITS = {"pa", "hpa", "kpa", "mbar", "millibar", "millibars", "mb", "bar"}

_LAT_NAMES = {"lat", "latitude", "lats", "nav_lat", "xlat", "glat"}
_LON_NAMES = {"lon", "longitude", "lons", "long", "nav_lon", "xlong", "xlon", "glon"}
_VERTICAL_NAMES = {"plev", "lev", "level", "levels", "isobaric", "pressure",
                   "height", "depth", "altitude", "z", "nisolevels"}
_VERTICAL_STANDARD_NAMES = {"air_pressure", "altitude", "height", "depth",
                            "model_level_number", "geopotential_height"}

#: axes that are regular in *their own* space but not on a lat/lon map:
#: rotated-pole and projected grids. Drawing one as degrees is a wrong map, so
#: these are never taken as lat/lon, however they are otherwise marked.
_NOT_GEOGRAPHIC = {"grid_latitude", "grid_longitude",
                   "projection_x_coordinate", "projection_y_coordinate"}


def _norm_units(var) -> str:
    return str(var.attrs.get("units", "")).lower().replace("_", "").replace(" ", "")


def _evidence(var, name: str, axis: str) -> int:
    """How strongly `var` claims to be the "lat" or "lon" axis; 0 is not at all.

    Scored rather than first-match so a file carrying both a named `lat` and a
    properly attributed `nav_lat` resolves to the attributed one.
    """
    std = str(var.attrs.get("standard_name", "")).lower()
    if std in _NOT_GEOGRAPHIC:
        return 0
    units = _norm_units(var)
    want = {"lat": ("latitude", _LAT_UNITS, "Y", "lat", _LAT_NAMES),
            "lon": ("longitude", _LON_UNITS, "X", "lon", _LON_NAMES)}[axis]
    std_name, unit_set, cf_axis, cat, names = want
    score = 0
    if std == std_name:
        score += 8
    if units in unit_set:
        score += 4
    if str(var.attrs.get("_CoordinateAxisType", "")).lower() == cat:
        score += 4
    # `axis` alone also marks projected metres; only count it when the units
    # don't say otherwise
    if str(var.attrs.get("axis", "")).upper() == cf_axis and units in (
            "", "degrees", "degree", *unit_set):
        score += 2
    if name.lower() in names:
        score += 1
    return score


def _find_axis(ds, axis: str, where: str = "") -> tuple[str, str]:
    """(coordinate variable, the dimension it indexes) for "lat" or "lon".

    The two usually share a name -- `lat(lat)` -- but need not: `nav_lat(y)`
    is a 1D latitude over a dimension called `y`, and slicing has to use `y`.

    **Rank first, then look at dimensionality.** The strongest claim in the
    file wins even when it is 2D, because a 2D winner means the grid really
    is curvilinear and the right answer is the refusal below. Filtering to 1D
    candidates *first* is how a file with a properly attributed `nav_lat`
    (score 13) alongside a bare index axis `y` carrying `axis: Y` (score 2)
    used to be drawn on the index axis: the refusal written for exactly that
    file never fired, and a global NEMO grid came out as an 11-degree box.
    """
    scored = sorted(((_evidence(v, str(n), axis), str(n)) for n, v in ds.variables.items()),
                    reverse=True)
    best = [(sc, n) for sc, n in scored if sc > 0]
    if not best:
        raise ValueError(
            f"no {axis} coordinate found{where}. The lat/lon reader looks for CF "
            f"standard_name/units/axis attributes, or a name like "
            f"{sorted(_LAT_NAMES if axis == 'lat' else _LON_NAMES)}. A projected "
            f"or unstructured file needs a real mesh instead."
        )
    top = best[0][0]
    leaders = [n for sc, n in best if sc == top]
    one_d = [n for n in leaders if ds[n].ndim == 1]
    if not one_d:
        n = leaders[0]
        weaker = [f"{m!r}" for sc, m in best if sc < top and ds[m].ndim == 1]
        instead = (f" The 1D {' and '.join(weaker)} scored lower, so "
                   f"{'it is' if len(weaker) == 1 else 'they are'} an index axis "
                   f"rather than a coordinate." if weaker else "")
        raise ValueError(
            f"{n!r} is the {axis} coordinate{where} but has dims {ds[n].dims}: this "
            f"is a curvilinear grid (2D lat/lon, e.g. WRF's XLAT/XLONG).{instead} "
            f"The lat/lon reader needs a regular grid, where {axis} is 1D; regrid it "
            f"first."
        )
    # among equally strong 1D candidates, prefer a true dimension coordinate
    name = next((n for n in one_d if ds[n].dims == (n,)), one_d[0])
    dim = str(ds[name].dims[0])

    values = np.asarray(ds[name].values, dtype=np.float64)
    step = np.diff(values)
    if values.size > 1 and not (np.all(step > 0) or np.all(step < 0)):
        raise ValueError(
            f"{name!r} is not monotonic{where}, so it cannot be sliced as a regular "
            f"grid axis. The lat/lon reader needs a sorted 1D {axis}."
        )
    if axis == "lat" and np.nanmax(np.abs(values)) > 90.001:
        raise ValueError(
            f"{name!r} looks like latitude{where} but runs to "
            f"{np.nanmax(np.abs(values)):g}; degrees cannot exceed 90. Is it a "
            f"projected coordinate in metres?"
        )
    return name, dim

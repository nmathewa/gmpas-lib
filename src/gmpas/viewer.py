"""A local browser viewer for MPAS output -- ncview for an unstructured mesh.

The trick that makes this interactive: **the pixel to cell mapping depends only
on the mesh and the view box**, not on the variable, the timestep or the level.
So the KD-tree is queried once per view (~200 ms on a 400k-cell mesh) and every
frame after that is a gather, `values[idx]`, at a few milliseconds. Changing
variable or scrubbing time is instant; only panning and zooming pay again.

Coastlines are drawn once per view into a transparent overlay and stacked in
the browser, so geographic context costs nothing per frame either.

Served over stdlib http.server on localhost, which means it also works through
an SSH tunnel -- the case where ncview's X11 forwarding hurts most.
"""

from __future__ import annotations

import errno
import functools
import getpass
import gzip
import hashlib
import hmac
import html as _html
import io
import ipaddress
import json
import math
import os
import re
import secrets
import socket
import sys
import threading
import time as _time
import webbrowser
from collections import OrderedDict
from contextlib import nullcontext as _nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

import numpy as np

from . import _addons, naturalearth, timing
from . import colour as _colour
from . import data as _data
from . import derive as _derive
from . import jobs as _jobs
from . import layers as _layers
from . import script as _script
from . import variables as _variables
from .cache import BuildCache
from .mesh import MpasMesh
from .projection import PAGE_CHOICES
from .raster import grid_points, target_grid
from .series import PARALLEL_MIN_FILES, Series, series_workers

#: the matplotlib colormaps offered in the picker, chosen to cover the usual
#: field kinds. Both viewers now offer the cmocean, Ferret and GrADS palettes
#: beside them -- see `gmpas.colour.describe` -- and this stays as the
#: matplotlib group of that list, and as the set the prep pages draw from.
CMAPS = ["viridis", "plasma", "magma", "cividis", "turbo",
         "RdBu_r", "coolwarm", "BrBG", "Blues", "Spectral_r"]

#: How many steps a point series will read. One open per step on a run that
#: writes a file per step, so this is a guard against a click starting a read
#: that would outlast the person who clicked.
MAX_SERIES_STEPS = 20000

#: a field reduced over time that reads more than this is asked about first,
#: and then read as a job with progress (`reduce_progress`); smaller ones are
#: read when drawn. The same names and values as the lat/lon viewer's.
REDUCE_ASK_BYTES = 1 << 30
#: how many reduced fields are kept (each is one float64 value per cell)
REDUCED_KEPT = 8
#: a figure-per-frame GIF renders each step through matplotlib (~0.3 s each)
GIF_FIGURE_FRAMES = 1000

#: what each plot kind on the MPAS page uses -- the same table, and the same
#: entries, as the lat/lon viewer's KIND_CAPS, so the page treats both alike
KIND_CAPS = {
    "map": {"colour": True, "options": True, "pan": True, "frames": True,
            "probe": True, "gif": True, "data": True},
    "hovmoller": {"colour": True, "options": False, "pan": False, "frames": False,
                  "probe": False, "gif": False, "data": True},
    # MPAS only: a vertical section along a path, native cells and levels
    "section": {"colour": True, "options": False, "pan": False, "frames": False,
                "probe": False, "gif": False, "data": True},
    # the cells in view, counted by value: a figure, not a map
    "hist": {"colour": False, "options": False, "pan": False, "frames": False,
             "probe": False, "gif": False, "data": False},
    # a figure of layers; every layer carries its own colours. A GIF draws a
    # figure per step with the colour ranges frozen from the first
    "layers": {"colour": False, "options": False, "pan": False, "frames": False,
               "probe": False, "gif": True, "data": False},
}

def _in_box(lon, lat, values, extent) -> np.ndarray:
    """Which points (cell centres or vertices) are in `extent` and have a value."""
    w, e, s, n = (float(v) for v in extent)
    inside = (lat >= s) & (lat <= n) & np.isfinite(values)
    if e - w < 360.0:
        inside &= ((lon - w) % 360.0) <= (e - w)
    return inside


def _extreme(values, inside, lon, lat, what: str) -> dict:
    """The answer `Viewer.extreme` and `GenericViewer.extreme` share."""
    if what not in ("max", "min"):
        raise ValueError(f"{what!r} is not max or min")
    found = np.flatnonzero(inside)
    if not found.size:
        raise ValueError("there is no data in this view")
    pick = found[np.argmax(values.ravel()[found]) if what == "max"
                 else np.argmin(values.ravel()[found])]
    return {"what": what, "value": float(values.ravel()[pick]), "cell": int(pick),
            "lon": round(float(np.ravel(lon)[pick]), 4),
            "lat": round(float(np.ravel(lat)[pick]), 4), "cells": int(found.size)}


#: The most pixels along a side that a layer of an MPAS figure is sampled at.
LAYER_SAMPLES = 480


class _MeshOnGrid:
    """An MPAS run as `gmpas.layers` sees a lat/lon file.

    A layer is the field sampled onto the view's pixels, exactly as the fast
    map samples it -- the cell under each pixel, no interpolation -- and then
    contoured or drawn as arrows on that grid. Zoomed in until cells are wider
    than pixels, a contour therefore follows cell edges.
    """

    lon_name = lon_dim = "lon"
    lat_name = lat_dim = "lat"
    cyclic = False

    class _Fields:
        def __init__(self, series):
            self.series = series
            self.variables = ()

        def __getitem__(self, name):
            import xarray as xr

            try:
                return self.series.dataarray(name, 0)
            except KeyError:                 # an expression: it has no attributes
                return xr.DataArray(0.0, name=name)

    def __init__(self, viewer, extent, width: int, height: int):
        self.viewer = viewer
        self.home = tuple(viewer.home)
        self.labels = viewer.series.labels
        self.ds = self._Fields(viewer.series)
        scale = LAYER_SAMPLES / max(width, height, 1)
        self.nx = max(16, int(width * min(1.0, scale)))
        self.ny = max(16, int(height * min(1.0, scale)))
        self.lon, _ = target_grid(tuple(extent), self.nx, self.ny)
        self._lon_file, self._lat_file = target_grid(tuple(extent), self.nx, self.ny)

    def _stack_dims(self, da):
        return []

    def _cropped(self, var, time, level, extent):
        import xarray as xr

        extent = tuple(float(v) for v in extent)
        lon, lat = target_grid(extent, self.nx, self.ny)
        index = self.viewer.view(extent, self.nx, self.ny)
        image = index.frame(self.viewer.values(var, time, level))   # south first
        attrs = dict(self.ds[var].attrs) if var in self.viewer.plottable_cell_vars() \
            else {}
        return xr.DataArray(image, dims=("lat", "lon"), name=var, attrs=attrs,
                            coords={"lat": lat, "lon": lon})


#: largest coastline overlay, in pixels per side, a request may ask for
OVERLAY_MAX_PX = 4096
#: The widest or tallest frame a request may ask for: a frame costs about 17
#: bytes a pixel while it is made, so an unbounded one is a way to exhaust
#: memory with one request.
FRAME_MAX_PX = 8192


def _px(q: dict, key: str) -> int | None:
    """A requested frame size, within 16 to FRAME_MAX_PX, or None for the default."""
    return int(np.clip(int(q[key]), 16, FRAME_MAX_PX)) if q.get(key) else None


def _projected_axes(fig, extent, crs):
    """A full-figure GeoAxes spanning projected `extent` edge to edge -- the
    box the projected raster's pixels tile, so the two line up."""
    x0, x1, y0, y1 = (float(v) for v in extent)
    ax = fig.add_axes([0, 0, 1, 1], projection=crs)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("auto")
    return ax


def _overlay_projected(extent, nx: int, ny: int, crs) -> bytes:
    """`_overlay` in a projection: same strokes, axis limits in projected units
    and aspect auto, so it lines up pixel for pixel with the projected raster."""
    import matplotlib
    matplotlib.use("Agg")
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    x0, x1, y0, y1 = (float(v) for v in extent)
    fig = plt.figure(figsize=(nx / 100, ny / 100), dpi=100)
    ax = _projected_axes(fig, extent, crs)
    # the scale follows the width on the ground, about a degree per 111 km
    scale = naturalearth.pick("physical", "coastline", coast_scale(abs(x1 - x0) / 111_000.0))
    if scale:
        coast = cfeature.NaturalEarthFeature("physical", "coastline", scale,
                                             facecolor="none")
        ax.add_feature(coast, linewidth=1.8, edgecolor="#ffffff", alpha=0.45)
        ax.add_feature(coast, linewidth=0.7, edgecolor="#111")
    ax.patch.set_alpha(0)
    ax.spines["geo"].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=100)
    plt.close(fig)
    return buf.getvalue()


def ramp(name: str, n: int = 32) -> list[str]:
    """Hex stops for a colormap, so the browser's bar matches the image."""
    from matplotlib import colormaps

    cm = colormaps[name]
    return ["#{:02x}{:02x}{:02x}".format(*(int(round(255 * c))
                                           for c in cm(i / (n - 1))[:3]))
            for i in range(n)]


# --------------------------------------------------------------- view index


class ViewIndex:
    """Pixel to cell lookup for one view box, reused across every frame."""

    def __init__(self, mesh: MpasMesh, extent, nx: int, ny: int, crs=None):
        """`extent` is a lon/lat box; with `crs` (a cartopy CRS, see
        gmpas.projection) it is a projected (x0, x1, y0, y1) in that CRS's
        units instead, and pixels off the projection's map are blank."""
        self.extent, self.nx, self.ny = tuple(extent), nx, ny

        with timing.step("view.build", px=nx * ny):
            on_map = None
            if crs is None:
                pts = grid_points(self.extent, nx, ny)
            else:
                from .projection import projected_points
                pts, on_map = projected_points(crs, self.extent, nx, ny)

            radius = np.sqrt(np.asarray(mesh.area_cell) / np.pi) / mesh.sphere_radius
            with timing.step("view.query", px=nx * ny):
                dist, idx = mesh.tree().query(
                    pts, workers=-1, distance_upper_bound=2.0 * float(radius.max())
                )
            missing = idx >= mesh.n_cells
            idx = np.where(missing, 0, idx)
            blank = missing | (dist > 2.0 * radius[idx])
            if on_map is not None:
                blank |= ~on_map

            self.idx = idx
            self.blank = blank.reshape(ny, nx)

    @property
    def nbytes(self) -> int:
        """What this index costs to keep, so a cache can budget for it."""
        return int(self.idx.nbytes + self.blank.nbytes)

    def frame(self, values: np.ndarray) -> np.ndarray:
        """One field, sampled onto this view. A gather, nothing more."""
        img = np.asarray(values, dtype=np.float64)[self.idx].reshape(self.ny, self.nx)
        return np.where(self.blank, np.nan, img)

    def frame_masked(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The frame, and which pixels are on the mesh at all.

        `frame` folds both kinds of emptiness into NaN, which is all the plain
        encoder needs. Giving missing values a colour needs them apart: a cell
        that holds NaN is missing data and takes that colour, a pixel with no
        cell under it is off the mesh and stays transparent.
        """
        return self.frame(values), ~self.blank


def _png(img: np.ndarray, cmap: str, vmin: float, vmax: float,
         compress: int = 1) -> bytes:
    """Colour-map an array straight to an 8-bit palette PNG.

    A colormap is a 256-entry lookup table, so the coloured image never holds
    more than 256 distinct colours -- encoding it as 32-bit RGBA means
    compressing four bytes per pixel to say what one byte already says.
    Writing a palette PNG instead is 6.5x faster to encode and ~25% smaller,
    and differs from the RGBA version by at most 3/255 in any channel, which
    comes from quantising to 255 levels so index 255 can mean transparent.

    Going through a matplotlib Figure would cost tens of milliseconds more and
    undo the point of reusing the view index.
    """
    from PIL import Image

    with timing.step("png.encode", px=img.size):
        im = Image.fromarray(_quantize(img, vmin, vmax)[::-1], mode="P")
        im.putpalette(_palette(cmap))                  # imshow origin=lower

        buf = io.BytesIO()
        im.save(buf, format="PNG", transparency=255, compress_level=compress)
        return buf.getvalue()


@functools.lru_cache(maxsize=32)
def _palette(cmap: str) -> list:
    """The flat 768-entry palette PIL wants, built once per colormap.

    Rebuilding this per frame meant a colormap call, a round, a cast, a vstack
    and a 768-element `.tolist()` on every frame of every animation, to produce
    a value that depends on nothing but the colormap name.
    """
    from matplotlib import colormaps

    lut = (np.asarray(colormaps[cmap](np.linspace(0, 1, 255)))[:, :3] * 255)
    return np.vstack([lut.round().astype(np.uint8), [[0, 0, 0]]]).ravel().tolist()


def _frame_range(img: np.ndarray, vmin, vmax) -> tuple[float, float]:
    """The colour range a frame is drawn with.

    Estimates the percentiles from a subsample: scanning every pixel of a
    1.5M-pixel frame costs ~8 ms to place two percentiles, and a ninth of the
    pixels puts them in the same place to well within a colour step.
    """
    if vmin is not None and vmax is not None:
        lo, hi = vmin, vmax            # animation fixes the range: measure nothing
    else:
        sample = img[::3, ::3]
        finite = sample[np.isfinite(sample)]
        if finite.size < 1000:                     # sparse view: be exact
            finite = img[np.isfinite(img)]
        lo = vmin if vmin is not None else (
            float(np.percentile(finite, 2)) if finite.size else 0.0)
        hi = vmax if vmax is not None else (
            float(np.percentile(finite, 98)) if finite.size else 1.0)
    return (lo, lo + 1.0) if hi <= lo else (lo, hi)


def data_range(img: np.ndarray) -> tuple[float, float] | None:
    """The smallest and largest value a frame was drawn from, or None if it
    holds no finite value. The key marks these (Ferret's KEYMARK), and says
    when the colour range clips them; nothing about the image changes."""
    finite = np.isfinite(img)
    if not finite.any():                 # all-NaN: no range, and no warning
        return None
    return float(np.min(img, where=finite, initial=np.inf)), \
        float(np.max(img, where=finite, initial=-np.inf))


def _quantize(img: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Scale a frame to palette indices, with 255 reserved for "no data".

    Done in place through one scratch buffer. The arithmetic version of this
    allocated a fresh full-frame float64 array per step -- five of them, 13 MB
    each at the browser's 1680x980 -- which at 3000 animation frames is a great
    deal of allocator traffic for a result that is written straight to a PNG.

    The non-finite mask is recomputed rather than taken from `ViewIndex.blank`,
    which looks redundant but is not: `blank` marks pixels that fall outside
    the mesh, while a field can also carry NaN at cells inside it. `blank` is a
    subset of what has to be masked here, not the whole of it.
    """
    span = (vmax - vmin) or 1.0
    buf = np.subtract(img, vmin, dtype=np.float64)
    np.multiply(buf, 254.0 / span, out=buf)
    np.rint(buf, out=buf)
    np.clip(buf, 0, 254, out=buf)
    # must land before the cast, not after: casting NaN to uint8 is undefined
    # and numpy warns on it, which this package turns into an error
    np.copyto(buf, 255.0, where=~np.isfinite(img))
    return buf.astype(np.uint8)


#: Natural Earth coastline scale by the width of the view, in degrees of
#: longitude: finer as the map zooms in, never finer than what is on disk
#: 50m even for the whole globe: 110m loses islands and draws coasts as a
#: handful of straight segments, and 50m costs ~40 ms more per view (78 vs 39 ms
#: warm at 1196x591). 10m only once zoomed in: a global 10m overlay takes ~0.3 s.
COAST_SCALES = ((10.0, "50m"), (0.0, "10m"))


def _coast_on_disk(scale: str) -> bool:
    """Whether a Natural Earth coastline scale is already on this machine.

    Asked without downloading: cartopy fetches a missing layer on first use,
    and inside an overlay request that would hang the map on the network --
    or fail outright on an offline compute node.
    """
    import cartopy
    from cartopy.io import Downloader

    fmt = {"config": cartopy.config, "category": "physical", "name": "coastline",
           "resolution": scale}
    try:
        d = Downloader.from_config(("shapefiles", "natural_earth", scale,
                                    "physical", "coastline"))
        # pre_downloaded_path is where such a file would be, whether or not it is
        pre = d.pre_downloaded_path(fmt)
        return bool(pre and Path(pre).exists()) or Path(d.target_path(fmt)).exists()
    except Exception:
        return False


def coast_scale(lon_span: float) -> str:
    """The coastline scale for a view `lon_span` degrees wide.

    50m down to 10 degrees wide, the whole globe included, and 10m below;
    a finer scale that is not on disk falls back to the next coarser one. 110m is always
    used as the floor (cartopy fetches it on first use, as it always has). Pre-fetch
    the finer ones on a machine with internet:
    `python -c "from cartopy.io import shapereader as s;
    [s.natural_earth(r, 'physical', 'coastline') for r in ('50m', '10m')]"`.
    """
    wanted = next(scale for above, scale in COAST_SCALES if lon_span > above)
    order = ["10m", "50m", "110m"]
    for scale in order[order.index(wanted):-1]:
        if _coast_on_disk(scale):
            return scale
    return "110m"


def _overlay(extent, nx: int, ny: int, crs=None) -> bytes:
    """Transparent coastline layer for one view box.

    Only coastlines: the graticule is drawn in the browser from the same
    extent, so it toggles without a round trip and its labels stay sharp.
    With `crs`, `extent` is a projected (x0, x1, y0, y1) and the axis is in
    that projection, its limits the same box the projected raster spans.
    """
    import matplotlib
    matplotlib.use("Agg")
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    if crs is not None:
        return _overlay_projected(extent, nx, ny, crs)
    lon_min, lon_max, lat_min, lat_max = extent
    central = 0.5 * (lon_min + lon_max) if lon_max > 180.0 else 0.0
    src = ccrs.PlateCarree(central_longitude=central)

    fig = plt.figure(figsize=(nx / 100, ny / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1], projection=src)

    # Limits set directly, NOT through set_extent. set_extent clamps latitude
    # to the projection's valid domain, so a box reaching past a pole -- which
    # every global view does, because frames are rendered 1.4x wider than the
    # window -- came back covering only +-90 but still stretched to fill the
    # figure. The data raster spans the box it was asked for, so the two
    # disagreed by the amount of overshoot, and since that amount changes with
    # zoom the coastlines appeared to slide over the field as you zoomed.
    ax.set_xlim(lon_min - central, lon_max - central)
    ax.set_ylim(lat_min, lat_max)

    # GeoAxes defaults to aspect="equal", which letterboxes the extent inside
    # the figure box and leaves margins. The data raster spans the extent
    # exactly, edge to edge, so any letterboxing shifts the two layers apart
    # and the coastlines sit off the land. Stretch to fill instead, matching
    # the raster's linear lon/lat mapping precisely.
    ax.set_aspect("auto")

    # a light halo under the dark line: without it a coast vanishes over
    # the dark end of a colormap (land at 0 in viridis is near-black)
    scale = naturalearth.pick("physical", "coastline", coast_scale(lon_max - lon_min))
    if scale:                       # offline with none on disk: no coast, said once
        coast = cfeature.NaturalEarthFeature("physical", "coastline", scale,
                                             facecolor="none")
        ax.add_feature(coast, linewidth=1.8, edgecolor="#ffffff", alpha=0.45)
        ax.add_feature(coast, linewidth=0.7, edgecolor="#111")
    ax.patch.set_alpha(0)
    ax.spines["geo"].set_visible(False)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=100)
    plt.close(fig)
    return buf.getvalue()


# ------------------------------------------------------------------- state


#: `gif()` keeps every frame, one byte a pixel, until the file is written:
#: 3000 steps at the browser's 1680x980 are 4.6 GB. Above this many bytes the
#: page asks first and the terminal says what is being built (#78).
GIF_WARN_BYTES = 1 << 30
#: ...and one that would hold more than this is refused outright: the page
#: asks before 1 GB, but anything that can reach the port can ask for more
GIF_MAX_BYTES = 8 << 30

#: a frame bigger than this many pixels is built at most BIG_FRAMES at a time:
#: one 8192x8192 frame holds ~3 GB while it is built, and the server gives
#: every request its own thread. The page's own frames are ~1.6 Mpx.
BIG_FRAME_PX = 4_000_000
BIG_FRAMES = 2
_big_frames = threading.BoundedSemaphore(BIG_FRAMES)


def _frame_slot(nx, ny):
    """A context that waits for a turn when (nx, ny) is a big frame."""
    if nx and ny and int(nx) * int(ny) > BIG_FRAME_PX:
        return _big_frames
    return _nullcontext()


def _say_big_gif(frames: int, nx: int, ny: int) -> None:
    """One line before a GIF that will hold a lot of memory, so a server
    killed on a memory-capped node shows what it was doing."""
    held = frames * nx * ny
    if held > GIF_MAX_BYTES:
        raise ValueError(
            f"an animation of {frames:,} frames at {nx}x{ny} would hold about "
            f"{held / 2**30:.1f} GB in memory; the most is {GIF_MAX_BYTES / 2**30:.0f} GB. "
            f"Export a smaller window, or open fewer steps")
    if held > GIF_WARN_BYTES:
        print(f"gmpas: building an animation of {frames:,} frames at {nx}x{ny}, "
              f"which holds about {held / 2**30:.1f} GB in memory until it is "
              f"written", file=sys.stderr)


class Viewer:
    """Everything the request handlers need, built once at startup."""

    #: /api/frame and /api/overlay accept `proj`; see _proj_params
    supports_projection = True

    def __init__(self, data_path, mesh_path="", nx=1200, ny=700):
        # serve as soon as the mesh is ready; counting timesteps across
        # every file happens behind the first request
        self.series = Series(data_path, mesh_path, background_scan=True)
        self.mesh = self.series.mesh
        self.nx, self.ny = nx, ny
        self.home = self.mesh.extent
        # Each holds its own lock, and neither is held across a build -- a
        # KD-tree query or a cartopy render takes long enough that holding a
        # shared lock over it serialized every render in the process onto one
        # thread at a time regardless of whether they shared a key, even
        # though ThreadingHTTPServer already gives each request its own.
        self._views = BuildCache()
        # the mesh's dual, for vertex fields: read on first use (gmpas.vertices)
        self._vertices = None
        self._vertex_build: dict | None = None    # see vertices_progress
        self._vertex_job_lock = threading.Lock()
        self._vertex_lock = threading.Lock()
        self._overlays = BuildCache()
        # point series: read on a background thread, polled through 202
        self._jobs = _jobs.Jobs(name="gmpas-series")
        # Hovmöllers read every step; see hovmoller_progress
        self._hov_jobs = _jobs.Jobs(name="gmpas-hovmoller")
        # fields reduced over time, one value per cell, by (term, level, steps)
        self._reduced_fields: OrderedDict = OrderedDict()
        self._reduced_lock = threading.Lock()
        # big reductions over time, run once they are confirmed (reduce_progress)
        self._reduce_jobs = _jobs.Jobs(name="gmpas-reduce")

    # -- variables -------------------------------------------------------

    def plottable_cell_vars(self) -> list[str]:
        return self.series.variables("nCells")

    def vertex_vars(self) -> list[str]:
        """Fields on vertices (vorticity): drawn on their own triangles."""
        return self.series.variables("nVertices")

    def _not_on_vertices(self, var: str, what: str) -> None:
        """Refuse what vertex fields cannot do yet, by name."""
        if var in self.vertex_vars():
            raise ValueError(f"{var!r} is on vertices: for now a vertex field is "
                             f"drawn as a map, clicked and asked for its largest "
                             f"or smallest value; {what} is not offered yet")

    def vertices(self, progress=None):
        """The mesh's dual (gmpas.vertices), built on first use and kept."""
        from . import vertices as _vertices

        with self._vertex_lock:
            if self._vertices is None:
                self._vertices = _vertices.load(self.mesh, progress=progress)
            return self._vertices

    def vertices_progress(self) -> dict:
        """Where the mesh's dual stands: "done", or "running" with [blocks
        built, blocks]. The first ask starts the build on a thread of its own
        -- minutes on a 42M-cell mesh -- so polling never blocks: the build
        holds `_vertex_lock` throughout, and this takes only the job's own.
        A mesh file without the connectivity is a ValueError naming it."""
        from . import vertices as _vertices

        if self._vertices is not None:
            return {"state": "done"}
        with self._vertex_job_lock:
            state = self._vertex_build
            if state is None:
                if _vertices.built(self.mesh):         # built before: just open it
                    self.vertices()
                    return {"state": "done"}
                _vertices.check(self.mesh)
                state = self._vertex_build = {"progress": [0, 0], "error": None}

                def work():
                    def seen(done, total):
                        state["progress"] = [done, total]
                    try:
                        self.vertices(progress=seen)
                    except Exception as exc:           # said to the page, once asked
                        state["error"] = f"{type(exc).__name__}: {exc}"

                threading.Thread(target=work, name="gmpas-vertices",
                                 daemon=True).start()
            if state["error"]:
                self._vertex_build = None              # asked again, tried again
                raise ValueError(state["error"])
        if self._vertices is not None:
            return {"state": "done"}
        return {"state": "running", "progress": list(state["progress"])}

    def describe(self) -> dict:
        out = []
        time_dim = ""
        for name in self.series.variables("nCells"):
            da = self.series.dataarray(name, 0)
            time_dim = time_dim or (_data.time_axis(da) or "")
            attrs = _variables.filled(name, dict(da.attrs), "mpas")
            out.append({
                "name": name,
                # a long name or units the file leaves out, from MPAS's registry
                "label": _data.field_label(da, attrs),
                # what a MetPy calculation and the transcript read; the source
                # is named when the units are the registry's, not the file's
                "units": str(attrs.get("units", "")),
                "units_source": attrs.get("units_source", ""),
                # A history file carries the mesh alongside the fields, so
                # latCell, edgesOnCell, meshDensity and friends all live on
                # nCells too. Carrying a time dimension is what separates a
                # model field from mesh furniture -- found by CF evidence,
                # not the literal spelling, so `time` from ncrcat/CDO counts.
                "static": _data.time_axis(da) is None,
                # The slider drives one axis. A field with several -- ozone
                # by level and by month -- gets the first, and `_pins` holds
                # the rest at 0, so the browser shows a defined slice rather
                # than refusing the field. `dim` lets the UI say which.
                "levels": self._level_span(da),
                "dim": (_data.level_dims(da) or [""])[0],
                "pinned": _data.level_dims(da)[1:],
            })
            if not out[-1]["static"]:
                out[-1]["spatial"] = True
                out[-1]["kinds"] = ["map", "hovmoller"] + (
                    ["section"] if out[-1]["levels"] > 1 else []) + ["layers", "hist"]
        for name in self.vertex_vars():
            da = self.series.dataarray(name, 0)
            if _data.time_axis(da) is None:
                continue                      # mesh furniture, not a field
            attrs = _variables.filled(name, dict(da.attrs), "mpas")
            out.append({
                "name": name, "label": _data.field_label(da, attrs),
                "units": str(attrs.get("units", "")),
                "units_source": attrs.get("units_source", ""),
                "static": False, "levels": self._level_span(da),
                "dim": (_data.level_dims(da) or [""])[0],
                "pinned": _data.level_dims(da)[1:],
                # drawn on its own triangles: a map, a click and an extreme
                "element": "vertex", "spatial": True, "kinds": ["map"]})
        out.sort(key=lambda v: (v["static"], v["name"]))
        first = self.series.files[0].name
        title = (first if self.series.n_files == 1
                 else f"{first}  +{self.series.n_files - 1} more")
        return {
            "file": title,
            "mesh": self.mesh.path.name,
            "cells": int(self.mesh.n_cells),
            "regional": not self.mesh.is_global,
            "coverage": round(self.mesh.coverage * 100, 1),
            "files": self.series.n_files,
            "steps": len(self.series),
            "labels": self.series.labels,
            # what the file calls its time axis: a script may pick steps by it,
            # as xarray would -- `.isel(Time=3)`
            "time_dim": time_dim,
            "scanning": self.series.scanning,
            # a field may be reduced over time (`_reduced`): sst.mean('time')
            "time_statistics": True,
            # a derived field reduced over time: hypot(u, v).mean('time')
            "reduce_expressions": True,
            "home": list(self.home),
            "nx": self.nx,
            "ny": self.ny,
            **_colour.description(),
            # the page's Hovmöller estimate: whole fields per step, mesh bins
            "native": True,
            # the page's projection select: lon/lat is the default, the rest
            # go through /api/projview and the `proj` frame parameters
            "projections": list(PAGE_CHOICES),
            "kind_labels": {"map": "map (native mesh)",
                            "hovmoller": "Hovmöller (time × lon, area-weighted)",
                            "section": "vertical section along a path",
                            "layers": "layers (composite)",
                            "hist": "histogram (cells in view, unweighted)"},
            "kind_caps": KIND_CAPS,
            "layer_schema": _layers.schema(),
            # a layer may be an expression of fields: `values` computes those
            "layer_expressions": True,
            # a point's series and column are read in the point panel
            "point_panel": True,
            "variables": out,
        }

    # -- frames ----------------------------------------------------------

    def view(self, extent, nx=None, ny=None, proj=None) -> ViewIndex:
        """The pixel-to-cell index for a view. `proj` is (name, params) from
        gmpas.projection; `extent` is then in that projection's units."""
        nx, ny = nx or self.nx, ny or self.ny
        key = (*(round(float(v), 6) for v in extent), nx, ny)
        if proj is None:
            return self._views.get(key, lambda: ViewIndex(self.mesh, extent, nx, ny))
        from .projection import make_crs
        pkey = _proj_key(proj)
        return self._views.get(key + pkey, lambda: ViewIndex(
            self.mesh, extent, nx, ny, crs=make_crs(*proj)))

    def vertex_view(self, extent, nx=None, ny=None, proj=None) -> ViewIndex:
        """`view` for a vertex field: the same pixels, each given the vertex
        whose triangle holds it (gmpas.vertices.pick). Kept with the views."""
        import copy

        from . import vertices as _vertices

        nx, ny = nx or self.nx, ny or self.ny
        cells = self.view(extent, nx, ny, proj)
        key = ("vertex", *(round(float(v), 6) for v in extent), nx, ny) + \
            (_proj_key(proj) if proj is not None else ())

        def build():
            if proj is None:
                pts = grid_points(tuple(extent), nx, ny)
            else:
                from .projection import make_crs, projected_points
                pts, _ = projected_points(make_crs(*proj), tuple(extent), nx, ny)
            on = ~cells.blank.ravel()
            idx = np.zeros(cells.idx.shape, dtype=np.int64)
            idx[on] = _vertices.pick(self.mesh, self.vertices(), pts[on], cells.idx[on])
            out = copy.copy(cells)
            out.idx = idx
            return out
        return self._views.get(key, build)

    def overlay(self, extent, nx=None, ny=None, proj=None) -> bytes:
        nx, ny = nx or self.nx, ny or self.ny
        key = (*(round(float(v), 6) for v in extent), nx, ny)
        if proj is None:
            return self._overlays.get(key, lambda: _overlay(extent, nx, ny))
        from .projection import make_crs
        return self._overlays.get(key + _proj_key(proj), lambda: _overlay(
            extent, nx, ny, crs=make_crs(*proj)))

    def projected_home(self, name: str, params: dict | None = None) -> dict:
        """The mesh framed in a projection, for the page's select: the full
        parameters (so every later request names the same map) and the
        projected box that holds the mesh."""
        from .projection import home_view

        name, params, extent = home_view(name, params, self.home, self.mesh.coverage)
        return {"proj": name, "extent": list(extent),
                "plon": params.get("central_longitude"),
                "plat": params.get("central_latitude"),
                "psp": list(params["standard_parallels"])
                if "standard_parallels" in params else None}

    def unproject(self, proj, x: float, y: float, tol: float) -> dict:
        """Projected (x, y) back to lon/lat; `on` is False off the map."""
        from .projection import make_crs, unproject

        lon, lat, on = unproject(make_crs(*proj), [x], [y], tol)
        return {"lon": float(lon[0]), "lat": float(lat[0]), "on": bool(on[0])}

    @staticmethod
    def _level_span(da) -> int:
        axes = _data.level_dims(da)
        return int(da.sizes[axes[0]]) if axes else 1

    def _pins(self, var: str) -> dict[str, int]:
        """Hold every stacking axis but the first at 0.

        `select` refuses to guess when a field has two of them, which is right
        for a script but wrong for a browser: the viewer lists whatever is on
        nCells and has one slider, so it has to name a defined slice or drop
        the field entirely. Pinning is the visible choice -- `describe` sends
        the pinned names on so the UI can show what is being held.
        """
        da = self.series.dataarray(var, 0)
        return {d: 0 for d in _data.level_dims(da)[1:]}

    def values(self, var: str, time: int, level: int) -> np.ndarray:
        """`time` indexes the whole series, across files, not one file.

        `var` is usually a real field name, looked up directly. It can also
        be a small derived expression built from real field names -- see
        `_derived` -- in which case every operand still goes through this
        same cached `Series.values()` a real name would, so a derived
        variable costs one cheap elementwise numpy op on top of ordinary
        (cached) reads, nothing more.
        """
        if var in self.plottable_cell_vars() or var in self.vertex_vars():
            return self.series.values(var, step=time, level=level,
                                      sel=self._pins(var))
        return self._derived(var, time, level)

    def _derived(self, expr: str, time: int, level: int) -> np.ndarray:
        for name in self.vertex_vars():
            if re.search(rf"\b{re.escape(name)}\b", expr):
                self._not_on_vertices(name, "an expression with it")
        """Evaluate a derived-variable expression against the fixed grammar
        in `derive` -- never eval()/exec(). Every field operand is read
        through `Series.values()`, as a real name would be."""
        def read(name: str, step: int) -> np.ndarray:
            return self.series.values(name, level=level, sel=self._pins(name), step=step)

        plan = _derive.parse(expr, self.plottable_cell_vars())
        return _derive.evaluate(plan, time, read,
                                reduce=lambda term: self._reduced(term, level),
                                about=self._units_about)

    def _units_about(self, what):
        """A MetPy calculation's units: the file's, else MPAS's registry.
        MPAS model levels carry no pressure: the pressure field is it."""
        if isinstance(what, tuple):
            raise KeyError(f"{what[1]!r} is not a level axis with values on this "
                           f"mesh; pass the pressure field instead")
        attrs = _variables.filled(what, dict(self.series.dataarray(what, 0).attrs),
                                  "mpas")
        return str(attrs.get("units", ""))

    # -- fields reduced over time: sst.mean('time') -------------------------

    def _term_cost(self, term: tuple) -> tuple[int, int]:
        """(steps, bytes) a term reads: every step it picks, every cell, at the
        file's own precision."""
        steps = _derive.steps_for(term[3], self.series.labels)
        names = _derive.fields(term[1]) if _derive.derived(term) else [term[1]]
        item = sum(np.dtype(self.series.dataarray(n, 0).dtype).itemsize for n in names)
        return len(steps), len(steps) * int(self.mesh.n_cells) * item

    def reduce_cost(self, var: str, level: int) -> dict:
        """What drawing `var` would read for its fields reduced over time that
        are not built yet: {"steps", "bytes", "done"}."""
        self._not_on_vertices(var, "a reduction over time")
        try:
            plan = _derive.parse(var, self.plottable_cell_vars())
        except KeyError:
            return {"steps": 0, "bytes": 0, "done": True}
        steps = size = 0
        for term in _derive.terms(plan):
            if (term[4], int(level), len(self.series)) in self._reduced_fields:
                continue
            n, b = self._term_cost(term)
            steps, size = steps + n, size + b
        return {"steps": steps, "bytes": size, "done": steps == 0}

    def reduce_progress(self, var: str, level: int, go: bool = False) -> dict:
        """Where building `var`'s reductions over time stands: "done", "ask"
        (bigger than REDUCE_ASK_BYTES and not confirmed, with what it would
        read), or "running" with [steps read, steps]. `go` confirms and
        starts it as a job; polling it never blocks."""
        if self.series.scanning:
            raise ValueError("this run's time axis is still being read; ask again "
                             "in a moment")
        try:
            cost = self.reduce_cost(var, level)
        except KeyError as exc:
            raise ValueError(str(exc.args[0])) from None
        if cost["done"]:
            return {"state": "done"}
        if cost["bytes"] >= REDUCE_ASK_BYTES and not go:
            return {"state": "ask", "steps": cost["steps"], "bytes": cost["bytes"]}
        terms = _derive.terms(_derive.parse(var, self.plottable_cell_vars()))
        key = ("reduce", var, int(level), len(self.series))
        # the job's "done" outlives what it built once that has been evicted
        # (REDUCED_KEPT): not built now means build again, not "done"
        self._reduce_jobs.cache.discard(key)

        def work(progress, cancel, publish=None):
            done = 0
            for term in terms:
                n = self._term_cost(term)[0]
                self._reduced(term, level, progress=lambda i, d=done: progress(d + i),
                              cancel=cancel, confirmed=True)
                done += n
            return True

        return self._reduce_jobs.progress(key, cost["steps"], work)

    def reduce_cancel(self, var: str, level: int) -> bool:
        """Stop building `var`'s reductions: the user moved on."""
        return self._reduce_jobs.cancel(("reduce", var, int(level), len(self.series)))

    def _reduced(self, term: tuple, level: int, progress=None, cancel=None,
                 confirmed: bool = False) -> np.ndarray:
        """A field reduced over time (`derive.reduced`): one float64 value per
        cell, from the steps its picks select. Read one step at a time
        without keeping them, so it costs two fields of memory however many
        steps it covers; built once for a term and level, and kept.

        One bigger than REDUCE_ASK_BYTES is built only `confirmed`, as the job
        `reduce_progress` starts, which passes `progress(steps read)` and a
        `cancel` event checked between steps."""
        _, name, how, picks, text = term
        if self.series.scanning:
            raise ValueError("this run's time axis is still being read; ask again "
                             "in a moment")
        try:
            steps = _derive.steps_for(picks, self.series.labels)
        except KeyError as exc:
            raise ValueError(f"{text}: {exc.args[0]}") from None
        key = (text, int(level), len(self.series))
        with self._reduced_lock:
            got = self._reduced_fields.get(key)
            if got is not None:
                self._reduced_fields.move_to_end(key)
                return got
        if not confirmed:
            n, size = self._term_cost(term)
            if size >= REDUCE_ASK_BYTES:
                raise ValueError(f"{text} reads {n:,} steps, about {size / 2**30:.1f} "
                                 f"GB: it runs once it is confirmed")

        def read(field: str, step: int) -> np.ndarray:
            return self.series.values(field, step=step, level=level,
                                      sel=self._pins(field), keep=False)

        def each():
            for i, step in enumerate(steps):
                if cancel is not None and cancel.is_set():
                    raise _jobs.Cancelled()
                # a derived field is computed at each step, then reduced
                yield _derive.evaluate(name, step, read, about=self._units_about) \
                    if _derive.derived(term) else read(name, step)
                if progress is not None:
                    progress(i + 1)
        got = _derive.accumulate(how, each())
        got.setflags(write=False)            # shared by every reader of the view
        with self._reduced_lock:
            self._reduced_fields[key] = got
            while len(self._reduced_fields) > REDUCED_KEPT:
                self._reduced_fields.popitem(last=False)
        return got

    #: the handler forwards a colour parameter only to a viewer that has this,
    #: and returns the bar it produces as the X-Colorbar header
    clean_colour = staticmethod(_colour.clean)

    def frame(self, var, time, level, extent, cmap, vmin, vmax,
              nx=None, ny=None, compress=1, colour=None, meta=None, proj=None):
        """A map frame. Without `colour` options this is what it always was,
        byte for byte; with them the indexed encoder draws it and `meta` comes
        back holding the bar the page should draw beside it."""
        view = self.vertex_view(extent, nx, ny, proj) if var in self.vertex_vars() \
            else self.view(extent, nx, ny, proj)
        values = self.values(var, time, level)
        # the plain path does not need the mask, so it does not build one
        on_grid = None
        if _colour.clean(colour):
            img, on_grid = view.frame_masked(values)
        else:
            img = view.frame(values)

        lo, hi = _colour.centred(*_frame_range(img, vmin, vmax), colour, vmin, vmax)
        if meta is not None:
            meta["data_range"] = data_range(img)
        outside = None if on_grid is None else ~on_grid
        return _colour.frame_png(img, cmap, lo, hi, compress, colour,
                                 outside=outside, meta=meta), lo, hi

    # -- export ----------------------------------------------------------

    def figure(self, var, time, level, extent, cmap, vmin, vmax, style="paper",
               colour=None, kind="map", hov=None, **extra):
        """A publication-shaped figure, not the bare raster the browser shows.

        Goes through the ordinary plotting path so it gets cartopy axes,
        coastlines, a labelled colorbar and a title -- the things a screenshot
        of the viewer does not give you.
        """
        self._not_on_vertices(var, "a figure export")
        import matplotlib
        matplotlib.use("Agg")

        from .plot import cell_field
        from .style import Style

        if kind == "hovmoller":
            st = Style.preset(style)
            return self._render_hovmoller(var, level, extent, cmap, vmin, vmax, hov,
                                          st.figsize, st.dpi)
        if kind == "section":
            st = Style.preset(style)
            return self._render_section(var, time, extent, cmap, vmin, vmax,
                                        extra.get("sec"), st.figsize, st.dpi)
        if kind == "hist":
            st = Style.preset(style)
            return self._render_hist(var, time, level, extent, st.figsize, st.dpi)
        if kind == "layers":
            st = Style.preset(style)
            return self._render_layers(var, time, level, extent, extra.get("layers"),
                                       int(st.figsize[0] * st.dpi),
                                       int(st.figsize[1] * st.dpi))
        values = self.values(var, time, level)
        title = f"{var} — {self.series.labels[time]}"
        if var in self.plottable_cell_vars():
            da = self.series.dataarray(var, time)
            label = _data.field_label(da)
            if int(da.sizes.get("nVertLevels", 1)) > 1:
                title += f"  (level {level})"
        else:
            # an expression of fields -- an anomaly, a reduction over time --
            # is labelled as written; its units are whatever the terms make
            label = var

        # the exported figure is drawn by matplotlib, not by the fast map's
        # encoder, so the options become a colormap and a norm here
        lo, hi = self._figure_range(values, vmin, vmax, colour)
        cm, norm, extend = _colour.figure_scale(cmap, lo, hi, colour)
        fig, _ = cell_field(self.mesh, values, style=Style.preset(style),
                            cmap=cm, vmin=vmin, vmax=vmax, norm=norm, extend=extend,
                            extent=tuple(extent), label=label, title=title)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=Style.preset(style).dpi)
        import matplotlib.pyplot as plt
        plt.close(fig)
        return buf.getvalue()

    @staticmethod
    def _figure_range(values, vmin, vmax, colour):
        """The range a coloured figure spans, settled before it is drawn.

        Bands and a power scale need their edges up front, and they have to be
        the edges `cell_field` would have used, or the key would describe a
        picture the figure does not draw. So this is `plot._limits`, the rule
        that function applies to the same values.
        """
        if not _colour.clean(colour):
            return 0.0, 1.0                       # unused: no norm is built
        from .plot import _limits

        lo, hi = _limits(np.asarray(values).squeeze(), vmin, vmax,
                         symmetric=False, robust=True)
        return _colour.centred(lo, hi, colour, vmin, vmax)

    def gif(self, var, level, extent, cmap, vmin, vmax, nx, ny, fps=8, colour=None,
            kind="map", layers=None, **_):
        """Every timestep as one animated GIF.

        Map frames are already palette images, which is exactly what GIF
        wants, so this is a re-container rather than a re-encode. A figure of
        layers is drawn per step instead (`_layers_gif`).
        """
        from PIL import Image

        if kind == "layers":
            return self._layers_gif(var, level, extent, layers, fps)
        if kind != "map":
            raise ValueError(f"a GIF steps through time, and a {kind} is not drawn "
                             f"per step -- export a figure instead")

        # Encoding a PNG per step and decoding it straight back looks like
        # waste, and a version that built the palette image directly was tried
        # and measured: byte-identical output, and SLOWER (1.74 s against
        # 1.52 s over 120 frames at 1200x700), because PIL's GIF writer is
        # happier with what its own PNG decoder hands it. Left alone.
        _say_big_gif(len(self.series), nx or self.nx, ny or self.ny)
        frames = []
        for step in range(len(self.series)):
            png, _, _ = self.frame(var, step, level, extent, cmap,
                                   vmin, vmax, nx, ny, compress=1, colour=colour)
            frames.append(Image.open(io.BytesIO(png)).convert("P"))

        buf = io.BytesIO()
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                       duration=max(20, int(1000 / max(fps, 1))), loop=0,
                       disposal=2, transparency=255)
        return buf.getvalue()

    def _layers_gif(self, var, level, extent, layers, fps) -> bytes:
        """A figure of layers per step, each layer's open colour range frozen
        from the first step (`layers.freeze_ranges`), so a colour means one
        value in every frame -- the lat/lon viewer's rule."""
        from PIL import Image

        from .style import Style

        n = len(self.series)
        if n < 2:
            raise ValueError("a GIF steps through time, and there is only one step")
        if n > GIF_FIGURE_FRAMES:
            raise ValueError(
                f"{n} steps would be {n} matplotlib figures (~{n * 0.3 / 60:.0f} min); "
                f"a layers GIF is limited to {GIF_FIGURE_FRAMES}. Open fewer files, "
                f"or use the map kind.")
        st = Style.preset("notebook")
        width, height = int(st.figsize[0] * 80), int(st.figsize[1] * 80)
        frozen = _layers.freeze_ranges(_MeshOnGrid(self, extent, width, height),
                                       self.layer_stack(layers, var), level, extent)
        frames = []
        for step in range(n):
            png = self._render_layers(var, step, level, extent, frozen, width, height)
            frames.append(Image.open(io.BytesIO(png)).convert("RGB")
                          .convert("P", palette=Image.ADAPTIVE))
        buf = io.BytesIO()
        frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:],
                       duration=max(20, int(1000 / max(fps, 1))), loop=0, disposal=2)
        return buf.getvalue()

    def netcdf(self, var, time, level, extent, nx, ny, colour=None, kind="map",
               hov=None, **extra):
        """The current view sampled onto a regular lat-lon grid, as netCDF.

        NEAREST-CELL SAMPLING, not a conservative remap: every point takes the
        value of the cell containing it. Cell integrals are NOT preserved, so
        this is for inspection and downstream plotting, not for budgets.
        """
        if kind == "hovmoller":
            return self.hovmoller(var, level, hov, extent).to_netcdf()
        if kind == "section":
            return self.section(var, time, extent, extra.get("sec")).to_netcdf()
        import xarray as xr

        from .raster import target_grid

        if var not in self.plottable_cell_vars():
            raise ValueError(
                f"{var!r} is a derived expression -- netCDF export needs a "
                f"real field's attrs (units, long_name), which a derived "
                f"variable doesn't have. Export the underlying variable(s) "
                f"instead."
            )
        view = self.view(extent, nx, ny)
        img = view.frame(self.values(var, time, level)).astype(np.float32)
        lon, lat = target_grid(tuple(extent), view.nx, view.ny)
        da = self.series.dataarray(var, time)

        ds = xr.Dataset(
            {var: (("lat", "lon"), img, dict(da.attrs))},
            coords={"lat": ("lat", lat, {"units": "degrees_north"}),
                    "lon": ("lon", lon, {"units": "degrees_east"})},
            attrs={
                "title": f"{var} sampled from an MPAS native mesh",
                "source_mesh": self.mesh.path.name,
                "mesh_cells": int(self.mesh.n_cells),
                "valid_time": self.series.labels[time],
                "method": "nearest cell centre (Voronoi containment); "
                          "NOT area-conservative",
                "longitude_convention":
                    "continuous across the antimeridian: values may exceed "
                    "180 degrees east so a dateline-crossing domain stays "
                    "contiguous",
                "history": "written by gmpas",
            },
        )
        buf = io.BytesIO()
        buf.write(ds.to_netcdf())
        return buf.getvalue()

    def close(self) -> None:
        """Stop any series job, then let go of the files.

        A job left reading past its viewer keeps entering HDF5 while whatever
        runs next may be writing a file without the lock -- the same reason
        `GenericViewer.close` stops its own.
        """
        self._jobs.stop()
        self._hov_jobs.stop()
        self._reduce_jobs.stop()
        self.series.close()

    # -- Hovmöller on the native mesh: see gmpas.native ---------------------

    def _hov_request(self, var, level, hov, extent) -> tuple:
        """The band, longitudes and steps a Hovmöller covers, checked.

        Defaults are the view on screen: its latitudes as the band, its
        longitudes (at most a full circle) as the range.
        """
        if self.series.scanning:
            raise ValueError(
                "the time axis is still being counted across the files; a "
                "Hovmöller over steps whose numbering is about to change would "
                "mix them up -- try again when the scan finishes")
        if var not in self.plottable_cell_vars():
            raise ValueError(f"{var!r} is not a cell field, so it has no Hovmöller")
        if _data.time_axis(self.series.dataarray(var, 0)) is None:
            raise ValueError(f"{var!r} has no time axis, so it has no Hovmöller")
        hov = hov or {}
        band = tuple(float(v) for v in (hov.get("band") or (extent[2], extent[3])))
        lon0, lon1 = (float(v) for v in (hov.get("lons") or (extent[0], extent[1])))
        lons = (lon0, min(lon1, lon0 + 360.0))
        n = len(self.series)
        steps = tuple(int(v) for v in hov["steps"]) if hov.get("steps") else (0, n - 1)
        return band, lons, steps

    def _hov_work(self, var, level, band, lons, steps):
        from . import native

        def work(progress, cancel, publish=None):
            return native.hovmoller(self.series, var, level, band, lons, steps,
                                    sel=self._pins(var), progress=progress,
                                    cancel=cancel)
        return work

    def hovmoller_progress(self, var: str, level: int, hov: dict | None, extent) -> dict:
        """Where a Hovmöller stands, starting it if nothing has: done, running or
        error. Never blocks; the page polls this through HTTP 202."""
        self._not_on_vertices(var, "a Hovmöller")
        band, lons, steps = self._hov_request(var, level, hov, extent)
        key = (var, int(level), band, lons, steps, len(self.series))
        return self._hov_jobs.progress(key, steps[1] - steps[0] + 1,
                                       self._hov_work(var, level, band, lons, steps))

    def hovmoller(self, var: str, level: int, hov: dict | None, extent):
        """The finished Hovmöller, waiting for its job if one is reading it."""
        self._not_on_vertices(var, "a Hovmöller")
        band, lons, steps = self._hov_request(var, level, hov, extent)
        key = (var, int(level), band, lons, steps, len(self.series))
        return self._hov_jobs.result(key, steps[1] - steps[0] + 1,
                                     self._hov_work(var, level, band, lons, steps))

    def _render_hovmoller(self, var, level, extent, cmap, vmin, vmax, hov,
                          figsize, dpi, meta=None) -> bytes:
        """Drawn the way the lat/lon Hovmöller is: longitude across, time
        down by default, and the step rows reported for the page's marker."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .plot import hov_axis

        da = self.hovmoller(var, level, hov, extent)
        tdim = da.dims[0]
        down = (hov or {}).get("ydir", "down") != "up"
        fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained")
        try:
            ax = fig.add_subplot()
            da.plot.pcolormesh(ax=ax, x="lon", y=tdim, yincrease=not down,
                               cmap=cmap or None, vmin=vmin, vmax=vmax,
                               cbar_kwargs={"label": _data.field_label(
                                   self.series.dataarray(var, 0)), "shrink": 0.9})
            ax.set_title(f"{var} · mean {da.attrs['band'].split(' (')[0]} · "
                         f"{da.attrs['bin_width']} bins, area-weighted", fontsize=10)
            ax.set_xlabel("longitude [degrees east]")
            ax._gmpas_hov_time = (tdim, np.asarray(da[tdim].values))
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            if meta is not None:
                meta.update(hov_axis(fig, ax))
            return buf.getvalue()
        finally:
            plt.close(fig)

    def plot(self, var, time, level, kind, extent, width=900, height=560,
             cmap=None, vmin=None, vmax=None, hov=None, meta=None, sec=None,
             **_) -> bytes:
        """The plot pane: the Hovmöller, or a vertical section."""
        width, height = int(np.clip(width, 200, 4000)), int(np.clip(height, 150, 3000))
        if kind == "section":
            return self._render_section(var, time, extent, cmap, vmin, vmax, sec,
                                        (width / 100, height / 100), 100)
        if kind == "layers":
            return self._render_layers(var, time, level, extent, _.get("layers"),
                                       width, height)
        if kind == "hist":
            return self._render_hist(var, time, level, extent,
                                     (width / 100, height / 100), 100)
        if kind != "hovmoller":
            raise ValueError(f"the MPAS viewer has no {kind!r} plot")
        return self._render_hovmoller(var, level, extent, cmap, vmin, vmax, hov,
                                      (width / 100, height / 100), 100, meta)

    # -- a histogram of the cells in view ------------------------------------

    def _in_view(self, values, extent) -> np.ndarray:
        """Which cells have their centre in `extent` and a value: the cells a
        question or a histogram of the view is about."""
        return _in_box(np.asarray(self.mesh.lon_cell), np.asarray(self.mesh.lat_cell),
                       values, extent)

    def _render_hist(self, var, time, level, extent, figsize, dpi) -> bytes:
        """The values of the cells in view, counted as xarray's `.plot.hist`
        counts them: one count per cell, whatever its area. On a mesh whose
        cells vary in size the fine region counts for more than its area, and
        the figure says so."""
        self._not_on_vertices(var, "a histogram")
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import xarray as xr

        values = np.asarray(self.values(var, time, level), dtype=np.float64)
        inside = self._in_view(values, extent)
        if not inside.any():
            raise ValueError("there is no data in this view")
        attrs = {}
        if var in self.plottable_cell_vars():
            attrs = {k: v for k, v in self.series.dataarray(var, time).attrs.items()
                     if k in ("units", "long_name")}
        da = xr.DataArray(values[inside], dims="nCells", name=var, attrs=attrs)
        fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained")
        try:
            ax = fig.add_subplot()
            da.plot.hist(ax=ax)
            # the field's label as the map's colour bar writes it (units as
            # W m⁻², not W m^{-2}); xarray's own wraps a long one in three
            label = (_data.field_label(self.series.dataarray(var, time))
                     if var in self.plottable_cell_vars() else var)
            ax.set_xlabel(label)
            ax.set_ylabel("cells")
            area = np.asarray(self.mesh.area_cell)[inside]
            note = f"{int(inside.sum()):,} cells in view, each counted once"
            if area.size and np.ptp(area) > 1e-6 * float(area.max()):
                note += "; the cells differ in area and are not weighted by it"
            # the note under the title, inside the layout, never over an axis
            fig.suptitle(f"{var} — {self.series.labels[time]}")
            ax.set_title(note, fontsize=8, color="0.35")
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            return buf.getvalue()
        finally:
            plt.close(fig)

    # -- a figure of layers: fields and winds over one another ----------------

    def _spatial_vars(self) -> list[str]:
        return [v for v in self.plottable_cell_vars()
                if _data.time_axis(self.series.dataarray(v, 0)) is not None]

    def layer_stack(self, stack, var: str):
        """A validated layer stack; the default, one filled contour of `var`."""
        if isinstance(stack, _layers.Stack):
            return stack
        if stack is None:
            stack = _layers.default_stack(var)
        names = self._spatial_vars()
        counts = {v: self._level_span(self.series.dataarray(v, 0)) for v in names}

        def derived(name: str) -> bool:
            try:
                _derive.parse(name, names)
            except KeyError:
                return False
            return True
        return _layers.clean(stack, names, counts, derived)

    def bind_preset(self, stack, mapping: dict | None = None) -> dict:
        """A saved layer preset fitted to this run -- see `layers.bind`: its
        names kept, mapped, or matched case-insensitively, and anything the
        run lacks named in one refusal."""
        names = self._spatial_vars()
        counts = {v: self._level_span(self.series.dataarray(v, 0)) for v in names}
        mapped, _ = _layers.bind(stack, names, counts, mapping)
        return mapped

    def _render_layers(self, var, time, level, extent, layers, width, height) -> bytes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        stack = self.layer_stack(layers, var)
        grid = _MeshOnGrid(self, extent, width, height)
        fig = plt.figure(figsize=(width / 100, height / 100), dpi=100,
                         layout="constrained")
        try:
            _layers.draw(grid, fig, stack, int(time), int(level), extent)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            return buf.getvalue()
        finally:
            plt.close(fig)

    # -- vertical section along a great circle: see gmpas.native --------------

    def section(self, var: str, time: int, extent, sec=None):
        """The section on screen: the path asked for, or west to east through
        the middle of the view."""
        self._not_on_vertices(var, "a vertical section")
        from . import native

        if sec is None:
            lat = 0.5 * (float(extent[2]) + float(extent[3]))
            sec = ((float(extent[0]), lat), (float(extent[1]), lat))
        if var not in self.plottable_cell_vars():
            raise ValueError(f"{var!r} is not a cell field, so it has no section")
        return native.cross_section(self.series, var, int(time), sec[0], sec[1],
                                    sel=self._pins(var))

    def _render_section(self, var, time, extent, cmap, vmin, vmax, sec,
                        figsize, dpi) -> bytes:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from . import native

        da = self.section(var, time, extent, sec)
        fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained")
        try:
            ax = fig.add_subplot()
            artist = native.draw_section(ax, da, cmap=cmap or None, vmin=vmin, vmax=vmax)
            fig.colorbar(artist, ax=ax, shrink=0.9,
                         label=_data.field_label(self.series.dataarray(var, time)))
            ax.set_title(f"{var} · {da.attrs['path']} · "
                         f"{int((da['cell'] >= 0).sum())} cells, native", fontsize=10)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi)
            return buf.getvalue()
        finally:
            plt.close(fig)

    def _cell_at(self, lon, lat) -> int:
        """The cell containing a point, or -1 where the map draws nothing:
        further from the nearest centre than `ViewIndex` lets a pixel be. A
        click answers for what is under it, and past the edge of a regional
        mesh that is no cell at all, not the boundary cell nearest by."""
        from . import native

        mesh = self.mesh
        dist, idx = mesh.tree().query(native._unit(lon, lat)[None])
        radius = math.sqrt(float(mesh.area_cell[idx[0]]) / math.pi) / mesh.sphere_radius
        return int(idx[0]) if dist[0] <= 2.0 * radius else -1

    def probe(self, lon, lat, var, time, level):
        cell = self._cell_at(lon, lat)
        if cell < 0:
            return {"cell": -1, "value": float("nan"),
                    "lon": float(lon), "lat": float(lat)}
        if var in self.vertex_vars():
            # the vertex whose triangle holds the point; "cell" stays the cell
            # the point is in, so nothing reading it is told a vertex number
            from . import native
            from . import vertices as _vertices

            verts = self.vertices()
            v = int(_vertices.pick(self.mesh, verts, native._unit(lon, lat)[None],
                                   np.array([cell]))[0])
            return {"element": "vertex", "vertex": v, "cell": cell,
                    "value": float(self.values(var, time, level)[v]),
                    "lon": round(float(verts.lon_vertex[v]), 4),
                    "lat": round(float(verts.lat_vertex[v]), 4)}
        value = float(self.values(var, time, level)[cell])
        return {"cell": cell, "value": value,
                "lon": round(float(self.mesh.lon_cell[cell]), 4),
                "lat": round(float(self.mesh.lat_cell[cell]), 4)}

    def extreme(self, var, time, level, extent, what="max") -> dict:
        """The largest (or smallest) value among the cells in `extent`, and
        the cell that holds it: {value, cell, lon, lat, cells}."""
        values = np.asarray(self.values(var, time, level), dtype=np.float64)
        if var in self.vertex_vars():
            verts = self.vertices()
            lon, lat = np.asarray(verts.lon_vertex), np.asarray(verts.lat_vertex)
            out = _extreme(values, _in_box(lon, lat, values, extent), lon, lat, what)
            out["element"] = "vertex"
            out["vertex"] = out.pop("cell")
            return out
        inside = self._in_view(values, extent)
        return _extreme(values, inside, np.asarray(self.mesh.lon_cell),
                        np.asarray(self.mesh.lat_cell), what)

    def profile_at_point(self, lon, lat, var, time) -> dict:
        """The clicked cell's column: its value on every level, at one step."""
        self._not_on_vertices(var, "a profile")
        from . import native

        if var not in self.plottable_cell_vars():
            raise ValueError(f"{var!r} is a derived expression; take the profile "
                             f"of the underlying variable(s) instead")
        cell = self._cell_at(lon, lat)
        if cell < 0:
            raise ValueError(f"({lat:g}, {lon:g}) is outside the mesh")
        prof = native.profile(self.series, var, int(time), cell, sel=self._pins(var))
        point = {"cell": cell, "lon": round(float(self.mesh.lon_cell[cell]), 4),
                 "lat": round(float(self.mesh.lat_cell[cell]), 4)}
        return profile_body(point, _data.field_label(self.series.dataarray(var, time)),
                            self.series.labels[int(time)], prof)

    def series_at_point(self, lon, lat, var, level=0, blocking=False) -> dict:
        """The clicked cell's value at every step: state, or the series itself.

        Never blocks unless asked to: a run is one file per step, so this is
        one open per step however small each read is, and the page polls
        through HTTP 202 rather than holding a request open for it.
        """
        self._not_on_vertices(var, "a time series")
        if var not in self.plottable_cell_vars():
            raise ValueError(
                f"{var!r} is a derived expression -- a time series of it would "
                f"have to read every cell of every step to combine the fields. "
                f"Take the series of the underlying variable(s) instead."
            )
        if len(self.series) > MAX_SERIES_STEPS:
            raise ValueError(
                f"{len(self.series):,} steps is past the {MAX_SERIES_STEPS:,} a "
                f"point series will read; open a shorter run."
            )
        cell = self._cell_at(lon, lat)
        if cell < 0:
            raise ValueError(f"({lat:g}, {lon:g}) is outside the mesh")
        key = (var, cell, int(level), tuple(sorted(self._pins(var).items())))

        def work(progress, cancel, publish=None):
            return _point_series(self.series, var, cell, int(level),
                                 self._pins(var), progress, cancel, publish)

        total = len(self.series)
        found = (self._jobs.result(key, total, work) if blocking
                 else self._jobs.peek(key))
        if found is None:
            state = {"state": "running", **self._jobs.progress(key, total, work)}
            partial = state.pop("partial", None)
            if partial is not None:
                state.update(preview=True, **self._series_body(cell, var, partial))
            return state
        return {"state": "done", **self._series_body(cell, var, found)}

    def warm_readers(self) -> None:
        """Start the series readers now, because a point was just clicked.

        Eight worker processes take about half a second to come up, and that
        used to land on the first series a user asked for. Opening the point
        panel is the earliest honest signal that one is coming, and the
        seconds spent reading the value and reaching for the button are
        enough to have them ready. Costs nothing if no series follows: the
        pool lets its memory go once it has been idle a while.
        """
        if len(self.series) >= PARALLEL_MIN_FILES:
            self.series.readers.warm(series_workers())

    def cancel_series(self, lon, lat, var, level=0) -> bool:
        """Stop the read for this point, if one is going."""
        cell = self._cell_at(lon, lat)
        return self._jobs.cancel(
            (var, cell, int(level), tuple(sorted(self._pins(var).items()))))

    def _series_body(self, cell: int, var: str, values) -> dict:
        """The series as the page wants it. Unread steps -- a preview's gaps --
        come through as null, which the chart draws as a break in the line."""
        labels = list(self.series.labels)
        values = list(values)
        if len(values) != len(labels):
            # the axis grew under us; say nothing rather than plot a value
            # against the wrong time
            raise ValueError("the time axis changed while the series was read; "
                             "ask again")
        return {"cell": cell,
                "lon": round(float(self.mesh.lon_cell[cell]), 4),
                "lat": round(float(self.mesh.lat_cell[cell]), 4),
                "label": _data.field_label(self.series.dataarray(var, 0)),
                "labels": labels,
                "values": [None if not np.isfinite(v) else float(v) for v in values]}


# ----------------------------------------------------------------- serving


def profile_body(point: dict, label: str, when: str, prof: dict) -> dict:
    """A profile as the page wants it: plain lists, null for no data. Shared
    with the lat/lon viewer, so both answer /api/profile in one shape."""
    return {**point, "label": label, "time": when,
            "dim": prof["dim"], "axis": prof["axis"],
            "axis_units": prof["axis_units"], "down": bool(prof["down"]),
            "levels": [float(v) for v in prof["levels"]],
            "values": [None if not np.isfinite(v) else float(v)
                       for v in prof["values"]]}


def _safe_header_value(value: str) -> str:
    """Strip control characters before a request-derived string reaches a
    response header.

    `http.server.BaseHTTPRequestHandler.send_header` does not sanitize its
    input -- it just formats `"%s: %s\\r\\n" % (keyword, value)` and encodes
    as latin-1, so an embedded CR/LF (e.g. from a query parameter decoded by
    `parse_qs`, which turns `%0d%0a` into a literal newline) would split the
    header stream and let a request inject arbitrary extra response headers.
    """
    return re.sub(r"[\x00-\x1f\x7f]", "", value)


class _DeadlineReader:
    """The request stream, read against the handler's whole-request deadline."""

    def __init__(self, raw, handler):
        self._raw, self._handler = raw, handler

    def readline(self, *args):
        self._handler._left()
        return self._raw.readline(*args)

    def read(self, *args):
        self._handler._left()
        return self._raw.read(*args)

    def __getattr__(self, name):
        return getattr(self._raw, name)


class _PiecewiseWriter:
    """The response stream, written a piece at a time.

    The socket's timeout bounds a whole sendall, so one call with a 270 MB
    export cut a slow client off after `timeout` seconds however steadily it
    read; written in pieces, the timeout is how long a client may stop
    reading, which is what it is meant to be."""

    PIECE = 1 << 20

    def __init__(self, raw):
        self._raw = raw

    def write(self, data) -> int:
        view = memoryview(data)
        for i in range(0, len(view), self.PIECE):
            self._raw.write(view[i:i + self.PIECE])
        return len(view)

    def __getattr__(self, name):
        return getattr(self._raw, name)


#: connections handled at once; past it a new one is closed at once rather
#: than given a thread, which counts against the user's process limit
MAX_CONNECTIONS = 256


class _Server(ThreadingHTTPServer):
    """The HTTP server: a thread per connection, as many as MAX_CONNECTIONS,
    and a client that went away is not a traceback in the user's log."""

    daemon_threads = True

    def __init__(self, *args, **kwargs):
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError, socket.timeout)):
            return                      # the client left, or was too slow: nothing to say
        super().handle_error(request, client_address)


def _error_reply(handler, exc) -> None:
    """A request that failed, answered: what was asked that cannot be -- a
    ValueError, KeyError or IndexError -- as 400 in plain words; anything
    else as 500, named by its type."""
    mistake = isinstance(exc, (ValueError, KeyError, IndexError))
    said = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
    if isinstance(exc, IndexError):
        said = "a step or level outside what this file has"
    body = json.dumps({"error": str(said) if mistake
                       else f"{type(exc).__name__}: {exc}"}).encode()
    handler.send_response(400 if mistake else 500)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _compress(q: dict) -> int:
    """The PNG compression a request asks for, as zlib takes it (0-9)."""
    try:
        return int(np.clip(int(q.get("compress", 1)), 0, 9))
    except (TypeError, ValueError):
        return 1


class PageHandler(BaseHTTPRequestHandler):
    """What every gmpas page handler has in common.

    Shared rather than copied because the dashboard mounts these handlers
    behind a prefix by calling one's `do_GET` with another's `self`. That only
    works if `_send` is part of the contract between them, so it lives here
    instead of being repeated identically in each.
    """

    #: an idle connection is let go: each holds a thread and a socket
    timeout = 60
    #: ...and a request must arrive whole within this, however slowly it is
    #: fed: the timeout above counts per read, and a header line every few
    #: seconds would hold a thread for ever
    request_deadline = 30.0

    def setup(self):
        super().setup()
        self._deadline = _time.monotonic() + self.request_deadline
        self.rfile = _DeadlineReader(self.rfile, self)
        self.wfile = _PiecewiseWriter(self.wfile)

    def _left(self) -> float:
        left = self._deadline - _time.monotonic()
        if left <= 0:
            raise TimeoutError("the request did not arrive in time")
        self.connection.settimeout(min(left, self.timeout))
        return left

    def send_response(self, *args, **kwargs):
        # the request is in: the deadline was for reading it. Left on the
        # socket, it would cut off any answer slower to send than what was
        # left of it -- a big export down an SSH tunnel -- part way through
        self.connection.settimeout(self.timeout)
        super().send_response(*args, **kwargs)

    def log_message(self, *a):              # keep the console quiet
        pass

    def end_headers(self):
        # on every response: the page is never framed by another site, a
        # type is never sniffed, and the address -- which may carry the
        # access token -- is never sent on as a Referer
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Referrer-Policy", "no-referrer")
        super().end_headers()

    def _token_ok(self) -> bool:
        """Whether this request carries the server's access token, as the
        cookie the first visit set or as ?token= on that first visit itself
        (answered with the cookie and a redirect to the same page without it).
        A server bound without a token (`bind(..., token=None)`) lets all in."""
        token = getattr(self.server, "gmpas_token", None)
        if not token:
            return True
        name = _cookie_name(token)
        have = _cookie(self.headers.get("Cookie", ""), name)
        if have and hmac.compare_digest(have, token):
            return True
        url = urlparse(self.path)
        given = parse_qs(url.query).get("token", [""])[0]
        if given and hmac.compare_digest(given, token):
            rest = urlencode([(k, v) for k, v in parse_qsl(url.query, keep_blank_values=True)
                              if k != "token"])
            # a page that moves on by itself, not a redirect: a redirect from
            # a link on another site (mail, a chat) is still that site's
            # navigation, and the browser holds a Strict cookie back from it;
            # this page's own move is this site's, and carries it
            where = _html.escape(url.path + (f"?{rest}" if rest else ""), quote=True)
            body = (f'<!doctype html><meta http-equiv="refresh" content="0;url={where}">'
                    f'<a href="{where}">open gmpas</a>\n').encode()
            self.send_response(200)
            self.send_header("Set-Cookie", f"{name}={token}; Path=/; HttpOnly; "
                                           f"SameSite=Strict")
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return False
        body = (b"This gmpas server needs its access link. Open the address gmpas "
                b"printed when it started -- it ends in ?token=...\n")
        self.send_response(403)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return False

    def parse_request(self):
        """Refuse what another web site makes a browser send here. A page
        elsewhere can point an <img> at /api/chat, which spends the chat key,
        or rename itself to 127.0.0.1 (DNS rebinding) and read every answer:
        so the Host must be this machine, and a request a browser marks as
        coming from another site is refused, but for opening the page."""
        if not super().parse_request():
            return False
        why = _foreign(self.headers, urlparse(self.path).path)
        if why:
            self.send_error(403, why)
            return False
        return self._token_ok()

    def _send(self, body: bytes, ctype: str, status: int = 200):
        compress = _gzip_wanted(self.headers.get("Accept-Encoding", ""), ctype, len(body))
        if compress:
            body = gzip.compress(body, compresslevel=6, mtime=0)
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if compress:
            self.send_header("Content-Encoding", "gzip")
        if _compressible(ctype):
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def _cookie_name(token: str) -> str:
    """The access cookie's name, from the token rather than the port: two
    servers behind tunnels can share a port number, and a cookie named by it
    let the second overwrite the first's."""
    return "gmpas_" + hashlib.sha256(token.encode()).hexdigest()[:12]


def _cookie(header: str, name: str) -> str:
    """The value of cookie `name` in a Cookie header, or "". Read by hand:
    the standard parser gives up at the first cookie it cannot read, so one
    set by any other local app -- a JSON value, a space -- hid this one and
    locked the owner out of their own viewer."""
    for part in header.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value.strip().strip('"')
    return ""


def _host_name(value: str) -> str:
    """The host in a Host or Origin header, without scheme, port or brackets."""
    value = value.strip().lower()
    if "://" in value:
        value = value.split("://", 1)[1]
    value = value.split("/", 1)[0]
    if value.startswith("["):
        return value[1:value.find("]")] if "]" in value else value[1:]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


@functools.lru_cache(maxsize=1)
def _own_names() -> frozenset:
    names = {"localhost"}
    for name in (socket.gethostname(), socket.getfqdn()):
        if name:
            names |= {name.lower(), name.lower().split(".")[0]}
    return frozenset(names)


def _ours(host: str) -> bool:
    """A name that is this machine, or an address: rebinding needs a name."""
    if not host or host in _own_names() or host.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _foreign(headers, path: str) -> str:
    """Why a request is refused as coming from another site, or ""."""
    host = _host_name(headers.get("Host", ""))
    if not _ours(host):
        return "this server answers to its own host name only"
    # the page's own requests carry its own host; an address is "ours" only
    # as a Host, since a site can be served from an address too
    # host and port: a page on another port of this machine is another site
    origin = headers.get("Origin")
    if origin is not None and urlparse(origin).netloc.lower() != \
            (headers.get("Host") or "").strip().lower():
        return "requests from another site are refused"
    site = headers.get("Sec-Fetch-Site", "")
    if site in ("cross-site", "same-site") and not (
            path == "/" and headers.get("Sec-Fetch-Mode") == "navigate"):
        return "requests from another site are refused"
    return ""


#: Text responses smaller than this go out as they are: the gzip header and
#: the CPU are not worth it for a status poll of a few hundred bytes.
GZIP_MIN_BYTES = 1024


def _compressible(ctype: str) -> bool:
    """Text and JSON shrink well. PNG frames are already deflate-compressed,
    and gzip on top would cost CPU on every frame for nothing."""
    ctype = ctype.split(";")[0].strip().lower()
    return ctype.startswith("text/") or ctype == "application/json"


def _gzip_wanted(accept: str, ctype: str, size: int) -> bool:
    """Whether to gzip this response. The page and /api/meta are ~140 KiB of
    text and every byte crosses the SSH tunnel on a cluster (issue 132), but
    only a client that asked for gzip gets it -- and `gzip;q=0` is a refusal."""
    if size < GZIP_MIN_BYTES or not _compressible(ctype):
        return False
    for part in accept.split(","):
        name, _, params = part.strip().partition(";")
        if name.strip().lower() in ("gzip", "*"):
            q = params.strip()
            return not (q.startswith("q=") and float(q[2:] or 0) == 0)
    return False


def _plot_extras(q: dict) -> dict:
    """The plot kind and probe point, passed on only when the page sent them.

    Only the lat/lon page sends them, and only ncvista's `GenericViewer` accepts them;
    the MPAS page never does, so `Viewer.figure`/`gif` keep their signatures.
    """
    out: dict = {}
    if q.get("kind"):
        out["kind"] = q["kind"]
    if q.get("layers"):
        out["layers"] = q["layers"]            # JSON text; gmpas.layers checks it
    if q.get("colour"):
        out["colour"] = q["colour"]            # JSON text; the viewer's clean_colour checks it
    for key in ("lon", "lat"):
        if q.get(key):
            out[key] = float(q[key])
    if q.get("hlat0") or q.get("hlat1"):
        out["hov"] = _hov_params(q)
    if all(q.get(k) for k in ("s0lon", "s0lat", "s1lon", "s1lat")):
        try:
            p = [float(q[k]) for k in ("s0lon", "s0lat", "s1lon", "s1lat")]
        except ValueError:
            raise ValueError("section end points must be numbers") from None
        if not all(math.isfinite(v) for v in p) or abs(p[1]) > 90 or abs(p[3]) > 90:
            raise ValueError("section end points must be finite, latitude within 90")
        out["sec"] = ((p[0], p[1]), (p[2], p[3]))
    return out


def _proj_key(proj) -> tuple:
    """A hashable key for a (name, params) projection, for the view caches."""
    name, params = proj
    return (name, *sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v)
                          for k, v in (params or {}).items()))


def _proj_params(q: dict, viewer) -> tuple[str, dict]:
    """The projection a request names: `proj`, and `plon`/`plat` for its
    centre, `psp` ("lat1,lat2") for Lambert conformal's standard parallels.
    The extent of such a request is in the projection's own units. Only
    viewers with `supports_projection` draw projected frames."""
    from .projection import NAMES

    if not getattr(viewer, "supports_projection", False):
        raise ValueError("this viewer does not draw projected frames")
    name = q["proj"]
    if name not in NAMES:
        raise ValueError(f"unknown projection {name!r}; one of {', '.join(NAMES)}")
    params: dict = {}
    for key, out in (("plon", "central_longitude"), ("plat", "central_latitude")):
        if q.get(key):
            v = float(q[key])
            if not math.isfinite(v):
                raise ValueError(f"{key} must be finite")
            params[out] = v
    if q.get("psp"):
        sp = tuple(float(v) for v in q["psp"].split(","))
        if len(sp) != 2 or not all(math.isfinite(v) for v in sp):
            raise ValueError("psp takes two finite latitudes, e.g. psp=30,60")
        params["standard_parallels"] = sp
    return name, params


def _hov_params(q: dict) -> dict:
    """A Hovmöller's band, longitudes, steps and drawing, checked as they arrive.

    Query names are prefixed `h` because `lon`/`lat` already carry the probe
    point and `style` the export size.
    """
    def number(key, cast=float):
        try:
            value = cast(q[key])
        except (KeyError, ValueError):
            raise ValueError(f"Hovmöller parameter {key}={q.get(key)!r} is not a number") \
                from None
        if cast is float and not math.isfinite(value):
            raise ValueError(f"Hovmöller parameter {key} must be finite")
        return value

    hov = {"band": (number("hlat0"), number("hlat1"))}
    if q.get("hlon0") or q.get("hlon1"):
        hov["lons"] = (number("hlon0"), number("hlon1"))
    if q.get("hs0") or q.get("hs1"):
        hov["steps"] = (number("hs0", int), number("hs1", int))
    method = q.get("hmethod") or "auto"
    if method not in ("auto", "contourf", "pcolormesh", "contour"):
        raise ValueError(f"Hovmöller method {method!r} is not auto, contourf, "
                         f"pcolormesh or contour")
    ydir = q.get("hydir") or "down"
    if ydir not in ("down", "up"):
        raise ValueError(f"Hovmöller time direction {ydir!r} is not down or up")
    hov.update(method=method, ydir=ydir)
    return hov


#: How many steps a preview reads. ncview strides for the same reason: the
#: shape of a series is legible from a hundred points, and a hundred opens is
#: seconds where three thousand is a minute.
PREVIEW_STEPS = 100


def _point_series(series, var, cell, level, pins, progress, cancel, publish):
    """A point's series, drawn coarse first and then in full.

    Two passes over one pool of reader processes: a strided preview so the
    panel has something within a second or so, then every step. The pool is
    the Series' own and outlives this read, so starting the workers -- about
    460 ms for eight -- is paid once per session rather than once per click.
    """
    import numpy as np

    # The time axis is provisional until the background scan has counted every
    # file: until then step i means (file i, step 0), which for multi-step
    # files is a different moment than it will be in a minute. A series read
    # against that axis is wrong in both its values and its length, and the
    # answer would be cached. So wait; it is seconds at worst, and the map
    # keeps drawing throughout.
    while series.scanning:
        if cancel is not None and cancel.is_set():
            raise _jobs.Cancelled()
        _time.sleep(0.05)

    total = len(series.steps)
    workers = series_workers()
    parallel = workers > 1 and total >= PARALLEL_MIN_FILES
    held = series.readers.lease(workers) if parallel else _nullcontext(None)
    with held as pool:
        if parallel and total > PREVIEW_STEPS * 2:
            stride = np.unique(np.linspace(0, total - 1, PREVIEW_STEPS).astype(int))
            coarse = series.at_cell(var, cell, level, pins, steps=stride,
                                    cancel=cancel, pool=pool)
            if publish is not None:
                publish(coarse)
        return series.at_cell(var, cell, level, pins, progress=progress,
                              cancel=cancel, pool=pool)


def _serve_dims(handler, viewer, q: dict) -> None:
    """Read or set which dimension is x, y, time and level.

    The one route in this server that changes anything -- every other one is
    a pure read. `configure` takes the viewer's setup lock and stops the
    background scan before it rebuilds, because that scan is reading the very
    names being replaced.
    """
    if not hasattr(viewer, "configure"):
        raise ValueError("this viewer's dimensions are fixed by its mesh")
    if not q.get("map"):
        return handler._send(json.dumps(viewer.setup()).encode(),
                             "application/json")
    raw = q["map"]
    if len(raw) > _colour.MAX_JSON:
        raise ValueError("dims: that is too large to be a dimension mapping")
    try:
        given = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"dims: not valid JSON: {exc}") from None
    if not isinstance(given, dict):
        raise ValueError("dims: expected an object of role -> dimension")
    allowed = viewer.setup()["options"]
    unknown = sorted(set(given) - set(allowed))
    if unknown:
        raise ValueError(f"dims: unknown role(s) {unknown}; "
                         f"allowed: {sorted(allowed)}")
    viewer.configure({k: str(v) for k, v in given.items() if v not in (None, "")})
    return handler._send(json.dumps({"state": "configured",
                                     **viewer.setup()}).encode(),
                         "application/json")


def _serve_series(handler, viewer, q: dict) -> None:
    """One point's series: 202 with a count while it reads, then the numbers.

    `stop=1` cancels instead of asking, so a panel closed on a three-thousand
    file run does not leave a pool of readers working for nobody. `warm=1`
    says a panel just opened and a series is plausible, so the readers may as
    well start now rather than on the click.
    """
    if q.get("warm"):
        if hasattr(viewer, "warm_readers"):
            viewer.warm_readers()
        return handler._send(b'{"state":"warming"}', "application/json")
    if q.get("stop"):
        # A viewer with no reads to cancel, or a field that has no series (an
        # expression), has nothing running: say so, and start nothing.
        stopped = False
        if hasattr(viewer, "cancel_series"):
            try:
                stopped = viewer.cancel_series(float(q["lon"]), float(q["lat"]),
                                               q["var"], int(q.get("level", 0)))
            except (KeyError, ValueError):
                stopped = False
        return handler._send(json.dumps({"state": "stopped",
                                         "was_running": stopped}).encode(),
                             "application/json")
    return _serve_series_state(handler, viewer, q)


def _serve_series_state(handler, viewer, q: dict) -> None:
    """The state of the read, as the page polls it.

    A function taking the handler rather than a method on it, for the reason
    `_serve_hovmoller` is one: the dashboard mounts a page by calling its
    `do_GET` with the router's own `self`, so only what PageHandler defines
    exists there.
    """
    state = viewer.series_at_point(float(q["lon"]), float(q["lat"]), q["var"],
                                   int(q.get("level", 0)))
    if state["state"] == "error":                 # a 200 would be a lie, and
        raise ValueError(state["error"])          # the page shows the message
    body = json.dumps(state).encode()
    status = 202 if state["state"] == "running" else 200
    return handler._send(body, "application/json", status)


def _serve_hovmoller(handler, viewer, q: dict, extent) -> None:
    """202 with progress while the job reads; then the image, with the row of
    every step so the page can mark the current one itself.

    A function taking the handler, not a method on it: the dashboard mounts a
    page by calling its `do_GET` with the router's own `self`, so only what
    PageHandler defines exists there.
    """
    extras = _plot_extras(q)
    var, level = q["var"], int(q.get("level", 0))
    state = viewer.hovmoller_progress(var, level, extras.get("hov"), extent)
    if state["state"] == "running":
        return handler._send(json.dumps(state).encode(), "application/json", 202)
    if state["state"] == "error":
        raise ValueError(state["error"])
    meta: dict = {}
    png = viewer.plot(
        var, int(q.get("time", 0)), level, "hovmoller", extent,
        int(q.get("w", 900)), int(q.get("h", 560)), q.get("cmap") or None,
        float(q["vmin"]) if q.get("vmin") else None,
        float(q["vmax"]) if q.get("vmax") else None,
        hov=extras.get("hov"), meta=meta)
    handler.send_response(200)
    handler.send_header("Content-Type", "image/png")
    handler.send_header("X-Hov-Y", ",".join(str(v) for v in meta.get("y", [])))
    handler.send_header("X-Hov-Box", ",".join(str(v) for v in meta.get("box", [])))
    handler.send_header("Content-Length", str(len(png)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(png)


def _serve_bind(handler, viewer, q: dict):
    """Fit a saved layer preset to this file, or say which variables it lacks.

    200 with the renamed stack; 400 with `missing` and `choices` when the
    preset names variables this file does not have, so the page can ask for
    each one instead of drawing a stack with a hole in it.
    """
    from .layers import MissingVariables

    try:
        mapping = json.loads(q.get("map") or "{}")
        if not isinstance(mapping, dict):
            raise ValueError("map must be a JSON object")
        body = {"stack": viewer.bind_preset(q.get("stack", ""), mapping)}
        status = 200
    except MissingVariables as exc:
        body = {"error": str(exc), "missing": exc.missing, "choices": exc.choices}
        status = 400
    except (ValueError, json.JSONDecodeError) as exc:
        body = {"error": str(exc)}
        status = 400
    return handler._send(json.dumps(body).encode(), "application/json", status)


#: The add-ons that bring page code of their own (a `page` module), and the
#: slots in PAGE it goes into.
PAGE_ADDONS = ("chat",)
_SLOTS = {"CSS": "/*gmpas:addon-css*/\n", "PANEL": "<!--gmpas:addon-panel-->\n",
          "JS": "//gmpas:addon-js\n"}


def _page_addons() -> list:
    return [_addons.require(a, "page") for a in PAGE_ADDONS if _addons.have(a)]


def _dressed(html: str) -> str:
    """`html` with each installed add-on's styles, panel and script in their
    slots; with none installed, the slots are simply empty."""
    pages = _page_addons()
    for part, slot in _SLOTS.items():
        html = html.replace(slot, "".join(getattr(p, part) for p in pages))
    return html


def _addon_routes(path: str):
    """The page module that answers `path` (/api/<add-on>/...), or None."""
    for addon in PAGE_ADDONS:
        if path == f"/api/{addon}" or path.startswith(f"/api/{addon}/"):
            return addon
    return None


def _handler(viewer: Viewer, html: str = ""):
    """Routes for one run. `html` overrides the page, which is how the
    dashboard splices its source switcher in without forking `PAGE`."""
    html = _dressed(html or PAGE)

    class Handler(PageHandler):
        def do_POST(self):
            # the only writes are an add-on's own forms (the chat's model
            # form saves chat.conf, key and all). A browser sends Origin on
            # every POST, and JSON from another site would need a preflight
            # this server never answers
            url = urlparse(self.path)
            addon = _addon_routes(url.path)
            if addon is None:
                return self.send_error(404)
            # exactly this page's origin, port and all: another page on this
            # machine could otherwise point the saved key at its own server
            origin = urlparse(self.headers.get("Origin") or "")
            if origin.scheme not in ("http", "https") or \
                    origin.netloc.lower() != (self.headers.get("Host") or "").lower() or \
                    self.headers.get("Content-Type", "").split(";")[0] \
                    != "application/json":
                return self.send_error(403, "the page's own form only")
            try:
                size = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                size = -1
            if not 0 < size <= 4096:
                return self.send_error(413, "a form is under 4 KB")
            try:
                given = json.loads(self.rfile.read(size))
                if not isinstance(given, dict):
                    raise ValueError
            except ValueError:
                return self._send(b'{"error": "not a form"}', "application/json", 400)
            try:
                status, got = _addons.require(addon, "page").post(url.path, given)
            except _addons.MissingAddon as exc:
                status, got = 400, {"error": str(exc)}
            return self._send(json.dumps(got).encode(), "application/json", status)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    return self._send(html.encode(), "text/html; charset=utf-8")
                if url.path == "/api/status":
                    # cheap: how the time axis stands while the scan runs
                    return self._send(json.dumps({
                        "scanning": viewer.series.scanning,
                        "steps": len(viewer.series),
                        "labels": viewer.series.labels,
                    }).encode(), "application/json")
                if url.path == "/api/meta":
                    # the script box is the server's: the static demo, which
                    # bakes describe() alone, has no parser and shows no box
                    meta = {**viewer.describe(),
                            "script": {"keys": _script.keys(),
                                       "startup": _script.startup()}}
                    # what each add-on's panel needs to start (the chat's
                    # model, from chat.conf); with no add-on, no panel
                    for addon in PAGE_ADDONS:
                        if _addons.have(addon):
                            meta[addon] = _addons.require(addon, "page").meta()
                    return self._send(json.dumps(meta).encode(), "application/json")
                if url.path == "/api/dims":
                    return _serve_dims(self, viewer, q)
                if url.path == "/api/layers/bind" and hasattr(viewer, "bind_preset"):
                    return _serve_bind(self, viewer, q)
                if getattr(viewer, "needs_setup", False):
                    # No grid yet, so there is nothing honest to draw. Say so
                    # once, here, rather than letting every route fail its own
                    # way further down.
                    raise ValueError(
                        f"this file's grid has not been worked out yet: "
                        f"{viewer.setup_problem} Choose the dimensions in the "
                        f"panel on the right.")
                if url.path == "/api/frame":
                    extent = [float(v) for v in q["extent"].split(",")]
                    # colour options only for a viewer that has them (lat/lon);
                    # the MPAS viewer's frame call is exactly what it was
                    # `meta` comes back with the frame's data range (and, with
                    # colour options, the bar the image was drawn with)
                    colours: dict = {"meta": {}}
                    if hasattr(viewer, "clean_colour") and q.get("colour"):
                        colours["colour"] = q["colour"]
                    if q.get("proj"):
                        colours["proj"] = _proj_params(q, viewer)
                    with _frame_slot(_px(q, "nx"), _px(q, "ny")):
                        png, lo, hi = viewer.frame(
                            q["var"], int(q.get("time", 0)), int(q.get("level", 0)),
                            extent, q.get("cmap", "viridis"),
                            float(q["vmin"]) if q.get("vmin") else None,
                            float(q["vmax"]) if q.get("vmax") else None,
                            _px(q, "nx"),
                            _px(q, "ny"),
                            _compress(q),
                            **colours,
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Range", f"{lo},{hi}")
                    if colours["meta"].get("data_range"):
                        dlo, dhi = colours["meta"]["data_range"]
                        self.send_header("X-Data-Range", f"{dlo!r},{dhi!r}")
                    if colours["meta"].get("colorbar"):
                        # ASCII JSON: header values are latin-1
                        spec = json.dumps(colours["meta"]["colorbar"])
                        self.send_header("X-Colorbar", spec)
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    return self.wfile.write(png)
                if url.path == "/api/vertices":
                    # a vertex field's first map builds the mesh's dual: a job
                    # the page polls, with a bar, rather than one long request
                    if not hasattr(viewer, "vertices_progress"):
                        return self._send(b'{"state": "done"}', "application/json")
                    state = viewer.vertices_progress()
                    return self._send(json.dumps(state).encode(), "application/json",
                                      202 if state["state"] == "running" else 200)
                if url.path == "/api/reduce":
                    # a field reduced over time, built before it is drawn:
                    # asked about when big, then read as a job the page polls
                    if not hasattr(viewer, "reduce_progress"):
                        return self._send(b'{"state": "done"}', "application/json")
                    level = int(q.get("level", 0))
                    if q.get("cancel") == "1":
                        viewer.reduce_cancel(q["var"], level)
                        return self._send(b'{"state": "cancelled"}', "application/json")
                    state = viewer.reduce_progress(q["var"], level, go=q.get("go") == "1")
                    if state["state"] == "error":
                        raise ValueError(state["error"])
                    return self._send(json.dumps(state).encode(), "application/json",
                                      202 if state["state"] == "running" else 200)
                if url.path == "/api/plot" and hasattr(viewer, "plot"):
                    extent = [float(v) for v in q["extent"].split(",")]
                    hov_viewer = hasattr(viewer, "hovmoller_progress")
                    if q.get("kind") == "hovmoller" and hov_viewer:
                        return _serve_hovmoller(self, viewer, q, extent)
                    return self._send(viewer.plot(
                        q["var"], int(q.get("time", 0)), int(q.get("level", 0)),
                        q.get("kind", "auto"), extent,
                        int(q.get("w", 900)), int(q.get("h", 560)),
                        q.get("cmap") or None,
                        float(q["vmin"]) if q.get("vmin") else None,
                        float(q["vmax"]) if q.get("vmax") else None,
                        **{k: v for k, v in _plot_extras(q).items() if k != "kind"}),
                        "image/png")
                if url.path == "/api/overlay":
                    extent = [float(v) for v in q["extent"].split(",")]
                    # sized by the browser's map box; the cap keeps a request
                    # from asking matplotlib for an arbitrarily large canvas
                    size = [int(np.clip(int(q[k]), 16, OVERLAY_MAX_PX))
                            if q.get(k) else None for k in ("nx", "ny")]
                    if q.get("proj"):
                        return self._send(viewer.overlay(
                            extent, *size, proj=_proj_params(q, viewer)), "image/png")
                    return self._send(viewer.overlay(extent, *size), "image/png")
                if url.path.startswith("/api/export/"):
                    with _big_frames:          # a figure, a GIF or a grid: one of the big ones
                        kind = url.path.rsplit("/", 1)[-1]
                        extent = [float(v) for v in q["extent"].split(",")]
                        var, lvl = q["var"], int(q.get("level", 0))
                        step = int(q.get("time", 0))
                        vmin = float(q["vmin"]) if q.get("vmin") else None
                        vmax = float(q["vmax"]) if q.get("vmax") else None
                        stem = f"{var}_{viewer.series.labels[step]}".replace(" ", "_") \
                                                                    .replace(":", "")
                        if kind == "figure":
                            body, ctype, name = (
                                viewer.figure(var, step, lvl, extent,
                                              q.get("cmap", "viridis"), vmin, vmax,
                                              q.get("style", "paper"), **_plot_extras(q)),
                                "image/png", f"{stem}.png")
                        elif kind == "gif":
                            body, ctype, name = (
                                viewer.gif(var, lvl, extent, q.get("cmap", "viridis"),
                                           vmin, vmax,
                                           _px(q, "nx"),
                                           _px(q, "ny"),
                                           int(q.get("fps", 8)), **_plot_extras(q)),
                                "image/gif", f"{var}_animation.gif")
                        elif kind == "netcdf":
                            body, ctype, name = (
                                viewer.netcdf(var, step, lvl, extent,
                                              _px(q, "nx"),
                                              _px(q, "ny"),
                                              **_plot_extras(q)),
                                "application/x-netcdf", f"{stem}.nc")
                        else:
                            return self.send_error(404)
                        # name is built from `var`, a raw query parameter -- strip
                        # control characters (the CRLF-injection sink) and quotes
                        # (which would otherwise close the filename="..." early
                        # and let extra Content-Disposition parameters follow)
                        safe_name = _safe_header_value(name).replace('"', "")
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Disposition",
                                         f'attachment; filename="{safe_name}"')
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        return self.wfile.write(body)
                if url.path == "/api/projview" and \
                        getattr(viewer, "supports_projection", False):
                    name = q.get("proj", "auto")
                    params = {} if name == "auto" else \
                        _proj_params({**q, "proj": name}, viewer)[1]
                    home = viewer.projected_home(name, params)
                    return self._send(json.dumps(home).encode(), "application/json")
                if url.path == "/api/script":
                    try:
                        # `shown` is the field on screen: what an overlay
                        # written alone is drawn over (script.underlay)
                        text, state = _script.read(q.get("text", ""), viewer.describe(),
                                                   q.get("shown") or None)
                        if text != q.get("text", ""):
                            state = {**state, "text": text}
                    except _script.ScriptError as exc:
                        return self._send(json.dumps({"error": str(exc)}).encode(),
                                          "application/json", 400)
                    return self._send(json.dumps(state).encode(), "application/json")
                if (addon := _addon_routes(url.path)) is not None:
                    try:
                        status, got = _addons.require(addon, "page").get(url.path, q,
                                                                         viewer)
                    except _addons.MissingAddon as exc:
                        status, got = 400, {"error": str(exc)}
                    return self._send(json.dumps(got).encode(), "application/json",
                                      status)
                if url.path == "/api/projbox":
                    # a lon/lat region as the box that holds it in a projection
                    from .projection import make_crs, projected_extent

                    region = [float(v) for v in q["region"].split(",")]
                    box = projected_extent(make_crs(*_proj_params(q, viewer)), region)
                    return self._send(json.dumps({"extent": list(box)}).encode(),
                                      "application/json")
                if url.path == "/api/unproject":
                    out = viewer.unproject(_proj_params(q, viewer), float(q["x"]),
                                           float(q["y"]), float(q.get("tol", 1.0)))
                    return self._send(json.dumps(out).encode(), "application/json")
                if url.path == "/api/probe":
                    out = viewer.probe(float(q["lon"]), float(q["lat"]), q["var"],
                                       int(q.get("time", 0)), int(q.get("level", 0)))
                    if not math.isfinite(out["value"]):
                        out["value"] = None       # NaN is not JSON: a missing value
                    return self._send(json.dumps(out).encode(), "application/json")
                if url.path == "/api/extreme":
                    out = viewer.extreme(
                        q["var"], int(q.get("time", 0)), int(q.get("level", 0)),
                        [float(v) for v in q["extent"].split(",")], q.get("what", "max"))
                    return self._send(json.dumps(out).encode(), "application/json")
                if url.path == "/api/profile" and hasattr(viewer, "profile_at_point"):
                    out = viewer.profile_at_point(float(q["lon"]), float(q["lat"]),
                                                  q["var"], int(q.get("time", 0)))
                    return self._send(json.dumps(out).encode(), "application/json")
                if url.path == "/api/series" and hasattr(viewer, "series_at_point"):
                    return _serve_series(self, viewer, q)
            except (BrokenPipeError, ConnectionResetError):
                # the page stopped waiting -- it asked for a newer frame -- so
                # there is nobody to send this one, or an error about it, to
                return None
            except Exception as exc:                      # surface, don't hang
                return _error_reply(self, exc)
            self.send_error(404)

    return Handler


#: consecutive ports to try before asking the OS to pick one
PORT_ATTEMPTS = 20


def _loopback_only(name: str, timeout: float = 1.0) -> bool:
    """Whether `name` is known to point at this machine and nowhere else.

    A name that resolves purely to 127.0.0.0/8 or ::1 cannot be what somebody
    else's laptop connects to, whatever it looks like. That is not a rare
    misconfiguration: the stock Debian/Ubuntu `/etc/hosts` maps the machine's
    own fully qualified name to 127.0.1.1, so `getfqdn()` hands back something
    plausible -- `box.example.dom` -- that is a loopback alias and nothing more.

    Only *proves* the negative. A name that fails to resolve here is left
    alone rather than rejected: a cluster login node commonly resolves from
    the outside world and not from inside its own network namespace, and
    discarding a correct name is the worse error -- the reader can see whether
    a hostname looks right, but cannot recover one gmpas silently dropped.

    Resolution runs on a thread and is abandoned after `timeout`, because this
    is on the path to printing a banner: a wedged resolver is common on a busy
    login node, and waiting on it would stall a viewer that is already serving.
    """
    import ipaddress

    result: list[bool] = []

    def _look() -> None:
        try:
            infos = socket.getaddrinfo(name, None)
        except OSError:
            return                            # unresolvable: prove nothing
        addrs = [ipaddress.ip_address(i[4][0]) for i in infos]
        result.append(bool(addrs) and all(a.is_loopback for a in addrs))

    worker = threading.Thread(target=_look, daemon=True)
    worker.start()
    worker.join(timeout)
    return result[0] if result else False


def ssh_target() -> str:
    """The name to SSH *to*, preferring one that resolves off this machine.

    `gethostname()` alone gives the bare label -- `node7` -- which is not
    something a laptop can look up. The fully qualified name usually is:
    `node7.cluster.example.org` can be typed straight into `ssh`, which is
    the entire point of printing the command at all.

    Only taken when it genuinely extends the short name, since `getfqdn()`
    falls back to whatever /etc/hosts says and can answer `localhost` or some
    placeholder domain on a misconfigured box, and only when it is not a
    loopback alias -- see `_loopback_only`, which is what a stock Linux
    /etc/hosts turns the machine's own FQDN into. In either case the short
    name is no worse and reads less like a promise.
    """
    node = socket.gethostname()
    fqdn = socket.getfqdn()
    if not fqdn.startswith(f"{node}."):
        return node
    return node if _loopback_only(fqdn) else fqdn


#: environment a batch scheduler sets on a compute node. Both pairs are read
#: from the environment at run time -- no site, cluster or hostname is ever
#: baked in here, so this works on any PBS or Slurm system and knows nothing
#: about any particular one.
JOB_ID_VARS = ("PBS_JOBID", "SLURM_JOB_ID")
SUBMIT_HOST_VARS = ("PBS_O_HOST", "SLURM_SUBMIT_HOST")


def in_batch_job() -> bool:
    """Whether this is running inside a scheduler allocation."""
    return any(os.environ.get(v) for v in JOB_ID_VARS)


def submit_host() -> str:
    """The host the job was submitted from -- the login node, if known.

    PBS sets `PBS_O_HOST` and Slurm `SLURM_SUBMIT_HOST` to wherever the job
    was queued, which on a cluster is exactly the node a tunnel has to hop
    through. Reading it beats asking the user to remember it, and beats
    hardcoding anything: the value comes from their own session.
    """
    for var in SUBMIT_HOST_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return "<login-node>"


def reach_lines(host: str, port: int, token: str | None = None) -> list[str]:
    lines = _reach_lines(host, port, token)
    if token:
        # the address is the key: whoever reads it -- or a log it went to -- can open the viewer
        lines.append("  the address carries this server's access token: keep it, and any log "
                     "this is written to, to yourself")
    return lines


def _reach_lines(host: str, port: int, token: str | None) -> list[str]:
    """How to actually open this server, as lines ready to print.

    The tunnel command is the whole point of this banner: on anything but a
    laptop the viewer sits on the far side of an SSH hop, and that hop is the
    step people miss -- an editor like VS Code forwards the port silently, so
    the first plain-terminal run looks like the server never started.

    Which command is right depends on where this is running, and that is
    knowable rather than guessable. Inside a batch job the viewer is on a
    compute node, unreachable from outside, and the hop has to go through the
    submitting host -- which the scheduler names in the environment. Anywhere
    else, including on a login node, the machine is reachable directly, and
    telling the reader to go via "<login-node>" would send them hopping
    through the box they are already on.
    """
    # the address carries the server's access token, when it has one
    q = f"/?token={token}" if token else ""
    target = ssh_target()
    node = socket.gethostname()
    user = getpass.getuser()

    if host in ("127.0.0.1", "localhost"):
        if in_batch_job():
            # The one case where the printed tunnel would not work: a tunnel
            # from a laptop lands on the login node, and from there the
            # compute node's own loopback is a different machine's loopback.
            # There is no command to give that fixes it, so say the one thing
            # that does rather than offering a tunnel that cannot land.
            return [
                f"listening on 127.0.0.1:{port} — this compute node only, and "
                f"nothing outside {node} can reach that",
                f"  you are inside a batch job, so a tunnel from your machine "
                f"lands on {submit_host()} and stops there.",
                "  restart with --host 0.0.0.0 to be reachable, and gmpas "
                "will print the tunnel command for it.",
            ]
        return [
            f"listening on 127.0.0.1:{port} — this machine only",
            f"  on this machine:  http://127.0.0.1:{port}{q}",
            "  from another machine, forward the port first — run this THERE:",
            f"      ssh -N -L {port}:localhost:{port} {user}@{target}",
            f"    then open       http://localhost:{port}{q}",
            "  (an HPC compute node is different: a tunnel lands on the login"
            " node and will not reach here, so restart with --host 0.0.0.0)",
        ]

    if in_batch_job():
        # a compute node: reachable only through whoever queued the job
        return [
            f"listening on {host}:{port} — reachable as {node}:{port}",
            "  from your own machine, run this THERE:",
            f"      ssh -N -L {port}:{node}:{port} {user}@{submit_host()}",
            f"    then open       http://localhost:{port}{q}",
        ]

    if host not in ("0.0.0.0", "::", ""):
        # one address (a tailnet's, a LAN's): nothing listens on localhost,
        # so a tunnel has to land on that address -- and anyone who can
        # reach it needs no tunnel at all
        shown = f"[{host}]" if ":" in host else host
        return [
            f"listening on {host}:{port} — this address only",
            f"  open             http://{shown}:{port}{q}",
            "  from a machine that cannot reach it, run this THERE:",
            f"      ssh -N -L {port}:{shown}:{port} {user}@{target}",
            f"    then open       http://localhost:{port}{q}",
        ]

    return [
        f"listening on {host}:{port} — reachable as {target}:{port}",
        "  from your own machine, run this THERE:",
        f"      ssh -N -L {port}:localhost:{port} {user}@{target}",
        f"    then open       http://localhost:{port}{q}",
    ]


def can_open_browser() -> tuple[bool, str]:
    """Whether opening a browser here is likely to work, and why not if not.

    `$BROWSER` wins outright: it is the hook VS Code sets in its integrated
    terminal to route a URL back to the real browser at the other end of its
    connection, which is the entire reason `gmpas view` pops a tab there and
    not from a plain SSH session. Anyone can set it by hand to get the same.
    """
    if os.environ.get("BROWSER"):
        return True, ""
    if sys.platform == "darwin" or sys.platform.startswith("win"):
        return True, ""                       # `open` / `start` always exist
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return True, ""
    return False, "no DISPLAY, no WAYLAND_DISPLAY and no $BROWSER"


#: browsers that render *into the terminal*. Launching one would seize the
#: very TTY the server is logging to, so they are never an acceptable answer
#: here however far down `webbrowser`'s list they sit.
CONSOLE_BROWSERS = frozenset(
    {"www-browser", "links", "elinks", "lynx", "w3m"}
)


def _console_browser(controller) -> bool:
    """Whether launching this would take over the terminal rather than open a window.

    A delegator counts as one when nothing graphical is running: it will pass
    the URL to the system default, and on a node with no display the system
    default is a text browser. That is the case `CONSOLE_BROWSERS` alone
    cannot see, because the name gmpas is handed is `xdg-open`.
    """
    name = getattr(controller, "name", "") or ""
    if not name:                              # MacOSX / WindowsDefault: GUI
        return False
    exe = os.path.basename(name.split()[0])
    if exe in CONSOLE_BROWSERS:
        return True
    headless = not (os.environ.get("DISPLAY") or
                    os.environ.get("WAYLAND_DISPLAY"))
    return exe in DELEGATING_BROWSERS and headless


#: openers that do not render anything themselves but hand the URL to
#: whatever the system considers the default. On a desktop that is a GUI
#: browser; on a headless node it resolves to w3m or elinks, which is how a
#: text browser ends up seizing the terminal even though `CONSOLE_BROWSERS`
#: names every one of them -- the name gmpas sees is the delegator's.
DELEGATING_BROWSERS = frozenset({"xdg-open", "gio", "gvfs-open",
                                 "x-www-browser", "sensible-browser"})


def open_in_browser(url: str, delay: float = 0.5) -> threading.Timer | None:
    """Open `url`, or say plainly why it could not -- but never in silence.

    Only ever called when asked for (`gmpas view --browser`). It used to be
    the default, which is backwards for a tool whose main home is an HPC
    login or compute node: there the best case is a browser that cannot open,
    and the realistic case is that `webbrowser` resolves a *delegating*
    opener like `xdg-open`, which then launches elinks or w3m straight into
    the terminal running the server. What that renders is the viewer's
    JavaScript shell with no JavaScript -- an unusable page, on top of the
    log the user was reading. The URL and the tunnel command printed above
    are what is actually wanted there, and they are printed either way.

    `webbrowser.open` returns False when it cannot launch anything and raises
    on some platforms; both results used to be dropped inside a Timer thread,
    so "your browser is opening" and "nothing will ever happen" printed the
    same thing. On a compute node or over a bare SSH session that reads as the
    viewer being broken, when in fact the server is up and only needs the URL
    to be opened by hand -- which is what the tunnel instructions above cover.

    Deliberately resolves ONE controller and uses it, rather than calling
    `webbrowser.open`, which walks its whole list until something works. That
    list ends in terminal browsers, so a `$BROWSER` pointing at anything
    broken does not fail -- it cascades into elinks and takes the terminal
    with it. Better to try the browser the environment actually nominates and
    report honestly when that one does not work.

    Returns the timer doing the work, so a caller that needs to know the
    attempt finished (a test, mainly) can join it; `serve` does not care.
    """
    ok, why = can_open_browser()
    if not ok:
        print(f"gmpas: --browser asked for, but not opening a browser -- {why}.\n"
              f"       open {url} yourself (see the tunnel note above if this "
              f"is a remote node).", file=sys.stderr)
        return None

    def _say(reason: str) -> None:
        print(f"gmpas: could not open a browser ({reason}) -- open {url} "
              f"yourself. The server is up either way.", file=sys.stderr)

    def _try() -> None:
        try:
            controller = webbrowser.get()
        except Exception as exc:              # nothing registered at all
            return _say(f"{type(exc).__name__}: {exc}")
        if _console_browser(controller):
            return _say(f"only a terminal browser ({controller.name}) is "
                        f"available, which would take over this terminal")
        try:
            if not controller.open(url):
                _say("the browser did not start")
        except Exception as exc:              # a broken $BROWSER, a dead DISPLAY
            _say(f"{type(exc).__name__}: {exc}")

    # still deferred: the socket is listening already, but a browser racing the
    # first request adds nothing, and this keeps the banner above unbroken
    timer = threading.Timer(delay, _try)
    timer.start()
    return timer


def new_token() -> str:
    """An access token for one server: what the printed address carries."""
    return secrets.token_urlsafe(24)


def bind(handler, port: int, host: str = "127.0.0.1",
         attempts: int = PORT_ATTEMPTS,
         strict: bool = False, token: str | None = None) -> ThreadingHTTPServer:
    """Bind to `port`, or -- unless `strict` -- the next free one after it.

    `strict` matters for tunnelling. Somebody who passed an explicit port did
    so because an SSH tunnel is already pointing at it, and quietly listening
    somewhere else leaves them staring at a browser that will never load. So
    an explicit port fails loudly, and only the default wanders.
    """
    server = _bind(handler, port, host, attempts, strict)
    # every request must then carry it (PageHandler._token_ok): another user
    # on a shared login node can reach 127.0.0.1 too
    server.gmpas_token = token
    return server


def _bind(handler, port, host, attempts, strict) -> ThreadingHTTPServer:
    last = None
    for candidate in range(port, port + (1 if strict else attempts)):
        try:
            return _Server((host, candidate), handler)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
            last = exc
    if strict:
        raise OSError(
            last.errno,
            f"cannot bind {host}:{port} — {last.strerror}. "
            f"Pick a free port, or drop --port to let one be chosen."
        )
    return _Server((host, 0), handler)                  # 0 = any free port


def serve(data_path, mesh_path="", port=8765, nx=1200, ny=700, open_browser=False,
          host="127.0.0.1", strict_port=False, token=True):
    """Start the viewer and block until interrupted.

    `host` defaults to loopback, which is right on a laptop and wrong on a
    compute node: an SSH tunnel from your machine lands on the *login* node,
    so a viewer listening only on the compute node's loopback is unreachable.
    Pass host="0.0.0.0" there, exactly as one does for Jupyter.

    `open_browser` is off by default: see `open_in_browser` for why launching
    one unasked is the wrong default where gmpas actually runs.

    `token`: True (the default) makes a random access token that every
    request must carry -- the printed address does -- since other users of a
    shared node reach 127.0.0.1 too; a string uses that one; False, none.
    """
    viewer = Viewer(data_path, mesh_path, nx=nx, ny=ny)
    token = new_token() if token is True else (token or None)
    server = bind(_handler(viewer), port, host=host, strict=strict_port, token=token)
    port = server.server_address[1]

    cells = viewer.mesh.n_cells
    kind = "regional" if not viewer.mesh.is_global else "global"
    print(f"{cells:,} cells, {kind} — {len(viewer.series)} steps across "
          f"{viewer.series.n_files} file(s), "
          f"{len(viewer.plottable_cell_vars())} plottable fields")

    for line in reach_lines(host, port, token):
        print(line)
    print("ctrl-c to stop")
    # see the note in dashboard.serve: a redirected log stayed empty otherwise
    sys.stdout.flush()

    if open_browser:
        open_in_browser(f"http://127.0.0.1:{port}" + (f"/?token={token}" if token else ""))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
        viewer.series.close()


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>gmpas view</title>
<script>try{const t=localStorage.getItem("gmpas-theme");
  if(t==="light"||t==="dark") document.documentElement.dataset.theme=t;}catch(e){}</script>
<link rel="icon" href="data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20112%20112%22%20width%3D%22112%22%20height%3D%22112%22%20role%3D%22img%22%20aria-label%3D%22gmpas%22%3E%3CclipPath%20id%3D%22m565649%22%3E%3Cpath%20d%3D%22M105.28%2C56.00%20L80.64%2C98.68%20L31.36%2C98.68%20L6.72%2C56.00%20L31.36%2C13.32%20L80.64%2C13.32%20Z%22%2F%3E%3C%2FclipPath%3E%3Cg%20clip-path%3D%22url%28%23m565649%29%22%3E%3Cpath%20d%3D%22M43.14%2C37.44%20L33.50%2C54.14%20L14.22%2C54.14%20L4.58%2C37.44%20L14.22%2C20.74%20L33.50%2C20.74%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3Cpath%20d%3D%22M43.14%2C74.56%20L33.50%2C91.26%20L14.22%2C91.26%20L4.58%2C74.56%20L14.22%2C57.86%20L33.50%2C57.86%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3Cpath%20d%3D%22M75.28%2C18.89%20L65.64%2C35.59%20L46.36%2C35.59%20L36.72%2C18.89%20L46.36%2C2.19%20L65.64%2C2.19%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3Cpath%20d%3D%22M75.28%2C56.00%20L65.64%2C72.70%20L46.36%2C72.70%20L36.72%2C56.00%20L46.36%2C39.30%20L65.64%2C39.30%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%221.00%22%2F%3E%3Cpath%20d%3D%22M75.28%2C93.11%20L65.64%2C109.81%20L46.36%2C109.81%20L36.72%2C93.11%20L46.36%2C76.41%20L65.64%2C76.41%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3Cpath%20d%3D%22M107.42%2C37.44%20L97.78%2C54.14%20L78.50%2C54.14%20L68.86%2C37.44%20L78.50%2C20.74%20L97.78%2C20.74%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3Cpath%20d%3D%22M107.42%2C74.56%20L97.78%2C91.26%20L78.50%2C91.26%20L68.86%2C74.56%20L78.50%2C57.86%20L97.78%2C57.86%20Z%22%20fill%3D%22%234a90d9%22%20opacity%3D%220.53%22%2F%3E%3C%2Fg%3E%3Cpath%20d%3D%22M105.28%2C56.00%20L80.64%2C98.68%20L31.36%2C98.68%20L6.72%2C56.00%20L31.36%2C13.32%20L80.64%2C13.32%20Z%22%20fill%3D%22none%22%20stroke%3D%22%234a90d9%22%20stroke-width%3D%224.2%22%2F%3E%3C%2Fsvg%3E">
<style>
/* --brand is the logo blue, for light backgrounds. --accent is the same
   blue lifted for this dark one: the brand blue itself has a contrast
   ratio of 3.28 against the page and looks muddy, where this is 5.32.
   Text sitting *on* the accent is near-black (5.64), not white (3.34). */
:root{--bg:#16181c;--panel:#1e2127;--line:#2c313a;--fg:#e6e8ec;--dim:#9aa3b0;
      --brand:#2b6cb0;--accent:#4a90d9;--on-accent:#08121c;--field:#14161a;
      --hover:#252932;--bad:#e88;
      color-scheme:dark}       /* native parts -- pickers, spinners, scrollbars -- dark too */
/* The light theme: the brand blue itself is the accent here (5.6 against
   white), with white text on it. Chosen by the system until the page's own
   switch is used, which is remembered in this browser. The map's own marks
   -- graticule, scale bar, point marker -- are white with a dark edge and
   read on either theme, so they are left as they are. */
:root[data-theme="light"]{--bg:#f4f5f7;--panel:#ffffff;--line:#d5d9e0;--fg:#1c1f24;
      --dim:#59616e;--accent:#2b6cb0;--on-accent:#ffffff;--field:#ffffff;
      --hover:#e8ecf1;--bad:#c0392b;color-scheme:light}
@media (prefers-color-scheme: light){
  :root:not([data-theme="dark"]){--bg:#f4f5f7;--panel:#ffffff;--line:#d5d9e0;
      --fg:#1c1f24;--dim:#59616e;--accent:#2b6cb0;--on-accent:#ffffff;--field:#ffffff;
      --hover:#e8ecf1;--bad:#c0392b;color-scheme:light}}
.logo [fill="#e6e8ec"]{fill:var(--fg)}   /* the wordmark's letters follow the theme */
*{box-sizing:border-box}
body{margin:0;font:13px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
     background:var(--bg);color:var(--fg);display:flex;height:100vh;overflow:hidden}
#side{width:250px;flex:none;background:var(--panel);border-right:1px solid var(--line);
      display:flex;flex-direction:column;overflow:hidden}
#side h1{font-size:13px;font-weight:500;margin:0;padding:12px 14px;border-bottom:1px solid var(--line)}
/* The wordmark is generated: docs/logo/make_logo.py writes it, and it is
   inlined here so the page stays one self-contained file with no extra
   request -- which is also what lets the static demo serve it. */
#side h1 .logo{display:block;height:22px;width:auto;margin-bottom:9px}
#side h1 small{display:block;color:var(--dim);font-weight:400;margin-top:2px}
.sec{padding:10px 14px;border-bottom:1px solid var(--line);flex:none}
.sec label{display:block;color:var(--dim);font-size:11px;letter-spacing:.04em;
           text-transform:uppercase;margin-bottom:6px}
/* every field, not only type=text: number inputs, the JSON box, and inputs the
   page creates without a type attribute were all left browser-white */
select,textarea,input:not([type=range]):not([type=checkbox]):not([type=color]){
  width:100%;background:var(--field);color:var(--fg);
  border:1px solid var(--line);border-radius:4px;padding:5px 6px;font:inherit}
input[type=color]{background:var(--field);border:1px solid var(--line);border-radius:4px}
input[type=range]{width:100%;accent-color:var(--accent)}
#vars{flex:1;overflow-y:auto;padding:6px 0;min-height:60px}
#vars div{padding:4px 14px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#vars div:hover{background:var(--hover)}
#vars div.on{background:var(--accent);color:var(--on-accent)}
#vars div.static{color:var(--dim);font-style:italic}
#main{flex:1;display:flex;flex-direction:column;min-width:0}
#right{width:220px;flex:none;background:var(--panel);border-left:1px solid var(--line);
       overflow-y:auto}
#right h1{font-size:13px;font-weight:500;margin:0;padding:12px 14px;
          border-bottom:1px solid var(--line)}
#right .row{display:flex;gap:6px}
#right .kv{display:flex;justify-content:space-between;color:var(--dim);font-size:11px;
           margin-bottom:4px}
#right .kv b{color:var(--fg);font-weight:500;font-variant-numeric:tabular-nums}
.hint{color:var(--dim);font-size:11px;margin-top:6px;line-height:1.45;
      font-variant-numeric:tabular-nums;word-break:break-word}
#top{padding:8px 14px;border-bottom:1px solid var(--line);display:flex;gap:14px;
     align-items:center;color:var(--dim);flex-wrap:wrap}
#top b{color:var(--fg);font-weight:500;white-space:nowrap}
#tlab{font-variant-numeric:tabular-nums}
#stage{flex:1;display:flex;align-items:center;justify-content:center;position:relative;
       padding:12px;min-height:0;overflow:hidden}
#frame{display:grid;grid-template-columns:auto auto;grid-template-rows:auto auto}
#plotimg{display:none;max-width:100%;max-height:100%;background:#fff;border-radius:4px}
/* a plot kind chosen but not drawn yet -- a Hovmöller waiting for "compute",
   a section for its path -- has no image: show nothing, not a broken one */
#plotimg:not([src]),#plotimg[src=""]{visibility:hidden}
/* over a figure the message sits in the top corner: centred it covered the
   title, and at the bottom the x axis */
#stage.plotting #msg{top:6px;left:auto;right:10px;transform:none}
/* layers: a stack editor in a wider right panel */
body.layering #right{width:330px}
/* a narrow window gives the map the room: the side panels narrow first,
   rather than squeezing the map to a strip between two fixed columns */
@media (max-width:1180px){
  #side{width:190px} #right{width:190px} body.layering #right{width:260px}
  #top{gap:8px;padding:6px 10px}
}
@media (max-width:960px){
  #side{width:150px} #right{width:165px} body.layering #right{width:220px}
}
body.layering #cmapsec,body.layering #rangesec,body.layering #coloursec{display:none}
#lyList{margin-top:8px;border:1px solid var(--line);border-radius:4px}
.lyrow{display:flex;align-items:center;gap:5px;padding:5px 6px;
       border-bottom:1px solid var(--line);font-size:12px;cursor:pointer;user-select:none}
.lyrow:last-child{border-bottom:none}
.lyrow.sel{background:color-mix(in srgb,var(--accent) 22%,transparent)}
.lyrow.off .lyname{opacity:.45;text-decoration:line-through}
.lyrow.drop{box-shadow:inset 0 2px 0 var(--accent)}
.lyrow input[type=checkbox]{width:auto;margin:0}
.lyname{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.lyrow button{padding:1px 5px;font-size:11px;min-width:0}
.lygroup{color:var(--dim);font-size:10px;text-transform:uppercase}
#lyEdit{margin-top:10px}
#lyEdit .f,#lyFigForm .f,#colourForm .f{display:grid;grid-template-columns:78px 1fr;
       gap:4px 6px;align-items:center;margin-bottom:4px;font-size:11px;color:var(--dim)}
#colourForm .f input,#colourForm .f select{width:100%;box-sizing:border-box;font-size:11px;
       padding:2px 4px}
#colourForm .f .pair{display:flex;gap:4px}
#colourForm .f input[type=color]{width:26px;padding:0;flex:none}
#lyEdit .f input,#lyEdit .f select,#lyFigForm .f input,#lyFigForm .f select{
       width:100%;box-sizing:border-box;font-size:11px;padding:2px 4px}
#lyEdit .f .pair{display:flex;gap:4px}
#lyEdit .f input[type=color]{width:26px;padding:0;flex:none}
/* the right panel's sections fold to their heading, as the script box does */
#right .sec>label.fold{cursor:pointer;user-select:none}
#right .sec>label.fold::before{content:"\u25be";display:inline-block;width:12px}
#right .sec.min>label.fold::before{content:"\u25b8"}
#right .sec.min>label.fold{margin-bottom:0}
#right .sec.min>:not(label.fold){display:none!important}
#scriptsec summary{cursor:pointer;color:var(--dim);font-size:11px;
                   text-transform:uppercase;letter-spacing:.06em}
#scriptBox{width:100%;box-sizing:border-box;height:150px;font:11px monospace;
           margin-top:6px;resize:vertical;white-space:pre}
#scriptsec .row{display:flex;gap:6px}
#scripthint.bad{color:var(--bad)}
#vmin.bad,#vmax.bad{outline:1px solid var(--bad)}
/*gmpas:addon-css*/
#lyJsonBox{width:100%;box-sizing:border-box;height:180px;font:11px monospace;margin-top:6px}
#lyFig summary{cursor:pointer;color:var(--dim);font-size:11px;margin-top:8px}
#hovmark{position:absolute;height:0;border-top:2px dashed #111;pointer-events:none;
         display:none;box-shadow:0 1px 0 #fffc}
/* a field reduced over time being read: how far, across the top of the map */
#reducebar{position:absolute;left:0;top:0;height:4px;width:0;background:var(--accent);
           z-index:5;display:none;transition:width .3s}
/* number inputs carry a wide intrinsic size; two to a row must share 220px */
#hovbox .row>input,#hovbox .row>select{min-width:0;width:0;flex:1}
#hovbox .kv{flex-wrap:wrap;gap:2px 8px}
#latax{position:relative;width:52px}
#lonax{position:relative;height:18px}
#corner{width:52px;height:18px}
#latax span,#lonax span{position:absolute;color:var(--dim);font-size:11px;
  font-variant-numeric:tabular-nums;white-space:nowrap}
#latax span{right:6px;transform:translateY(-50%)}
#lonax span{top:2px;transform:translateX(-50%)}
#grat{position:absolute;inset:0;pointer-events:none}
#grat i{position:absolute;background:#fff;opacity:.28}
#grat i.v{top:0;bottom:0;width:1px}
#grat i.h{left:0;right:0;height:1px}
#wrap{position:relative;line-height:0;box-shadow:0 0 0 1px var(--line);overflow:hidden;
      cursor:grab}
#wrap.drag{cursor:grabbing}
/* -webkit-user-drag as well as the draggable attribute: without both, a drag
   begun on the map becomes the browser's own image drag, which fires
   pointercancel mid-gesture and leaves the pan half-finished. */
#wrap img{display:block;width:100%;height:100%;transform-origin:0 0;will-change:transform;
          -webkit-user-drag:none;user-select:none}
#over{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#scale{position:absolute;left:14px;bottom:14px;color:#fff;font-size:11px;
       text-shadow:0 0 3px #000,0 0 6px #000;pointer-events:none;
       background:#000a;padding:3px 6px 4px;border-radius:3px}
#scalebar{height:5px;border:1px solid #fff;border-top:none;box-shadow:0 0 3px #000;
          margin-top:2px}
#scaletext{display:block;font-variant-numeric:tabular-nums}
/* the point panel: ncview's popup, kept inside the page */
#point{position:absolute;display:none;z-index:6;width:330px;background:var(--panel);
       border:1px solid var(--line);border-radius:6px;box-shadow:0 6px 24px #0008;
       font-size:12px;color:var(--fg)}
#pthead{display:flex;align-items:center;gap:6px;padding:5px 8px;cursor:move;
        border-bottom:1px solid var(--line);user-select:none}
#pttitle{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--dim)}
#ptclose{background:none;border:none;color:var(--dim);cursor:pointer;padding:0 4px;
         font-size:14px;line-height:1}
#ptclose:hover{color:var(--fg)}
#ptbody{padding:8px}
#ptnow{font-variant-numeric:tabular-nums;margin-bottom:6px}
#ptnow b{color:var(--fg);font-size:14px}
#ptnow .at{color:var(--dim);font-size:11px}
#ptchart .ln.coarse{stroke-dasharray:4 3;opacity:.75}
#ptchart{width:100%;height:150px;display:none}
#ptchart .ax{stroke:var(--line);stroke-width:1}
#ptchart .ln{fill:none;stroke:var(--accent);stroke-width:1.5}
#ptchart .lev{fill:var(--fg);stroke:none;opacity:.8}
#ptchart .now{stroke:var(--fg);stroke-width:1;opacity:.5;stroke-dasharray:3 3}
#ptchart .hit{stroke:none;fill:transparent}
#ptchart .pt{fill:var(--accent);stroke:none}
#ptchart text{fill:var(--dim);font-size:9px}
#ptfoot{display:flex;gap:6px;align-items:center;margin-top:6px}
#ptfoot .hint{flex:1;margin:0}
#ptmark{position:absolute;pointer-events:none;display:none;z-index:4}
#ptmark i{position:absolute;background:#fff;box-shadow:0 0 2px #000}
#keyhelp{position:fixed;inset:0;display:none;align-items:center;justify-content:center;
  background:#0008;z-index:20}
#keyhelp.on{display:flex}
#keyhelp div{background:var(--panel);border:1px solid var(--line);border-radius:6px;
  padding:14px 18px;font-size:12px;line-height:1.7}
#keyhelp kbd{display:inline-block;min-width:22px;padding:0 5px;margin-right:8px;text-align:center;
  border:1px solid var(--line);border-radius:3px;background:var(--bg);font:11px monospace}
#msg{position:absolute;top:14px;left:50%;transform:translateX(-50%);background:#000a;
     padding:4px 10px;border-radius:4px;color:#c9ced6;opacity:0;transition:opacity .2s;
     pointer-events:none}
#bar{padding:8px 14px;border-top:1px solid var(--line)}
#ramp{height:14px;border-radius:2px;border:1px solid var(--line)}
/* lat/lon colour options: a row with out-of-range triangles either side */
.cbrow{display:flex;align-items:center}
.cbrow #ramp{flex:1}
#cbunder,#cbover{display:none;width:12px;height:16px;flex:none}
#ramp{position:relative}
#ramp .mark{position:absolute;top:-3px;bottom:-3px;width:2px;margin-left:-1px;
            background:var(--fg);box-shadow:0 0 0 1px #000a}
#cbdata{color:var(--dim);font-size:11px;margin-top:2px;font-variant-numeric:tabular-nums}
#cbunder{clip-path:polygon(100% 0,100% 100%,0 50%)}
#cbover{clip-path:polygon(0 0,100% 50%,0 100%)}
#ticks{display:flex;justify-content:space-between;margin-top:3px;color:var(--dim);
       font-size:11px;font-variant-numeric:tabular-nums}
#ticks.edges{display:block;position:relative;height:1.3em}
#ticks.edges span{position:absolute;white-space:nowrap}
#cblabel{color:var(--dim);font-size:11px;margin-bottom:4px}
button{background:var(--hover);color:var(--fg);border:1px solid var(--line);border-radius:4px;
       padding:5px 9px;font:inherit;cursor:pointer}
button:hover{border-color:var(--accent)}
button:disabled{opacity:.5;cursor:default;border-color:var(--line)}
button.on{background:var(--accent);color:var(--on-accent);border-color:var(--accent)}
#animstate{font-variant-numeric:tabular-nums}
#fps{width:80px}
.animrow{display:flex;align-items:center;gap:6px;padding:4px 0;
         border-bottom:1px solid var(--line)}
.animrow:last-child{border-bottom:none}
.animrow.on{color:var(--accent)}
.pin{color:var(--dim);font-size:11px}
.animrow-name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:12px}
.animrow-status{color:var(--dim);font-size:11px;font-variant-numeric:tabular-nums}
.animrow-play,.animrow-clear{background:none;border:none;padding:2px 4px;
                              color:var(--fg);cursor:pointer;font-size:12px}
.animrow-play:hover,.animrow-clear:hover{color:var(--accent)}
</style></head><body>
<div id="side">
  <h1><svg class="logo" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 528 180" width="528" role="img" aria-label="gmpas"><clipPath id="m669052"><path d="M118.00,90.00 L92.00,135.03 L40.00,135.03 L14.00,90.00 L40.00,44.97 L92.00,44.97 Z"/></clipPath><g clip-path="url(#m669052)"><path d="M52.43,70.42 L42.26,88.04 L21.91,88.04 L11.74,70.42 L21.91,52.80 L42.26,52.80 Z" fill="#4a90d9" opacity="0.53"/><path d="M52.43,109.58 L42.26,127.20 L21.91,127.20 L11.74,109.58 L21.91,91.96 L42.26,91.96 Z" fill="#4a90d9" opacity="0.53"/><path d="M86.35,50.84 L76.17,68.46 L55.83,68.46 L45.65,50.84 L55.83,33.22 L76.17,33.22 Z" fill="#4a90d9" opacity="0.53"/><path d="M86.35,90.00 L76.17,107.62 L55.83,107.62 L45.65,90.00 L55.83,72.38 L76.17,72.38 Z" fill="#4a90d9" opacity="1.00"/><path d="M86.35,129.16 L76.17,146.78 L55.83,146.78 L45.65,129.16 L55.83,111.54 L76.17,111.54 Z" fill="#4a90d9" opacity="0.53"/><path d="M120.26,70.42 L110.09,88.04 L89.74,88.04 L79.57,70.42 L89.74,52.80 L110.09,52.80 Z" fill="#4a90d9" opacity="0.53"/><path d="M120.26,109.58 L110.09,127.20 L89.74,127.20 L79.57,109.58 L89.74,91.96 L110.09,91.96 Z" fill="#4a90d9" opacity="0.53"/></g><path d="M118.00,90.00 L92.00,135.03 L40.00,135.03 L14.00,90.00 L40.00,44.97 L92.00,44.97 Z" fill="none" stroke="#4a90d9" stroke-width="4.4"/><g transform="translate(144.0,126.0)"><path d="M45.6,-9.3 Q42.0,-4.5 37.6,-2.2 Q33.3,-0.0 27.6,-0.0 Q17.6,-0.0 11.0,-7.9 Q4.5,-15.8 4.5,-28.0 Q4.5,-40.2 11.0,-48.1 Q17.6,-55.9 27.6,-55.9 Q33.3,-55.9 37.6,-53.7 Q42.0,-51.4 45.6,-46.6 L45.6,-54.7 L63.2,-54.7 L63.2,-5.5 Q63.2,7.7 54.9,14.6 Q46.5,21.6 30.7,21.6 Q25.6,21.6 20.8,20.8 Q16.0,20.0 11.2,18.4 L11.2,4.8 Q15.8,7.4 20.2,8.7 Q24.6,10.0 29.0,10.0 Q37.6,10.0 41.6,6.2 Q45.6,2.5 45.6,-5.5 L45.6,-9.3 Z M34.1,-43.3 Q28.7,-43.3 25.6,-39.3 Q22.6,-35.3 22.6,-28.0 Q22.6,-20.5 25.5,-16.6 Q28.5,-12.7 34.1,-12.7 Q39.5,-12.7 42.6,-16.7 Q45.6,-20.7 45.6,-28.0 Q45.6,-35.3 42.6,-39.3 Q39.5,-43.3 34.1,-43.3 Z M130.7,-45.6 Q134.0,-50.7 138.5,-53.3 Q143.1,-56.0 148.6,-56.0 Q158.0,-56.0 162.9,-50.2 Q167.9,-44.4 167.9,-33.3 L167.9,-0.0 L150.3,-0.0 L150.3,-28.5 Q150.3,-29.2 150.4,-29.8 Q150.4,-30.5 150.4,-31.8 Q150.4,-37.6 148.7,-40.2 Q147.0,-42.8 143.2,-42.8 Q138.2,-42.8 135.5,-38.7 Q132.8,-34.6 132.7,-26.9 L132.7,-0.0 L115.1,-0.0 L115.1,-28.5 Q115.1,-37.6 113.5,-40.2 Q112.0,-42.8 108.0,-42.8 Q102.9,-42.8 100.2,-38.7 Q97.5,-34.6 97.5,-26.9 L97.5,-0.0 L79.9,-0.0 L79.9,-54.7 L97.5,-54.7 L97.5,-46.7 Q100.7,-51.3 104.9,-53.7 Q109.0,-56.0 114.1,-56.0 Q119.7,-56.0 124.1,-53.3 Q128.4,-50.5 130.7,-45.6 Z M201.7,-7.9 L201.7,20.8 L184.2,20.8 L184.2,-54.7 L201.7,-54.7 L201.7,-46.7 Q205.3,-51.5 209.7,-53.7 Q214.1,-56.0 219.8,-56.0 Q229.9,-56.0 236.4,-48.0 Q242.9,-39.9 242.9,-27.3 Q242.9,-14.7 236.4,-6.6 Q229.9,1.4 219.8,1.4 Q214.1,1.4 209.7,-0.8 Q205.3,-3.1 201.7,-7.9 Z M213.3,-43.3 Q207.7,-43.3 204.7,-39.2 Q201.7,-35.1 201.7,-27.3 Q201.7,-19.5 204.7,-15.4 Q207.7,-11.3 213.3,-11.3 Q218.9,-11.3 221.8,-15.4 Q224.8,-19.5 224.8,-27.3 Q224.8,-35.1 221.8,-39.2 Q218.9,-43.3 213.3,-43.3 Z M280.3,-24.6 Q274.8,-24.6 272.0,-22.8 Q269.3,-20.9 269.3,-17.3 Q269.3,-14.0 271.5,-12.1 Q273.7,-10.2 277.7,-10.2 Q282.6,-10.2 286.0,-13.7 Q289.4,-17.3 289.4,-22.6 L289.4,-24.6 L280.3,-24.6 Z M307.0,-31.2 L307.0,-0.0 L289.4,-0.0 L289.4,-8.1 Q285.8,-3.1 281.4,-0.8 Q277.0,1.4 270.8,1.4 Q262.2,1.4 257.0,-3.5 Q251.7,-8.5 251.7,-16.4 Q251.7,-26.0 258.3,-30.5 Q264.9,-35.0 279.0,-35.0 L289.4,-35.0 L289.4,-36.4 Q289.4,-40.5 286.1,-42.5 Q282.8,-44.4 275.9,-44.4 Q270.3,-44.4 265.4,-43.3 Q260.6,-42.1 256.4,-39.9 L256.4,-53.2 Q262.1,-54.6 267.7,-55.3 Q273.4,-56.0 279.0,-56.0 Q293.8,-56.0 300.4,-50.2 Q307.0,-44.3 307.0,-31.2 Z M366.0,-53.0 L366.0,-39.7 Q360.4,-42.0 355.1,-43.2 Q349.9,-44.4 345.3,-44.4 Q340.3,-44.4 337.9,-43.1 Q335.5,-41.9 335.5,-39.3 Q335.5,-37.2 337.3,-36.1 Q339.1,-35.0 343.8,-34.4 L346.9,-34.0 Q360.4,-32.3 365.0,-28.4 Q369.6,-24.5 369.6,-16.1 Q369.6,-7.4 363.2,-3.0 Q356.7,1.4 344.0,1.4 Q338.5,1.4 332.7,0.6 Q327.0,-0.3 320.8,-2.0 L320.8,-15.3 Q326.1,-12.8 331.6,-11.5 Q337.1,-10.2 342.7,-10.2 Q347.9,-10.2 350.4,-11.6 Q353.0,-13.0 353.0,-15.8 Q353.0,-18.2 351.2,-19.3 Q349.5,-20.5 344.1,-21.1 L341.1,-21.5 Q329.4,-23.0 324.7,-26.9 Q320.0,-30.9 320.0,-38.9 Q320.0,-47.6 326.0,-51.8 Q331.9,-56.0 344.2,-56.0 Q349.1,-56.0 354.4,-55.3 Q359.7,-54.5 366.0,-53.0 Z" fill="#e6e8ec"/></g></svg><span id="title">loading…</span><small id="sub"></small></h1>
  <div class="sec"><label style="margin:0"><input type="checkbox" id="showstatic"
    style="width:auto;vertical-align:-1px"> show mesh &amp; static arrays</label></div>
  <div id="vars"></div>
  <div class="sec">
    <label>derive</label>
    <div style="display:flex;gap:6px">
      <input type="text" id="deriveExpr" aria-label="derived field expression" placeholder="a - b, q * 1000, hypot(a,b), diff(a)">
      <button id="deriveBtn">show</button>
    </div>
  </div>
  <details class="sec" id="scriptsec" style="display:none"><summary>script</summary>
    <textarea id="scriptBox" aria-label="script" spellcheck="false"
      placeholder="var = t2m&#10;time = 0&#10;levels = (0,30,2)&#10;proj = Mercator"></textarea>
    <div class="row" style="margin-top:6px"><button id="scriptApply" style="flex:1">apply</button>
      <button id="scriptFrom" title="write this view as a script">from view</button>
      <button id="scriptCopy">copy</button></div>
    <div class="hint" id="scripthint">one <i>key = value</i> per line; # starts a
      comment. Only what is named changes.</div>
  </details>
</div>
<div id="keyhelp"><div><b>keys</b><br>
  <kbd>\u2190</kbd><kbd>\u2192</kbd>previous / next time step<br>
  <kbd>Home</kbd><kbd>End</kbd>first / last time step<br>
  <kbd>\u2191</kbd><kbd>\u2193</kbd>level up / down<br>
  <kbd>[</kbd><kbd>]</kbd>previous / next variable<br>
  <kbd>space</kbd>play / pause<br>
  <kbd>+</kbd><kbd>-</kbd>zoom in / out<br>
  <kbd>r</kbd>reset view<br>
  <kbd>?</kbd><kbd>Esc</kbd>this help</div></div>
<div id="main">
  <div id="top">
    <span>time <b id="tlab">–</b></span><input type="range" id="time" aria-label="time step" min="0" max="0" style="width:150px">
    <span><span id="lname">level</span> <b id="llab">0</b></span><input type="range" id="level" aria-label="level" min="0" max="0" style="width:110px"><span id="lpin" class="pin"></span>
    <span id="kindbox" style="display:none">plot
      <select id="kind" style="width:auto"></select></span>
    <span>zoom</span><input type="range" id="zoom" aria-label="zoom" min="0" max="800" value="0" style="width:110px">
    <label style="white-space:nowrap"><input type="checkbox" id="grid" checked
      style="vertical-align:-1px"> grid</label>
    <button id="home">reset view</button>
    <button id="theme" title="light or dark page">light</button>
    <button id="anim">▶ play</button>
    <span id="animstate"></span>
    <span id="keyhint" class="pin" title="press ? for every key">keys: \u2190\u2192 time \u00b7 \u2191\u2193 level \u00b7 space play \u00b7 ?</span>
  </div>
  <div id="stage">
    <div id="reducebar" role="progressbar" aria-label="reading steps"></div>
    <img id="plotimg" alt="the plot"><div id="hovmark"></div>
    <div id="frame">
      <div id="latax"></div>
      <div id="wrap">
        <img id="data" draggable="false" alt="the field on the map"><img id="over" draggable="false" alt="">
        <div id="grat"></div>
        <div id="ptmark"><i></i><i></i></div>
        <div id="scale"><span id="scaletext"></span><div id="scalebar"></div></div>
      </div>
      <div id="corner"></div>
      <div id="lonax"></div>
    </div>
    <div id="point">
      <div id="pthead"><span id="pttitle"></span>
        <button id="ptclose" title="close">\u00d7</button></div>
      <div id="ptbody">
        <div id="ptnow"></div>
        <div class="row"><button id="ptgo" style="flex:1">time series</button>
          <button id="ptprof" style="flex:1"
            title="this point on every level">profile</button></div>
        <svg id="ptchart" preserveAspectRatio="none"></svg>
        <div id="ptfoot">
          <div class="hint" id="pthint">the value here, through the run</div>
          <button id="ptstop" style="display:none" title="stop reading">stop</button>
          <button id="ptlog" title="log scale">log</button>
          <button id="ptcsv" title="copy the numbers">copy</button>
          <button id="ptsave" title="save as CSV">save</button>
        </div>
      </div>
    </div>
    <div id="msg"></div>
  </div>
  <div id="bar">
    <div id="cblabel"></div>
    <div class="cbrow">
      <div id="cbunder"></div><div id="ramp"></div><div id="cbover"></div></div>
    <div id="ticks"></div>
    <div id="cbdata"></div>
  </div>
</div>
<div id="right">
  <h1>options</h1>

<!--gmpas:addon-panel-->

  <div class="sec" id="dimssec" style="display:none"><label>dimensions</label>
    <div class="hint" id="dimswhy"></div>
    <div id="dimsForm"></div>
    <div class="row" style="margin-top:6px"><button id="dimsApply">apply</button>
      <button id="dimsAuto">detect again</button></div>
    <div class="hint" id="dimshint"></div>
  </div>

  <div class="sec" id="layersec" style="display:none"><label>layers</label>
    <div class="row"><select id="lyAddKind" style="flex:1"></select>
      <button id="lyAdd">add</button></div>
    <div id="lyList"></div>
    <div class="hint">top of the list draws on top &middot;
      drag or \u25b2\u25bc to reorder</div>
    <div id="lyEdit"></div>
    <details id="lyFig"><summary>figure: projection, title, colorbars</summary>
      <div id="lyFigForm" style="margin-top:6px"></div></details>
    <div class="row" style="margin-top:8px">
      <button id="lyJson" style="flex:1">edit as JSON</button>
      <button id="lyReset">reset</button></div>
    <textarea id="lyJsonBox" style="display:none" spellcheck="false"></textarea>
    <div class="row" id="lyJsonRow" style="display:none;margin-top:4px">
      <button id="lyJsonApply" style="flex:1">apply JSON</button></div>
    <div class="kv" style="margin-top:10px"><span>presets</span></div>
    <div class="row"><select id="lyPreset" style="flex:1"></select>
      <button id="lyPresetApply">apply</button></div>
    <div class="row" style="margin-top:4px"><button id="lyPresetSave" style="flex:1">save as</button>
      <button id="lyPresetRename">rename</button><button id="lyPresetDel">delete</button></div>
    <div class="row" style="margin-top:4px"><button id="lyPresetExport" style="flex:1">export</button>
      <button id="lyPresetImport" style="flex:1">import</button>
      <input type="file" id="lyPresetFile" accept=".json,application/json" style="display:none"></div>
    <div id="lyPresetMap"></div>
    <div class="hint" id="lyhint"></div>
  </div>

  <div class="sec" id="secbox" style="display:none"><label>section</label>
    <div class="kv"><span>from (lon, lat)</span></div>
    <div class="row"><input type="number" id="s0lon" step="any" placeholder="lon">
      <input type="number" id="s0lat" step="any" placeholder="lat"></div>
    <div class="kv" style="margin-top:6px"><span>to (lon, lat)</span></div>
    <div class="row"><input type="number" id="s1lon" step="any" placeholder="lon">
      <input type="number" id="s1lat" step="any" placeholder="lat"></div>
    <div class="row" style="margin-top:6px">
      <button id="secgo" style="flex:1">draw</button>
      <button id="secview">use view</button></div>
    <div class="hint">along the great circle; one column per crossed cell, as wide as
      the path inside it, one row per level in the file -- nothing interpolated</div>
  </div>
  <div class="sec" id="hovbox" style="display:none"><label>Hovm\u00f6ller</label>
    <div class="kv"><span>latitude band (averaged)</span></div>
    <div class="row"><input type="number" id="hlat0" step="any" placeholder="lat min">
      <input type="number" id="hlat1" step="any" placeholder="lat max"></div>
    <div class="kv" style="margin-top:6px"><span>longitudes</span></div>
    <div class="row"><input type="number" id="hlon0" step="any" placeholder="lon min">
      <input type="number" id="hlon1" step="any" placeholder="lon max"></div>
    <div class="kv" style="margin-top:6px"><span>steps</span><b id="hstep"></b></div>
    <div class="row"><input type="number" id="hs0" min="0" step="1">
      <input type="number" id="hs1" min="0" step="1"></div>
    <div class="row" style="margin-top:6px">
      <select id="hmethod" title="how it is drawn">
        <option value="auto">auto</option><option value="contourf">filled contour</option>
        <option value="pcolormesh">pcolormesh</option>
        <option value="contour">contour lines</option>
      </select>
      <select id="hydir" title="which way time runs">
        <option value="down">time \u2193</option><option value="up">time \u2191</option>
      </select></div>
    <div class="row" style="margin-top:6px">
      <button id="hovgo" style="flex:1">compute</button>
      <button id="hovview">use view</button></div>
    <div class="hint" id="hovhint">cos(latitude)-weighted mean over the band; the grid's own
      columns, no interpolation</div>
  </div>

  <div class="sec" id="projsec" style="display:none"><label>projection</label>
    <select id="proj"><option value="">lon/lat (default)</option></select>
    <div class="hint" id="projhint"></div></div>
  <div class="sec" id="cmapsec"><label>colormap</label><select id="cmap"></select></div>

  <div class="sec" id="coloursec" style="display:none"><label>colour options</label>
    <div id="colourForm"></div>
    <div class="row" style="margin-top:6px"><button id="colourReset">reset</button></div>
  </div>

  <div class="sec" id="rangesec"><label>colour range</label>
    <div class="row">
      <input type="text" id="vmin" aria-label="colour range minimum" placeholder="auto"><input type="text" id="vmax" aria-label="colour range maximum" placeholder="auto">
    </div>
    <div class="row" style="margin-top:6px">
      <button id="reset">auto</button><button id="lockrange">lock to view</button>
    </div>
  </div>

  <div class="sec" id="extentsec"><label>extent</label>
    <div class="row"><input type="text" id="elon0" aria-label="longitude minimum" placeholder="lon min"><input type="text" id="elon1" aria-label="longitude maximum" placeholder="lon max"></div>
    <div class="row" style="margin-top:6px"><input type="text" id="elat0" aria-label="latitude minimum" placeholder="lat min"><input type="text" id="elat1" aria-label="latitude maximum" placeholder="lat max"></div>
    <div class="row" style="margin-top:6px"><button id="applyext">apply</button><button id="copyext">copy</button></div>
    <div class="hint" id="exthint"></div>
  </div>

  <div class="sec" id="animsec"><label>animation</label>
    <div class="kv"><span>frames / second</span><b id="fpslab">8</b></div>
    <input type="range" id="fps" aria-label="frames per second" min="1" max="24" value="8">
    <div class="kv" style="margin-top:8px"><span>quality</span><b id="qlab">fast</b></div>
    <input type="range" id="quality" min="1" max="9" value="1"
           title="PNG compression: lower is faster to build, higher is smaller to transfer">
    <div id="animlist" style="margin-top:8px"></div>
    <div class="row" style="margin-top:8px"><button id="clearanim">clear all</button></div>
    <div class="hint" id="animhint"></div>
  </div>

  <div class="sec" id="exportsec"><label>export</label>
    <select id="figstyle" title="figure size and dpi">
      <option value="paper">paper &middot; 10x6 @130</option>
      <option value="notebook">notebook &middot; 9x5 @100</option>
      <option value="poster">poster &middot; 16x9 @200</option>
    </select>
    <div class="row" style="margin-top:6px">
      <button id="expfig">figure</button><button id="expnc">data</button>
    </div>
    <div class="row" style="margin-top:6px">
      <button id="expgif" style="flex:1">animation (GIF)</button>
    </div>
    <div class="hint" id="exphint">figure is a full plot with axes and
      colorbar; data is this view on a lat-lon grid, sampled nearest-cell
      and <b>not</b> area-conservative</div>
  </div>

  <div class="sec" id="probesec"><label>probe</label>
    <div class="hint" id="probe2">click the map</div>
  </div>
</div>
<script>
function themeNow(){
  const t=document.documentElement.dataset.theme;
  return t || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
}
function themeLabel(){ $("#theme").textContent = themeNow()==="light" ? "dark" : "light"; }
const $=s=>document.querySelector(s);
let M=null, cur=null, drawCtrl=null;
let view=null, home=null, rendered=null;      // geographic state
// A projection, when one is chosen: {proj, plon, plat, psp}. The view box is
// then in the projection's own metres -- still a linear box, so boxOf, fit,
// clamp, outset, preview, wheel zoom and drag pan work unchanged in x/y, and
// the server inverts each pixel to its cell (gmpas/projection.py). null is the
// lon/lat map, exactly as it always was.
let P=null;
const EARTH_A=6378137;                        // cartopy's sphere for Orthographic
function globe(){ return !!P && P.proj==="Orthographic"; }
function projQ(p){
  if(!P) return p;
  p.set("proj", P.proj);
  if(P.plon!=null) p.set("plon", P.plon);
  if(P.plat!=null) p.set("plat", P.plat);
  if(P.psp) p.set("psp", P.psp.join(","));
  return p;
}
const ZMAX=800;                               // slider units, 100 per doubling

// Any message, as a reader should see it: no Python class name in front, no
// quotes a KeyError adds, and a server that has gone said as that
function plain(t){
  let s=String(t==null ? "" : t);
  if(/Failed to fetch|NetworkError|Load failed/.test(s))
    return "no answer from the gmpas server \u2014 has it stopped?";
  s=s.replace(/^(TypeError|[A-Za-z]*Error): /, "");
  const q=s.match(/^(["'])(.*)\\1$/s);
  return q ? q[2] : s;
}
function say(t){const m=$("#msg");m.textContent=plain(t);m.style.opacity=t?1:0;}
// a request nothing else caught -- a click, a script applied, after the
// server stopped -- is said rather than lost in the console
window.addEventListener("unhandledrejection", e=>{
  const r=e.reason; if(r && r.name==="AbortError") return;
  say(r && r.message ? r.message : r);
});
function aspect(){ return M.nx/M.ny; }

// a view is a centre plus a longitude span; latitude span follows the image
// aspect so nothing is ever stretched
function boxOf(v){
  const h=v.w/aspect();
  return [v.clon-v.w/2, v.clon+v.w/2, v.clat-h/2, v.clat+h/2];
}
function fit(box){
  const [a,b,c,d]=box, clon=(a+b)/2, clat=(c+d)/2;
  // "contain" the box unstretched: w covers whichever dimension is binding.
  // For a near-global box in a window whose aspect isn't exactly 2:1, that
  // pads latitude past the binding dimension -- fine in general, but there's
  // nothing beyond +-90 to pad into. Cap w (and so h=w/aspect, together, at
  // the same scale) at the point where h would just reach 180, rather than
  // clamping h alone after the fact and desyncing it from w's aspect.
  // In a projection there are no poles to pad past: the box is metres.
  const w = P ? Math.max(b-a, (d-c)*aspect())
              : Math.min(Math.max(b-a, (d-c)*aspect()), 180*aspect());
  return {clon, clat, w};
}
function clamp(){
  view.w = Math.min(view.w, home.w);                 // never wider than the mesh
  view.w = Math.max(view.w, home.w/Math.pow(2,ZMAX/100));
  const h=view.w/aspect(), hh=home.w/aspect();
  const dx=Math.max(0,(home.w-view.w)/2), dy=Math.max(0,(hh-h)/2);
  view.clon=Math.min(home.clon+dx, Math.max(home.clon-dx, view.clon));
  view.clat=Math.min(home.clat+dy, Math.max(home.clat-dy, view.clat));
  $("#zoom").value = Math.round(Math.log2(home.w/view.w)*100);
}

// The mesh framed in a projection comes from the server (/api/projview), with
// every parameter filled in so later requests name the same map; "auto" lets
// gmpas/projection.auto_projection choose. "" is the lon/lat map.
async function setProjection(name, centre){
  stopPlayback();
  if(PT) ptClose();                 // its place on screen is not that place any more
  if(!name){
    P=null; $("#projhint").textContent="";
    home=fit(M.home);
  }else{
    const q=new URLSearchParams({proj:name});
    // a script names the centre it was written with: a turned globe comes back
    if(centre && name!=="auto") ["plon","plat"].forEach(k=>{
      if(centre[k]!=null) q.set(k, centre[k]); });
    const r=await fetch("api/projview?"+q);
    const d=await r.json();
    if(!r.ok){ say(d.error); $("#proj").value=P ? P.proj : ""; return; }
    if(d.proj==="PlateCarree"){
      // "auto" keeps a global mesh (and a tall tropical box) on today's lon/lat
      // map: draw that map itself, in degrees, rather than a projection whose
      // units are degrees too
      P=null; $("#projhint").textContent="auto: lon/lat";
      home=fit(M.home);
    }else{
      P={proj:d.proj, plon:d.plon, plat:d.plat, psp:d.psp};
      $("#projhint").textContent = name==="auto" ? `auto: ${d.proj}` :
        (globe() ? "drag to turn the globe" : "");
      home=fit(d.extent);
    }
  }
  view={...home}; rendered=null; clamp();
  if($("#kind") && $("#kind").value!=="map" && P){ $("#kind").value="map"; }
  setMode(); overlay(); draw();
}
async function boot(){
  M = await (await fetch("api/meta")).json();
  $("#title").textContent = M.file;
  if(M.palettes){                      // lat/lon: palettes grouped by their source
    const names={common:"common", matplotlib:"matplotlib", cmocean:"cmocean",
                 ferret:"Ferret", grads:"GrADS"};
    Object.entries(M.palettes).forEach(([group, list])=>{
      if(!list.length) return;
      const og=document.createElement("optgroup"); og.label=names[group]||group;
      list.forEach(c=>{
        const o=document.createElement("option"); o.textContent=c; og.append(o); });
      $("#cmap").append(og);
    });
    colourOpen();
  }else{
    M.cmaps.forEach(c=>{
      const o=document.createElement("option");o.textContent=c;$("#cmap").append(o)});
  }
  if(M.layer_schema){                  // lat/lon: colormap suggestions for layer forms
    const dl=document.createElement("datalist"); dl.id="lyCmaps";
    M.cmaps.forEach(c=>{ const o=document.createElement("option"); o.value=c;
      dl.append(o); });
    document.body.append(dl);
  }
  CMAP0=$("#cmap").value;              // what `cmap =` goes back to
  home = fit(M.home); view = {...home}; rendered = null;
  if(M.projections){
    M.projections.forEach(n=>{ const o=document.createElement("option");
      o.value=n; o.textContent=n==="auto" ? "auto (from the data)" : n; $("#proj").append(o); });
    $("#projsec").style.display="";
    $("#proj").onchange=e=>setProjection(e.target.value);
  }
  layout();
  subtitle(); fillVars();
  if(M.scanning) setTimeout(pollScan, 400);
  renderAnimList();
  if(await dimsBoot()) return;       // no grid yet: ask, and draw nothing
  // a file with nothing plottable used to throw here and leave the page on
  // "loading…" with no explanation
  const first = M.variables.find(v=>!v.static) ?? M.variables[0];
  if(!first){ say("this file has no variables to draw"); return; }
  scriptBoot(); ADDON_BOOT.forEach(f=>f());
  if(M.script && M.script.startup){      // gmpas view --script
    $("#scriptBox").value=M.script.startup; $("#scriptsec").open=true;
    if(await scriptRun(M.script.startup, first.name)) return;
  }
  if(!cur) pick(first.name);
}
// ------------------------------------------------------------------- fold
// A section of the right panel folds to its heading on a click, and stays
// folded on the next visit. Only what is drawn changes: a folded section's
// controls keep their values and still apply.
const FOLD_KEY="gmpas.fold";
function foldBoot(){
  let shut=[];
  try{ shut=JSON.parse(localStorage.getItem(FOLD_KEY)||"[]")||[]; }catch(e){}
  if(!Array.isArray(shut)) shut=[];
  for(const sec of document.querySelectorAll("#right > .sec")){
    const head=sec.querySelector(":scope > label");
    if(!head || !sec.id) continue;
    head.classList.add("fold"); head.tabIndex=0; head.setAttribute("role","button");
    const set=min=>{ sec.classList.toggle("min",min);
                     head.setAttribute("aria-expanded", String(!min)); };
    set(shut.includes(sec.id));
    const flip=()=>{
      set(!sec.classList.contains("min"));
      const ids=[...document.querySelectorAll("#right > .sec.min")].map(s=>s.id);
      try{ localStorage.setItem(FOLD_KEY, JSON.stringify(ids)); }catch(e){}
    };
    head.onclick=flip;
    // stopped here: Space is also the page's play key
    head.onkeydown=e=>{ if(e.key==="Enter"||e.key===" "){
      e.preventDefault(); e.stopPropagation(); flip(); } };
  }
}
// ------------------------------------------------------------------ script
// The view as a few lines of text (gmpas/script.py). The server parses and
// checks a script against the open file and answers with plain settings; this
// only puts them where the controls already keep them, so a script can do
// nothing the controls cannot. Writing one from the view is the same in
// reverse, and the two are tested against each other.
function scriptBoot(){
  if(!M.script) return;
  $("#scriptsec").style.display="";
  $("#scripthint").title=Object.entries(M.script.keys)
    .map(([k,h])=>`${k}: ${h}`).join("\\n");
}
// an add-on's own page code (the chat panel) is spliced in here by
// gmpas.viewer._dressed, and starts with the page from ADDON_BOOT
const ADDON_BOOT=[];
//gmpas:addon-js
function scriptSay(text, bad){
  const h=$("#scripthint"); h.textContent=plain(text); h.classList.toggle("bad", !!bad);
}
// A script changes several things at once, and each control would ask for
// its own frame. Held, they ask for none; one frame is drawn at the end.
let HOLD=false, ANSWER="";      // ANSWER: what a script's question found
function scriptNum(v){ return String(+(+v).toPrecision(10)); }
// A figure of layers, as the calls that draw it: the Python form of a script
const LY_VERB={pcolormesh:"pcolormesh", contourf:"contourf", contour:"contour",
               imshow:"imshow", quiver:"vectors", barbs:"barbs", streamplot:"streamlines",
               gridvalues:"gridvalues", coastlines:"coastlines", borders:"borders", states:"states",
               land:"land", ocean:"ocean", lakes:"lakes", rivers:"rivers",
               gridlines:"gridlines"};
function scriptPy(v){
  if(typeof v==="boolean") return v ? "True" : "False";
  if(typeof v==="number") return String(v);
  return JSON.stringify(String(v));
}
// The view box in degrees as a script may write it: a frame can reach past a
// pole on screen, a region cannot.
function regionOf(v){
  const b=boxOf(v);
  return [b[0], b[1], Math.max(-90, b[2]), Math.min(90, b[3])];
}
function scriptLayers(){
  const t=$("#time").value, rows=[`view(region=(${regionOf(view).map(scriptNum).join(", ")}))`];
  for(const L of LY.layers){
    const verb=LY_VERB[L.kind];
    if(!verb || L.visible===false) continue;
    const lev=(L.level==null || L.level==="follow") ? $("#level").value : L.level;
    const pick=n=>{ const v=varNamed(n);
      const what=/^\\w+$/.test(n) ? n : `(${n})`;       // (a - b).isel(...)
      return `${what}.isel(time=${t}${v && v.levels>1 ? `, level=${lev}` : ""})`; };
    const args=(L.var ? [pick(L.var)] : L.u ? [pick(L.u), pick(L.v)] : []).concat(
      Object.entries({...(L.options||{}), mpl:undefined, ...((L.options||{}).mpl||{})})
        .filter(([,v])=>v!=null && v!=="")
        .map(([k,v])=>`${k}=${Array.isArray(v) ? "["+v.map(scriptPy).join(", ")+"]"
                                                : scriptPy(v)}`));
    rows.push(`${verb}(${args.join(", ")})`);
  }
  const fig=Object.entries(LY.figure||{}).filter(([,v])=>v!=null && v!=="")
    .map(([k,v])=>`${k}=${scriptPy(v)}`);
  if(fig.length) rows.push(`figure(${fig.join(", ")})`);
  return rows.join("\\n")+"\\n";
}
function scriptText(){
  if(cur.kinds && $("#kind").value==="layers" && LY && LY.layers.length)
    return scriptLayers();
  const rows=[["var", cur.name], ["time", $("#time").value],
              ["level", $("#level").value]];
  if(cur.kinds && $("#kind").value && $("#kind").value!=="map")
    rows.push(["kind", $("#kind").value]);
  rows.push(["cmap", $("#cmap").value],
              ["vmin", $("#vmin").value.trim()], ["vmax", $("#vmax").value.trim()]);
  if(M.projections){
    rows.push(["proj", P ? P.proj : "lonlat"]);
    if(P && P.plon!=null) rows.push(["plon", scriptNum(P.plon)]);
    if(P && P.plat!=null) rows.push(["plat", scriptNum(P.plat)]);
  }
  rows.push([P ? "box" : "region",
             (P ? boxOf(view) : regionOf(view)).map(scriptNum).join(", ")]);
  if(M.colour_options) Object.keys(M.colour_options).forEach(k=>{
    if(COL[k]!=null) rows.push([k, String(COL[k])]); });
  const w=Math.max(...rows.map(r=>r[0].length));
  return rows.map(([k,v])=>`${k.padEnd(w)} = ${v}`.trimEnd()).join("\\n")+"\\n";
}
async function scriptRun(text, first){
  const r=await fetch("api/script?"+new URLSearchParams(
    // at startup nothing is on screen yet: the field it will open on is shown
    {text, shown:cur ? cur.name : (first || "")}));
  const s=await r.json();
  if(!r.ok){ scriptSay(String(s.error).replace(/^[A-Za-z]*Error: /, ""), true); return false; }
  // the script as applied: it may now name the field its overlay lies over
  if(s.text && $("#scriptBox").value.trim()===text.trim()) $("#scriptBox").value=s.text;
  HOLD=true;
  try{ return await scriptSet(s, first); }
  finally{ HOLD=false; rendered=null; overlay(); draw(); panel(); }
}
let CMAP0="";
async function scriptSet(s, first){
  stopPlayback();
  if(!cur) pick(s.var!=null && varNamed(s.var) ? s.var : first);
  if(s.var!=null && s.var!==cur.name){
    // the level and the plot kind follow the variable, as on a click
    const keep=$("#level").value;
    if(varNamed(s.var)) pick(s.var); else pickDerived(s.var);
    if(!("level" in s)){ $("#level").value=Math.min(keep, cur.levels-1);
      $("#llab").textContent=$("#level").value; }
  }
  // `key =` puts a setting back as the page opens: the first step, the map
  if("time" in s){ const t=s.time==null ? 0 : s.time;
    $("#time").value=t; $("#tlab").textContent=M.labels[t]; }
  if(s.point) probePt={lon:s.point[0], lat:s.point[1]};
  if("kind" in s && s.kind==null && cur.kinds){ $("#kind").value=cur.kinds[0]; setMode();
    if(!plotMode()) layout(); }
  if(s.kind!=null && cur.kinds){
    if(!cur.kinds.includes(s.kind)){
      scriptSay(`kind: ${cur.name} has no ${s.kind} plot`, true); return false; }
    // the other plots are drawn on the lon/lat map
    if(s.kind!=="map" && P && !("proj" in s)){
      $("#proj").value=""; await setProjection(""); }
    $("#kind").value=s.kind; setMode();
    if(s.kind==="layers" && s.layers){
      LY=s.layers; lySel=Math.max(0, LY.layers.length-1); lyRender();
      try{ localStorage.setItem(lyKey(), JSON.stringify(LY)); }catch(e){}
    }
    if(!plotMode()) layout();
  }
  if("level" in s){
    const lev=s.level==null ? 0 : s.level;
    if(lev>cur.levels-1){ scriptSay(`level: ${lev} is outside ${cur.name}'s `+
      `${cur.levels} level(s)`, true); return false; }
    $("#level").value=lev; $("#llab").textContent=lev;
  }
  if("cmap" in s) $("#cmap").value = s.cmap==null ? CMAP0 : s.cmap;
  ["vmin","vmax"].forEach(k=>{ if(k in s) $("#"+k).value = s[k]==null ? "" : s[k]; });
  if(s.colour){
    Object.entries(s.colour).forEach(([k,v])=>{ if(v==null) delete COL[k]; else COL[k]=v; });
    try{ localStorage.setItem(colourKey(), JSON.stringify(COL)); }catch(e){}
    colourForm();
  }
  if("proj" in s || (P && (s.plon!=null || s.plat!=null))){
    const name="proj" in s ? s.proj : P.proj;
    $("#proj").value=name;
    await setProjection(name, {plon:s.plon, plat:s.plat});
  }
  let box=s.box;
  if(s.region){
    box=s.region;
    if(P){
      const q=projQ(new URLSearchParams({region:s.region.join(",")}));
      const got=await fetch("api/projbox?"+q), d=await got.json();
      if(!got.ok){ scriptSay(String(d.error).replace(/^[A-Za-z]*Error: /, ""), true);
        return false; }
      box=d.extent;
    }
  }
  if(box){ view=fit(box); clamp(); }
  else if("region" in s || "box" in s){ view={...home}; clamp(); }
  if(PT) ptStale("the view changed");
  // a series or a profile at a point, on a page that reads them in the point
  // panel: open it there once the map this script asked for is drawn
  if(s.panel && s.point) setTimeout(()=>ptAt(s.point[0], s.point[1], s.panel), 0);
  ANSWER="";
  if(s.ask){
    // a question: the largest or smallest value in view, and where it is.
    // The picture stays as it is; in a projection the view box is not
    // degrees, so the whole of the data is searched and the answer says so.
    const b=P ? M.home : boxOf(view).map((v,i)=>i<2 ? v : Math.max(-90, Math.min(90, v)));
    const q=new URLSearchParams({var:s.ask.var, what:s.ask.what, extent:b.join(","),
      time:s.ask.time!=null ? s.ask.time : $("#time").value,
      level:s.ask.level!=null ? s.ask.level : Math.min(+$("#level").value,
        levelsOf(s.ask.var)-1)});
    const res=await fetch("api/extreme?"+q), d=await res.json();
    if(!res.ok){ scriptSay(String(d.error).replace(/^[A-Za-z]*Error: /, ""), true);
      return false; }
    ANSWER=`${s.ask.what==="max" ? "largest" : "smallest"} ${s.ask.var} `+
      `${P ? "in the data" : "in view"}: ${+d.value.toPrecision(6)} at `+
      `${fmtLat(d.lat)}, ${fmtLon(d.lon)}`;
    // mark(x.max()): the place is marked too, where the map can be marked
    if(s.ask.mark) setTimeout(()=>ptAnswer(d, s.ask.var, +q.get("time"), +q.get("level")), 0);
    scriptSay(ANSWER);
    return true;
  }
  // what was read other than as written -- the nearest level to one the file
  // lacks -- is said, not hidden behind "applied"
  scriptSay(s.notes && s.notes.length ? "applied: "+s.notes.join("; ") : "applied");
  return true;
}
$("#scriptApply").onclick = ()=>scriptRun($("#scriptBox").value);
$("#scriptFrom").onclick = ()=>{ if(!cur) return;
  $("#scriptBox").value=scriptText(); scriptSay("this view, as a script"); };
// "copied" only when it was: a page opened by address rather than as
// localhost has no clipboard to write to, and the write itself can be refused
async function copyText(text){
  if(!navigator.clipboard) return "no clipboard here (the page is not on localhost): select and copy it by hand";
  try{ await navigator.clipboard.writeText(text); return ""; }
  catch(e){ return "the browser refused the clipboard: select and copy it by hand"; }
}
$("#scriptCopy").onclick = async ()=>{
  const why=await copyText($("#scriptBox").value); scriptSay(why || "copied", !!why); };
$("#scriptBox").addEventListener("keydown", e=>{
  e.stopPropagation();                 // typing is not the map's arrow keys
  if(e.key==="Enter" && (e.ctrlKey||e.metaKey)){ e.preventDefault();
    $("#scriptApply").click(); }
});

// ------------------------------------------------------- dimension mapping
// Which dimension is x, y, time and level. Shown when the server could not
// work it out, when it had to guess, and on demand -- the guess that draws a
// plausible wrong map is more dangerous than the file that refuses to open.
const dimsKey = () => "gmpas.dims."+M.file;
let DIMS = {};
async function dimsBoot(){
  const s = M.setup;
  if(!s) return false;                       // MPAS: its mesh fixes all this
  try{ DIMS = JSON.parse(localStorage.getItem(dimsKey()) || "{}"); }catch(e){ DIMS={}; }
  if(Object.keys(DIMS).length){
    const ok = await dimsSend(DIMS, true);   // a remembered mapping, reapplied
    if(ok) return false;
    DIMS = {};                               // the file changed under it
  }
  if(s.needed){ dimsOpen(true); return true; }
  if(s.doubts.length) dimsNotice(s.doubts);
  return false;
}
function dimsNotice(doubts){
  $("#dimssec").style.display="";
  $("#dimswhy").innerHTML = "drawn, but these were guesses:<br>· "+
                            doubts.map(esc).join("<br>· ");
  dimsForm();
}
function dimsOpen(blocking){
  const s = M.setup;
  $("#dimssec").style.display="";
  $("#dimswhy").textContent = blocking
    ? "nothing can be drawn until this is answered. "+(s.problem||"")
    : "which dimension is which";
  if(blocking){ $("#stage").style.visibility="hidden"; say("choose the dimensions"); }
  dimsForm();
}
function dimsForm(){
  const host=$("#dimsForm"); host.innerHTML="";
  const s=M.setup;
  Object.entries(s.options).forEach(([role, spec])=>{
    lyField(host, role, spec, DIMS[role] ?? (s.current[role]||""),
            v=>{ if(v===null) delete DIMS[role]; else DIMS[role]=v; });
  });
}
async function dimsSend(map, quiet){
  try{
    const r = await fetch("api/dims?map="+encodeURIComponent(JSON.stringify(map)));
    const body = await r.json();
    if(!r.ok){ if(!quiet) $("#dimshint").textContent = body.error; return false; }
    try{ localStorage.setItem(dimsKey(), JSON.stringify(map)); }catch(e){}
    M = await (await fetch("api/meta")).json();     // the axes moved: re-read
    return true;
  }catch(e){ if(!quiet) $("#dimshint").textContent = String(e); return false; }
}
function subtitle(){
  $("#sub").textContent = `${M.cells.toLocaleString()} cells \u00b7 `+
    `${M.regional?"regional":"global"} \u00b7 ${M.steps} step${M.steps>1?"s":""}`+
    ` in ${M.files} file${M.files>1?"s":""}${M.scanning?" \u00b7 scanning\u2026":""}`;
}
function fillVars(){
  const show=$("#showstatic").checked;
  $("#vars").innerHTML="";
  M.variables.filter(v=>show||!v.static).forEach(v=>{
    const d=document.createElement("div");d.textContent=v.name;d.title=v.label;
    if(v.static) d.classList.add("static");
    d.onclick=()=>pick(v.name);$("#vars").append(d);
  });
  if(cur) [...$("#vars").children].forEach(d=>d.classList.toggle("on",d.textContent===cur.name));
}
$("#showstatic").addEventListener("change", fillVars);

function pick(name){
  stopPlayback();
  cur = M.variables.find(v=>v.name===name);
  [...$("#vars").children].forEach(d=>d.classList.toggle("on",d.textContent===name));
  $("#time").max=M.steps-1; $("#tlab").textContent=M.labels[$("#time").value|0];
  $("#level").max=cur.levels-1; $("#level").value=0; $("#llab").textContent=0;
  // Say which axis the one slider drives. A field with more than one -- ozone
  // by level and by month -- has the rest held at 0 server-side (Viewer._pins),
  // and silently showing January as "level" is how you misread a plot.
  $("#lname").textContent = cur.dim || "level";
  $("#lpin").textContent = (cur.pinned||[]).length
    ? `${cur.pinned.join(", ")} at 0` : "";
  levelShown();
  fillKinds();
  if(!plotMode()) overlay();
  ptRefresh();                 // the panel was about the variable we just left
  draw();
}
// lat/lon only: each variable says which plots it has (GenericViewer.kinds),
// and the MPAS page, whose variables carry no `kinds`, never shows the menu.
// The kind survives a variable switch when the new variable has it too, so
// stepping through fields as filled contours stays filled contours.
function fillKinds(){
  const box=$("#kindbox"), sel=$("#kind");
  if(!cur || !cur.kinds){ box.style.display="none"; setMode(); return; }
  const keep=sel.value;
  sel.innerHTML="";
  cur.kinds.forEach(k=>{ const o=document.createElement("option"); o.value=k;
    o.textContent=(M.kind_labels||{})[k]||k; sel.append(o); });
  sel.value = cur.kinds.includes(keep) ? keep : cur.kinds[0];
  box.style.display="";
  setMode();
}
function plotMode(){
  return !!(cur && cur.kinds && $("#kind").value && $("#kind").value!=="map");
}
// A plot is a whole matplotlib figure -- its own axes, labels and colorbar --
// so the map's furniture (coastline overlay, graticule, colour ramp, pan and
// zoom) steps aside rather than being drawn over or beside it.
// What the current plot kind uses, from the server's table (the lat/lon viewer's
// KIND_CAPS). The MPAS page sends none and only ever draws the fast map, so
// the fallback is the map's own set.
const LONLAT_ONLY="available in lon/lat view";
const MAP_CAPS={colour:true, options:true, pan:true, frames:true, probe:true,
                gif:true, data:true};
function caps(){
  if(!M) return MAP_CAPS;
  // a projected map: the fast map and the probe; frames, animations, exports
  // and the plot kinds work in lon/lat boxes, so they wait for that view
  if(P) return {...MAP_CAPS, frames:false, gif:false, data:false};
  const kind = (cur && cur.kinds && $("#kind").value) || "map";
  return (M.kind_caps||{})[kind] || MAP_CAPS;
}
// One place decides what applies: a control that cannot do anything for this
// plot is hidden, or disabled and left saying why. Before this, each control
// set its own state and they disagreed -- the play button switched itself back
// on whenever the animation list refreshed.
function setMode(){
  const p=plotMode(), c=caps();
  $("#frame").style.display = p ? "none" : "";
  $("#plotimg").style.display = p ? "block" : "none";
  $("#bar").style.visibility = p ? "hidden" : "";
  $("#stage").classList.toggle("plotting", p);
  const layering = p && $("#kind").value==="layers";
  document.body.classList.toggle("layering", layering);
  $("#layersec").style.display = layering ? "" : "none";
  if(layering) lyOpen();
  ["#zoom","#home","#grid"].forEach(id=>{ $(id).disabled=!c.pan || (id==="#grid" && !!P); });
  $("#grid").title = P ? LONLAT_ONLY : "";
  if($("#kind")){ $("#kind").disabled=!!P; $("#kind").title = P ? LONLAT_ONLY : ""; }
  ["#applyext","#copyext"].forEach(id=>{ const b=$(id); if(b){ b.disabled=!!P;
    b.title = P ? LONLAT_ONLY : ""; } });
  if(!c.frames) stopPlayback();
  show("#cmapsec", c.colour); show("#rangesec", c.colour);
  if(M.colour_options) show("#coloursec", c.options);
  show("#animsec", c.frames); show("#probesec", c.probe);
  // the point panel marks a place on the map; a figure has no place to mark
  ptShown(!p && c.probe);
  hovMode(p && $("#kind").value==="hovmoller");
  secMode(p && $("#kind").value==="section");
  renderAnimList();
  exportModes();
}
function show(sel, on){ const el=$(sel); if(el) el.style.display = on ? "" : "none"; }
// An export the kind cannot produce stays visible but disabled, so the button
// tells you it is not on offer rather than vanishing as you look for it.
function exportModes(){
  const c=caps();
  const off=(sel, why)=>{ const b=$(sel); if(!b) return;
    b.disabled=!!why; b.title = why || ""; };
  off("#expgif", P ? LONLAT_ONLY : c.gif ? "" : "this plot has no animated export");
  off("#expnc", P ? LONLAT_ONLY : c.data ? "" : "netCDF export is for the map and the Hovmöller");
  off("#expfig", P ? LONLAT_ONLY : "");
}
let probePt=null;       // last clicked map point: where series and profiles are taken
// A field by name as the server resolves it (gmpas/derive.py): the exact
// spelling, else its one case-insensitive match -- ERA5 writes `q`, people type Q.
// How many levels a name or an expression has, as the map would show it: the
// field's own, or the operands' when they share one level axis (pickDerived)
function levelsOf(n){
  if(cur && cur.name===n) return cur.levels||1;
  const v=varNamed(n);
  if(v) return v.levels||1;
  const ops=(n.match(/\\w+/g)||[]).map(varNamed).filter(Boolean);
  return ops.length && ops.every(o=>o.levels===ops[0].levels && o.dim===ops[0].dim)
    ? (ops[0].levels||1) : 1;
}
function varNamed(n){
  const exact=M.variables.find(v=>v.name===n);
  if(exact) return exact;
  const hits=M.variables.filter(v=>v.name.toLowerCase()===n.toLowerCase());
  return hits.length===1 ? hits[0] : null;
}
// A derived expression ("a - b", "q * 1000", "hypot(a,b)", "diff(a)") isn't in
// M.variables -- it's evaluated server-side against real fields, see
// gmpas/derive.py -- so `cur` is built by hand rather than looked up. A bare
// name in the wrong case is just that field, with everything a field has.
// The level slider follows the operands when they all share one level axis;
// otherwise it stays at 0, since combining different axes' levels is ambiguous.
function pickDerived(expr){
  if(!expr) return;
  const same=varNamed(expr);
  if(same){ pick(same.name); return; }
  stopPlayback();
  if(cur && !shownBefore) shownBefore={name:cur.name, derived:!!cur.derived};
  const ops=(expr.match(/\\w+/g)||[]).map(varNamed).filter(Boolean);
  const lv=ops.length && ops.every(v=>v.levels===ops[0].levels && v.dim===ops[0].dim)
    ? ops[0] : null;
  cur = {name: expr, label: expr, static: false, levels: lv ? lv.levels : 1,
         derived: true};
  [...$("#vars").children].forEach(d=>d.classList.remove("on"));
  $("#time").max=M.steps-1; $("#tlab").textContent=M.labels[$("#time").value|0];
  $("#level").max=cur.levels-1; $("#level").value=0; $("#llab").textContent=0;
  $("#lname").textContent=(lv && lv.dim) || "level"; $("#lpin").textContent="";
  levelShown();
  fillKinds();
  ptRefresh();
  overlay(); draw();
}
$("#deriveBtn").onclick = ()=>pickDerived($("#deriveExpr").value.trim());
$("#deriveExpr").addEventListener("keydown", e=>{
  if(e.key==="Enter"){ e.preventDefault(); $("#deriveBtn").click(); }
});
async function pollScan(){
  if(!M||!M.scanning) return;
  const s=await (await fetch("api/status")).json();
  const keep=$("#time").value;
  M.steps=s.steps; M.labels=s.labels; M.scanning=s.scanning;
  $("#time").max=M.steps-1; $("#time").value=keep;
  subtitle();
  if(M.scanning) setTimeout(pollScan, 700);
}

// Coastlines are lines, so they are drawn at the size they are shown -- the
// map box on screen, outset, at the display's pixel ratio. Sizing them by
// M.nx drew them at the data's resolution: on a 60x60 lat/lon grid that is
// an 84-pixel image stretched over the whole map, coasts as smudges.
function overlaySize(){
  const r=$("#wrap").getBoundingClientRect(), dpr=window.devicePixelRatio||1;
  const fit=v=>Math.max(16, Math.min(OVERLAY_MAX, Math.round(v*OUTSET*dpr)));
  return [fit(r.width||M.nx), fit(r.height||M.ny)];
}
async function overlay(){
  if(HOLD) return;
  const b=outset(boxOf(view)), [nx, ny]=overlaySize();
  // one assignment: setting src twice starts a request only to abandon it
  $("#over").src=`api/overlay?extent=${b.join(",")}&nx=${nx}&ny=${ny}`+
    (P ? "&"+projQ(new URLSearchParams()) : "");
}

// show the frame we already have, transformed into place, until the real one
// lands. Without this a zoom looks like nothing happens and then it jumps.
const OVERLAY_MAX = 4096;     // the server's own cap, see OVERLAY_MAX_PX
function preview(){
  if(!rendered){ return; }
  const b=boxOf(view), s=(rendered[1]-rendered[0])/(b[1]-b[0]);
  const fx=(b[0]-rendered[0])/(rendered[1]-rendered[0]);
  const fy=(rendered[3]-b[3])/(rendered[3]-rendered[2]);
  const t=`translate(${-fx*s*100}%, ${-fy*s*100}%) scale(${s})`;
  $("#data").style.transform=t; $("#over").style.transform=t;
}
function scalebar(){
  const b=boxOf(view);
  // projected metres: true at the projection's centre, which is what a bar says
  const wkm = P ? (b[1]-b[0])/1000 : (b[1]-b[0])*111.320*Math.cos(view.clat*Math.PI/180);
  const px=$("#wrap").clientWidth||600;
  let target=wkm*0.25, mag=Math.pow(10,Math.floor(Math.log10(target)));
  const nice=[1,2,5,10].map(n=>n*mag).filter(n=>n<=wkm*0.45);
  const len=nice.length?nice[nice.length-1]:target;
  $("#scalebar").style.width=(len/wkm*px)+"px";
  $("#scaletext").textContent = len>=1 ? `${len.toLocaleString()} km`
                                       : `${Math.round(len*1000).toLocaleString()} m`;
}
// Fit the image into whatever the stage has left, preserving the raster's
// aspect. Letting CSS decide meant an unconstrained height, so a wide view
// spilled over the colorbar; and the graticule needs exact pixel dimensions
// anyway.
const GUTTER_X=52, GUTTER_Y=18;
// Frames are rendered wider than the window. Without a margin, dragging slid
// the image off its own edge and exposed blank background until the redraw
// landed -- which read as the pan being broken. 1.4x costs ~2x the pixels and
// buys a screen-width of slack in every direction.
const OUTSET=1.4;
function outset(b, f=OUTSET){
  const cx=(b[0]+b[1])/2, cy=(b[2]+b[3])/2, w=(b[1]-b[0])*f/2, h=(b[3]-b[2])*f/2;
  return [cx-w, cx+w, cy-h, cy+h];
}
function covers(outer, inner){
  return outer && outer[0]<=inner[0]+1e-9 && outer[1]>=inner[1]-1e-9
                && outer[2]<=inner[2]+1e-9 && outer[3]>=inner[3]-1e-9;
}
function layout(){
  if(!M) return;
  const st=$("#stage"), cs=getComputedStyle(st), pad=parseFloat(cs.padding)||0;
  const availW=st.clientWidth-2*pad-GUTTER_X, availH=st.clientHeight-2*pad-GUTTER_Y;
  const a=aspect();
  let w=availW, h=w/a;
  if(h>availH){ h=availH; w=h*a; }
  const wrap=$("#wrap");
  wrap.style.width=Math.max(80,Math.floor(w))+"px";
  wrap.style.height=Math.max(60,Math.floor(h))+"px";
}

const STEPS=[0.05,0.1,0.2,0.25,0.5,1,2,2.5,5,10,15,20,30,45,60];
function niceStep(span, want){
  for(const s of STEPS) if(span/s <= want) return s;
  return STEPS[STEPS.length-1];
}
function fmtLon(v){
  let x=((v+180)%360+360)%360-180;                 // a view can run past +180
  const r=Math.round(x*100)/100;
  if(r===0) return "0\u00b0";
  if(Math.abs(r)===180) return "180\u00b0";        // the antimeridian is neither
  return `${Math.abs(r)}\u00b0${r>0?"E":"W"}`;
}
function fmtLat(v){
  const r=Math.round(v*100)/100;
  return r===0?"0\u00b0":`${Math.abs(r)}\u00b0${r>0?"N":"S"}`;
}
function graticule(){
  const g=$("#grat"), la=$("#latax"), lo=$("#lonax");
  g.innerHTML=""; la.innerHTML=""; lo.innerHTML="";
  if(!$("#grid").checked || P) return;    // lon/lat lines are curves in a projection
  const b=boxOf(view);
  const w=$("#wrap").clientWidth, h=$("#wrap").clientHeight;
  la.style.height=h+"px"; lo.style.width=w+"px";

  const sx=niceStep(b[1]-b[0], 7), sy=niceStep(b[3]-b[2], 6);
  for(let v=Math.ceil(b[0]/sx)*sx; v<=b[1]+1e-9; v+=sx){
    const f=(v-b[0])/(b[1]-b[0]);
    g.insertAdjacentHTML("beforeend",`<i class="v" style="left:${f*100}%"></i>`);
    lo.insertAdjacentHTML("beforeend",`<span style="left:${f*w}px">${fmtLon(v)}</span>`);
  }
  for(let v=Math.ceil(b[2]/sy)*sy; v<=b[3]+1e-9; v+=sy){
    const f=(b[3]-v)/(b[3]-b[2]);
    g.insertAdjacentHTML("beforeend",`<i class="h" style="top:${f*100}%"></i>`);
    la.insertAdjacentHTML("beforeend",`<span style="top:${f*h}px">${fmtLat(v)}</span>`);
  }
}

let lastBar=null;          // lat/lon: the server's description of the bar
let lastData=null;         // [min,max] of the values the frame was drawn from
// Ferret's KEYMARK: where the data really ends, on the key. A mark sits on the
// ramp at the data min/max when they fall inside the colour range; when the
// range clips them, a triangle in the end colour says so -- the image already
// draws those values in the end colour, so the key now tells the truth about
// it. A triangle the colour options set (under/over) is left as it is.
function dataMarks(lo, hi, fmt, ends, explicit, pos){
  $("#ramp").querySelectorAll(".mark").forEach(m=>m.remove());
  $("#cbdata").textContent="";
  if(!lastData) return;
  // the data ends need more digits than the ticks: 1.01e+5 says nothing
  fmt=v=>Math.abs(v)>=1e6||(v!==0&&Math.abs(v)<1e-3) ? v.toExponential(4)
        : +v.toPrecision(6)+"";
  const [dmin, dmax]=lastData, span=hi-lo;
  const mark=(v, what)=>{ if(!(span>0) || v<lo || v>hi) return;
    const m=document.createElement("i"); m.className="mark";
    m.style.left=(100*(pos ? pos(v) : (v-lo)/span)).toFixed(3)+"%";
    m.title=`data ${what} ${fmt(v)}`;
    $("#ramp").append(m); };
  mark(dmin, "min"); mark(dmax, "max");
  // Only for an end the user fixed: the automatic range is the 2nd-98th
  // percentile, so it clips by design and a triangle would show on every view.
  const fixed={"#cbunder": !!$("#vmin").value, "#cbover": !!$("#vmax").value};
  const auto=(id, on, colour, text)=>{ if(explicit[id]) return;
    on = on && fixed[id];
    const el=$(id); el.style.display=on?"block":"none"; el.title=on?text:"";
    if(on) el.style.background=colour; el.classList.toggle("auto", on); };
  auto("#cbunder", dmin<lo, ends[0], `data below the colour range (min ${fmt(dmin)})`);
  auto("#cbover", dmax>hi, ends[1], `data above the colour range (max ${fmt(dmax)})`);
  $("#cbdata").textContent=`data ${fmt(dmin)} \u2026 ${fmt(dmax)}`;
}
function colorbar(lo,hi){
  const fmt=v=>Math.abs(v)>=1e4||(v!==0&&Math.abs(v)<1e-3)
    ? v.toExponential(2) : v.toPrecision(4);
  if(lastBar){ return colorbarSpec(lastBar, fmt); }
  $("#cbunder").style.display="none"; $("#cbover").style.display="none";
  const stops=M.ramps[$("#cmap").value];
  $("#ramp").style.background=`linear-gradient(90deg,${stops.join(",")})`;
  const n=5, out=[];
  for(let i=0;i<n;i++){
    const v=lo+(hi-lo)*i/(n-1);
    out.push(`<span>${fmt(v)}</span>`);
  }
  $("#ticks").classList.remove("edges"); $("#ticks").innerHTML=out.join("");
  $("#cblabel").textContent=cur?cur.label:"";
  dataMarks(lo, hi, fmt, [stops[0], stops[stops.length-1]], {});
}
// Bands as hard colour steps, triangles for the out-of-range colours: drawn
// from the colours the server used for the image, so the two cannot disagree.
function colorbarSpec(spec, fmt){
  const s=spec.stops;
  if(spec.edges){
    const w=100/s.length;
    $("#ramp").style.background="linear-gradient(90deg,"+
      s.map((c,i)=>`${c} ${(i*w).toFixed(3)}% ${((i+1)*w).toFixed(3)}%`).join(",")+")";
  }else{
    $("#ramp").style.background=`linear-gradient(90deg,${s.join(",")})`;
  }
  const tri=(id, colour)=>{ const el=$(id);
    el.style.display=colour?"block":"none"; if(colour) el.style.background=colour; };
  tri("#cbunder", spec.under); tri("#cbover", spec.over);
  const e=spec.edges, tk=$("#ticks");
  if(e){
    // every step is as wide on the key as any other, uneven levels too, so
    // a tick sits at its edge's index. Long lists label the ends and each
    // edge where the step size changes, then every k-th edge between them.
    const n=e.length-1, k=Math.ceil(n/12), d=i=>e[i+1]-e[i];
    const near=(i, j)=>Math.abs(i-j)<k*0.75;
    const keep=[0, n];
    for(let i=1;i<n;i++) if(Math.abs(d(i)-d(i-1))>1e-9*Math.abs(d(i))
                            && !keep.some(j=>near(i, j))) keep.push(i);
    for(let i=0;i<=n;i+=k) if(!keep.some(j=>near(i, j))) keep.push(i);
    const at=keep.sort((a, b)=>a-b);
    tk.classList.add("edges");
    tk.innerHTML=at.map(i=>{ const p=(100*i/n).toFixed(3);
      return `<span style="left:${p}%;transform:translateX(-${p}%)">${fmt(e[i])}</span>`;
    }).join("");
  }else{
    tk.classList.remove("edges");
    tk.innerHTML=[0,1,2,3,4].map(i=>spec.lo+(spec.hi-spec.lo)*i/4)
      .map(v=>`<span>${fmt(v)}</span>`).join("");
  }
  $("#cblabel").textContent=cur?cur.label:"";
  // a value's place on the key: within its step when the steps are edges
  const pos = e ? v=>{ const n=e.length-1;
    let i=0; while(i<n-1 && v>=e[i+1]) i++;
    return (i+Math.min(1, Math.max(0, (v-e[i])/(e[i+1]-e[i]))))/n; } : null;
  dataMarks(e ? e[0] : spec.lo, e ? e[e.length-1] : spec.hi, fmt, [s[0], s[s.length-1]],
            {"#cbunder": !!spec.under, "#cbover": !!spec.over}, pos);
}

// ------------------------------------------------------- colour options
// lat/lon only: the fast map's bands, out-of-range and missing colours,
// reverse and power scale. Saved per file; sent as one JSON parameter the
// server checks against the same table layers use.
let COL={};
function colourKey(){ return "gmpas.colour."+M.file; }
function colourParam(){
  if(!M || !M.colour_options) return "";
  return Object.keys(COL).length ? JSON.stringify(COL) : "";
}
function colourOpen(){
  if(!M.colour_options) return;
  try{ COL=JSON.parse(localStorage.getItem(colourKey())||"{}")||{}; }catch(e){ COL={}; }
  $("#coloursec").style.display="";
  colourForm();
}
function colourForm(){
  const host=$("#colourForm"); host.innerHTML="";
  Object.entries(M.colour_options).filter(([k, spec])=>!spec.hidden
      || COL[k]!=null).forEach(([k, spec])=>lyField(host, k.replace("_"," "),
    spec, COL[k], v=>{
      if(v===null) delete COL[k]; else COL[k]=v;
      try{ localStorage.setItem(colourKey(), JSON.stringify(COL)); }catch(e){}
      stopPlayback(); draw();
    }));
}
$("#colourReset").onclick=()=>{
  COL={}; try{ localStorage.removeItem(colourKey()); }catch(e){}
  colourForm(); stopPlayback(); draw();
};

// A field reduced over time -- sst.mean("time") -- is built before it is
// drawn. A small one is built as the frame is asked for; a big one is asked
// about first (it may read gigabytes for minutes), then read as a job the
// page polls, with the bar across the map showing how far it has got.
let reducePoll=null, reduceKey=null;
const REDUCE_YES={};
const REDUCES=/\\.(mean|max|min)\\(/;
function reduceBar(frac){
  const b=$("#reducebar");
  b.style.display = frac==null ? "none" : "block";
  if(frac!=null) b.style.width=(100*frac).toFixed(1)+"%";
}
async function reduceReady(ctrl){
  const key=cur.name+"|"+$("#level").value;
  if(reduceKey && reduceKey!==key){        // moved on: stop the read nobody wants
    const [v, l]=reduceKey.split("|");
    fetch("api/reduce?"+new URLSearchParams({var:v, level:l, cancel:"1"}));
  }
  reduceKey=key;
  const p=new URLSearchParams({var:cur.name, level:$("#level").value});
  if(REDUCE_YES[key]) p.set("go","1");
  const r=await fetch("api/reduce?"+p, {signal:ctrl.signal});
  const d=await r.json();
  if(!r.ok){ reduceBar(null); say(d.error); return false; }
  if(d.state==="done"){ reduceBar(null); reduceKey=null; return true; }
  if(d.state==="ask"){
    const gb=d.bytes/2**30;
    if(!confirm(`${cur.name} reads ${d.steps.toLocaleString("en")} steps, about `+
        `${gb>=10 ? gb.toFixed(0) : gb.toFixed(1)} GB, from the files. `+
        `That can take minutes on the machine running gmpas.\n\nRead them?`)){
      reduceKey=null;
      say("not read: pick fewer steps, or ask again and confirm"); return false; }
    REDUCE_YES[key]=true;
    return reduceReady(ctrl);
  }
  const [done, total]=d.progress;
  reduceBar(total ? done/total : 0);
  say(`reading ${done.toLocaleString("en")} / ${total.toLocaleString("en")} steps `+
      `for ${cur.name}\u2026`);
  clearTimeout(reducePoll);
  reducePoll=setTimeout(()=>{
    if(cur && cur.name+"|"+$("#level").value===key) draw(); }, 700);
  return false;
}

let vertexPoll=null;
async function vertexReady(ctrl){
  // the first vertex field on a mesh builds its dual: minutes at 3.75 km
  const name=cur.name;
  const r=await fetch("api/vertices", {signal:ctrl.signal});
  const d=await r.json();
  if(!r.ok){ reduceBar(null); say(d.error); return false; }
  if(d.state==="done"){ reduceBar(null); VERTS_READY=true; return true; }
  const [done, total]=d.progress;
  reduceBar(total ? done/total : 0);
  say(`building this mesh's vertex connectivity for ${name} (first vertex field `+
      `on this mesh only): ${done} / ${total || "?"} blocks\u2026`);
  clearTimeout(vertexPoll);
  vertexPoll=setTimeout(()=>{ if(cur && cur.name===name) draw(); }, 700);
  return false;
}
let VERTS_READY=false;

// What a refused frame undoes, so a bad entry cannot stick: a colour option
// is saved in this browser, and a rejected one used to break every later
// frame, after a reload too; a derived field that does not parse used to
// leave the old map on screen under the new name.
let COL_OK={}, shownBefore=null, afterDraw="";
function refused(err){
  if(/^colour:/.test(err||"") && JSON.stringify(COL)!==JSON.stringify(COL_OK)){
    COL={...COL_OK};
    try{ localStorage.setItem(colourKey(), JSON.stringify(COL)); }catch(e){}
    colourForm(); afterDraw="not kept: "+err; draw(); return;
  }
  if(cur && cur.derived && shownBefore && shownBefore.name!==cur.name){
    const back=shownBefore; shownBefore=null;
    afterDraw="not shown: "+err;
    back.derived ? pickDerived(back.name) : pick(back.name); return;
  }
  say(err);
}

async function draw(){
  if(!cur || HOLD) return;
  if(plotMode()) return drawPlot();
  // Selecting something new mid-render used to queue behind the render
  // already in flight, so switching variable/time/level while a frame was
  // loading made the new selection wait on work nobody wants anymore.
  // Abort it instead: the browser drops the response, and the request
  // being superseded (rather than blocking a fresh one from starting) is
  // exactly what makes the new selection feel immediate.
  if(drawCtrl) drawCtrl.abort();
  const ctrl = drawCtrl = new AbortController();
  try{
  if(M.time_statistics && REDUCES.test(cur.name) && !(await reduceReady(ctrl))) return;
  else if(reduceKey){ reduceReady(ctrl).catch(()=>{}); }
  if(cur.element==="vertex" && !VERTS_READY && !(await vertexReady(ctrl))) return;
  const b=outset(boxOf(view));
  const p=new URLSearchParams({var:cur.name,time:$("#time").value,
    level:$("#level").value,extent:b.join(","),cmap:$("#cmap").value,
    nx:Math.round(M.nx*OUTSET), ny:Math.round(M.ny*OUTSET)});
  rangeQ(p);
  if(colourParam()) p.set("colour", colourParam());
  projQ(p);
  const t0=performance.now();
  const r=await fetch("api/frame?"+p, {signal: ctrl.signal});
  if(!r.ok){ return refused((await r.json()).error); }
  const [lo,hi]=r.headers.get("X-Range").split(",").map(Number);
  lastBar = r.headers.get("X-Colorbar") ? JSON.parse(r.headers.get("X-Colorbar")) : null;
  const dr=r.headers.get("X-Data-Range");
  lastData = dr ? dr.split(",").map(Number) : null;
  const url=URL.createObjectURL(await r.blob());
  const img=$("#data"), old=img.src;
  img.onload=()=>{ if(old.startsWith("blob:")) URL.revokeObjectURL(old); };
  img.src=url;
  rendered=b;
  preview();          // the frame is larger than the window: crop to the view
  lastRange=[lo,hi];
  colorbar(lo,hi); scalebar(); graticule(); renderAnimList();
  const note=afterDraw || (rangeProblem() ? "range not applied: "+rangeProblem() : "");
  afterDraw="";
  say((note ? note+" \u00b7 " : "")+(lastData ? "" : "no value in view is finite \u00b7 ")+
      `${cur.label} \u00b7 ${Math.round(performance.now()-t0)} ms`);
  COL_OK={...COL};      // what drew: the state a refused frame goes back to
  shownBefore = cur.derived ? {name:cur.name, derived:true} : null;
  }catch(e){
    if(e.name==="AbortError") return;   // superseded by a newer draw()
    say(e);
  }finally{
    if(drawCtrl===ctrl) drawCtrl=null;  // don't clobber a newer request's state
  }
}
let plotSayTimer=null;
async function drawPlot(){
  if($("#kind").value==="hovmoller") return drawHov();
  if(drawCtrl) drawCtrl.abort();
  const ctrl = drawCtrl = new AbortController();
  try{
    const st=$("#stage"), pt=probePt||{lon:view.clon, lat:view.clat};
    const p=new URLSearchParams({var:cur.name, time:$("#time").value,
      level:$("#level").value, kind:$("#kind").value, extent:boxOf(view).join(","),
      cmap:$("#cmap").value, lon:pt.lon, lat:pt.lat,
      w:Math.max(300, st.clientWidth-24), h:Math.max(220, st.clientHeight-24)});
    rangeQ(p);
    if($("#kind").value==="layers") p.set("layers", JSON.stringify(LY));
    if($("#kind").value==="section")
      Object.entries(secParams()).forEach(([k,v])=>p.set(k,v));
    if(colourParam()) p.set("colour", colourParam());
    const t0=performance.now();
    const r=await fetch("api/plot?"+p, {signal: ctrl.signal});
    if(!r.ok){
      const err=(await r.json()).error;
      clearTimeout(plotSayTimer); say(err);          // an error stays until fixed
      if($("#kind").value==="layers") $("#lyhint").textContent=err;
      return;
    }
    if($("#kind").value==="layers") $("#lyhint").textContent="";
    const url=URL.createObjectURL(await r.blob());
    const img=$("#plotimg"), old=img.src;
    img.onload=()=>{ if(old.startsWith("blob:")) URL.revokeObjectURL(old); };
    img.src=url;
    const at = ["series","profile"].includes($("#kind").value)
      ? ` \u00b7 at ${(+pt.lat).toFixed(2)}\u00b0, ${(+pt.lon).toFixed(2)}\u00b0` : "";
    say(`${cur.label} \u00b7 ${$("#kind").selectedOptions[0].textContent}${at} \u00b7 `+
        `${Math.round(performance.now()-t0)} ms`);
    // the figure carries its own title and colorbar; don't sit on top of them
    clearTimeout(plotSayTimer);
    plotSayTimer=setTimeout(()=>{ if(plotMode()) say(""); }, 2500);
  }catch(e){
    if(e.name==="AbortError") return;
    say("plot failed: "+e);
  }finally{
    if(drawCtrl===ctrl) drawCtrl=null;
  }
}
$("#kind").onchange = ()=>{
  setMode();
  if(!plotMode()){ layout(); overlay(); scalebar(); graticule(); ptMark(); }
  draw();
};
// ---------------------------------------------------------------- layers
// The stack lives here, in the page, and goes to the server with each draw;
// gmpas/layers.py validates and draws it. `options` holds only what the user
// set -- everything else is the schema's default, shown as a placeholder --
// so a stack stays short and survives new defaults. Saved per file in
// localStorage, and editable as JSON to copy a composite between files.
let LY=null, lySel=0, lyTimer=null, lyDragFrom=null;
function lyS(){ return M.layer_schema; }
function lyKey(){ return "gmpas.layers."+M.file; }
function lySpatial(){ return M.variables.filter(v=>v.spatial).map(v=>v.name); }
function lyGuess(names, re, fallback){ return names.find(n=>re.test(n)) || fallback; }
function lyNew(kind){
  const spec=lyS().kinds[kind], names=lySpatial();
  const L={kind, visible:true, opacity:1, level:"follow", options:{}};
  if(spec.needs.includes("var")) L.var = (cur && cur.spatial) ? cur.name : names[0];
  if(spec.needs.includes("u")){
    L.u = lyGuess(names, /^(u|u10|u100|uwnd|ua|uas|u_?wind|.*_u)$/i, names[0]);
    L.v = lyGuess(names, /^(v|v10|v100|vwnd|va|vas|v_?wind|.*_v)$/i, names[1]||names[0]);
  }
  return L;
}
function lyDefault(){
  return {figure:{}, layers:[lyNew("contourf"), lyNew("coastlines"), lyNew("gridlines")]};
}
function lyOpen(){
  if(!LY){
    try{ LY=JSON.parse(localStorage.getItem(lyKey())||"null"); }catch(e){ LY=null; }
    if(!LY || !Array.isArray(LY.layers)) LY=lyDefault();
    lySel=Math.max(0, LY.layers.length-1);
    const sel=$("#lyAddKind"); sel.innerHTML="";
    for(const group of ["field","vector","feature"]){
      const og=document.createElement("optgroup"); og.label=group+"s";
      Object.entries(lyS().kinds).filter(([,s])=>s.group===group).forEach(([k,s])=>{
        const o=document.createElement("option"); o.value=k; o.textContent=s.label;
          og.append(o); });
      sel.append(og);
    }
  }
  lyRender();
}
function lyChanged(now){
  try{ localStorage.setItem(lyKey(), JSON.stringify(LY)); }catch(e){}
  clearTimeout(lyTimer); lyTimer=setTimeout(draw, now?0:350);
}
function lyTitle(L){
  const s=lyS().kinds[L.kind];
  const what = L.var ? `: ${L.var}` : L.u ? `: ${L.u} / ${L.v}` : "";
  const lvl = (s.needs.length && L.level!=="follow" && L.level!=null) ? ` @${L.level}` : "";
  return s.label+what+lvl;
}
function lyRender(){
  const list=$("#lyList"); list.innerHTML="";
  // shown top-first, like a layers panel: the last layer drawn is the first row
  for(let i=LY.layers.length-1; i>=0; i--){
    const L=LY.layers[i], row=document.createElement("div");
    row.className="lyrow"+(i===lySel?" sel":"")+(L.visible===false?" off":"");
    row.draggable=true; row.dataset.i=i;
    const vis=document.createElement("input"); vis.type="checkbox";
      vis.checked=L.visible!==false;
    vis.title="show"; vis.onclick=e=>{ e.stopPropagation(); L.visible=vis.checked;
      lyRender(); lyChanged(true); };
    const name=document.createElement("span"); name.className="lyname";
      name.textContent=lyTitle(L);
    const grp=document.createElement("span"); grp.className="lygroup";
      grp.textContent=lyS().kinds[L.kind].group;
    const btn=(t, tip, fn)=>{ const b=document.createElement("button"); b.textContent=t;
      b.title=tip;
      b.onclick=e=>{ e.stopPropagation(); fn(); }; return b; };
    row.append(vis, name, grp,
      btn("▲", "up (draw later)", ()=>lyMove(i, i+1)),
      btn("▼", "down (draw earlier)", ()=>lyMove(i, i-1)),
      btn("⧉", "duplicate", ()=>{ LY.layers.splice(i+1, 0, JSON.parse(JSON.stringify(L)));
                                     lySel=i+1; lyRender(); lyChanged(true); }),
      btn("✕", "delete", ()=>{ LY.layers.splice(i, 1);
        lySel=Math.min(lySel, LY.layers.length-1);
                                  lyRender(); lyChanged(true); }));
    row.onclick=()=>{ lySel=i; lyRender(); };
    row.ondragstart=e=>{ lyDragFrom=i; e.dataTransfer.effectAllowed="move"; };
    row.ondragover=e=>{ e.preventDefault(); row.classList.add("drop"); };
    row.ondragleave=()=>row.classList.remove("drop");
    row.ondrop=e=>{ e.preventDefault(); row.classList.remove("drop");
      if(lyDragFrom!==null && lyDragFrom!==i) lyMove(lyDragFrom, i); lyDragFrom=null; };
    list.append(row);
  }
  if(!LY.layers.length)
    list.innerHTML='<div class="hint" style="padding:6px">no layers: add one above</div>';
  lyEditor(); lyFigure();
}
function lyMove(from, to){
  if(to<0 || to>=LY.layers.length) return;
  const [L]=LY.layers.splice(from, 1); LY.layers.splice(to, 0, L);
  lySel=to; lyRender(); lyChanged(true);
}
// One form row per schema option. Empty means "the default", which is shown
// as the placeholder, so clearing a field is how an option is reset.
function lyField(host, label, spec, value, set){
  const f=document.createElement("div"); f.className="f";
  const lab=document.createElement("span"); lab.textContent=label;
    if(spec.help) lab.title=spec.help;
  let input;
  const dflt = spec.default==null ? "" : String(spec.default);
  if(spec.type==="choice" || spec.type==="bool"){
    input=document.createElement("select");
    const opts = spec.type==="bool" ? ["true","false"] : spec.choices;
    const d=document.createElement("option"); d.value="";
      d.textContent=`default (${dflt||"auto"})`; input.append(d);
    opts.forEach(c=>{ const o=document.createElement("option"); o.value=c;
      o.textContent=c; input.append(o); });
    input.value = value==null ? "" : String(value);
    input.onchange=()=>set(input.value==="" ? null
      : spec.type==="bool" ? input.value==="true" : input.value);
  }else if(spec.type==="cmap"){
    input=document.createElement("input"); input.setAttribute("list","lyCmaps");
    input.placeholder=dflt||"none"; input.value=value??"";
    input.onchange=()=>set(input.value.trim()||null);
  }else if(spec.type==="color"){
    input=document.createElement("div"); input.className="pair";
    const text=document.createElement("input"); text.placeholder=dflt; text.value=value??"";
    const pick=document.createElement("input"); pick.type="color";
    pick.value=/^#[0-9a-f]{6}$/i.test(text.value||dflt) ? (text.value||dflt) : "#000000";
    pick.oninput=()=>{ text.value=pick.value; set(pick.value); };
    text.onchange=()=>{
      if(/^#[0-9a-f]{6}$/i.test(text.value.trim())) pick.value=text.value.trim();
      set(text.value.trim()||null);
    };
    input.append(text, pick);
  }else{
    input=document.createElement("input");
    if(spec.type==="float"||spec.type==="int"){ input.type="number";
      input.step=spec.type==="int"?"1":"any"; }
    input.placeholder=dflt||"auto"; input.value=value??"";
    input.onchange=()=>{ const t=input.value.trim();
      set(t==="" ? null : (spec.type==="float"||spec.type==="int") ? Number(t) : t); };
  }
  if(spec.help && input.title!==undefined) input.title=spec.help;
  f.append(lab, input); host.append(f);
}
function lyEditor(){
  const host=$("#lyEdit"); host.innerHTML="";
  const L=LY.layers[lySel]; if(!L) return;
  const spec=lyS().kinds[L.kind], names=lySpatial();
  const head=document.createElement("div"); head.className="kv";
  head.innerHTML=`<span>editing</span><b></b>`;
    head.querySelector("b").textContent=spec.label;
  host.append(head);
  const pick=(key)=>lyField(host, key,
    {type:"choice", choices:names, default:L[key]}, L[key],
                             v=>{ if(v){ L[key]=v; lyRender(); lyChanged(); } });
  spec.needs.forEach(pick);
  if(spec.needs.length){
    const row=M.variables.find(v=>v.name===(L.var||L.u)) || {levels:1, dim:""};
    const choices=["follow"]; for(let k=0;k<row.levels;k++) choices.push(String(k));
    lyField(host, row.dim ? `level (${row.dim})` : "level",
            {type:"choice", choices, default:"follow",
             help:"follow the level slider, or pin this layer to one level"},
            L.level==null||L.level==="follow" ? null : String(L.level),
            v=>{ L.level = (v===null||v==="follow") ? "follow" : Number(v); lyRender();
              lyChanged(); });
  }
  const op=document.createElement("div"); op.className="f";
  op.innerHTML=`<span>opacity</span><input type="range" min="0" max="1" step="0.05">`;
  const range=op.querySelector("input"); range.value=L.opacity??1;
  range.oninput=()=>{ L.opacity=Number(range.value); lyChanged(); };
  host.append(op);
  Object.entries(spec.options).forEach(([k, o])=>lyField(host, k, o, L.options[k],
    v=>{ if(v===null) delete L.options[k]; else L.options[k]=v; lyChanged(); }));
}
function lyFigure(){
  const host=$("#lyFigForm"); host.innerHTML="";
  LY.figure = LY.figure || {};
  Object.entries(lyS().figure).forEach(([k, o])=>lyField(
    host, k.replace("_"," "), o, LY.figure[k],
    v=>{ if(v===null) delete LY.figure[k]; else LY.figure[k]=v; lyChanged(); }));
}
$("#lyAdd").onclick=()=>{
  LY.layers.push(lyNew($("#lyAddKind").value)); lySel=LY.layers.length-1;
  lyRender(); lyChanged(true);
};
$("#lyReset").onclick=()=>{ LY=lyDefault(); lySel=LY.layers.length-1; lyRender();
  lyChanged(true); };
$("#lyJson").onclick=()=>{
  const box=$("#lyJsonBox"), open=box.style.display==="none";
  box.style.display=open?"":"none"; $("#lyJsonRow").style.display=open?"":"none";
  if(open) box.value=JSON.stringify(LY, null, 1);
};
$("#lyJsonApply").onclick=()=>{
  try{
    const next=JSON.parse($("#lyJsonBox").value);
    if(!next || !Array.isArray(next.layers))
      throw new Error('needs {"figure": {...}, "layers": [...]}');
    LY=next; lySel=Math.max(0, LY.layers.length-1); lyRender(); lyChanged(true);
    $("#lyhint").textContent="";
  }catch(e){ $("#lyhint").textContent="JSON: "+e.message; }
};
// ------------------------------------------------------------ presets
// A preset is a named stack kept for every file, not one: saved in the
// browser, exported and imported as JSON. Applying one goes through the
// server (layers.bind), which keeps each variable this file has, matches the
// rest case-insensitively, and names whatever is still missing -- the page
// then asks for each of those instead of drawing a stack with a hole in it.
const PZ_KEY="gmpas.layer-presets";
function pzLoad(){
  try{ const p=JSON.parse(localStorage.getItem(PZ_KEY)||"{}");
       return (p && typeof p==="object" && !Array.isArray(p)) ? p : {}; }
  catch(e){ return {}; }
}
function pzStore(p){
  try{ localStorage.setItem(PZ_KEY, JSON.stringify(p)); return true; }
  catch(e){ $("#lyhint").textContent="presets: browser storage is not available"; return false; }
}
function pzRender(keep){
  const sel=$("#lyPreset"), names=Object.keys(pzLoad()).sort();
  sel.innerHTML="";
  if(!names.length){ const o=document.createElement("option"); o.value="";
    o.textContent="(none saved)"; sel.append(o); }
  names.forEach(n=>{ const o=document.createElement("option"); o.value=n;
    o.textContent=n; sel.append(o); });
  if(keep && names.includes(keep)) sel.value=keep;
}
async function pzApply(stack, map){
  $("#lyPresetMap").innerHTML="";
  const r=await fetch("api/layers/bind?"+new URLSearchParams(
    {stack:JSON.stringify(stack), map:JSON.stringify(map||{})}));
  const d=await r.json();
  if(r.ok){
    LY=d.stack; lySel=Math.max(0, LY.layers.length-1); lyRender(); lyChanged(true);
    $("#lyhint").textContent=""; return;
  }
  $("#lyhint").textContent="preset: "+d.error;
  if(!d.missing) return;
  // one choice per missing variable, then the same preset again with the map
  const box=$("#lyPresetMap");
  d.missing.forEach(name=>{
    const row=document.createElement("div"); row.className="f";
    const lab=document.createElement("span"); lab.textContent=name+" \u2192";
    const sel=document.createElement("select"); sel.dataset.from=name;
    d.choices.forEach(c=>{ const o=document.createElement("option"); o.value=c;
      o.textContent=c; sel.append(o); });
    row.append(lab, sel); box.append(row);
  });
  const go=document.createElement("button"); go.textContent="apply with these";
  go.onclick=()=>{ const m={...(map||{})};
    box.querySelectorAll("select").forEach(s=>{ m[s.dataset.from]=s.value; });
    pzApply(stack, m); };
  box.append(go);
}
$("#lyPresetApply").onclick=()=>{
  const p=pzLoad(), n=$("#lyPreset").value;
  if(p[n]) pzApply(p[n], {});
};
$("#lyPresetSave").onclick=()=>{
  const n=(prompt("save the current layers as preset:", $("#lyPreset").value||"")||"").trim();
  if(!n) return;
  const p=pzLoad(); p[n]=JSON.parse(JSON.stringify(LY));
  if(pzStore(p)) pzRender(n);
};
$("#lyPresetRename").onclick=()=>{
  const p=pzLoad(), old=$("#lyPreset").value;
  if(!p[old]) return;
  const n=(prompt("rename preset:", old)||"").trim();
  if(!n || n===old) return;
  p[n]=p[old]; delete p[old];
  if(pzStore(p)) pzRender(n);
};
$("#lyPresetDel").onclick=()=>{
  const p=pzLoad(), n=$("#lyPreset").value;
  if(!p[n] || !confirm(`delete preset "${n}"?`)) return;
  delete p[n]; if(pzStore(p)) pzRender();
};
$("#lyPresetExport").onclick=()=>{
  const blob=new Blob([JSON.stringify({gmpas_layer_presets:1, presets:pzLoad()}, null, 1)],
                      {type:"application/json"});
  const a=document.createElement("a"); a.href=URL.createObjectURL(blob);
  a.download="gmpas-layer-presets.json"; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href), 1000);
};
$("#lyPresetImport").onclick=()=>$("#lyPresetFile").click();
$("#lyPresetFile").onchange=async ()=>{
  const f=$("#lyPresetFile").files[0]; $("#lyPresetFile").value="";
  if(!f) return;
  try{
    const d=JSON.parse(await f.text()), got=(d && d.presets) || {};
    const p=pzLoad(), bad=[];
    let n=0;
    for(const [name, st] of Object.entries(got)){
      if(st && Array.isArray(st.layers)){ p[name]=st; n++; } else bad.push(name);
    }
    if(pzStore(p)) pzRender();
    $("#lyhint").textContent=`imported ${n} preset(s)`+
      (bad.length ? `; skipped ${bad.join(", ")} (not a layer stack)` : "");
  }catch(e){ $("#lyhint").textContent="import: "+e.message; }
};
pzRender();
// ------------------------------------------------------------- Hovmöller
// Nothing is read until "compute": a year of hourly files is minutes of I/O,
// and switching the plot menu must not start that. The server answers 202
// with progress while its job reads; the page polls, and a poll never
// outlives the mode, variable or band it was for. The finished image comes
// with the row of every step, so the time slider moves a marker locally.
let hovWant=null, hovPoll=null, hovAxis=null;
function hovParams(){
  const v=id=>$(id).value;
  return {hlat0:v("#hlat0"), hlat1:v("#hlat1"), hlon0:v("#hlon0"), hlon1:v("#hlon1"),
          hs0:v("#hs0"), hs1:v("#hs1"), hmethod:v("#hmethod"), hydir:v("#hydir")};
}
// What the server computes -- method and time direction only change the drawing
function hovKey(){
  const h=hovParams();
  return JSON.stringify([cur&&cur.name, $("#level").value,
                         h.hlat0, h.hlat1, h.hlon0, h.hlon1, h.hs0, h.hs1]);
}
function hovFromView(){
  const b=boxOf(view);
  $("#hlat0").value=Math.max(-90, b[2]).toFixed(2);
  $("#hlat1").value=Math.min(90, b[3]).toFixed(2);
  $("#hlon0").value=b[0].toFixed(2); $("#hlon1").value=b[1].toFixed(2);
  $("#hs0").value=0; $("#hs1").value=Math.max(0, M.steps-1);
  hovEstimate();
}
function hovEstimate(){
  const n=id=>parseFloat($(id).value);
  const dlon=(M.home[1]-M.home[0])/Math.max(1, M.nx-1);
  const dlat=(M.home[3]-M.home[2])/Math.max(1, M.ny-1);
  const cols=Math.max(1, Math.round((n("#hlon1")-n("#hlon0"))/dlon)+1);
  const rows=Math.max(1, Math.round((n("#hlat1")-n("#hlat0"))/dlat)+1);
  const steps=Math.max(0, n("#hs1")-n("#hs0")+1);
  // MPAS: every step reads the whole field, and the bins come from the mesh
  // (as wide as its coarsest cell in the band), so there is no column count
  const mb=M.native ? steps*M.cells*8/1048576 : steps*rows*cols*8/1048576;
  $("#hstep").textContent = `${M.labels[n("#hs0")]??""} \u2192 ${M.labels[n("#hs1")]??""}`;
  if(!isFinite(mb)) return;
  $("#hovhint").textContent=(M.native
      ? `${steps} steps \u00b7 area-weighted bins on the native mesh \u00b7 reads ~`
      : `${steps} steps \u00d7 ~${cols} longitudes \u00b7 reads ~`)+
    (mb>=1024 ? `${(mb/1024).toFixed(1)} GB` : mb<1 ? "<1 MB" : `${mb.toFixed(0)} MB`)+
    (hovWant===hovKey() ? "" : " \u00b7 press compute");
}
function hovMode(on){
  $("#hovbox").style.display = on ? "" : "none";
  if(!on){ clearTimeout(hovPoll); $("#hovmark").style.display="none"; return; }
  if(!$("#hlat0").value) hovFromView();
  hovEstimate();
}
function hovMark(){
  const m=$("#hovmark"), img=$("#plotimg");
  if(!hovAxis || !plotMode() || $("#kind").value!=="hovmoller" || !img.naturalWidth){
    m.style.display="none"; return; }
  const i=(+$("#time").value) - hovAxis.s0;
  if(i<0 || i>=hovAxis.y.length){ m.style.display="none"; return; }
  const ir=img.getBoundingClientRect(), sr=$("#stage").getBoundingClientRect();
  const sx=ir.width/hovAxis.box[2], sy=ir.height/hovAxis.box[3];
  m.style.display="block";
  m.style.left=(ir.left-sr.left+hovAxis.box[0]*sx)+"px";
  m.style.width=((hovAxis.box[1]-hovAxis.box[0])*sx)+"px";
  m.style.top=(ir.top-sr.top+hovAxis.y[i]*sy)+"px";
}
async function drawHov(){
  clearTimeout(hovPoll);
  if(hovWant!==hovKey()){
    $("#hovmark").style.display="none";
    say("set the band and steps, then press compute"); hovEstimate(); return;
  }
  if(drawCtrl) drawCtrl.abort();
  const ctrl = drawCtrl = new AbortController(), key=hovWant;
  try{
    const st=$("#stage");
    const p=new URLSearchParams({var:cur.name, time:$("#time").value,
      level:$("#level").value, kind:"hovmoller", extent:boxOf(view).join(","),
      cmap:$("#cmap").value, w:Math.max(300, st.clientWidth-24),
      h:Math.max(220, st.clientHeight-24), ...hovParams()});
    rangeQ(p);
    const t0=performance.now();
    const r=await fetch("api/plot?"+p, {signal: ctrl.signal});
    if(r.status===202){                 // fetch calls 202 ok: check it first
      const [done, total]=(await r.json()).progress;
      clearTimeout(plotSayTimer);
      say(`Hovm\u00f6ller: reading ${done} / ${total} steps\u2026`);
      $("#hovhint").textContent=`reading ${done} / ${total} steps\u2026`;
      if(!ctrl.signal.aborted)
        hovPoll=setTimeout(()=>{
          if(plotMode() && $("#kind").value==="hovmoller" && hovWant===key) draw(); }, 700);
      return;
    }
    if(!r.ok){
      const err=(await r.json()).error;
      clearTimeout(plotSayTimer); say(err); $("#hovhint").textContent=err;
      hovWant=null; return;
    }
    const nums=h=>(r.headers.get(h)||"").split(",").filter(Boolean).map(Number);
    hovAxis={y:nums("X-Hov-Y"), box:nums("X-Hov-Box"), s0:+$("#hs0").value};
    const url=URL.createObjectURL(await r.blob());
    const img=$("#plotimg"), old=img.src;
    img.onload=()=>{ if(old.startsWith("blob:")) URL.revokeObjectURL(old); hovMark(); };
    img.src=url;
    hovEstimate();
    say(`${cur.label} \u00b7 Hovm\u00f6ller \u00b7 ${Math.round(performance.now()-t0)} ms`);
    clearTimeout(plotSayTimer);
    plotSayTimer=setTimeout(()=>{ if(plotMode()) say(""); }, 2500);
  }catch(e){
    if(e.name==="AbortError") return;
    say("Hovm\u00f6ller failed: "+e);
  }finally{
    if(drawCtrl===ctrl) drawCtrl=null;
  }
}
$("#hovgo").onclick=()=>{ hovWant=hovKey(); hovAxis=null; draw(); };
$("#hovview").onclick=()=>{ hovFromView(); if(plotMode()) draw(); };
// A vertical section along a great circle (MPAS only, gmpas.native). The
// default path runs west to east through the middle of the view.
function secFromView(){
  const b=boxOf(view), lat=(Math.max(-90,b[2])+Math.min(90,b[3]))/2;
  $("#s0lon").value=b[0].toFixed(2); $("#s0lat").value=lat.toFixed(2);
  $("#s1lon").value=b[1].toFixed(2); $("#s1lat").value=lat.toFixed(2);
}
function secMode(on){
  $("#secbox").style.display = on ? "" : "none";
  if(on && !$("#s0lon").value) secFromView();
}
function secParams(){
  const out={};
  ["s0lon","s0lat","s1lon","s1lat"].forEach(k=>{ out[k]=$("#"+k).value; });
  return out;
}
$("#secgo").onclick=()=>{ if(plotMode()) draw(); };
$("#secview").onclick=()=>{ secFromView(); if(plotMode()) draw(); };
["#hlat0","#hlat1","#hlon0","#hlon1","#hs0","#hs1"].forEach(id=>
  $(id).addEventListener("input", ()=>{
    hovEstimate();
    if(hovWant!==hovKey()) $("#hovmark").style.display="none";
  }));
["#hmethod","#hydir"].forEach(id=>$(id).addEventListener("change", ()=>{
  if(plotMode() && $("#kind").value==="hovmoller" && hovWant===hovKey()) draw(); }));
addEventListener("resize", ()=>hovMark());
let plotResize=null;
addEventListener("resize", ()=>{
  if(!plotMode()) return;
  clearTimeout(plotResize); plotResize=setTimeout(draw, 250);
});
// Named, independently-loading animations, one entry per (variable, level,
// extent, cmap, colour range) combination -- keyed the same way the old
// single animCache was. Loading and playing are deliberately decoupled:
// - LOADING is a background fetch loop scoped entirely to its own entry and
//   the params frozen when it started. It never reads `cur`, the level
//   slider, or any other live control again, so switching variables (or
//   panning, or anything else) mid-load can no longer mix frames from two
//   different configurations into one stream, which is what a shared
//   `cur.name` read on every loop iteration used to do.
// - PLAYING is which single entry currently drives #data/#time/#tlab. Any
//   number of entries can be loading at once regardless of which, if any,
//   is playing -- switching what you're looking at never stops another
//   variable's animation from finishing in the background.
const anims=new Map();
let playingKey=null, animTimer=null;
let lastRange=null;

function animParams(){
  return {varName:cur.name, level:$("#level").value, box:boxOf(view),
          cmap:$("#cmap").value, vmin:$("#vmin").value, vmax:$("#vmax").value,
          colour:colourParam()};
}
function animKeyOf(p){
  return JSON.stringify([p.varName, p.level, p.box.map(v=>+v.toFixed(4)),
                         p.cmap, p.vmin, p.vmax, p.colour||""]);
}

function animRow(key, entry){
  const div=document.createElement("div");
  div.className="animrow"+(playingKey===key?" on":"");
  const status=entry.loading ? `${entry.ready}/${entry.total}` : "ready";
  div.innerHTML=
    `<span class="animrow-name" title="${esc(entry.varName)}">${esc(entry.varName)}</span>`+
    `<span class="animrow-status">${status}</span>`+
    `<button class="animrow-play" title="play">${playingKey===key?"\u23f8":"\u25b6"}</button>`+
    `<button class="animrow-clear" title="clear">\u00d7</button>`;
  div.querySelector(".animrow-play").onclick=()=>togglePlay(key);
  div.querySelector(".animrow-clear").onclick=()=>clearAnim(key);
  return div;
}
function renderAnimList(){
  const list=$("#animlist");
  if(list){
    list.innerHTML="";
    for(const [key,entry] of anims) list.appendChild(animRow(key,entry));
  }
  const frames=[...anims.values()].reduce((n,e)=>n+e.ready,0);
  $("#animhint").textContent = anims.size
    ? `${frames} frame${frames===1?"":"s"} across ${anims.size} animation${anims.size>1?"s":""}`
    : "";

  // the top-bar button always reflects the entry for whatever is currently
  // selected, independent of the per-row buttons in the list below
  const btn=$("#anim");
  if(cur){
    const curKey=animKeyOf(animParams());
    const entry=anims.get(curKey);
    const playing=entry && playingKey===curKey;
    // a plot that is not the fast map has no frames to play, and setMode's
    // ruling must survive this refresh rather than be overwritten by it
    btn.disabled = !caps().frames
      || (!!entry && entry.loading && !playing && entry.ready===0);
    // paused while frames still arrive is play again, not "loading": the
    // frames already here play at once
    btn.textContent = playing ? "⏸ pause"
                     : (entry && entry.loading && entry.ready===0) ? "loading…"
                     : "▶ play";
    btn.classList.toggle("on", !!playing);
  }
  panel();
}

async function ensureLoaded(key, params){
  if(anims.has(key)) return anims.get(key);

  let resolveFirst;
  const entry={varName:params.varName, level:params.level, box:params.box,
              cmap:params.cmap, loading:true, ready:0, total:M.steps,
              urls:new Array(M.steps)};
  entry.firstReady=new Promise(res=>{resolveFirst=res});
  entry.resolveFirst=resolveFirst;
  anims.set(key, entry);
  renderAnimList();

  if(M.steps<2){
    say("only one timestep");
    anims.delete(key); resolveFirst(); renderAnimList();
    return entry;
  }

  // Lock the colour range across the run, resolved once now rather than
  // re-read per frame: autoscaling every frame separately makes the
  // sequence flicker and stops frames being comparable.
  let vmin=params.vmin, vmax=params.vmax;
  if(!vmin && !vmax){
    if(!lastRange) await draw();
    [vmin,vmax]=lastRange||[0,1];
  }
  entry.vmin=vmin; entry.vmax=vmax;
  animLoad(key, {...params, vmin, vmax, total:entry.total});
  return entry;
}

async function animLoad(key, params){
  const entry=anims.get(key);
  const urls=entry.urls, n=params.total;
  const fetchBox=outset(params.box);
  const nx=Math.round(M.nx*OUTSET), ny=Math.round(M.ny*OUTSET);
  try{
    for(let i=0;i<n;i++){
      if(!anims.has(key)) return;      // cleared out from under this loop
      const p=new URLSearchParams({var:params.varName, time:i, level:params.level,
        extent:fetchBox.join(","), cmap:params.cmap, nx, ny,
        vmin:params.vmin, vmax:params.vmax, compress:$("#quality").value});
      if(params.colour) p.set("colour", params.colour);
      const r=await fetch("api/frame?"+p);
      if(!r.ok) throw new Error((await r.json()).error);
      urls[i]=URL.createObjectURL(await r.blob());
      await new Promise(res=>{ const im=new Image(); im.onload=im.onerror=res; im.src=urls[i]; });
      if(!anims.has(key)){ urls.forEach(u=>u&&URL.revokeObjectURL(u)); return; }
      // frame 0 is the earliest point playback can usefully start -- resolve
      // as soon as it lands rather than waiting for the whole run
      entry.ready=i+1;
      if(i===0) entry.resolveFirst();
      renderAnimList();
    }
  }catch(e){
    say(`animation for ${params.varName} failed: ${e}`);
    urls.filter(Boolean).forEach(u=>u&&URL.revokeObjectURL(u));
    anims.delete(key);
    entry.resolveFirst();
    if(playingKey===key) stopPlayback();
    renderAnimList();
    return;
  }
  entry.loading=false;
  renderAnimList();
}

function stopPlayback(){
  const was=playingKey;
  playingKey=null; clearInterval(animTimer); animTimer=null; renderAnimList();
  // the status line was the playing one: say it stopped, and how far the
  // frames still loading in the background have got
  const entry=was && anims.get(was);
  $("#animstate").textContent = entry && entry.loading
    ? `paused \u00b7 ${entry.ready}/${entry.total} frames loaded` : "";
}
function startPlaybackOf(key){
  const entry=anims.get(key);
  if(!entry) return;
  playingKey=key;
  clearInterval(animTimer);
  const tick=()=>{
    if(playingKey!==key) return;
    // urls is pre-sized to the full run and filled in as frames arrive, so
    // its own .length is not how many are actually usable yet -- loop over
    // what entry.ready says is loaded so far while still filling, and only
    // then over the whole thing
    const ready=entry.loading ? entry.ready : entry.total;
    if(ready<1) return;
    let i=(+$("#time").value+1)%ready;
    $("#time").value=i; $("#tlab").textContent=M.labels[i];
    $("#data").src=entry.urls[i];
    $("#animstate").textContent = entry.loading
      ? `playing \u00b7 ${i+1}/${ready} rendered (of ${entry.total})`
      : `${i+1} / ${entry.total}`;
  };
  animTimer=setInterval(tick, 1000/(+$("#fps").value||8));
  renderAnimList();
}

// Reflects an entry's frozen settings into the live controls, so what gets
// shown once playback starts matches what the sidebar/colour panel display
// -- used when picking an animation from the list rather than the one for
// whatever is currently selected.
function switchViewToMatch(entry){
  if(cur?.name!==entry.varName){
    const v=M.variables.find(x=>x.name===entry.varName);
    if(v){ cur=v;
      [...$("#vars").children].forEach(d=>d.classList.toggle("on", d.textContent===entry.varName));
    }
  }
  $("#level").value=entry.level; $("#llab").textContent=entry.level;
  $("#cmap").value=entry.cmap;
  view=fit(entry.box); clamp();
  overlay();
}

async function playKey(key, params){
  if(playingKey===key){ stopPlayback(); return; }
  const entry=await ensureLoaded(key, params);
  await entry.firstReady;
  if(entry.ready>0 && playingKey!==key) startPlaybackOf(key);
}
function togglePlay(key){
  if(playingKey===key){ stopPlayback(); return; }
  const entry=anims.get(key);
  if(!entry) return;
  switchViewToMatch(entry);
  startPlaybackOf(key);
}
function clearAnim(key){
  const entry=anims.get(key);
  if(!entry) return;
  if(playingKey===key) stopPlayback();
  entry.urls.forEach(u=>u&&URL.revokeObjectURL(u));
  anims.delete(key);
  renderAnimList();
}

function panel(){
  const b=boxOf(view);
  $("#elon0").placeholder=b[0].toFixed(2); $("#elon1").placeholder=b[1].toFixed(2);
  $("#elat0").placeholder=b[2].toFixed(2); $("#elat1").placeholder=b[3].toFixed(2);
  $("#exthint").textContent=`${b[0].toFixed(2)}, ${b[1].toFixed(2)}, `+
                            `${b[2].toFixed(2)}, ${b[3].toFixed(2)}`;
  $("#fpslab").textContent=$("#fps").value;
  const q=+$("#quality").value;
  $("#qlab").textContent = q<=2?"fast" : q<=5?"balanced" : "small";
}
$("#fps").addEventListener("input", panel);
$("#quality").addEventListener("input", panel);
$("#applyext").onclick = ()=>{
  const bad=["#elon0","#elon1","#elat0","#elat1"].find(id=>{
    const t=$(id).value.trim(); return t!=="" && !isFinite(Number(t)); });
  if(bad){ say(`${$(bad).getAttribute("aria-label")}: ${$(bad).value.trim()} is not a number`);
           return; }
  const g=(id,d)=>{ const v=parseFloat($(id).value); return isFinite(v)?v:d; };
  const b=boxOf(view);
  const box=[g("#elon0",b[0]), g("#elon1",b[1]), g("#elat0",b[2]), g("#elat1",b[3])];
  if(box[1]<=box[0]||box[3]<=box[2]){ say("extent must be min then max"); return; }
  stopPlayback(); view=fit(box); clamp(); overlay(); draw(); panel();
};
$("#copyext").onclick = async ()=>{
  const b=boxOf(view).map(v=>v.toFixed(4)).join(", ");
  const why=await copyText(b);
  say(why ? `${why}: ${b}` : "extent copied");
};
$("#lockrange").onclick = ()=>{
  if(!lastRange) return;
  $("#vmin").value=lastRange[0].toPrecision(6);
  $("#vmax").value=lastRange[1].toPrecision(6);
  stopPlayback(); draw(); panel();
};
$("#clearanim").onclick = ()=>{
  stopPlayback();
  for(const entry of anims.values()) entry.urls.forEach(u=>u&&URL.revokeObjectURL(u));
  anims.clear();
  renderAnimList();
  say("all animations cleared");
};

// The server keeps every frame of a GIF, one byte a pixel, until the file is
// written. Ask before a large one: viewer.GIF_WARN_BYTES, kept in step by
// test_viewer.py. A contour or profile GIF is a figure a step and has its
// own limit on the server.
const GIF_WARN_BYTES=1073741824;
function gifAllowed(){
  if(cur.kinds && $("#kind").value!=="map") return true;
  const held=M.steps*Math.round(M.nx*OUTSET)*Math.round(M.ny*OUTSET);
  return held<=GIF_WARN_BYTES || confirm(
    `This animation has ${M.steps.toLocaleString("en")} frames. Building it holds `+
    `about ${(held/2**30).toFixed(1)} GB in memory on the machine running gmpas, `+
    `and a memory-limited node may kill it.\\n\\nBuild it anyway?`);
}

async function exportAs(kind, label){
  if(kind==="gif" && !gifAllowed()){
    $("#exphint").textContent="animation not built"; return;
  }
  if(rangeProblem()){ $("#exphint").textContent="not exported: "+rangeProblem(); return; }
  const btns=[...document.querySelectorAll("#expfig,#expnc,#expgif")];
  btns.forEach(b=>b.disabled=true);
  $("#exphint").textContent=`building ${label}\u2026`;
  const b=kind==="figure" ? boxOf(view) : outset(boxOf(view));
  const p=new URLSearchParams({var:cur.name, time:$("#time").value,
    level:$("#level").value, extent:b.join(","), cmap:$("#cmap").value,
    style:$("#figstyle").value, fps:$("#fps").value,
    nx:Math.round(M.nx*OUTSET), ny:Math.round(M.ny*OUTSET)});
  rangeQ(p);
  if(cur.kinds){                       // lat/lon: export what is on screen
    p.set("kind", $("#kind").value);
    if($("#kind").value==="layers") p.set("layers", JSON.stringify(LY));
    if(colourParam()) p.set("colour", colourParam());
    const pt=probePt||{lon:view.clon, lat:view.clat};
    p.set("lon", pt.lon); p.set("lat", pt.lat);
    if($("#kind").value==="hovmoller")
      Object.entries(hovParams()).forEach(([k,v])=>p.set(k,v));
    if($("#kind").value==="section")
      Object.entries(secParams()).forEach(([k,v])=>p.set(k,v));
  }
  // A map exported -- a figure or a GIF -- takes the range the screen shows
  // unless one was typed: a figure picking its own differed from the map it
  // was exported from, and a GIF must hold one range for every frame
  if((kind==="gif" || kind==="figure") && !$("#vmin").value && !$("#vmax").value
     && lastRange && !plotMode()){
    p.set("vmin",lastRange[0]); p.set("vmax",lastRange[1]);
  }
  const t0=performance.now();
  try{
    const r=await fetch(`api/export/${kind}?`+p);
    if(!r.ok) throw new Error((await r.json()).error);
    const blob=await r.blob();
    const name=(r.headers.get("Content-Disposition")||"").match(/filename="(.+?)"/);
    const a=document.createElement("a");
    a.href=URL.createObjectURL(blob);
    a.download=name?name[1]:`gmpas.${kind}`;
    a.click(); setTimeout(()=>URL.revokeObjectURL(a.href), 10000);
    $("#exphint").textContent=`${a.download} \u00b7 ${(blob.size/1048576).toFixed(1)} MB `+
                              `\u00b7 ${((performance.now()-t0)/1000).toFixed(1)}s`;
  }catch(e){ $("#exphint").textContent="export failed: "+plain(e); }
  finally{ exportModes(); }       // back as this plot kind has them, not all on
}
$("#expfig").onclick = ()=>exportAs("figure","figure");
$("#expnc").onclick  = ()=>exportAs("netcdf","netCDF");
$("#expgif").onclick = ()=>{ stopPlayback(); exportAs("gif","animation"); };

$("#anim").onclick = async ()=>{
  const params=animParams();
  await playKey(animKeyOf(params), params);
};
$("#fps").oninput = ()=>{ if(playingKey) startPlaybackOf(playingKey); };

let redrawTimer=null;
function schedule(ms){ stopPlayback(); preview(); scalebar(); graticule(); ptMark();
  clearTimeout(redrawTimer);
  redrawTimer=setTimeout(()=>{ overlay(); draw(); }, ms); }

$("#time").oninput = e=>{ $("#tlab").textContent=M.labels[e.target.value];
  if(PT){ ptFollow(); if(PT.series) ptChart(); }   // the panel is about a moment
  if(PT && PT.show==="profile" && PT.profile) ptProfFollow();
  // a Hovmöller already holds every step: moving time only moves its marker
  if(plotMode() && $("#kind").value==="hovmoller"){ hovMark(); return; }
  if(plotMode()){ clearTimeout(redrawTimer); redrawTimer=setTimeout(draw, 120); return; }
  if(playingKey) return;                         // scrubbing during playback
  const entry=anims.get(animKeyOf(animParams()));
  if(entry && entry.urls[e.target.value]){ $("#data").src=entry.urls[e.target.value]; return; }
  draw(); };
$("#level").oninput = e=>{ $("#llab").textContent=e.target.value; stopPlayback();
  // a profile holds every level already: only its marker moves
  if(PT && PT.show==="profile" && PT.profile){ PT.series=null; PT.key=null;
    ptValue(PT.profile.values[+e.target.value]); ptChart(); }
  else ptStale("level changed");
  draw(); };
$("#cmap").onchange = ()=>{ stopPlayback(); draw(); };
// A field with one level has no level to choose: the slider is not shown
function levelShown(){
  const one=(+$("#level").max||0)<1;
  $("#level").style.display = one ? "none" : "";
  $("#lname").parentNode.style.display = one ? "none" : "";
}
// The colour range is checked before it is used: a minimum above the
// maximum, or a word, used to draw a flat field or come back as an error.
// One rule for the boxes, every draw and the exports: a range that fails it
// is not sent at all, so a draw already on its way, or a figure exported
// meanwhile, cannot quietly use a range of its own.
function rangeProblem(){
  const lo=$("#vmin").value.trim(), hi=$("#vmax").value.trim();
  return (lo && !isFinite(+lo)) ? `${lo} is not a number`
       : (hi && !isFinite(+hi)) ? `${hi} is not a number`
       : (lo && hi && +lo>=+hi) ? `the colour range runs from low to high: ${lo} is not below ${hi}`
       : "";
}
function rangeQ(p){
  if(rangeProblem()) return;
  if($("#vmin").value) p.set("vmin",$("#vmin").value);
  if($("#vmax").value) p.set("vmax",$("#vmax").value);
}
function rangeChanged(){
  const bad=rangeProblem();
  $("#vmin").classList.toggle("bad", !!bad); $("#vmax").classList.toggle("bad", !!bad);
  if(bad){ say(bad); return; }
  draw();
}
$("#vmin").onchange = rangeChanged; $("#vmax").onchange = rangeChanged;
$("#reset").onclick = ()=>{ $("#vmin").value=""; $("#vmax").value="";
  $("#vmin").classList.remove("bad"); $("#vmax").classList.remove("bad"); draw(); };
$("#home").onclick = ()=>{ view={...home}; clamp(); schedule(0); };
$("#theme").onclick = ()=>{
  const t = themeNow()==="light" ? "dark" : "light";
  document.documentElement.dataset.theme = t;
  try{ localStorage.setItem("gmpas-theme", t); }catch(e){}
  themeLabel();
};
themeLabel();

// ncview-style keys. Each one does exactly what its control does -- it moves
// the slider and fires the slider's own handler, or clicks the button -- so
// the keyboard and the mouse can never disagree about what happened.
function nudge(id, by, to){
  const el=$(id); if(!el || el.disabled) return false;
  const lo=+el.min, hi=+el.max, now=+el.value;
  const next = to===undefined ? Math.max(lo, Math.min(hi, now+by)) : to;
  if(next===now) return true;
  el.value=next; el.dispatchEvent(new Event("input"));
  return true;
}
function stepVar(by){
  const rows=[...$("#vars").children].filter(d=>d.offsetParent!==null && d.onclick);
  if(!rows.length) return;
  const at=rows.findIndex(d=>d.classList.contains("on"));
  const next=rows[(at<0 ? 0 : (at+by+rows.length)%rows.length)];
  next.click(); next.scrollIntoView({block:"nearest"});
}
document.addEventListener("keydown", e=>{
  if(e.ctrlKey || e.altKey || e.metaKey) return;
  const t=e.target, tag=(t && t.tagName)||"";
  if(tag==="INPUT" && t.type!=="range" && t.type!=="checkbox" ||
     tag==="TEXTAREA" || tag==="SELECT" || (t && t.isContentEditable)) return;
  // a focused slider other than time moves itself with the arrow keys, as
  // any slider does; only time's own keys are the page's
  if(tag==="INPUT" && t.type==="range" && t.id!=="time" &&
     ["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Home","End","PageUp","PageDown"]
       .includes(e.key)) return;
  const help=$("#keyhelp");
  if(e.key==="?"){ help.classList.toggle("on"); e.preventDefault(); return; }
  if(e.key==="Escape" && help.classList.contains("on")){ help.classList.remove("on"); return; }
  const timeKey=["ArrowLeft","ArrowRight","Home","End"].includes(e.key);
  if(timeKey && playingKey) stopPlayback();        // stepping by hand ends playback
  let done=true;
  switch(e.key){
    case "ArrowLeft":  nudge("#time", -1); break;
    case "ArrowRight": nudge("#time", +1); break;
    case "Home":       nudge("#time", 0, +$("#time").min); break;
    case "End":        nudge("#time", 0, +$("#time").max); break;
    case "ArrowUp":    nudge("#level", +1); break;
    case "ArrowDown":  nudge("#level", -1); break;
    case "[":          stepVar(-1); break;
    case "]":          stepVar(+1); break;
    case " ":          if(playingKey) stopPlayback(); else $("#anim").click(); break;
    case "+": case "=": if(!plotMode()) nudge("#zoom", +50); break;
    case "-": case "_": if(!plotMode()) nudge("#zoom", -50); break;
    case "r":          if(!plotMode()) $("#home").click(); break;
    default: done=false;
  }
  if(done) e.preventDefault();
});
$("#zoom").oninput = e=>{ view.w = home.w/Math.pow(2, e.target.value/100);
                          clamp(); schedule(180); };

$("#wrap").onwheel = ev=>{
  ev.preventDefault();
  const r=$("#wrap").getBoundingClientRect();   // untransformed reference
  const fx=(ev.clientX-r.left)/r.width, fy=(ev.clientY-r.top)/r.height;
  const b=boxOf(view);
  const lon=b[0]+fx*(b[1]-b[0]), lat=b[3]-fy*(b[3]-b[2]);
  const k=Math.exp(ev.deltaY*0.0015);        // continuous, not stepped
  const nw=Math.min(home.w, Math.max(home.w/Math.pow(2,ZMAX/100), view.w*k));
  const s=nw/view.w;
  view.clon = lon + (view.clon-lon)*s;       // keep the cursor point fixed
  view.clat = lat + (view.clat-lat)*s;
  view.w = nw;
  clamp(); schedule(160);
};

let drag=null;
let lastClickPx=null;      // where a projected probe was clicked: see ptPlace
// Letting go of a drag has to be handled everywhere it can happen, not just
// on pointerup. A drag begun on the map used to become the browser's own
// image drag: that fires pointercancel instead of pointerup, so `drag` was
// never cleared and the map then followed the cursor around the screen with
// no button held. The images are `draggable="false"` now so it should not
// arise -- and this still ends the drag if anything else takes the pointer.
function endDrag(){
  const moved = drag && drag.moved;
  drag = null;
  $("#wrap").classList.remove("drag");
  return moved;
}
$("#wrap").onpointerdown = ev=>{
  if(ev.button !== 0) return;         // right/middle: not a pan, and the
                                      // context menu would swallow the up
  ev.preventDefault();                // no text selection, no image drag
  drag={x:ev.clientX, y:ev.clientY, clon:view.clon, clat:view.clat, moved:false,
        plon:P&&P.plon, plat:P&&P.plat};
  try{ $("#wrap").setPointerCapture(ev.pointerId); }catch(e){}   // may refuse
  $("#wrap").classList.add("drag");
};
$("#wrap").onpointermove = ev=>{
  if(!drag) return;
  // The button was released somewhere we never heard about -- a pointerup
  // outside the window, a capture lost to something else. Stop, rather than
  // panning for the rest of the session.
  if(ev.buttons === 0){ if(endDrag()) schedule(0); return; }
  const r=$("#wrap").getBoundingClientRect(), b=boxOf(view);
  const dx=(ev.clientX-drag.x)/r.width*(b[1]-b[0]);
  const dy=(ev.clientY-drag.y)/r.height*(b[3]-b[2]);
  if(Math.abs(ev.clientX-drag.x)+Math.abs(ev.clientY-drag.y)>3) drag.moved=true;
  if(globe()){
    // the globe turns under the cursor: metres at the centre -> degrees of arc.
    // Nothing is previewed (a rotation is not an image transform); the exact
    // frame comes when the button is let go.
    const deg=180/Math.PI/EARTH_A;
    P.plon=((drag.plon - dx*deg + 540)%360)-180;
    P.plat=Math.max(-90, Math.min(90, drag.plat - dy*deg));
    return;
  }
  view.clon=drag.clon-dx; view.clat=drag.clat+dy;
  clamp(); preview(); scalebar(); graticule(); ptMark();
  if(!covers(rendered, boxOf(view))) schedule(90);   // ran past the margin
};
$("#wrap").onpointercancel = ()=>{ if(endDrag()) schedule(0); };
$("#wrap").ondragstart = ev=>ev.preventDefault();
$("#wrap").onpointerup = async ev=>{
  const moved=endDrag();
  if(moved){ schedule(globe() ? 150 : 0); return; }
  if(!cur) return;
  const r=$("#wrap").getBoundingClientRect(), b=boxOf(view);
  let lon=b[0]+((ev.clientX-r.left)/r.width)*(b[1]-b[0]);
  let lat=b[3]-((ev.clientY-r.top)/r.height)*(b[3]-b[2]);
  lastClickPx={x:ev.clientX, y:ev.clientY};
  if(P){                        // lon/lat above are metres: invert on the server
    const q=projQ(new URLSearchParams({x:lon, y:lat, tol:(b[1]-b[0])/r.width}));
    const u=await (await fetch("api/unproject?"+q)).json();
    if(!u.on){ $("#probe2").textContent="off the map"; return; }
    lon=u.lon; lat=u.lat;
  }
  probePt={lon, lat};
  const q=new URLSearchParams({lon,lat,var:cur.name,
    time:$("#time").value,level:$("#level").value});
  const res=await fetch("api/probe?"+q);
  const d=await res.json();
  if(!res.ok || d.value===undefined){      // lat/lon has no derived probe
    const why=(d && d.error) ? String(d.error).replace(/^[A-Za-z]*Error: /, "")
                             : "no value here";
    $("#probe2").textContent=why;
    if(PT) $("#pthint").textContent=why;
    return;
  }
  if(d.cell<0){                            // beyond a regional grid or mesh
    $("#probe2").textContent="outside the data";
    // the panel showed the last point: left open it read as this one
    if(PT) ptClose();
    say("that point is outside the data");
    return;
  }
  $("#probe2").innerHTML=`cell ${d.cell}<br>${d.lat}\u00b0, ${d.lon}\u00b0<br>`+
    `<b>${d.value===null ? "no data" : d.value.toPrecision(6)}</b>`;
  ptOpen(lon, lat, d);
};
$("#grid").onchange = ()=>{ graticule(); ptMark(); };
function relayout(){
  if(!M || !view) return;      // the observer fires once before the page has booted
  layout(); scalebar(); graticule(); ptMark(); ptClamp(); }
addEventListener("resize", relayout);
// The stage also changes size without the window doing so: the toolbar
// wrapping to a second line, a panel opening. Sized only at load and on window
// resize, the map box kept its first height and was cut off at top and bottom.
if(window.ResizeObserver) new ResizeObserver(relayout).observe($("#stage"));
// ------------------------------------------------------------ point panel
// ncview's gesture: click the map, and this location's numbers are one button
// away. The value is instant -- the step is already in hand -- but the series
// is one read per file, so it is asked for, not assumed, and the server
// answers 202 with a count while it reads.
let PT=null;                 // {lon, lat, cell, key, series, log}
let ptPoll=null, ptDrag=null;

function ptKey(){ return JSON.stringify([cur&&cur.name, $("#level").value,
                                         PT&&PT.lon, PT&&PT.lat]); }
// The panel is about one place at one moment, and both of those change under
// it: the time slider moves, the variable list is clicked. Every readout it
// shows is stamped with which step it belongs to, and anything that stops
// being true is cleared rather than left to be believed.
function ptTitle(d){
  const what = d.element==="vertex" ? ` \u00b7 vertex ${d.vertex}`
             : d.cell>=0 ? ` \u00b7 cell ${d.cell}` : "";
  $("#pttitle").textContent=`${d.lat}\u00b0, ${d.lon}\u00b0`+what;
}
function ptOpen(lon, lat, d){
  if(!caps().probe) return;
  const box=$("#point");
  const moved=PT && PT.placed;
  // a profile on screen follows the click: the next point's column replaces it
  const again=PT && PT.show==="profile" && PT.profile;
  PT={lon, lat, cell:d.cell, series:null, log:PT?PT.log:false, key:null,
      placed:moved, snapped:{lon:+d.lon, lat:+d.lat}, var:cur.name,
      profile:null, show:"series"};
  ptProfOffer();
  box.style.display="block";
  ptTitle(d);
  ptValue(d.value);
  $("#ptchart").style.display="none";
  const onVertex = cur.element==="vertex";
  $("#pthint").textContent = onVertex ? "a time series is offered for cell fields"
                                      : "the value here, through the run";
  $("#ptgo").disabled=onVertex;
  $("#ptstop").style.display="none";
  clearTimeout(ptPoll);
  if(!moved) ptPlace(lon, lat);
  ptClamp();
  ptMark();
  ptWarm();
  if(again && cur.levels>1) ptProfile();
}
// The reader processes take about half a second to start, and that used to
// land on the first series asked for. The panel being open is the earliest
// honest sign one is coming; starting them now spends that half second while
// the user is reading the value instead. Debounced: dragging the point across
// the map is one intent, not thirty.
let ptWarmTimer=null;
function ptWarm(){
  if(!caps().probe) return;
  clearTimeout(ptWarmTimer);
  ptWarmTimer=setTimeout(()=>{ fetch("api/series?warm=1").catch(()=>{}); }, 250);
}
// Beside the point, on whichever side has room -- never on top of the cross
// it just drew, and never parked in a corner over the data.
function ptPlace(lon, lat){
  const box=$("#point"), st=$("#stage").getBoundingClientRect();
  const wr=$("#wrap").getBoundingClientRect(), b=boxOf(view);
  const w=box.offsetWidth||330, h=box.offsetHeight||170, pad=12;
  let px=wr.left-st.left+(lon-b[0])/(b[1]-b[0])*wr.width;
  let py=wr.top-st.top+(b[3]-lat)/(b[3]-b[2])*wr.height;
  if(P && lastClickPx){ px=lastClickPx.x-st.left; py=lastClickPx.y-st.top; }
  if(!isFinite(px)||!isFinite(py)){ px=pad; py=pad; }
  let x=px+pad, y=py+pad;
  if(x+w>st.width-pad) x=px-w-pad;            // flip to the other side
  if(y+h>st.height-pad) y=py-h-pad;
  box.style.left=Math.max(pad, Math.min(st.width-w-pad, x))+"px";
  box.style.top=Math.max(pad, Math.min(st.height-h-pad, y))+"px";
}
// A resized window must not clip the panel away, dragged or not
function ptClamp(){
  const box=$("#point"); if(!PT) return;
  const st=$("#stage").getBoundingClientRect();
  const w=box.offsetWidth||330, h=box.offsetHeight||170;
  const x=parseFloat(box.style.left)||0, y=parseFloat(box.style.top)||0;
  box.style.left=Math.max(0, Math.min(st.width-w, x))+"px";
  box.style.top=Math.max(0, Math.min(st.height-h, y))+"px";
}
// The headline value, always stamped with the step it came from
function ptValue(value, step){
  const at=(step===undefined) ? (+$("#time").value) : step;
  const text=(value===null||value===undefined||!isFinite(value))
    ? "no data" : (+value).toPrecision(6);
  $("#ptnow").innerHTML=`${esc(cur?cur.label:"")}<br><b>${text}</b>`+
    `<span class="at"> at ${esc(M.labels[at]||"")}</span>`;
}
// The slider moved: the panel's number belongs to the new step, not the old
let ptValueTimer=null;
function ptFollow(){
  if(!PT || plotMode()) return;
  const step=+$("#time").value;
  if(PT.series && PT.series.values && !PT.series.preview){
    ptValue(PT.series.values[step], step);      // already in hand, no request
    return;
  }
  clearTimeout(ptValueTimer);
  ptValueTimer=setTimeout(async ()=>{
    if(!PT || !cur) return;
    const q=new URLSearchParams({lon:PT.lon, lat:PT.lat, var:cur.name,
                                 time:step, level:$("#level").value});
    try{
      const r=await fetch("api/probe?"+q);
      if(!r.ok) return;
      const d=await r.json();
      if(PT && +$("#time").value===step) ptValue(d.value, step);
    }catch(e){ /* a stale probe is not worth a message */ }
  }, 120);
}
function ptClose(){
  ptCancel();                                // do not read for a closed panel
  clearTimeout(ptPoll); PT=null;
  $("#point").style.display="none"; $("#ptmark").style.display="none";
}
// Stopping matters on a shared machine: every read holds its own pool of
// file-opening processes, and a misclick on a three-thousand file run would
// otherwise keep them all busy for nobody.
function ptCancel(){
  clearTimeout(ptPoll);
  $("#ptstop").style.display="none";
  if(!PT || !cur) return;
  const q=new URLSearchParams({lon:PT.lon, lat:PT.lat, var:cur.name,
                               level:$("#level").value, stop:1});
  fetch("api/series?"+q).catch(()=>{});     // best effort; the panel is going
}
$("#ptstop").onclick=()=>{
  ptCancel();
  if(PT){ PT.key=null; $("#ptgo").disabled=false;
          $("#pthint").textContent="stopped"; }
};
// the clicked point, marked on the map: a cross, redrawn wherever the view goes
function ptMark(){
  const m=$("#ptmark");
  if(!PT || plotMode() || P || !$("#wrap").clientWidth){ m.style.display="none"; return; }
  const b=boxOf(view), w=$("#wrap").clientWidth, h=$("#wrap").clientHeight;
  let lon=PT.lon;
  while(lon<b[0]-180) lon+=360;              // the same point, one turn along
  while(lon>b[1]+180) lon-=360;
  const x=(lon-b[0])/(b[1]-b[0])*w, y=(b[3]-PT.lat)/(b[3]-b[2])*h;
  if(x<0||y<0||x>w||y>h){ m.style.display="none"; return; }
  m.style.display="block"; m.style.left="0"; m.style.top="0";
  const arms=m.querySelectorAll("i");
  arms[0].style.cssText=`left:${x-6}px;top:${y}px;width:13px;height:1px`;
  arms[1].style.cssText=`left:${x}px;top:${y-6}px;width:1px;height:13px`;
}
async function ptSeries(){
  if(!PT || !cur) return;
  const key=ptKey();
  PT.key=key;
  $("#ptgo").disabled=true;
  const q=new URLSearchParams({lon:PT.lon, lat:PT.lat, var:cur.name,
                               level:$("#level").value});
  try{
    const r=await fetch("api/series?"+q);
    if(r.status===202){                      // fetch calls 202 ok: check first
      const body=await r.json();
      const [done,total]=body.progress;
      // a preview arrives long before the full read: draw it rather than
      // making the user watch a counter
      if(body.values){
        PT.series=body; PT.show="series"; ptChart();
        const n=body.values.filter(v=>v!==null).length;
        $("#pthint").textContent=`preview: ${n} of ${total} steps\u2026`;
      }else{
        $("#pthint").textContent=`reading ${done} / ${total}\u2026`;
      }
      $("#ptstop").style.display="";           // it is reading: offer to stop
      // quick while there is nothing to look at, slower once there is
      ptPoll=setTimeout(()=>{
        if(PT && ptKey()===key) ptSeries();
        else if(PT){ $("#ptgo").disabled=false;   // the point or field moved
                     $("#ptstop").style.display="none"; }
      // A warm pool reads sixty files in ~45 ms, so a 150 ms first poll was
      // most of the wait for a short run. Ask again almost at once, then back
      // off once it is clear this is a long read.
      }, body.values ? 500 : (done ? 150 : 60));
      return;
    }
    if(!r.ok){
      $("#pthint").textContent=(await r.json()).error;
      $("#ptgo").disabled=false; return;
    }
    const body=await r.json();
    if(body.state==="error" || !body.values){    // belt and braces: say what
      $("#pthint").textContent=body.error||"the series could not be read";
      $("#ptgo").disabled=false; return;         // the server knew, not a
    }                                            // TypeError from undefined
    if(!PT || ptKey()!==key) return;         // moved on while it read
    PT.series=body; PT.show="series";
    $("#pthint").textContent=ptSummary(body);
    $("#ptgo").disabled=false;
    $("#ptstop").style.display="none";
    ptChart();
  }catch(e){
    $("#pthint").textContent="series failed: "+e;
    $("#ptgo").disabled=false;
  }
}
// ---- the column under the point: every level at this step, value across and
// level up, drawn in the series' own chart. One small read, so it follows the
// time slider and the next click without being asked again.
function ptProfOffer(){
  // a derived expression and a single-level field have no column to read
  const on=!!cur && cur.levels>1 && !!varNamed(cur.name);
  $("#ptprof").style.display = on ? "" : "none";
}
let ptProfTimer=null;
async function ptProfile(){
  if(!PT || !cur) return;
  const step=+$("#time").value, name=cur.name, at=[PT.lon, PT.lat];
  const q=new URLSearchParams({lon:PT.lon, lat:PT.lat, var:name, time:step});
  try{
    const r=await fetch("api/profile?"+q);
    const body=await r.json();
    if(!r.ok){ $("#pthint").textContent=
      String(body.error).replace(/^[A-Za-z]*Error: /, ""); return; }
    // the point, the field or the step moved on while it read
    if(!PT || !cur || cur.name!==name || PT.lon!==at[0] || PT.lat!==at[1] ||
       +$("#time").value!==step) return;
    clearTimeout(ptPoll); $("#ptgo").disabled=false; $("#ptstop").style.display="none";
    PT.profile=body; PT.show="profile";
    $("#pthint").textContent=ptSummary(body);
    ptChart();
  }catch(e){ $("#pthint").textContent="profile failed: "+e; }
}
function ptProfFollow(){                 // the time slider moved
  clearTimeout(ptProfTimer);
  ptProfTimer=setTimeout(ptProfile, 120);
}
function ptShownData(){ return PT && (PT.show==="profile" ? PT.profile : PT.series); }
function ptProfChart(){
  const svg=$("#ptchart"), body=PT.profile;
  const W=314, H=150, L=52, R=8, T=8, B=18;
  const vals=body.values, levs=body.levels;
  const finite=vals.filter(x=>x!==null);
  if(!finite.length){ svg.style.display="none";
    $("#pthint").textContent="no data in this column"; return; }
  let lo=Math.min(...finite), hi=Math.max(...finite);
  const logOK=PT.log && lo>0;
  if(PT.log && !logOK) $("#pthint").textContent=
    "log needs values above zero \u2014 drawn linear";
  const tr=v=>logOK ? Math.log10(v) : v;
  let tlo=tr(lo), thi=tr(hi);
  if(thi-tlo < 1e-12){ tlo-=0.5; thi+=0.5; }
  let zlo=Math.min(...levs), zhi=Math.max(...levs);
  if(zhi-zlo < 1e-12){ zlo-=0.5; zhi+=0.5; }
  const x=v=>L+(tr(v)-tlo)/(thi-tlo)*(W-L-R);
  // up is up: a pressure axis (down) puts its largest value at the bottom
  const y=z=>{ const t=(z-zlo)/(zhi-zlo); return T+(body.down ? t : 1-t)*(H-T-B); };
  const f=n=>Math.abs(n)>=1e4||(n!==0&&Math.abs(n)<1e-3)
    ? n.toExponential(1) : (+n.toPrecision(4)).toString();
  let d="", pen=false;
  vals.forEach((v,i)=>{
    if(v===null){ pen=false; return; }
    d+=(pen?"L":"M")+x(v).toFixed(1)+" "+y(levs[i]).toFixed(1)+" "; pen=true;
  });
  const ticks=[0, 0.5, 1].map(t=>{
    const z=zlo+(zhi-zlo)*t, yy=y(z);
    return `<text x="${L-5}" y="${(yy+3).toFixed(1)}" text-anchor="end">${f(z)}</text>`+
           `<line class="ax" x1="${L}" y1="${yy.toFixed(1)}" `+
           `x2="${L+3}" y2="${yy.toFixed(1)}"/>`;
  });
  // the level the map is showing, as a rule across and a dot on the line
  const k=+$("#level").value, onLine=k<vals.length && vals[k]!==null;
  const ky=k<levs.length ? y(levs[k]) : null;
  const ends=logOK ? [lo, hi] : [tlo, thi];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML=
    `<line class="ax" x1="${L}" y1="${T}" x2="${L}" y2="${H-B}"/>`+
    `<line class="ax" x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}"/>`+
    ticks.join("")+
    `<text x="${L}" y="${H-6}">${f(ends[0])}</text>`+
    `<text x="${W-R}" y="${H-6}" text-anchor="end">${f(ends[1])}</text>`+
    `<text x="${(L+W-R)/2}" y="${H-6}" text-anchor="middle">`+
      `${esc(body.axis)}${body.axis_units ? " ["+esc(body.axis_units)+"]" : ""}`+
      ` \u2191</text>`+
    (ky!==null ? `<line class="now" x1="${L}" y1="${ky.toFixed(1)}" `+
                 `x2="${W-R}" y2="${ky.toFixed(1)}"/>` : "")+
    `<path class="ln" d="${d.trim()}"/>`+
    (onLine ? `<circle class="lev" cx="${x(vals[k]).toFixed(1)}" `+
              `cy="${ky.toFixed(1)}" r="2.6"/>` : "")+
    `<rect class="hit" x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}"/>`;
  svg.style.display="block";
  const nearest=ev=>{
    const r=svg.getBoundingClientRect();
    const py=(ev.clientY-r.top)/r.height*H;
    let best=0, gap=Infinity;
    levs.forEach((z,i)=>{ const g=Math.abs(y(z)-py); if(g<gap){ gap=g; best=i; } });
    return best;
  };
  const hit=svg.querySelector(".hit");
  hit.onmousemove=ev=>{ const i=nearest(ev), v=vals[i];
    $("#pthint").textContent=`level ${i} \u00b7 ${f(levs[i])} ${body.axis_units} \u00b7 `+
                             (v===null ? "no data" : f(v)); };
  hit.onmouseleave=()=>{ $("#pthint").textContent=ptSummary(body); };
  // click a level on the profile and the map goes there
  hit.onclick=ev=>{ nudge("#level", 0, nearest(ev)); };
}
function ptSummary(body){
  if(body.levels){
    const v=body.values.filter(x=>x!==null);
    if(!v.length) return "no data in this column";
    const g=x=>Math.abs(x)>=1e4||(x!==0&&Math.abs(x)<1e-3)
      ? x.toExponential(2) : x.toPrecision(4);
    return `${v.length} levels \u00b7 ${body.time} \u00b7 min ${g(Math.min(...v))} `+
           `\u00b7 max ${g(Math.max(...v))}`;
  }
  const v=body.values.filter(x=>x!==null);
  if(!v.length) return "no data at this point";
  const mean=v.reduce((a,b)=>a+b,0)/v.length;
  const f=x=>Math.abs(x)>=1e4||(x!==0&&Math.abs(x)<1e-3)
    ? x.toExponential(2) : x.toPrecision(4);
  // A preview's statistics are a sample's statistics. Saying "100 steps" for
  // a run of 1500 reads as a finished answer, so it says which it is -- every
  // time it is written, not only the first.
  const head = body.preview
    ? `preview: ${v.length} of ${body.values.length} steps \u00b7 sampled`
    : `${v.length} steps`;
  return `${head} \u00b7 min ${f(Math.min(...v))} \u00b7 `+
         `mean ${f(mean)} \u00b7 max ${f(Math.max(...v))}`;
}
// A small SVG rather than a plotted PNG: it redraws on hover and on the time
// slider without asking the server for anything.
function ptChart(){
  // a chart makes the panel taller: keep it inside the map once it has grown,
  // or its log/copy/save buttons end up under the colour bar
  requestAnimationFrame(ptClamp);
  if(PT && PT.show==="profile" && PT.profile) return ptProfChart();
  const svg=$("#ptchart"), body=PT&&PT.series;
  if(!body){ svg.style.display="none"; return; }
  const W=314, H=150, L=52, R=6, T=8, B=18;   // L fits "0.008264", which
                                             // clipped its leading zero at 38
  const vals=body.values;
  const finite=vals.filter(x=>x!==null);
  if(!finite.length){ svg.style.display="none"; return; }
  let lo=Math.min(...finite), hi=Math.max(...finite);
  // a log axis needs positive values; say so rather than quietly drawing linear
  const logOK=PT.log && lo>0;
  if(PT.log && !logOK) $("#pthint").textContent=
    "log needs values above zero \u2014 drawn linear";
  const tr=x=>logOK ? Math.log10(x) : x;
  let tlo=tr(lo), thi=tr(hi);
  if(thi-tlo < 1e-12){ tlo-=0.5; thi+=0.5; }
  const x=i=>L+(vals.length<2 ? 0 : i/(vals.length-1)*(W-L-R));
  const y=v=>T+(1-(tr(v)-tlo)/(thi-tlo))*(H-T-B);
  const f=n=>Math.abs(n)>=1e4||(n!==0&&Math.abs(n)<1e-3)
    ? n.toExponential(1) : (+n.toPrecision(4)).toString();
  // A gap means two different things. In a finished series a null is missing
  // data and the line must break at it. In a preview the nulls are merely
  // steps not read yet, and breaking at them draws a hundred isolated
  // move-commands -- which renders as an empty box. So a preview joins its
  // samples up and marks them, and says in the hint that it is coarse.
  const coarse=!!body.preview;
  let d="", pen=false, dots="";
  vals.forEach((v,i)=>{
    if(v===null){ if(!coarse) pen=false; return; }
    d+=(pen?"L":"M")+x(i).toFixed(1)+" "+y(v).toFixed(1)+" "; pen=true;
    if(coarse) dots+=`<circle class="pt" cx="${x(i).toFixed(1)}" `+
                     `cy="${y(v).toFixed(1)}" r="1.4"/>`;
  });
  const step=+$("#time").value;
  const nowX=(step>=0 && step<vals.length) ? x(step) : null;
  // three labels, not two: with only the ends there is no sense of the middle
  const ticks=[0, 0.5, 1].map(t=>{
    const value=logOK ? Math.pow(10, tlo+(thi-tlo)*t) : tlo+(thi-tlo)*t;
    const yy=T+(1-t)*(H-T-B);
    return `<text x="${L-5}" y="${(yy+3).toFixed(1)}" text-anchor="end">`+
           `${f(value)}</text>`+
           `<line class="ax" x1="${L}" y1="${yy.toFixed(1)}" `+
           `x2="${L+3}" y2="${yy.toFixed(1)}"/>`;
  });
  const ends=[body.labels[0]||"", body.labels[vals.length-1]||""];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML=
    `<line class="ax" x1="${L}" y1="${T}" x2="${L}" y2="${H-B}"/>`+
    `<line class="ax" x1="${L}" y1="${H-B}" x2="${W-R}" y2="${H-B}"/>`+
    ticks.join("")+
    `<text x="${L}" y="${H-6}">${esc(ends[0].slice(0,16))}</text>`+
    `<text x="${W-R}" y="${H-6}" text-anchor="end">${esc(ends[1].slice(0,16))}</text>`+
    (nowX!==null ? `<line class="now" x1="${nowX.toFixed(1)}" y1="${T}" `+
                   `x2="${nowX.toFixed(1)}" y2="${H-B}"/>` : "")+
    `<path class="ln${coarse?" coarse":""}" d="${d.trim()}"/>`+dots+
    `<rect class="hit" x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}"/>`;
  svg.style.display="block";
  svg.querySelector(".hit").onmousemove=ev=>{
    const r=svg.getBoundingClientRect();
    const frac=(ev.clientX-r.left)/r.width*W;
    const i=Math.round((frac-L)/(W-L-R)*(vals.length-1));
    if(i<0||i>=vals.length) return;
    const v=vals[i];
    const missing = coarse ? "not read yet" : "no data";
    $("#pthint").textContent=`${body.labels[i]} \u00b7 `+
                             (v===null ? missing : f(v));
  };
  svg.querySelector(".hit").onmouseleave=()=>{
    $("#pthint").textContent=ptSummary(body); };
}
// the panel belongs to the map; a plot has no point to mark
function ptShown(on){
  if(!PT) return;
  $("#point").style.display = on ? "block" : "none";
  if(on) ptMark(); else $("#ptmark").style.display="none";
}
// the point still stands, the numbers no longer do
function ptStale(why){
  clearTimeout(ptPoll);
  if(!PT) return;
  PT.series=null; PT.key=null; PT.profile=null; PT.show="series";
  $("#ptchart").style.display="none";
  $("#ptgo").disabled=false;                 // a read in flight is abandoned,
  $("#ptstop").style.display="none";         // so the button must come back
  $("#pthint").textContent=`${why} \u2014 read it again`;
}
// The variable changed under the panel: its title, its value and its chart
// were all about the old one. Re-probe the same place for the new field.
async function ptRefresh(){
  if(!PT || !cur || plotMode()) return;
  const again=PT.show==="profile" && PT.profile;
  ptStale("variable changed");
  PT.var=cur.name;
  ptProfOffer();
  if(again && cur.levels>1 && varNamed(cur.name)) ptProfile();
  $("#ptnow").innerHTML=`${esc(cur.label)}<br><b>\u2026</b>`;
  const q=new URLSearchParams({lon:PT.lon, lat:PT.lat, var:cur.name,
                               time:$("#time").value, level:$("#level").value});
  try{
    const r=await fetch("api/probe?"+q);
    if(!r.ok){ $("#pthint").textContent=(await r.json()).error||"probe failed";
               $("#ptnow").innerHTML=`${esc(cur.label)}<br><b>no data</b>`; return; }
    const d=await r.json();
    if(!PT || cur.name!==PT.var) return;
    PT.cell=d.cell; PT.snapped={lon:+d.lon, lat:+d.lat};
    ptTitle(d);
    ptValue(d.value);
  }catch(e){ $("#pthint").textContent="probe failed: "+e; }
}
async function ptAt(lon, lat, what){
  if(!cur) return;
  if(plotMode()){
    scriptSay("a place is marked on the map, and a figure is on screen: "+
              "go back to the map first", true);
    return;
  }
  // the same place, in the longitudes this file uses (210 for -150, or back)
  if(!P && M.home){
    if(lon<M.home[0] && lon+360<=M.home[1]+1e-9) lon+=360;
    else if(lon>M.home[1] && lon-360>=M.home[0]-1e-9) lon-=360;
  }
  lastClickPx=null; probePt={lon, lat};
  const q=new URLSearchParams({lon, lat, var:cur.name,
    time:$("#time").value, level:$("#level").value});
  const res=await fetch("api/probe?"+q), d=await res.json();
  if(!res.ok || d.value===undefined){
    scriptSay(String((d && d.error) || "no value there"), true); return; }
  ptOpen(lon, lat, d);
  if(what==="profile") ptProfile(); else if(what==="series") ptSeries();
}
// mark(x.max()): the answer's own field, step and level, which need not be
// the map's. When they are, the place is probed as a click would be; when not,
// the panel shows the answer's value rather than the map's field there
function ptAnswer(d, name, step, level){
  if(name===cur.name && step===+$("#time").value && level===+$("#level").value)
    return ptAt(d.lon, d.lat, "mark");
  if(plotMode()) return ptAt(d.lon, d.lat, "mark");
  ptOpen(d.lon, d.lat, {lon:(+d.lon).toFixed(2), lat:(+d.lat).toFixed(2),
                        value:d.value, cell:-1});
  const lv=levelsOf(name)>1 ? ` \u00b7 level ${level}` : "";
  $("#ptnow").innerHTML=`${esc(name)}${lv}<br><b>${(+d.value).toPrecision(6)}</b>`+
    `<span class="at"> at ${esc(M.labels[step]||"")}</span>`;
  $("#ptgo").disabled=true; $("#ptprof").disabled=true;
  $("#pthint").textContent="the answer\u2019s field, not the one on the map";
}
$("#ptgo").onclick=ptSeries;
$("#ptprof").onclick=ptProfile;
$("#ptclose").onclick=ptClose;
$("#ptlog").onclick=()=>{
  const shown=ptShownData();
  if(!shown) return;
  const v=shown.values.filter(x=>x!==null);
  if(!PT.log && (!v.length || Math.min(...v)<=0)){
    // lighting the button over a linear line is the lie; decline out loud
    $("#pthint").textContent="log needs values above zero \u2014 this one "+
                             "reaches "+(v.length?Math.min(...v):"nothing");
    return;
  }
  PT.log=!PT.log;
  $("#ptlog").classList.toggle("on", PT.log);
  ptChart();
};
function ptRows(){
  const body=ptShownData();
  if(!body) return null;
  if(body.levels){
    const unit=body.axis_units ? ` [${body.axis_units}]` : "";
    const head=`# ${cur.label} at ${body.lat}, ${body.lon}, ${body.time}\\n`+
               `level,${body.axis}${unit},value\\n`;
    const rows=body.levels.map((z,i)=>
      `${i},${z},${body.values[i]===null?"":body.values[i]}`);
    return {text:head+rows.join("\\n")+"\\n", n:rows.length, what:"profile"};
  }
  if(body.preview){
    // 1400 empty rows labelled "1500 rows copied" is not an export
    $("#pthint").textContent="still a preview \u2014 wait for the full series";
    return null;
  }
  const head=`# ${cur.label} at ${body.lat}, ${body.lon}\\ntime,value\\n`;
  const rows=body.labels.map((t,i)=>`${t},${body.values[i]===null?"":body.values[i]}`);
  return {text:head+rows.join("\\n")+"\\n", n:rows.length};
}
// Saving works everywhere; the clipboard does not exist over plain HTTP,
// which is exactly the --host 0.0.0.0 tunnel this tool documents.
$("#ptsave").onclick=()=>{
  const out=ptRows(); if(!out) return;
  const name=`${(cur.name||"series").replace(/[^A-Za-z0-9._-]+/g,"_")}_`+
             (out.what ? out.what+"_" : "")+
             `${PT.snapped.lat}_${PT.snapped.lon}.csv`;
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([out.text], {type:"text/csv"}));
  a.download=name; a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href), 10000);
  $("#pthint").textContent=`${out.n} rows \u2192 ${name}`;
};
$("#ptcsv").onclick=async ()=>{
  const out=ptRows(); if(!out) return;
  try{
    if(!navigator.clipboard) throw new Error("no clipboard over plain HTTP");
    await navigator.clipboard.writeText(out.text);
    $("#pthint").textContent=`${out.n} rows copied`;
  }catch(e){
    $("#pthint").textContent="the clipboard is not available here \u2014 "+
                             "use save instead";
  }
};
// dragged by its title bar, with the pointer capture the map drag uses
$("#pthead").onpointerdown=ev=>{
  if(ev.target.closest("#ptclose")) return;   // the close button is not a handle
  const box=$("#point"), r=box.getBoundingClientRect();
  const st=$("#stage").getBoundingClientRect();
  ptDrag={dx:ev.clientX-r.left, dy:ev.clientY-r.top, st};
  $("#pthead").setPointerCapture(ev.pointerId);
};
$("#pthead").onpointermove=ev=>{
  if(!ptDrag) return;
  const box=$("#point"), st=ptDrag.st;
  const x=Math.max(0, Math.min(st.width-box.offsetWidth,
                               ev.clientX-st.left-ptDrag.dx));
  const y=Math.max(0, Math.min(st.height-box.offsetHeight,
                               ev.clientY-st.top-ptDrag.dy));
  box.style.left=x+"px"; box.style.top=y+"px";
};
$("#pthead").onpointerup=()=>{ ptDrag=null; };

$("#dimsApply").onclick=async()=>{
  $("#dimshint").textContent="applying…";
  if(!await dimsSend(DIMS)) return;           // the hint holds the reason
  $("#dimshint").textContent="";
  await dimsAfter();
};
$("#dimsAuto").onclick=async()=>{             // forget mine, read the file again
  DIMS={};
  try{ localStorage.removeItem(dimsKey()); }catch(e){}
  if(!await dimsSend({})) return;
  await dimsAfter();
};
async function dimsAfter(){
  $("#stage").style.visibility="";
  home=fit(M.home); view={...home}; rendered=null;
  layout(); subtitle(); fillVars();
  if(M.setup && M.setup.doubts.length) dimsNotice(M.setup.doubts);
  else { $("#dimswhy").textContent="which dimension is which"; dimsForm(); }
  const first=M.variables.find(v=>!v.static) ?? M.variables[0];
  if(first) pick(first.name);
}
// A name, a label or a time label comes from a file or from what was typed:
// it is text, and is escaped wherever markup is built around it.
const esc=s=>String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;")
                      .replace(/"/g,"&quot;").replace(/'/g,"&#39;");

foldBoot();
boot();
</script></body></html>
"""

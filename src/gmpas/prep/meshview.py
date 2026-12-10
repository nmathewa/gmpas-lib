"""Browse a mesh file on its own, with no model output anywhere near it.

`gmpas view` is built on a `Series`: it opens a run, finds the mesh alongside
it, and every route it serves is about a variable at a timestep. That is the
wrong shape for a mesh you have just generated and want to look at, which has
no run and no timesteps at all.

So this is the mesh-only half, and it starts from `MpasMesh.load()` -- the only
thing that has to succeed. The fields it draws are derived from geometry that
the mesh cache already holds, so nothing is computed twice:

    cell_width_km   where the mesh refines (mesh.cell_width_km)
    cell_area_km2   the same information as an area, for sizing work

The scale for each is fixed once from the whole mesh rather than autoscaled per
view, so a refinement band keeps its colour while you pan.

`gmpas view` is untouched: the rendering plumbing here is imported from it --
`ViewIndex`, the palette PNG encoder, the coastline overlay and `bind` -- and
none of it is modified.
"""

from __future__ import annotations

import json
import sys
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..cache import BuildCache
from ..mesh import MpasMesh
from ..viewer import (
    OVERLAY_MAX_PX,
    PageHandler,
    ViewIndex,
    _compress,
    _error_reply,
    _frame_slot,
    _overlay,
    _png,
    _px,
    bind,
    new_token,
    ramp,
    reach_lines,
)
from .layout import page

#: the one colormap this section uses. Sequential and perceptually uniform,
#: which is what a width field wants; there is nothing here to diverge about.
CMAP = "viridis"

#: fields derivable from mesh geometry alone -- label, and how to get it. Both
#: come off arrays the mesh cache already holds, so neither costs a rebuild.
FIELDS = {
    "cell_width_km": ("cell width (km)", lambda m: m.cell_width_km),
    "cell_area_km2": ("cell area (km²)", lambda m: np.asarray(m.area_cell) / 1.0e6),
}


class MeshViewer:
    """Everything the mesh-only routes need, built once at startup."""

    def __init__(self, mesh_path, nx: int = 1200, ny: int = 700):
        # Accepts an already-loaded mesh as well as a path. The dashboard shows
        # a run's data page and its mesh page side by side, and both are the
        # same mesh -- loading it twice meant two of every derived structure,
        # including two KD-trees, which on a large mesh is the single most
        # expensive thing either page does.
        self.mesh = (mesh_path if isinstance(mesh_path, MpasMesh)
                     else MpasMesh.load(mesh_path))
        self.nx, self.ny = nx, ny
        self.home = self.mesh.extent
        self._views = BuildCache()
        self._overlays = BuildCache()
        self._values: dict[str, np.ndarray] = {}
        self._limits: dict[str, tuple[float, float]] = {}

    # -- fields ----------------------------------------------------------

    def values(self, field: str) -> np.ndarray:
        """The cell array for one field, computed once and kept."""
        if field not in FIELDS:
            raise KeyError(f"unknown mesh field: {field}, "
                           f"expected one of {', '.join(FIELDS)}")
        if field not in self._values:
            self._values[field] = np.asarray(FIELDS[field][1](self.mesh))
        return self._values[field]

    def limits(self, field: str) -> tuple[float, float]:
        """(min, max) over the whole mesh for one field, without keeping it.

        `describe()` needs these for every field at once, but the page only
        ever renders one at a time. Going through `values()` would leave every
        field's full-length array resident for the life of the process -- two
        of them, and each is 8 bytes per cell, which on a 41M-cell mesh is most
        of a gigabyte to populate a sidebar. So the array is built, reduced,
        and dropped, unless something else already had a reason to keep it.
        """
        if field not in self._limits:
            v = (self._values[field] if field in self._values
                 else np.asarray(FIELDS[field][1](self.mesh)))
            self._limits[field] = (float(np.nanmin(v)), float(np.nanmax(v)))
        return self._limits[field]

    def describe(self) -> dict:
        fields = []
        for name, (label, _) in FIELDS.items():
            vmin, vmax = self.limits(name)
            fields.append({
                "name": name,
                "label": label,
                # fixed, whole-mesh limits: the front end has no vmin/vmax box
                # because there is nothing view-dependent to tune
                "vmin": vmin,
                "vmax": vmax,
            })
        cells, edges = int(self.mesh.n_cells), int(self.mesh.n_edges)
        coverage = round(self.mesh.coverage * 100, 1)
        regional = not self.mesh.is_global
        width = next(f for f in fields if f["name"] == "cell_width_km")
        return {
            "file": self.mesh.path.name,
            "cells": cells,
            "edges": edges,
            "regional": regional,
            "coverage": coverage,
            # the sidebar is data-driven now, so a step with no cells or edges
            # can reuse the same shell rather than fork it
            "subtitle": f"{cells:,} cells · {'regional' if regional else 'global'}"
                        f" · {coverage}% of its sphere",
            "facts_label": "mesh",
            "stats": [
                ["cells", f"{cells:,}"],
                ["edges", f"{edges:,}"],
                ["coverage", f"{coverage}%"],
                ["width min", f"{width['vmin']:.4g} km"],
                ["width max", f"{width['vmax']:.4g} km"],
            ],
            "home": list(self.home),
            "nx": self.nx,
            "ny": self.ny,
            "cmap": CMAP,
            "ramp": ramp(CMAP),
            "fields": fields,
        }

    # -- frames ----------------------------------------------------------

    def view(self, extent, nx=None, ny=None) -> ViewIndex:
        nx, ny = nx or self.nx, ny or self.ny
        key = (*(round(float(v), 6) for v in extent), nx, ny)
        return self._views.get(key, lambda: ViewIndex(self.mesh, extent, nx, ny))

    def overlay(self, extent, nx=None, ny=None) -> bytes:
        nx, ny = nx or self.nx, ny or self.ny
        key = (*(round(float(v), 6) for v in extent), nx, ny)
        return self._overlays.get(key, lambda: _overlay(extent, nx, ny))

    def frame(self, field: str, extent, nx=None, ny=None,
              compress: int = 1) -> tuple[bytes, float, float]:
        v = self.values(field)
        img = self.view(extent, nx, ny).frame(v)
        # whole-mesh limits, so they are the same for every view of this field
        # -- reducing over the full cell array again on each frame is a pass
        # over every cell in the mesh to re-derive two constants
        lo, hi = self.limits(field)
        return _png(img, CMAP, lo, hi, compress), lo, hi


# ------------------------------------------------------------------ serving


def _handler(viewer: MeshViewer, html: str):
    class Handler(PageHandler):
        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    return self._send(html.encode(), "text/html; charset=utf-8")
                if url.path == "/api/meta":
                    return self._send(json.dumps(viewer.describe()).encode(),
                                      "application/json")
                if url.path == "/api/frame":
                    extent = [float(v) for v in q["extent"].split(",")]
                    with _frame_slot(_px(q, "nx"), _px(q, "ny")):
                        png, lo, hi = viewer.frame(
                            q.get("field", "cell_width_km"), extent,
                            _px(q, "nx"),
                            _px(q, "ny"),
                            _compress(q),
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Range", f"{lo},{hi}")
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    return self.wfile.write(png)
                if url.path == "/api/overlay":
                    extent = [float(v) for v in q["extent"].split(",")]
                    size = [min(_px(q, k) or OVERLAY_MAX_PX, OVERLAY_MAX_PX)
                            if q.get(k) else None for k in ("nx", "ny")]
                    with _frame_slot(*size):
                        return self._send(viewer.overlay(extent, *size), "image/png")
            except Exception as exc:                      # surface, don't hang
                return _error_reply(self, exc)
            self.send_error(404)

    return Handler


def serve(mesh_path, port: int = 8765, nx: int = 1200, ny: int = 700,
          host: str = "127.0.0.1",
          strict_port: bool = False, token=True):
    """Start the mesh viewer and block until interrupted.

    Same tunnelling rules as `gmpas view`: loopback is right on a laptop and
    wrong on a compute node, where an SSH tunnel lands on the login node.
    """
    viewer = MeshViewer(mesh_path, nx=nx, ny=ny)
    token = new_token() if token is True else (token or None)
    server = bind(_handler(viewer, page(f"gmpas prep view · {viewer.mesh.path.name}")),
                  port, host=host, strict=strict_port, token=token)
    port = server.server_address[1]

    width = viewer.values("cell_width_km")
    kind = "regional" if not viewer.mesh.is_global else "global"
    print(f"{viewer.mesh.n_cells:,} cells, {viewer.mesh.n_edges:,} edges, {kind} — "
          f"cell width {width.min():.3g} to {width.max():.3g} km")

    # reach_lines rather than a hand-rolled banner: this one still printed
    # "<login-node>" for the reader to substitute, and could not tell a login
    # node from a compute node. The shared one reads the scheduler's own
    # environment and prints a command with nothing left to fill in.
    for line in reach_lines(host, port, token):
        print(line)
    print("ctrl-c to stop")
    sys.stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()

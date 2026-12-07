"""The mesh page: an MPAS mesh on its own, with no output data.

`gmpas view` serves it beside a run, and `gmpas prep view MESH` alone. It
reuses the viewer's plumbing (`ViewIndex`, the palette PNG encoder, the
coastline overlay, `bind`) by importing it, never by changing it.

`layout.page()` is the shared browser layout for this section: the same map,
graticule, scale bar and extent box, with a slot for whatever controls a page
needs. The tools that make and change meshes -- create-region, hfun,
generate, scale, relocate -- are the gmpas_tools add-on
(`pip install "gmpas[tools]"`); the hfun page is theirs.
"""

from __future__ import annotations

from .layout import page
from .meshview import MeshViewer, serve

__all__ = ["MeshViewer", "page", "serve"]

"""Fields on MPAS vertices: vorticity, and the rest of the dual mesh.

MPAS staggers its fields: most on cells, the normal wind on edges, and the
quantities built from a circulation -- vorticity -- on vertices, the corners
where three cells meet. A vertex's own area is the triangle joining the
centres of those three cells (`cellsOnVertex`), so a vertex field is drawn
as the file's value on each such triangle, with nothing averaged or moved.

A pixel is placed in two steps. Its cell is the one the viewer already
finds (the nearest cell centre, which on an MPAS mesh is the Voronoi cell);
its vertex is the one of that cell's corners whose triangle contains it.
Every point of a cell lies in one of its corners' triangles, except at the
outer boundary of a regional mesh, where a corner can lack one of its three
cells; such a point takes the nearest of the cell's corners instead.

The connectivity this needs is not in the mesh cache (changing that cache
would rebuild it for everyone, 12 GB at 3.75 km): it is a cache of its own
beside it, `<mesh cache>.vertices-v1`, built from the mesh file the first
time a vertex field is drawn and memory-mapped after that.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import netcdf
from .mesh import BUILD_CHUNK, MpasMesh, _sweep_partials, cache_path

VERSION = "vertices-v1"
#: what a vertex field needs from the mesh file
NEEDS = ("cellsOnVertex", "verticesOnCell", "nEdgesOnCell", "lonVertex", "latVertex")
_ARRAYS = ("cells_on_vertex", "vertices_on_cell", "lon_vertex", "lat_vertex")


@dataclass
class Vertices:
    """A mesh's dual: each vertex's three cells, each cell's vertices.

    Indices are 0-based; -1 is "none" (a corner past a cell's own count, or a
    corner's missing cell at a regional mesh's boundary)."""

    cells_on_vertex: np.ndarray     # (nVertices, 3) int32
    vertices_on_cell: np.ndarray    # (nCells, maxEdges) int32
    lon_vertex: np.ndarray          # (nVertices,) degrees, -180..180
    lat_vertex: np.ndarray          # (nVertices,)

    @property
    def n_vertices(self) -> int:
        return int(self.cells_on_vertex.shape[0])


def sidecar_path(mesh: MpasMesh) -> Path:
    cache = cache_path(mesh.path)
    return cache.parent / f"{cache.name}.{VERSION}"


def missing(path: Path) -> list[str]:
    """What the mesh file lacks for vertex fields (nothing: [])."""
    import netCDF4

    with netcdf.LOCK, netCDF4.Dataset(path) as nc:
        return [n for n in NEEDS if n not in nc.variables]


def built(mesh: MpasMesh) -> bool:
    """Whether the mesh's dual is already in its cache."""
    return (sidecar_path(mesh) / "meta.json").exists()


def check(mesh: MpasMesh) -> None:
    """Raise ValueError naming what the mesh file lacks for vertex fields."""
    lacks = missing(mesh.path)
    if lacks:
        raise ValueError(
            f"vertex fields need {', '.join(lacks)} from the mesh file, which "
            f"{mesh.path.name} does not have: pass a mesh (grid, static or init) "
            f"file that does, with -m")


def load(mesh: MpasMesh, progress=None) -> Vertices:
    """The mesh's dual, from its cache, built first if it is not there yet.
    `progress(done, total)` follows a build. Raises ValueError naming what
    the mesh file lacks."""
    where = sidecar_path(mesh)
    if not built(mesh):
        check(mesh)
        _build(mesh.path, where, progress)
    return Vertices(**{name: np.load(where / f"{name}.npy", mmap_mode="r")
                       for name in _ARRAYS})


def _build(path: Path, where: Path, progress=None) -> None:
    """Read the connectivity in blocks into .npy files, in a folder of its
    own that is renamed into place only when complete."""
    import netCDF4
    from numpy.lib.format import open_memmap

    from .timing import Progress

    try:
        where.parent.mkdir(parents=True, exist_ok=True)
        _sweep_partials(where)
        tmp = Path(tempfile.mkdtemp(prefix=where.name + ".partial-", dir=where.parent))
    except PermissionError:
        # a shared, read-only mesh cache (an HPC group folder) is the usual case
        raise ValueError(
            f"vertex fields need their connectivity cached beside the mesh cache, "
            f"and {where.parent} cannot be written: set GMPAS_CACHE_DIR to a folder "
            f"that can (the mesh cache is rebuilt or copied there)") from None
    (tmp / "builder").write_text(f"{os.uname().nodename} {os.getpid()}\n")
    print(f"gmpas: building the vertex connectivity of {path.name} at {where} "
          f"(first vertex field drawn on this mesh)", file=sys.stderr)
    try:
        with netcdf.LOCK, netCDF4.Dataset(path) as nc:
            nc.set_auto_mask(False)
            n_v = len(nc.dimensions["nVertices"])
            n_c = len(nc.dimensions["nCells"])
            max_e = nc.variables["verticesOnCell"].shape[1]
            out = {
                "cells_on_vertex": open_memmap(tmp / "cells_on_vertex.npy", "w+",
                                               np.int32, (n_v, 3)),
                "vertices_on_cell": open_memmap(tmp / "vertices_on_cell.npy", "w+",
                                                np.int32, (n_c, max_e)),
                "lon_vertex": open_memmap(tmp / "lon_vertex.npy", "w+", np.float64, (n_v,)),
                "lat_vertex": open_memmap(tmp / "lat_vertex.npy", "w+", np.float64, (n_v,)),
            }
            blocks = list(range(0, n_v, BUILD_CHUNK)) + list(range(0, n_c, BUILD_CHUNK))
            bar = Progress(len(blocks), unit="block")
            done = 0
            for i in range(0, n_v, BUILD_CHUNK):
                j = min(i + BUILD_CHUNK, n_v)
                # 1-based in the file, 0 for "no cell": 0-based here, -1 for none
                out["cells_on_vertex"][i:j] = \
                    nc.variables["cellsOnVertex"][i:j].astype(np.int64) - 1
                out["lon_vertex"][i:j] = \
                    (np.degrees(nc.variables["lonVertex"][i:j]) + 180.0) % 360.0 - 180.0
                out["lat_vertex"][i:j] = np.degrees(nc.variables["latVertex"][i:j])
                done += 1
                bar.advance()
                if progress is not None:
                    progress(done, len(blocks))
            for i in range(0, n_c, BUILD_CHUNK):
                j = min(i + BUILD_CHUNK, n_c)
                voc = nc.variables["verticesOnCell"][i:j].astype(np.int64) - 1
                edges = nc.variables["nEdgesOnCell"][i:j].astype(np.int64)
                voc[np.arange(max_e)[None, :] >= edges[:, None]] = -1
                out["vertices_on_cell"][i:j] = voc
                done += 1
                bar.advance()
                if progress is not None:
                    progress(done, len(blocks))
            for arr in out.values():
                arr.flush()
            del out
        (tmp / "meta.json").write_text(json.dumps({"version": VERSION,
                                                   "n_vertices": n_v, "n_cells": n_c}))
        (tmp / "builder").unlink(missing_ok=True)
        if where.exists():                     # built meanwhile by someone else
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            tmp.rename(where)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _xyz(lon, lat) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def pick(mesh: MpasMesh, verts: Vertices, points: np.ndarray,
         cells: np.ndarray) -> np.ndarray:
    """The vertex whose triangle holds each point: `points` are unit-sphere
    (n, 3), `cells` the cell each one is in. Exact inside the mesh; at a
    regional mesh's outer boundary, the nearest of the cell's corners."""
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    out = np.empty(cells.size, dtype=np.int64)
    centres = np.asarray(mesh.xyz_cell, dtype=np.float64)
    # in blocks: the candidates are (n, maxEdges, 3, 3) floats
    block = 200_000
    for s in range(0, cells.size, block):
        p = points[s:s + block]
        cand = np.asarray(verts.vertices_on_cell[cells[s:s + block]], dtype=np.int64)
        has = cand >= 0
        tri = np.asarray(verts.cells_on_vertex[np.where(has, cand, 0)], dtype=np.int64)
        whole = has & (tri >= 0).all(-1)
        corner = [centres[np.where(tri[..., k] >= 0, tri[..., k], 0)] for k in range(3)]
        q = p[:, None, :]
        sides = [np.einsum("...i,...i", np.cross(corner[k], corner[(k + 1) % 3]), q)
                 for k in range(3)]
        inside = whole & (((sides[0] >= 0) & (sides[1] >= 0) & (sides[2] >= 0))
                          | ((sides[0] <= 0) & (sides[1] <= 0) & (sides[2] <= 0)))
        found = inside.any(1)
        first = cand[np.arange(cand.shape[0]), inside.argmax(1)]
        if not found.all():
            # a regional boundary: the nearest of the cell's own corners
            lost = ~found
            near = cand[lost]
            vxyz = _xyz(np.asarray(verts.lon_vertex)[np.where(near >= 0, near, 0)],
                        np.asarray(verts.lat_vertex)[np.where(near >= 0, near, 0)])
            d = np.where(near >= 0, np.einsum("...i,...i", vxyz, p[lost][:, None, :]),
                         -np.inf)
            first[lost] = near[np.arange(near.shape[0]), d.argmax(1)]
        out[s:s + block] = first
    return out

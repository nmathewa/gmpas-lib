"""Rasterize a native MPAS field by exact Voronoi lookup.

Polygon rendering costs O(nCells): a 2-million-cell global mesh means two
million matplotlib paths, and it crawls regardless of how the geometry was
cached. Rasterizing costs O(pixels) instead, so cost stops depending on mesh
size altogether -- a refined mesh renders as fast as a coarse one.

The lookup is exact rather than approximate. An MPAS mesh is a spherical
Voronoi tessellation of the cell centres, which *means* every point belongs to
the cell whose centre is nearest. So a single KD-tree nearest-neighbour query
gives the containing cell with no polygon clipping and no interpolation -- the
rendered value in each pixel is the model's own cell value, not a blend.

The same query is what a conservative remap needs: supersample a target cell,
look up which source cells the samples land in, and the sample counts are area
weights. That is the `convert` half of this project, sharing this machinery.
"""

from __future__ import annotations

import numpy as np

from . import timing
from .mesh import MpasMesh

#: above this many cells, polygon rendering stops being the faster option
RASTER_THRESHOLD = 150_000


def target_grid(extent: tuple[float, float, float, float], nx: int, ny: int):
    """Pixel-centre lon/lat arrays for a regular lat-lon target."""
    lon_min, lon_max, lat_min, lat_max = extent
    dx = (lon_max - lon_min) / nx
    dy = (lat_max - lat_min) / ny
    lon = lon_min + dx * (np.arange(nx) + 0.5)
    lat = lat_min + dy * (np.arange(ny) + 0.5)
    return lon, lat


def grid_points(extent: tuple[float, float, float, float], nx: int, ny: int):
    """Unit vectors for every pixel centre of a lat-lon grid, (ny*nx, 3).

    A lat-lon grid is separable -- longitude varies along x only, latitude
    along y only -- so the sines and cosines are nx + ny of them, combined by
    outer product, rather than the 2*nx*ny a meshgrid would take them for. At
    a 4K window with the render outset that is 16 million pixels, where the
    difference is most of the time spent building a view.

    Bit-identical to the meshgrid form, not merely close: the same products of
    the same doubles, in the same order.
    """
    lon, lat = target_grid(extent, nx, ny)
    lon_r, lat_r = np.radians(lon), np.radians(lat)
    cos_lon, sin_lon = np.cos(lon_r), np.sin(lon_r)
    cos_lat, sin_lat = np.cos(lat_r), np.sin(lat_r)
    pts = np.empty((lat.size, lon.size, 3), dtype=np.float64)
    np.outer(cos_lat, cos_lon, out=pts[..., 0])
    np.outer(cos_lat, sin_lon, out=pts[..., 1])
    pts[..., 2] = sin_lat[:, None]
    return pts.reshape(-1, 3)


def rasterize(mesh: MpasMesh, values: np.ndarray,
              extent: tuple[float, float, float, float] | None = None,
              nx: int = 1600, ny: int = 900, mask_outside: bool = True):
    """Sample a cell-centred field onto a regular lat-lon pixel grid.

    Returns (image, lon, lat). `image` is (ny, nx), oriented for imshow with
    origin="lower". Cells are sampled, never interpolated, so discrete fields
    and sharp gradients survive intact.

    For a regional mesh, pixels falling outside the mesh would otherwise snap to
    the nearest boundary cell and smear it across the whole frame; mask_outside
    blanks anything further from a cell centre than that cell's own radius.
    """
    with timing.step("raster.rasterize", px=nx * ny):
        return _rasterize(mesh, values, extent, nx, ny, mask_outside)


def _rasterize(mesh, values, extent, nx, ny, mask_outside):
    extent = extent or mesh.extent
    lon, lat = target_grid(extent, nx, ny)
    pts = grid_points(extent, nx, ny)

    values = np.asarray(values, dtype=np.float64)

    if not mask_outside:
        _, idx = mesh.tree().query(pts, workers=-1)
        return values[idx].reshape(ny, nx), lon, lat

    idx, too_far = _pixel_cells(mesh, pts)
    img = values[idx].reshape(ny, nx)
    return np.where(too_far.reshape(ny, nx), np.nan, img), lon, lat


def rasterize_vertices(mesh: MpasMesh, values: np.ndarray,
                       extent: tuple[float, float, float, float] | None = None,
                       nx: int = 1600, ny: int = 900):
    """`rasterize` for a field on vertices: each pixel takes the vertex whose
    triangle holds it (gmpas.vertices), blank where the map has no cell."""
    from . import vertices as _vertices

    extent = extent or mesh.extent
    lon, lat = target_grid(extent, nx, ny)
    pts = grid_points(extent, nx, ny)
    idx, too_far = _pixel_cells(mesh, pts)
    on = ~too_far
    vidx = np.zeros(idx.shape, dtype=np.int64)
    vidx[on] = _vertices.pick(mesh, _vertices.load(mesh), pts[on], idx[on])
    img = np.asarray(values, dtype=np.float64)[vidx].reshape(ny, nx)
    return np.where(too_far.reshape(ny, nx), np.nan, img), lon, lat


def _pixel_cells(mesh: MpasMesh, pts: np.ndarray):
    """The cell under each pixel, and which pixels are off the mesh."""
    # A cell's own radius, in metres, converted to an angle on the sphere this
    # mesh is actually on -- not on Earth. Reduced-radius ("small planet") runs
    # are a real MPAS configuration, and dividing their metres by Earth's
    # radius would understate every cell's angular size by the radius ratio,
    # blanking almost the whole domain.
    radius = np.sqrt(mesh.area_cell / np.pi) / mesh.sphere_radius

    # Bound the search at the largest cell's own cutoff. Every pixel beyond it
    # would be blanked anyway, so the result is unchanged -- but an unbounded
    # nearest-neighbour query on a point far outside the mesh cannot prune, and
    # backtracks across the whole tree. Plotting a regional mesh on a wider
    # frame spends nearly all its time on empty space without this: measured
    # 132.5 s against 0.56 s on a 414k-cell mesh drawn at global extent.
    dist, idx = mesh.tree().query(pts, workers=-1,
                                  distance_upper_bound=2.0 * float(radius.max()))

    # points with no neighbour inside the bound come back as idx == nCells
    missing = idx >= mesh.n_cells
    idx = np.where(missing, 0, idx)
    return idx, missing | (dist > 2.0 * radius[idx])


def should_raster(mesh: MpasMesh, method: str = "auto") -> bool:
    """Whether to take the raster path, given a `auto` | `poly` | `raster` choice."""
    if method == "raster":
        return True
    if method == "poly":
        return False
    if method != "auto":
        raise ValueError(f"method must be 'auto', 'poly' or 'raster', not {method!r}")
    return mesh.n_cells >= RASTER_THRESHOLD

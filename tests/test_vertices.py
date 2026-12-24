"""Fields on MPAS vertices (vorticity): drawn on each vertex's own triangle.

The mesh here is a real spherical Voronoi diagram, so every vertex is the
corner of exactly three cells and its triangle (`cellsOnVertex`) is the
Delaunay triangle MPAS's dual is made of. What is checked is the file's own
value at the vertex whose triangle holds the point -- read with netCDF4.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest
import xarray as xr

from gmpas import vertices as V

R = 6_371_229.0


def _fibonacci(n):
    i = np.arange(n) + 0.5
    lat = np.arcsin(1 - 2 * i / n)
    lon = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], -1)


def voronoi_run(path, n=400, steps=2, cells_on_vertex=True):
    """A global MPAS-shaped file from scipy's spherical Voronoi diagram, with
    a cell field `t2m` and a vertex field `vorticity` (distinct per vertex)."""
    from scipy.spatial import SphericalVoronoi

    pts = _fibonacci(n)
    sv = SphericalVoronoi(pts, radius=1.0)
    sv.sort_vertices_of_regions()
    regions = sv.regions
    nv = len(sv.vertices)
    max_e = max(len(r) for r in regions)
    voc = np.zeros((n, max_e), np.int32)
    for c, r in enumerate(regions):
        voc[c, :len(r)] = np.asarray(r) + 1
    cov = np.zeros((nv, 3), np.int32)
    seen = np.zeros(nv, int)
    for c, r in enumerate(regions):
        for v in r:
            cov[v, seen[v]] = c + 1
            seen[v] += 1
    assert (seen == 3).all()                      # a true dual: three cells each
    edges = sorted({tuple(sorted((r[k], r[(k + 1) % len(r)])))
                    for r in regions for k in range(len(r))})
    voe = np.asarray(edges, np.int32) + 1
    mid = sv.vertices[voe[:, 0] - 1] + sv.vertices[voe[:, 1] - 1]
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)

    def lonlat(xyz):
        return np.arctan2(xyz[:, 1], xyz[:, 0]) % (2 * np.pi), np.arcsin(xyz[:, 2])

    lon_c, lat_c = lonlat(pts)
    lon_v, lat_v = lonlat(sv.vertices)
    lon_e, lat_e = lonlat(mid)
    rng = np.random.default_rng(0)
    data = {
        "latCell": ("nCells", lat_c), "lonCell": ("nCells", lon_c),
        "xCell": ("nCells", pts[:, 0] * R), "yCell": ("nCells", pts[:, 1] * R),
        "zCell": ("nCells", pts[:, 2] * R),
        "areaCell": ("nCells", sv.calculate_areas() * R * R),
        "nEdgesOnCell": ("nCells", np.array([len(r) for r in regions], np.int32)),
        "verticesOnCell": (("nCells", "maxEdges"), voc),
        "latVertex": ("nVertices", lat_v), "lonVertex": ("nVertices", lon_v),
        "verticesOnEdge": (("nEdges", "TWO"), voe),
        "latEdge": ("nEdges", lat_e), "lonEdge": ("nEdges", lon_e),
        "angleEdge": ("nEdges", np.zeros(len(voe))),
        "t2m": (("Time", "nCells"), 280 + rng.random((steps, n))),
        "vorticity": (("Time", "nVertices"),
                      np.arange(steps * nv, dtype=np.float64).reshape(steps, nv) * 1e-6),
        "xtime": (("Time", "StrLen"), np.array(
            [list(f"2012-01-01_{h:02d}:00:00".ljust(64)) for h in range(steps)], "S1")),
    }
    if cells_on_vertex:
        data["cellsOnVertex"] = (("nVertices", "vertexDegree"), cov)
    xr.Dataset(data, attrs={"sphere_radius": R, "on_a_sphere": "YES"}).to_netcdf(path)
    return path, sv


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return voronoi_run(tmp_path_factory.mktemp("vort") / "history.2012-01-01_00.00.00.nc")


@pytest.fixture
def viewer(run, tmp_path, monkeypatch):
    from gmpas.viewer import Viewer

    v = Viewer(run[0], nx=120, ny=60)
    yield v
    v.close()


def _centroids(sv, cov):
    """A point well inside each vertex's triangle: its three centres' mean."""
    c = sv.points[cov - 1].mean(axis=1)
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def test_each_point_goes_to_the_vertex_whose_triangle_holds_it(run, viewer):
    path, sv = run
    with netCDF4.Dataset(path) as nc:
        cov = nc["cellsOnVertex"][:]
    inside = _centroids(sv, cov)
    cells = viewer.mesh.tree().query(inside)[1]
    picked = V.pick(viewer.mesh, viewer.vertices(), inside, cells)
    assert (picked == np.arange(len(cov))).all()


def test_a_click_is_the_files_value_at_that_vertex(run, viewer):
    path, sv = run
    with netCDF4.Dataset(path) as nc:
        cov = nc["cellsOnVertex"][:]
        vort = nc["vorticity"][1, :]
    for v in (0, 17, len(cov) // 2, len(cov) - 1):
        p = _centroids(sv, cov)[v]
        lon, lat = np.degrees(np.arctan2(p[1], p[0])), np.degrees(np.arcsin(p[2]))
        got = viewer.probe(lon, lat, "vorticity", 1, 0)
        assert got["element"] == "vertex" and got["vertex"] == v
        assert got["value"] == float(vort[v])


def test_a_vertex_field_is_offered_as_a_map_and_drawn(viewer):
    meta = viewer.describe()
    entry = next(x for x in meta["variables"] if x["name"] == "vorticity")
    assert entry["element"] == "vertex" and entry["kinds"] == ["map"]
    png, lo, hi = viewer.frame("vorticity", 1, 0, (-180, 180, -90, 90), "viridis",
                               None, None)
    assert png[:4] == b"\x89PNG" and hi > lo


def test_the_largest_vertex_value_in_a_box_is_the_largest_there(viewer):
    verts = viewer.vertices()
    box = (0.0, 90.0, 0.0, 60.0)
    got = viewer.extreme("vorticity", 1, 0, box, "max")
    values = viewer.values("vorticity", 1, 0)
    lon, lat = np.asarray(verts.lon_vertex), np.asarray(verts.lat_vertex)
    inbox = (lon >= 0) & (lon <= 90) & (lat >= 0) & (lat <= 60)
    assert got["element"] == "vertex" and got["value"] == float(values[inbox].max())


@pytest.mark.parametrize("ask", [
    lambda v: v.series_at_point(10.0, 10.0, "vorticity", blocking=True),
    lambda v: v.hovmoller("vorticity", 0, None, (-180, 180, -90, 90)),
    lambda v: v.figure("vorticity", 0, 0, (-180, 180, -90, 90), "viridis", None, None),
    lambda v: v.values("vorticity - 1", 0, 0),
])
def test_what_vertex_fields_cannot_do_yet_is_said(viewer, ask):
    with pytest.raises(ValueError, match="on vertices"):
        ask(viewer)


def test_a_mesh_without_cells_on_vertex_is_said(tmp_path):
    from gmpas.mesh import MpasMesh

    path, _ = voronoi_run(tmp_path / "mesh.nc", cells_on_vertex=False)
    with pytest.raises(ValueError, match="cellsOnVertex"):
        V.load(MpasMesh.load(path))


def test_each_pixel_of_a_vertex_raster_is_its_triangles_value(run, viewer):
    from gmpas.raster import grid_points, rasterize_vertices

    path, _ = run
    with netCDF4.Dataset(path) as nc:
        vort = nc["vorticity"][1, :]
    box = (-40.0, 40.0, -30.0, 30.0)
    img, _, _ = rasterize_vertices(viewer.mesh, vort, box, nx=80, ny=60)
    pts = grid_points(box, 80, 60)
    cells = viewer.mesh.tree().query(pts)[1]
    want = vort[V.pick(viewer.mesh, viewer.vertices(), pts, cells)]
    np.testing.assert_array_equal(img.ravel(), want)


@pytest.mark.parametrize("how", ["accessor", "plot", "all-steps"])
def test_a_vertex_field_plots(run, tmp_path, how):
    import matplotlib
    matplotlib.use("Agg")

    path, _ = run
    if how == "accessor":
        import gmpas  # noqa: F401  (registers ds.mpas)

        with xr.open_dataset(path) as ds:
            fig, _ = ds.mpas.use_mesh(str(path)).plot("vorticity", time=1)
        out = tmp_path / "a.png"
        fig.savefig(out)
    else:
        from gmpas.cli import main

        out = tmp_path / ("p.png" if how == "plot" else "p_{step}.png")
        extra = ["--all-steps", "-j", "1"] if how == "all-steps" else []
        assert main(["plot", str(path), "vorticity", "-o", str(out), *extra]) == 0
        out = tmp_path / ("p.png" if how == "plot" else "p_1.png")
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_the_first_vertex_field_builds_the_dual_as_a_job_the_page_polls(tmp_path):
    """The build runs on its own thread with [blocks built, blocks] to show;
    once done, the map draws, and the next start finds it built (#13)."""
    import time

    from gmpas.viewer import Viewer

    path, _ = voronoi_run(tmp_path / "history.2012-01-01_00.00.00.nc")
    v = Viewer(path, nx=60, ny=30)
    try:
        seen = []
        for _ in range(400):
            state = v.vertices_progress()
            seen.append(state)
            if state["state"] == "done":
                break
            assert state["state"] == "running" and len(state["progress"]) == 2
            time.sleep(0.01)
        assert seen[-1] == {"state": "done"}
        png, _, _ = v.frame("vorticity", 0, 0, (-90, 90, -45, 45), "viridis", None, None)
        assert png[:4] == b"\x89PNG"
    finally:
        v.close()
    again = Viewer(path, nx=60, ny=30)
    try:
        assert again.vertices_progress() == {"state": "done"}
    finally:
        again.close()


def test_a_mesh_without_the_dual_is_refused_before_any_build(tmp_path):
    from gmpas.viewer import Viewer

    path, _ = voronoi_run(tmp_path / "history.2012-01-01_00.00.00.nc",
                          cells_on_vertex=False)
    v = Viewer(path, nx=60, ny=30)
    try:
        with pytest.raises(ValueError, match="cellsOnVertex"):
            v.vertices_progress()
        assert v._vertex_build is None
    finally:
        v.close()


def test_a_cache_folder_that_cannot_be_written_is_said_plainly(tmp_path, monkeypatch):
    """A shared, read-only mesh cache (HPC): the first vertex field says which
    folder and what to set, not a bare PermissionError."""
    import os

    from gmpas.mesh import MpasMesh

    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    path, _ = voronoi_run(tmp_path / "history.2012-01-01_00.00.00.nc")
    monkeypatch.setenv("GMPAS_CACHE_DIR", str(tmp_path / "shared"))
    mesh = MpasMesh.load(path)                    # the mesh cache, while writable
    shared = tmp_path / "shared"
    shared.chmod(0o555)
    try:
        with pytest.raises(ValueError, match="cannot be written.*GMPAS_CACHE_DIR"):
            V.load(mesh)
    finally:
        shared.chmod(0o755)

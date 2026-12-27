"""The mesh: MPAS's file conventions, its extent, and the on-disk cache.

The cache is what makes a 41M-cell mesh open in seconds, and the part of
gmpas that has broken most at scale (attention.md §4): it must equal a
direct build byte for byte, be mapped rather than read, never be written
through a mapping (#22), and recover from whatever a killed or planted
build leaves behind.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import xarray as xr

from conftest import write_mesh
from gmpas import MpasMesh
from gmpas.cache import BuildCache
from gmpas.mesh import EARTH_RADIUS, _build_to_dir, cache_path

GEOMETRY = ("lon_cell", "lat_cell", "cell_verts", "cell_wrapped", "edge_segs",
            "edge_wrapped", "lon_edge", "lat_edge", "angle_edge", "area_cell",
            "xyz_cell")


def _random_mesh(path, n=400, seed=1):
    rng = np.random.default_rng(seed)
    centres = np.stack([rng.uniform(-179, 179, n), rng.uniform(-85, 85, n)], -1)
    return write_mesh(path, centres, n_verts=rng.integers(4, 7, n))


# ------------------------------------------------------------- conventions


def test_mpas_conventions_are_read_as_mpas_writes_them(simple_mesh, simple_mesh_file):
    """Radians on [0, 2pi) become degrees on [-180, 180); connectivity is
    1-based in the file."""
    assert simple_mesh.lon_cell == pytest.approx([100.0, 110.0, 120.0, 130.0])
    assert simple_mesh.lat_cell == pytest.approx([0.0, 5.0, -5.0, 10.0])
    with xr.open_dataset(simple_mesh_file) as ds:
        first = int(ds.verticesOnCell.values[0, 0])
        lon_v = (np.degrees(float(ds.lonVertex.values[first - 1])) + 180) % 360 - 180
    assert simple_mesh.cell_verts[0, 0, 0] == pytest.approx(lon_v)


def test_a_pentagon_is_padded_with_its_last_real_vertex(tmp_path):
    """A ragged verticesOnCell (0-filled) repeats the last vertex, so the
    polygon draws as five-sided rather than reaching to vertex 0."""
    mesh = MpasMesh.load(write_mesh(tmp_path / "r.nc", [(0.0, 0.0), (10.0, 0.0)],
                                    n_verts=[5, 6]))
    pent, hexa = mesh.cell_verts[0], mesh.cell_verts[1]
    assert pent[5] == pytest.approx(pent[4]), "the unused slot repeats vertex 5"
    assert pent[4] != pytest.approx(pent[3])
    assert hexa[5] != pytest.approx(hexa[4]), "a hexagon is not padded"


def test_a_cell_across_the_dateline_is_drawn_on_one_branch(tmp_path):
    """Vertices at +179 and -179 would smear across the whole map; cells and
    edges crossing the seam are flagged and unwrapped past +180."""
    mesh = MpasMesh.load(write_mesh(tmp_path / "d.nc", [(180.0, 0.0), (100.0, 0.0)]))
    assert mesh.cell_wrapped.tolist() == [True, False]
    lons = mesh.cell_verts[0, :, 0]
    assert lons.max() - lons.min() < 180.0 and lons.max() > 180.0
    seg = mesh.edge_segs[mesh.edge_wrapped][..., 0]
    assert mesh.edge_wrapped.any() and (seg.max(1) - seg.min(1) < 180.0).all()


def test_the_mesh_is_on_the_sphere_it_says(tmp_path):
    """A JIGSAW mesh (sphere_radius 1) is redimensionalised to Earth; a
    reduced-radius ("small planet") run keeps its own radius, through the
    cache too; KD-tree coordinates are unit vectors either way."""
    unit = MpasMesh.load(write_mesh(tmp_path / "u.nc", [(30.0, 10.0)], sphere_radius=1.0))
    real = MpasMesh.load(write_mesh(tmp_path / "e.nc", [(30.0, 10.0)]))
    assert unit.sphere_radius == pytest.approx(EARTH_RADIUS)
    assert unit.area_cell == pytest.approx(1.0e10, rel=1e-9)
    assert np.linalg.norm(unit.xyz_cell, axis=-1) == pytest.approx(1.0)
    assert unit.xyz_cell == pytest.approx(real.xyz_cell)

    small = EARTH_RADIUS / 120.0
    path = write_mesh(tmp_path / "small.nc", [(0.0, 0.0)], sphere_radius=small,
                      areas=[6.7e5])
    MpasMesh.load(path)                                   # build the cache
    cached = MpasMesh.load(path)
    assert cached.sphere_radius == pytest.approx(small)
    assert isinstance(cached.sphere_radius, float)


def test_a_classic_format_mesh_builds_the_same(tmp_path):
    """Older MPAS tools write netCDF3; the cache comes out the same."""
    centres = [(100.0 + i, float(j)) for i in range(9) for j in range(-4, 5)]
    src = write_mesh(tmp_path / "hdf5.nc", centres)
    want = MpasMesh.load(src)
    with xr.open_dataset(src) as ds:
        full = ds.load()
    for fmt in ("NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"):
        full.to_netcdf(tmp_path / f"{fmt}.nc", format=fmt, engine="netcdf4")
        got = MpasMesh.load(tmp_path / f"{fmt}.nc")
        assert got.n_cells == len(centres), fmt
        assert np.array_equal(got.lon_cell, want.lon_cell), fmt
        assert np.array_equal(got.lat_cell, want.lat_cell), fmt


def test_float32_coordinates_are_kept_float32(tmp_path):
    """Upcasting doubled the two largest arrays for no extra digits."""
    path = write_mesh(tmp_path / "f.nc", [(0.0, 0.0), (10.0, 0.0)],
                      coord_dtype=np.float32)
    MpasMesh.load(path)
    mesh = MpasMesh.load(path)                          # from the cache
    assert mesh.cell_verts.dtype == mesh.edge_segs.dtype == np.float32


# ------------------------------------------------------------------ extent


@pytest.mark.parametrize("centres, is_global, why", [
    ([(100.0, 0.0), (110.0, 5.0), (120.0, -5.0), (130.0, 10.0)], False, "regional"),
    ([(0.0, 89.0), (0.0, -89.0)], False, "reaching both poles is not covering"),
    ([(179.0, 0.0), (-179.0, 0.0)], False, "wrapping the dateline is not covering"),
])
def test_a_regional_mesh_is_framed_around_itself(tmp_path, centres, is_global, why):
    """Coverage from areaCell decides global, not the span of the centres."""
    mesh = MpasMesh.load(write_mesh(tmp_path / "m.nc", centres))
    assert mesh.is_global is is_global, why
    lon0, lon1, lat0, lat1 = mesh.extent
    lons = np.asarray(mesh.lon_cell)
    if why.startswith("wrapping"):
        assert lon1 > 180.0 and lon1 - lon0 < 10.0, f"{why}: framed past +180"
    else:
        assert lon0 < lons.min() and lon1 > lons.max() and lon1 <= 180.0, why
    assert lat0 < mesh.lat_cell.min() and lat1 > mesh.lat_cell.max(), why


def test_a_mesh_covering_the_sphere_is_global(tmp_path):
    n = 60
    rng = np.random.default_rng(0)
    centres = np.stack([rng.uniform(-179, 179, n), rng.uniform(-89, 89, n)], -1)
    mesh = MpasMesh.load(write_mesh(tmp_path / "g.nc", centres,
                                    areas=np.full(n, 4 * np.pi * EARTH_RADIUS**2 / n)))
    assert mesh.coverage == pytest.approx(1.0, rel=1e-6)
    assert mesh.is_global and mesh.extent == (-180.0, 180.0, -90.0, 90.0)


def test_a_point_lands_in_the_cell_that_holds_it(simple_mesh):
    """On a Voronoi mesh the nearest centre is the containing cell."""
    lon = np.array([100.1, 109.5, 120.2, 129.9])
    lat = np.array([0.05, 4.8, -5.1, 10.2])
    assert simple_mesh.cell_of(lon, lat).tolist() == [0, 1, 2, 3]
    assert simple_mesh.cell_of(np.full((3, 2), 100.0), np.zeros((3, 2))).shape == (3, 2)


# ------------------------------------------------------------------- cache


def test_the_cache_is_the_direct_build_byte_for_byte_and_mapped(tmp_path):
    """Two code paths -- whole arrays via xarray, and a chunked stream into
    .npy -- must agree exactly at any chunk size; the result is memory-mapped
    read-only, its blocks really allocated (a sparse file fails later, as
    SIGBUS), and never written through a mapping (#22)."""
    path = _random_mesh(tmp_path / "many.nc")
    direct = MpasMesh.load(path, use_cache=False)
    assert not cache_path(path).exists(), "use_cache=False writes nothing"
    for chunk in (1, 37, 10_000):
        _build_to_dir(path, tmp_path / f"c{chunk}", chunk=chunk)
        chunked = MpasMesh._mapped(path, tmp_path / f"c{chunk}")
        for name in GEOMETRY:
            a, b = getattr(direct, name), np.asarray(getattr(chunked, name))
            assert a.dtype == b.dtype, f"{name}, chunk {chunk}"
            assert np.array_equal(a, b, equal_nan=True), f"{name}, chunk {chunk}"

    mesh = MpasMesh.load(path)
    assert isinstance(mesh.cell_verts, np.memmap) and isinstance(mesh.xyz_cell, np.memmap)
    assert not mesh.cell_verts.flags.writeable, "the mapping is read-only"
    assert "extent" in mesh._meta and mesh.extent == pytest.approx(direct.extent)
    for name in ("cell_verts.npy", "edge_segs.npy"):
        f = cache_path(path) / name
        assert os.stat(f).st_blocks * 512 >= os.path.getsize(f) * 0.9, f"{name} is sparse"


def test_the_cache_follows_the_file_not_its_name(tmp_path):
    """Same name, same size (netCDF padding), same second: a different mesh
    still gets its own cache, or the 3-cell mesh loads the 1-cell geometry."""
    a, b = tmp_path / "a.nc", tmp_path / "b.nc"
    write_mesh(a, [(0.0, 0.0)])
    write_mesh(b, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    assert a.stat().st_size == b.stat().st_size
    assert cache_path(a).name != cache_path(b).name

    path = tmp_path / "mesh.nc"
    write_mesh(path, [(0.0, 0.0)])
    assert MpasMesh.load(path).n_cells == 1
    path.unlink()
    write_mesh(path, [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)])
    assert MpasMesh.load(path).n_cells == 3


def test_a_broken_or_planted_cache_is_built_again(tmp_path, monkeypatch):
    """An interrupted build leaves nothing usable; a truncated array, a
    shrunken array with matching meta.json, or a symlinked cache folder is
    rebuilt from the mesh file, and nothing is written through the link."""
    from gmpas import mesh as mesh_mod
    from gmpas.mesh import CACHED_ARRAYS

    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    cache = cache_path(path)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mesh_mod, "_NpyWriter",
                   lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
        with pytest.raises(RuntimeError):
            MpasMesh.load(path)
    assert not (cache / "meta.json").exists(), "a half-written cache looks complete"
    assert MpasMesh.load(path).n_cells == 3, "the next try recovers"

    meta = json.loads((cache / "meta.json").read_text())
    for name in CACHED_ARRAYS:
        np.save(tmp_path / "x.npy", np.array(np.load(cache / f"{name}.npy"))[:1])
        os.replace(tmp_path / "x.npy", cache / f"{name}.npy")
    (cache / "meta.json").write_text(json.dumps({**meta, "n_cells": 1, "n_edges": 1}))
    assert MpasMesh.load(path).lon_cell.shape == (3,), "shrunken cache rebuilt"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    import shutil
    shutil.rmtree(cache)
    cache.symlink_to(elsewhere, target_is_directory=True)
    assert MpasMesh.load(path).lon_cell.shape == (3,)
    assert not cache.is_symlink() and list(elsewhere.iterdir()) == []


def test_a_build_that_cannot_fit_says_so_before_it_starts(tmp_path, monkeypatch):
    """A sentence about free space and GMPAS_CACHE_DIR, not a build that dies
    mid-way; the size it predicts is the size it writes."""
    import netCDF4

    from gmpas import mesh as mesh_mod
    from gmpas.mesh import _cache_bytes

    path = write_mesh(tmp_path / "sized.nc", [(float(i), 0.0) for i in range(500)])
    with netCDF4.Dataset(path) as nc:
        predicted = _cache_bytes(nc)
    cache = cache_path(MpasMesh.load(path).path)
    written = sum(f.stat().st_size for f in cache.glob("*.npy"))
    assert predicted <= written <= predicted + 11 * 128      # .npy headers only

    other = write_mesh(tmp_path / "toobig.nc", [(0.0, 0.0), (10.0, 0.0)])
    monkeypatch.setattr(mesh_mod.shutil, "disk_usage",
                        lambda p: type("U", (), {"free": 1024})())
    with pytest.raises(mesh_mod.MeshCacheError) as exc:
        MpasMesh.load(other)
    for word in ("toobig.nc", "GMPAS_CACHE_DIR", "quota"):
        assert word in str(exc.value), word


def test_view_caches_are_bounded_by_bytes(monkeypatch):
    """Capping by entries was ~20 GB of 41M-cell fields on a login node. The
    budget is bytes, oldest first out; an entry bigger than the budget is
    returned but not kept; a failed build caches nothing."""
    from gmpas.cache import VIEW_CACHE_BYTES, view_budget

    monkeypatch.setenv("GMPAS_VIEW_CACHE_MB", "0.5")
    assert view_budget() == 512 * 1024
    monkeypatch.setenv("GMPAS_VIEW_CACHE_MB", "lots")
    assert view_budget() == VIEW_CACHE_BYTES

    cache = BuildCache(budget=300)
    for i in range(10):
        cache.get(i, lambda: b"x" * 100)
    assert cache.nbytes <= 300 and len(cache) == 3
    assert 0 not in cache._items and 9 in cache._items

    assert cache.get("big", lambda: b"x" * 500) == b"x" * 500
    assert "big" not in cache._items
    with pytest.raises(RuntimeError):
        cache.get("k", lambda: (_ for _ in ()).throw(RuntimeError("bad day")))
    assert "k" not in cache._items


def test_a_slow_build_holds_up_no_other_key_and_runs_once(monkeypatch):
    """Holding the cache lock through a KD-tree build serialised every
    request in the process (#70); dropping it naively lets N threads each
    do the whole build."""
    import threading
    import time

    cache = BuildCache(budget=1_000_000)
    started, builds = threading.Event(), []

    def slow():
        builds.append(1)
        started.set()
        time.sleep(0.4)
        return b"slow"

    threads = [threading.Thread(target=lambda: cache.get("slow", slow)) for _ in range(4)]
    for t in threads:
        t.start()
    assert started.wait(2.0)
    began = time.perf_counter()
    cache.get("other", lambda: b"fast")
    assert time.perf_counter() - began < 0.25, "another key waited behind the build"
    for t in threads:
        t.join()
    assert builds == [1], "one key, one build"


def test_edge_normal_reconstruction_recovers_direction_but_halves_magnitude(tmp_path):
    """The documented approximation, pinned down.

    For uniform eastward flow U the edge-normal component is U*cos(angleEdge).
    Averaging u*(cos, sin) over six normals evenly spaced across [0, pi) gives
    U * mean(cos^2) = U/2 zonal and U * mean(cos*sin) = 0 meridional. The
    direction is right; the magnitude is not, because this is an unweighted
    average and not MPAS's RBF reconstruction.
    """
    from conftest import EDGE_ANGLES
    from gmpas import reconstruct_cell_winds

    path = write_mesh(tmp_path / "wind.nc", [(0.0, 0.0), (10.0, 0.0)])
    mesh = MpasMesh.load(path)

    speed = 20.0
    assert mesh.angle_edge == pytest.approx(np.tile(EDGE_ANGLES, mesh.n_cells))
    u_edge = speed * np.cos(mesh.angle_edge)
    zonal, meridional = reconstruct_cell_winds(mesh, u_edge)

    assert zonal == pytest.approx(speed / 2.0)
    assert meridional == pytest.approx(0.0, abs=1e-12)


def test_builds_of_one_mesh_at_once_all_end_with_a_whole_cache(tmp_path):
    """Several gmpas started together on a new mesh each build it. The first
    to finish is kept: replacing it took files away from under the others."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    from gmpas.mesh import _put_in_place, _unusable

    path = _random_mesh(tmp_path / "m.nc")
    _build_to_dir(path, tmp_path / "built")
    cache = tmp_path / "cache" / "m"
    cache.parent.mkdir()
    for _ in range(20):
        ready = [shutil.copytree(tmp_path / "built", cache.parent / f"m.partial-{i}")
                 for i in range(6)]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(lambda tmp: _put_in_place(tmp, cache, path), ready))
        assert [p.name for p in cache.parent.iterdir()] == ["m"]
        assert _unusable(cache, path) is None
        (cache / "meta.json").unlink()            # broken: the next round replaces it

    _build_to_dir(path, cache)
    kept = cache.stat().st_ino
    _build_to_dir(path, cache)
    assert cache.stat().st_ino == kept, "a whole cache was replaced"

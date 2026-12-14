"""Hovmöller and vertical section on the native, variable-resolution mesh.

The meshes here have a fine half and a coarse half: an unweighted mean, or a
bin narrower than the coarse cells, gives a different and wrong answer, and a
section must cross exactly the cells dense sampling meets. Values are the
cells' own, compared exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from gmpas import native
from gmpas.series import Series

FINE = [(lon + 0.5, lat) for lon in range(0, 10) for lat in (-0.5, 0.5)]   # 20 cells
COARSE = [(lon, lat) for lon in (12.5, 17.5, 22.5) for lat in (-2.0, 2.0)]  # 6 cells
# hexagon area for the cell spacing, as a real Voronoi mesh has it: the
# default bin width is derived from areaCell, so area and spacing must agree
FINE_AREA = np.sqrt(3) / 2 * (1.0 * 111.2e3) ** 2                          # m^2
COARSE_AREA = np.sqrt(3) / 2 * (5.0 * 111.2e3) ** 2


@pytest.fixture
def run(tmp_path):
    """Three steps, one file each; value = 100*step + (10 if coarse else 1)."""
    from conftest import write_mesh

    centres = FINE + COARSE
    areas = np.r_[np.full(len(FINE), FINE_AREA), np.full(len(COARSE), COARSE_AREA)]
    base = tmp_path / "mesh.nc"
    write_mesh(base, centres, areas=areas)
    mesh = xr.open_dataset(base)
    coarse = np.r_[np.zeros(len(FINE)), np.ones(len(COARSE))].astype(bool)
    folder = tmp_path / "run"
    folder.mkdir()
    for step in range(3):
        ds = mesh.copy(deep=True)
        v = 100.0 * step + np.where(coarse, 10.0, 1.0)
        ds["t2m"] = (("Time", "nCells"), v[None], {"units": "K"})
        ds.to_netcdf(folder / f"history.2012-02-{step + 1:02d}_00.00.00.nc")
    mesh.close()
    s = Series(folder)
    yield s
    s.close()





def test_each_bin_is_the_area_weighted_mean_of_the_cells_centred_in_it(run):
    """Brute force: loop over cells, put each in the bin its centre falls in,
    weight by its area. The sparse product must agree exactly."""
    da = native.hovmoller(run, "t2m", band=(-5, 5), lons=(0, 25), width=5.0)
    lon = np.asarray(run.mesh.lon_cell)
    area = np.asarray(run.mesh.area_cell)
    for step in range(3):
        field = run.values("t2m", step=step)
        for j, centre in enumerate(da.lon.values):
            inside = (lon >= centre - 2.5) & (lon < centre + 2.5)
            want = (field[inside] * area[inside]).sum() / area[inside].sum()
            assert da.values[step, j] == pytest.approx(want)


def test_a_bin_with_no_cell_is_nan_never_filled(run):
    """Bins finer than the coarse cells leave gaps there; they stay empty."""
    da = native.hovmoller(run, "t2m", band=(-5, 5), lons=(0, 25), width=1.0)
    assert np.isnan(da.values[0]).any() and da.attrs["empty_bins"] > 0
    assert np.all(np.isnan(da.values[0, da["cells"].values == 0]))
    assert not np.isnan(da.values[0, da["cells"].values > 0]).any()


KM = 111.2
SFINE = [(0.25 + 0.5 * i, -3.75 + 0.5 * j) for i in range(20) for j in range(16)]  # 0.5 deg
SCOARSE = [(11.0 + 2.0 * i, -3.0 + 2.0 * j) for i in range(10) for j in range(4)]   # 2 deg
PLEV = [50000.0, 70000.0, 85000.0]                                                 # Pa


@pytest.fixture
def sec_run(tmp_path):
    """A fine half and a coarse half, areas matching the spacing (a hexagon of
    width w has area sqrt(3)/2 w^2), with isobaric, model-level, flat and edge
    fields. Value = 100 * level + cell index, so a read names its cell."""
    from conftest import write_mesh

    centres = SFINE + SCOARSE
    w = np.r_[np.full(len(SFINE), 0.5 * KM), np.full(len(SCOARSE), 2.0 * KM)] * 1000
    write_mesh(tmp_path / "mesh.nc", centres, areas=np.sqrt(3) / 2 * w ** 2)
    ds = xr.open_dataset(tmp_path / "mesh.nc").load()
    n = ds.sizes["nCells"]
    code = 100.0 * np.arange(3)[None, :] + np.arange(n)[:, None]
    ds["t_isobaric"] = (("Time", "nCells", "nIsoLevelsT"), code[None], {"units": "K"})
    ds["t_iso_levels"] = (("nIsoLevelsT",), PLEV, {"units": "Pa"})
    ds["theta"] = (("Time", "nCells", "nVertLevels"), code[None])
    ds["t2m"] = (("Time", "nCells"), np.arange(n, dtype=float)[None])
    ds["u"] = (("Time", "nEdges"), np.zeros((1, ds.sizes["nEdges"])))
    folder = tmp_path / "run"
    folder.mkdir()
    ds.to_netcdf(folder / "history.2012-02-01_00.00.00.nc")
    s = Series(folder)
    yield s
    s.close()



def _dense_cells(mesh, p0, p1, n=2_000_000):
    """Brute force: the same path sampled at ~1-2 km, runs collapsed."""
    pts, _, _ = native._great_circle(p0, p1, n)
    ids = native._locate(mesh, pts)
    return ids[np.r_[True, ids[1:] != ids[:-1]]]


@pytest.mark.parametrize("p0, p1", [
    ((0.0, 0.0), (29.0, 0.5)),              # fine into coarse along the strip
    ((1.0, -3.5), (25.0, 3.0)),             # diagonal across both
    ((9.0, -3.0), (13.0, 2.5)),             # short, across the transition
])
def test_the_section_crosses_exactly_the_cells_a_dense_sampling_does(sec_run, p0, p1):
    sec = native.section_cells(sec_run.mesh, p0, p1)
    dense = _dense_cells(sec_run.mesh, p0, p1)
    # every cell dense sampling meets is there, in the same order...
    got = iter(sec.cells.tolist())
    assert all(c in got for c in dense.tolist())
    # ...and any it stepped over is a corner thinner than its own spacing
    spacing = sec.length / 2_000_000
    extra = ~np.isin(sec.cells, dense)
    assert np.all((sec.x1 - sec.x0)[extra] < 2 * spacing)
    on = sec.cells[sec.cells >= 0]
    assert on.size == np.unique(on).size                    # none repeated
    assert np.all(sec.cells[1:] != sec.cells[:-1])           # runs merged
    assert sec.x0[0] == 0 and sec.x1[-1] == pytest.approx(sec.length)
    np.testing.assert_allclose(sec.x0[1:], sec.x1[:-1])      # columns tile the path
    assert (sec.x1 - sec.x0).sum() == pytest.approx(sec.length)


def test_the_values_are_the_cells_own_on_the_pressure_axis_of_the_file(sec_run):
    da = native.cross_section(sec_run, "t_isobaric", 0, (0.0, 0.1), (29.0, 0.1))
    cells = da["cell"].values
    assert (cells >= 0).all()
    for k in range(3):
        np.testing.assert_array_equal(da.values[k],
                                      sec_run.values("t_isobaric", 0, level=k)[cells])
    assert da["level"].values.tolist() == [500.0, 700.0, 850.0]
    assert da["level"].attrs["units"] == "hPa" and da.attrs["pressure_down"] == 1



def test_a_section_of_model_levels_is_drawn_against_zgrid_not_a_layer_factor(tmp_path):
    """An MPAS init or history file holds rdzw, fzm, fzp and dzu on
    nVertLevels beside zgrid; those are layer factors, and a section once took
    rdzw for its vertical axis."""
    from conftest import write_mesh
    from gmpas.native import _vertical_axis
    from gmpas.series import Series

    path = tmp_path / "history.2012-02-01_00.00.00.nc"
    write_mesh(path, [(0.0, 0.0), (10.0, 0.0)])
    with xr.open_dataset(path) as ds:
        full = ds.load()
    full["rdzw"] = (("nVertLevels",), np.array([0.01, 0.005, 0.0025]), {"units": ""})
    full["zgrid"] = (("nCells", "nVertLevelsP1"),
                     np.array([[0.0, 100.0, 300.0, 700.0]] * 2))
    full["theta"] = (("Time", "nCells", "nVertLevels"), np.ones((1, 2, 3)))
    full.to_netcdf(path, mode="w")
    s = Series(tmp_path)
    try:
        name, units, centres, _, down = _vertical_axis(s, "theta", 0, "nVertLevels", 3,
                                                       np.array([0, 1]))
    finally:
        s.close()
    assert (name, units, down) == ("height", "m", False)
    np.testing.assert_allclose(centres, [50.0, 200.0, 500.0])

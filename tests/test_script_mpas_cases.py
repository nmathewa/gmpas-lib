"""Scripts on an MPAS run, case by case: each is read against the run's own
description, then drawn by the viewer, so a script that reads but cannot be
drawn fails here too.

The run is built in the test: four 6-hourly steps on a small global mesh,
with surface fields, a field on model levels and a field on isobaric levels
-- the three shapes MPAS history and diag files hold."""

from __future__ import annotations

import time

import numpy as np
import pytest
import xarray as xr

from conftest import EARTH_RADIUS, write_mesh
from gmpas import script

STEPS = 4


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
    from gmpas.viewer import Viewer

    folder = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(8)
    lon = rng.uniform(-180, 180, 600)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 600)))
    base = folder / "mesh.tmp"
    write_mesh(base, list(zip(lon, lat, strict=True)),
               areas=np.full(600, 0.85 * 4 * np.pi * EARTH_RADIUS ** 2 / 600))
    with xr.open_dataset(base) as ds:
        mesh = ds.load()
    base.unlink()
    n = mesh.sizes["nCells"]
    for step in range(STEPS):
        ds = mesh.copy(deep=True)
        warm = 290 + 15 * np.cos(np.radians(lat)) + step
        ds["t2m"] = (("Time", "nCells"), warm[None], {"units": "K"})
        ds["mslp"] = (("Time", "nCells"), (101000 + 50 * lon / 18 + step)[None],
                      {"units": "Pa"})
        ds["u10"] = (("Time", "nCells"), (5 + np.sin(np.radians(lon)))[None],
                     {"units": "m s-1"})
        ds["v10"] = (("Time", "nCells"), np.cos(np.radians(lat))[None], {"units": "m s-1"})
        ds["rainc"] = (("Time", "nCells"), np.full((1, n), 0.5 * step), {"units": "mm"})
        ds["rainnc"] = (("Time", "nCells"), np.full((1, n), 1.0 * step), {"units": "mm"})
        ds["theta"] = (("Time", "nCells", "nVertLevels"),
                       (300 + np.arange(4) * 5 + warm[:, None] * 0.01)[None],
                       {"units": "K"})
        ds["t_isobaric"] = (("Time", "nCells", "nIsoLevelsT"),
                            (warm[:, None] - np.array([0.0, 20.0, 50.0]))[None],
                            {"units": "K"})
        ds.to_netcdf(folder / f"history.2012-02-01_{6 * step:02d}.00.00.nc")
    v = Viewer(folder, nx=200, ny=100)
    while v.series.scanning:
        time.sleep(0.05)
    yield v
    v.close()


@pytest.fixture(scope="module")
def meta(viewer):
    return viewer.describe()


def _draw(viewer, state):
    """Draw what a state asks for, the way the page would."""
    extent = state.get("region") or viewer.home
    var = state.get("var") or "t2m"
    level = int(state.get("level") or 0)
    step = int(state.get("time") or 0)
    kind = state.get("kind") or "map"
    if kind in ("map", None):
        png, _, _ = viewer.frame(var, step, level, extent, state.get("cmap") or "viridis",
                                 state.get("vmin"), state.get("vmax"), 200, 100)
    else:
        png = viewer.plot(var, step, level, kind, extent, 400, 300,
                          layers=state.get("layers"))
    assert png[:4] == b"\x89PNG"


ACCEPTED = [
    # plain settings
    ("var = t2m", {"var": "t2m"}),
    ("var = t2m\ntime = 2", {"var": "t2m", "time": 2}),
    ("var = t2m\ntime = -1", {"time": 3}),
    ("var = t2m\ntime = 2012-02-01 12:00", {"time": 2}),
    ("var = theta\nlevel = 3", {"var": "theta", "level": 3}),
    ("var = t_isobaric\nlevel = 2", {"var": "t_isobaric", "level": 2}),
    ("var = t2m\ncmap = cmo.thermal\nvmin = 280\nvmax = 310",
     {"cmap": "cmo.thermal", "vmin": 280.0, "vmax": 310.0}),
    ("var = t2m   # a comment after the value", {"var": "t2m"}),
    ("# only a comment\nvar = mslp", {"var": "mslp"}),
    ("var = t2m\nproj = Robinson", {"proj": "Robinson"}),
    ("var = t2m\nregion = 100, 160, -20, 20", {"region": [100.0, 160.0, -20.0, 20.0]}),
    ("var = t2m\nlevels = 10\nreverse = true", {"var": "t2m"}),
    # expressions
    ("var = t2m - 273.15", {"var": "t2m - 273.15"}),
    ("var = hypot(u10, v10)", {"var": "hypot(u10, v10)"}),
    ("var = rainc + rainnc", {"var": "rainc + rainnc"}),
    ("var = mslp / 100", {"var": "mslp / 100"}),
    # xarray spellings
    ("var = t2m.isel(Time=1)", {"var": "t2m", "time": 1}),
    ("var = theta.isel(nVertLevels=2)", {"var": "theta", "level": 2}),
    ('var = t2m.sel(Time="2012-02-01 18:00")', {"time": 3}),
    # reductions over time and anomalies
    ('var = t2m.mean("time")', {"var": "t2m.mean('time')"}),
    # the file's own name for its time axis, as xarray on MPAS output writes it
    ("var = t2m.mean('Time')", {"var": "t2m.mean('time')"}),
    ('var = t2m.isel(time=slice(0, 2)).max("time")', None),
    ('var = t2m - t2m.mean("time")', None),
    ('var = rainnc.sel(time="2012-02-01").min("time")', None),
    # view calls
    ('view(region="papua new guinea")\nvar = t2m', None),
    ('view(proj="Orthographic", lon0=150, lat0=-5)', {"proj": "Orthographic"}),
    # questions
    ("t2m.max()", None),
    ("t2m.min()", None),
    # plot kinds
    ("hist(t2m)", {"kind": "hist"}),
    ("contourf(t2m)", {"kind": "layers"}),
    ('contourf(t2m)\ncontour(mslp, colors="black")\nquiver(u10, v10)', {"kind": "layers"}),
    ("contourf(theta.isel(nVertLevels=1))", {"kind": "layers"}),
    ("pcolormesh(t2m - 273.15)", {"kind": "layers"}),
]


@pytest.mark.parametrize("text, want", ACCEPTED, ids=[c[0][:40] for c in ACCEPTED])
def test_a_script_is_read_and_drawn(viewer, meta, text, want):
    _, state = script.read(text, meta, "t2m")
    for key, value in (want or {}).items():
        assert state.get(key) == value, (key, state)
    if "ask" not in state:
        _draw(viewer, state)


REFUSED = [
    ("var = nosuch", "not a variable"),
    ("var = t2m\nvar = mslp", "already set"),
    ("var = theta\nlevel = 9", "level"),
    ("var = t2m\ntime = 99", "outside"),
    ("var = t2m\ncmap = nosuchpalette", "cmap"),
    ("var = t2m\nproj = Nowhere", "proj"),
    ("var = t2m.sel(month=13).mean('time')", ""),
    ("var = __import__('os')", ""),
    ("var = t2m.__class__", ""),
    ('open("/etc/passwd")', ""),
    ("var = t2m ** 10 ** 10 ** 10", ""),
    ("var = " + "(" * 200 + "t2m" + ")" * 200, ""),
    ("var = t2m\nregion = 1, 2, 3", "region"),
    ("vmin = abc", ""),
]


@pytest.mark.parametrize("text, said", REFUSED, ids=[c[0][:40] for c in REFUSED])
def test_a_script_that_cannot_be_drawn_is_refused_by_name(meta, text, said):
    with pytest.raises(script.ScriptError) as err:
        script.read(text, meta, "t2m")
    assert said.lower() in str(err.value).lower(), str(err.value)


def test_an_anomaly_drawn_is_the_step_minus_the_mean(viewer, meta):
    _, state = script.read('var = t2m - t2m.mean("time")\ntime = 3', meta, "t2m")
    got = viewer.values(state["var"], state["time"], 0)
    every = np.stack([viewer.values("t2m", s, 0) for s in range(STEPS)])
    np.testing.assert_allclose(got, every[3] - every.mean(0), atol=1e-12)


def test_a_question_is_answered_with_the_cells_own_value(viewer, meta):
    _, state = script.read("t2m.max()", meta, "t2m")
    ask = state["ask"]
    found = viewer.extreme(ask["var"], 0, 0, viewer.home, ask["what"])
    assert found["value"] == pytest.approx(np.nanmax(viewer.values("t2m", 0, 0)))


def test_the_transcript_of_a_drawn_script_is_xarray(viewer, meta):
    from gmpas import transcript

    _, state = script.read("var = theta.isel(nVertLevels=2)\ntime = 1", meta, "t2m")
    code = transcript.spell(state, meta)
    assert 'ds["theta"]' in code and "nVertLevels=2" in code, code

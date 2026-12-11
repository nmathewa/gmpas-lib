"""A field reduced over time on an MPAS run: `t.mean('time')` and its kin.

The reference is xarray: the same files opened and joined along Time, then
`.mean/.max/.min("Time")`, which skips missing values as gmpas does. Every
reader of a view -- the map's values, a click, a question -- sees the one
reduced field."""

from __future__ import annotations

import json
import threading
import time
import urllib.request

import numpy as np
import pytest
import xarray as xr

from conftest import write_mesh
from gmpas import script

MONTHS = 6


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Six monthly history files, 2012-01 to 2012-06. `t` differs by cell and
    by step, and one cell has no value in March."""
    folder = tmp_path_factory.mktemp("run")
    centres = [(lon, lat) for lon in (-20.0, 0.0, 20.0) for lat in (-10.0, 0.0, 10.0)]
    base = folder / "mesh.tmp"
    write_mesh(base, centres)
    with xr.open_dataset(base) as ds:
        mesh = ds.load()
    base.unlink()
    rng = np.random.default_rng(3)
    n = mesh.sizes["nCells"]
    for m in range(MONTHS):
        ds = mesh.copy(deep=True)
        t = 280.0 + 10.0 * m + rng.normal(0, 3, n)
        if m == 2:
            t[4] = np.nan
        ds["t"] = (("Time", "nCells"), t[None], {"units": "K"})
        ds["u"] = (("Time", "nCells"), (m - 2.0) * np.ones((1, n)), {"units": "m s-1"})
        # a wind that turns from step to step: its mean speed is not the
        # speed of its mean
        ds["v"] = (("Time", "nCells"), rng.normal(0, 4, (1, n)), {"units": "m s-1"})
        ds.to_netcdf(folder / f"history.2012-{m + 1:02d}-01_00.00.00.nc")
    return folder


@pytest.fixture(scope="module")
def truth(run):
    fields = []
    for path in sorted(run.glob("history.*.nc")):
        with xr.open_dataset(path) as ds:
            fields.append(ds["t"].load())
    return xr.concat(fields, dim="Time")


@pytest.fixture(scope="module")
def wind(run):
    out = []
    for path in sorted(run.glob("history.*.nc")):
        with xr.open_dataset(path) as ds:
            out.append(ds[["u", "v"]].load())
    return xr.concat(out, dim="Time")


@pytest.fixture
def viewer(run):
    from gmpas.viewer import Viewer

    v = Viewer(run, nx=60, ny=40)
    while v.series.scanning:
        time.sleep(0.05)
    yield v
    v.close()


@pytest.mark.parametrize("how", ["mean", "max", "min"])
def test_a_reduction_is_xarrays_on_the_same_numbers(viewer, truth, how):
    got = viewer.values(f"t.{how}('time')", 0, 0)
    want = getattr(truth, how)("Time").values
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("text, steps", [
    ("t.sel(month=[1, 2]).mean('time')", [0, 1]),
    ("t.sel(season='DJF').mean('time')", [0, 1]),          # only Jan and Feb are here
    ("t.sel(season='MAM').max('time')", [2, 3, 4]),
    ("t.sel(time=slice('2012-02', '2012-04')).mean('time')", [1, 2, 3]),
    ("t.sel(time='2012-05').min('time')", [4]),
    ("t.isel(time=slice(0, 3)).mean('time')", [0, 1, 2]),
    ("t.sel(year=2012).mean('time')", list(range(MONTHS))),
])
def test_picks_choose_the_steps_xarray_would(viewer, truth, text, steps):
    how = text.rsplit(".", 1)[1].split("(")[0]
    want = getattr(truth.isel(Time=steps), how)("Time").values
    np.testing.assert_allclose(viewer.values(text, 0, 0), want, rtol=0, atol=1e-12)


def test_a_cell_missing_from_one_step_is_the_mean_of_the_rest(viewer, truth):
    got = viewer.values("t.mean('time')", 0, 0)
    rest = np.delete(truth.isel(nCells=4).values, 2)
    assert got[4] == pytest.approx(rest.mean(), abs=1e-12)


def test_an_anomaly_is_one_field_to_the_map_a_click_and_a_question(viewer, truth):
    expr = "t - t.mean('time')"
    want = (truth.isel(Time=3) - truth.mean("Time")).values
    got = viewer.values(expr, 3, 0)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)

    cell = 7
    lon, lat = float(viewer.mesh.lon_cell[cell]), float(viewer.mesh.lat_cell[cell])
    click = viewer.probe(lon, lat, expr, 3, 0)
    assert click["cell"] == cell and click["value"] == pytest.approx(want[cell])
    top = viewer.extreme(expr, 3, 0, viewer.home, "max")
    assert top["value"] == pytest.approx(np.nanmax(want))


@pytest.mark.parametrize("text, want", [
    ("hypot(u, v).mean('time')", lambda w, t: np.hypot(w.u, w.v).mean("Time")),
    ("hypot(u, v).sel(month=[2, 3]).max('time')",
     lambda w, t: np.hypot(w.u, w.v).isel(Time=[1, 2]).max("Time")),
    ("(t - 273.15).mean('time')", lambda w, t: (t - 273.15).mean("Time")),
    ("hypot(u, v).mean('time') - 1", lambda w, t: np.hypot(w.u, w.v).mean("Time") - 1),
])
def test_a_derived_field_is_computed_at_each_step_then_reduced(viewer, wind, truth,
                                                               text, want):
    np.testing.assert_allclose(viewer.values(text, 0, 0), want(wind, truth).values,
                               rtol=1e-6, atol=1e-6)


def test_the_mean_speed_is_not_the_speed_of_the_mean_wind(viewer, wind):
    speed = viewer.values("hypot(u, v).mean('time')", 0, 0)
    of_mean = np.hypot(wind.u.mean("Time"), wind.v.mean("Time")).values
    assert (speed > of_mean + 0.1).all()


def test_a_derived_reduction_reads_each_field(viewer):
    one = viewer.reduce_cost("u.mean('time')", 0)
    two = viewer.reduce_cost("hypot(u, v).mean('time')", 0)
    assert two["steps"] == one["steps"] == MONTHS and two["bytes"] == 2 * one["bytes"]


@pytest.mark.parametrize("text, var", [
    ('spd = hypot(u, v)\nvar = spd.sel(month=2).mean("time")',
     "hypot(u, v).sel(month=2).mean('time')"),
    ('shade(np.hypot(ds["u"], ds.v).mean("time"))', "hypot(u, v).mean('time')"),
    ('var = (t - 273.15).max("time")', "(t - 273.15).max('time')"),
])
def test_a_script_reduces_a_derived_field(viewer, text, var):
    _, state = script.read(text, viewer.describe())
    assert state["var"].replace('"', "'") == var


@pytest.mark.parametrize("text, says", [
    ('var = hypot(u.isel(time=0), v).mean("time")', "picks its steps after"),
    ('var = diff(t).mean("time")', "diff\\(\\) is not reduced over time"),
    ('var = (t - t.mean("time")).mean("time")', "reduced over time once"),
])
def test_a_derived_reduction_that_cannot_be_is_said(viewer, text, says):
    with pytest.raises(script.ScriptError, match=says):
        script.read(text, viewer.describe())


def test_a_view_that_reduces_only_fields_says_so(viewer):
    meta = {**viewer.describe(), "reduce_expressions": False}
    script.read('var = t.mean("time")', meta)
    with pytest.raises(script.ScriptError, match="not expressions"):
        script.read('var = hypot(u, v).mean("time")', meta)


def test_a_reduction_is_built_once_and_kept(viewer, monkeypatch):
    first = viewer.values("t.max('time')", 0, 0)
    reads = []
    real = viewer.series.values
    monkeypatch.setattr(viewer.series, "values",
                        lambda *a, **k: reads.append(a) or real(*a, **k))
    again = viewer.values("t.max('time')", 5, 0)        # another step: the same field
    assert reads == [] and again is first
    assert not first.flags.writeable


def test_a_run_offers_reductions_to_the_script_box(viewer):
    meta = viewer.describe()
    assert meta["time_statistics"] is True
    _, state = script.read('var = t.sel(season="MAM").mean("time")', meta)
    assert state["var"] == "t.sel(season='MAM').mean('time')"


def test_a_big_reduction_is_asked_about_then_read_as_a_job(viewer, monkeypatch):
    from gmpas import viewer as module

    monkeypatch.setattr(module, "REDUCE_ASK_BYTES", 1)
    expr = "t.min('time')"
    asked = viewer.reduce_progress(expr, 0)
    assert asked["state"] == "ask" and asked["steps"] == MONTHS and asked["bytes"] > 0
    with pytest.raises(ValueError, match="runs once it is confirmed"):
        viewer.values(expr, 0, 0)
    state = viewer.reduce_progress(expr, 0, go=True)
    deadline = time.time() + 30
    while state["state"] != "done" and time.time() < deadline:
        assert state["state"] == "running"
        time.sleep(0.05)
        state = viewer.reduce_progress(expr, 0)
    assert state["state"] == "done"
    assert np.isfinite(viewer.values(expr, 0, 0)).all()
    assert viewer.reduce_cost(expr, 0)["done"] is True


def test_a_reduction_pushed_out_is_built_again(viewer, monkeypatch):
    """Past REDUCED_KEPT the oldest reduction goes; asked for again, it was
    answered "done" by its finished job and could then never be drawn."""
    from gmpas import viewer as module

    monkeypatch.setattr(module, "REDUCE_ASK_BYTES", 1)

    def build(expr):
        state = viewer.reduce_progress(expr, 0, go=True)
        deadline = time.time() + 30
        while state["state"] == "running" and time.time() < deadline:
            time.sleep(0.05)
            state = viewer.reduce_progress(expr, 0, go=True)
        assert state["state"] == "done", state

    first = "t.mean('time')"
    others = [f"t.sel(month={m}).mean('time')" for m in range(1, MONTHS + 1)]
    others += ["t.max('time')", "t.min('time')"]
    for expr in [first] + others[:module.REDUCED_KEPT]:
        build(expr)
    assert viewer.reduce_cost(first, 0)["done"] is False          # pushed out
    build(first)
    assert np.isfinite(viewer.values(first, 0, 0)).all()


def test_a_pick_that_matches_nothing_is_said(viewer):
    with pytest.raises(ValueError, match="no time step matches"):
        viewer.values("t.sel(month=11).mean('time')", 0, 0)


def test_the_page_builds_a_reduction_over_http(viewer):
    from gmpas.viewer import PAGE, _handler, bind

    srv = bind(_handler(viewer, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        q = urllib.request.quote("u.mean('time')")
        deadline, state = time.time() + 30, None
        while state != "done" and time.time() < deadline:     # as the page polls
            with urllib.request.urlopen(f"{base}/api/reduce?var={q}&level=0") as r:
                state = json.load(r)["state"]
            time.sleep(0.05)
        assert state == "done"
        with urllib.request.urlopen(f"{base}/api/frame?var={q}&time=0&level=0"
                                    f"&extent=-30,30,-15,15") as r:
            assert r.read()[:4] == b"\x89PNG"
        np.testing.assert_allclose(viewer.values("u.mean('time')", 0, 0), 0.5)
    finally:
        srv.shutdown()


# --------------------------------------------- histograms and figure exports

def _bars(png: bytes):
    from PIL import Image

    image = Image.open(__import__("io").BytesIO(png))
    assert image.format == "PNG" and len(image.convert("RGB").getcolors(1 << 20)) > 2
    return image


def test_a_histogram_counts_the_cells_in_view_as_xarray_does(viewer, truth, monkeypatch):
    import matplotlib.axes

    counted = []
    real = matplotlib.axes.Axes.hist
    monkeypatch.setattr(matplotlib.axes.Axes, "hist",
                        lambda self, x, *a, **k: counted.append(np.asarray(x).ravel())
                        or real(self, x, *a, **k))
    assert "hist" in next(v for v in viewer.describe()["variables"]
                          if v["name"] == "t")["kinds"]
    extent = (-25.0, 5.0, -15.0, 15.0)                 # the cells at -20 and 0 E
    _bars(viewer.plot("t", 1, 0, "hist", extent, 500, 300))
    lon = np.asarray(viewer.mesh.lon_cell)
    want = truth.isel(Time=1).values[(lon > -25) & (lon < 5)]
    np.testing.assert_allclose(np.sort(counted[-1]), np.sort(want))


def test_a_histogram_of_an_anomaly_and_of_an_empty_view(viewer):
    _bars(viewer.plot("t - t.mean('time')", 2, 0, "hist", viewer.home, 400, 300))
    with pytest.raises(ValueError, match="no data in this view"):
        viewer.plot("t", 0, 0, "hist", (100.0, 110.0, 50.0, 60.0), 400, 300)


def test_a_figure_exports_an_expression_and_a_histogram(viewer):
    _bars(viewer.figure("t - t.mean('time')", 3, 0, viewer.home, "RdBu_r", None, None,
                        "notebook"))
    _bars(viewer.figure("t", 3, 0, viewer.home, None, None, None, "notebook",
                        kind="hist"))


def test_a_figure_of_layers_is_the_stack_not_the_map(viewer):
    from PIL import Image

    stack = {"layers": [{"kind": "contourf", "var": "t"},
                        {"kind": "contour", "var": "u"}]}
    png = viewer.figure("t", 0, 0, viewer.home, None, None, None, "notebook",
                        kind="layers", layers=stack)
    plain = viewer.figure("t", 0, 0, viewer.home, None, None, None, "notebook")
    assert png != plain
    assert Image.open(__import__("io").BytesIO(png)).size == (900, 500)

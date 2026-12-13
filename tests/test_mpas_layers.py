"""A figure of layers on an MPAS run: fields and winds over one another.

Each layer is the field sampled onto the view's pixels as the fast map samples
it -- the cell under each pixel -- and drawn by `gmpas.layers` on that grid.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
import xarray as xr

from gmpas import script

pytest.importorskip("cartopy", reason="layers are drawn on a map")


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
    from conftest import EARTH_RADIUS, write_mesh
    from gmpas.viewer import Viewer

    folder = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(0)
    lon = rng.uniform(-180, 180, 500)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
    mesh = folder / "mesh.nc"
    # cells wide enough to meet, so the map is drawn everywhere
    areas = np.full(500, 0.85 * 4 * np.pi * EARTH_RADIUS ** 2 / 500)
    write_mesh(mesh, list(zip(lon, lat, strict=True)), areas=areas)
    with xr.open_dataset(mesh) as ds:
        full = ds.load()
    mesh.unlink()
    n = full.sizes["nCells"]
    full["sst"] = (("Time", "nCells"), np.degrees(full["latCell"].values)[None])
    full["skintemp"] = (("Time", "nCells"), np.degrees(full["lonCell"].values)[None])
    full["u10"] = (("Time", "nCells"), np.ones((1, n)))
    full["v10"] = (("Time", "nCells"), np.zeros((1, n)))
    full.to_netcdf(folder / "history.2012-01-01_00.00.00.nc")
    v = Viewer(folder, nx=300, ny=150)
    yield v
    v.close()


def test_a_run_says_it_draws_layers(viewer):
    meta = viewer.describe()
    sst = next(v for v in meta["variables"] if v["name"] == "sst")
    assert "layers" in sst["kinds"] and sst["spatial"]
    assert "quiver" in meta["layer_schema"]["kinds"]
    assert meta["kind_caps"]["layers"]["colour"] is False


def test_a_layer_is_the_cell_under_each_pixel(viewer):
    from gmpas.viewer import _MeshOnGrid

    extent = (-60.0, 60.0, -30.0, 30.0)
    grid = _MeshOnGrid(viewer, extent, 400, 200)
    da = grid._cropped("sst", 0, 0, extent)
    assert da.dims == ("lat", "lon") and da.shape == (grid.ny, grid.nx)
    assert np.all(np.diff(da["lat"].values) > 0)
    # sst holds each cell's own latitude: the rows run south to north with it,
    # and every pixel is the value of the cell the mesh finds there
    lon, lat = np.meshgrid(da["lon"].values, da["lat"].values)
    cells = viewer.mesh.cell_of(lon.ravel(), lat.ravel())
    want = np.asarray(viewer.mesh.lat_cell)[cells].reshape(da.shape)
    shown = np.isfinite(da.values)
    assert shown.mean() > 0.5
    np.testing.assert_allclose(da.values[shown], want[shown])


def test_contours_and_winds_over_a_field_draw(viewer):
    from PIL import Image

    state = script.resolve(script.parse(
        "contourf(sst)\ncontour(skintemp, colors='black')\nvectors(u10, v10)"),
        viewer.describe())
    assert state["kind"] == "layers"
    png = viewer.plot("sst", 0, 0, "layers", (-60, 60, -30, 30), 640, 400,
                      layers=state["layers"])
    image = Image.open(io.BytesIO(png))
    assert image.size == (640, 400)
    assert len(image.convert("RGB").getcolors(1 << 20)) > 20      # not a blank page


def test_a_layer_the_run_does_not_have_is_refused(viewer):
    with pytest.raises(script.ScriptError, match="layer 2 \\(contour\\): var='slp'"):
        script.resolve(script.parse("contourf(sst)\ncontour(slp)"), viewer.describe())
    with pytest.raises(ValueError, match="not a map variable"):
        viewer.plot("sst", 0, 0, "layers", (-60, 60, -30, 30),
                    layers={"figure": {}, "layers": [{"kind": "contour", "var": "nope"}]})


def test_a_layer_may_be_an_expression_of_the_runs_fields(viewer):
    state = script.resolve(script.parse(
        "contourf(sst)\ncontour(skintemp - 273.15, labels=True, label_fontsize=6)"),
        viewer.describe())
    assert state["layers"]["layers"][1]["var"] == "skintemp - 273.15"
    from gmpas.viewer import _MeshOnGrid

    extent = (-60.0, 60.0, -30.0, 30.0)
    grid = _MeshOnGrid(viewer, extent, 400, 200)
    plain = grid._cropped("skintemp", 0, 0, extent).values
    shifted = grid._cropped("skintemp - 273.15", 0, 0, extent).values
    shown = np.isfinite(plain)
    np.testing.assert_allclose(shifted[shown], plain[shown] - 273.15)
    assert viewer.plot("sst", 0, 0, "layers", extent, 640, 400, layers=state["layers"])


def test_a_lone_contourf_on_a_run_is_drawn_as_one_layer(viewer):
    state = script.resolve(script.parse("contourf(sst)"), viewer.describe())
    assert state["kind"] == "layers"
    assert state["layers"]["layers"][0]["kind"] == "contourf"


def test_the_largest_value_in_view_is_the_cells_own(viewer):
    # sst holds each cell's latitude, skintemp its longitude
    whole = viewer.extreme("sst", 0, 0, (-180, 180, -90, 90), "max")
    lat = np.asarray(viewer.mesh.lat_cell)
    assert whole["cell"] == int(np.argmax(lat)) and whole["value"] == lat.max()
    assert whole["cells"] == lat.size
    box = viewer.extreme("sst", 0, 0, (-60, 60, -30, 30), "min")
    lon = np.asarray(viewer.mesh.lon_cell)
    inside = (lat >= -30) & (lat <= 30) & (((lon + 60) % 360) <= 120)
    assert box["cells"] == int(inside.sum())
    assert box["value"] == lat[inside].min() and box["lat"] == round(box["value"], 4)
    with pytest.raises(ValueError, match="no data in this view"):
        viewer.extreme("sst", 0, 0, (0, 0.0001, 89.9999, 90), "max")
    with pytest.raises(ValueError, match="not max or min"):
        viewer.extreme("sst", 0, 0, (-180, 180, -90, 90), "mean")


# ------------------------------------------- every kind, projection and look
# These were covered on lat/lon files only; core gmpas draws them on MPAS
# runs too (viewer._MeshOnGrid), so they are held to it here.

def _png(data: bytes):
    from PIL import Image

    assert data[:4] == b"\x89PNG"
    image = Image.open(io.BytesIO(data))
    assert len(image.convert("RGB").getcolors(1 << 20)) > 1     # not a blank page
    return image


def test_every_layer_kind_draws_on_a_run(viewer, monkeypatch):
    from gmpas import layers as L
    from gmpas import naturalearth

    # Natural Earth fetches are network I/O; features are drawn from what the
    # environment already has, and one not there is left out
    monkeypatch.setattr(naturalearth, "_fetch", lambda *a: "no network in tests")
    monkeypatch.setattr(naturalearth, "_warned", True)
    for kind, spec in L.LAYER_KINDS.items():
        if spec["group"] == "feature" and kind not in ("coastlines", "gridlines"):
            continue
        layer = {"kind": kind}
        if "var" in spec["needs"]:
            layer["var"] = "sst"
        if "u" in spec["needs"]:
            layer.update(u="u10", v="v10")
        stack = {"layers": [layer, {"kind": "coastlines"}]}
        _png(viewer.plot("sst", 0, 0, "layers", (-60, 60, -30, 30), 500, 300,
                         layers=stack))


@pytest.mark.parametrize("projection", ["PlateCarree", "Robinson", "Mollweide",
                                        "EqualEarth", "Orthographic",
                                        "NorthPolarStereo", "SouthPolarStereo",
                                        "LambertConformal", "Mercator"])
def test_every_projection_draws_a_run_with_its_title_inside(viewer, projection):
    import matplotlib.pyplot as plt

    from gmpas import layers as L
    from gmpas.viewer import _MeshOnGrid

    extent = (-30.0, 50.0, 20.0, 70.0)
    stack = viewer.layer_stack({"figure": {"projection": projection, "title": "T"},
                                "layers": [{"kind": "contourf", "var": "sst"},
                                           {"kind": "coastlines"}]}, "sst")
    fig = plt.figure(figsize=(8, 6), dpi=60, layout="constrained")
    try:
        L.draw(_MeshOnGrid(viewer, extent, 320, 200), fig, stack, 0, 0, extent)
        fig.canvas.draw()
        box = fig._suptitle.get_window_extent(fig.canvas.get_renderer())
        assert box.y1 <= fig.bbox.height + 0.5
    finally:
        plt.close(fig)


@pytest.mark.parametrize("extent", [(-179.5, 179.5, -90, 90), (100, 180, -60, -10),
                                    (-180, 179, -90, -60), (-180, 179, 60, 90),
                                    (10, 12, 45, 46)])
@pytest.mark.parametrize("projection", ["Robinson", "Orthographic",
                                        "LambertConformal", "SouthPolarStereo"])
def test_every_projection_survives_every_view_of_a_run(viewer, projection, extent):
    """A reload starts from the global view with the saved projection; a conic
    map there, or on the far pole, once had corners at inf and failed to draw."""
    stack = {"figure": {"projection": projection},
             "layers": [{"kind": "contourf", "var": "sst"}, {"kind": "coastlines"}]}
    assert viewer.plot("sst", 0, 0, "layers", extent, 320, 240,
                       layers=stack)[:4] == b"\x89PNG"


def test_gridlines_draw_above_a_filled_layer_of_a_run(viewer):
    """Gridliner pins itself to zorder 2, under any filled layer, whatever
    zorder it is given -- so it is set afterwards."""
    import matplotlib.pyplot as plt

    from gmpas import layers as L
    from gmpas.viewer import _MeshOnGrid

    extent = (-60.0, 60.0, -30.0, 30.0)
    stack = viewer.layer_stack({"layers": [{"kind": "contourf", "var": "sst"},
                                           {"kind": "gridlines"}]}, "sst")
    fig = plt.figure()
    try:
        ax = L.draw(_MeshOnGrid(viewer, extent, 300, 150), fig, stack, 0, 0, extent)
        grid = next(a for a in ax.artists if type(a).__name__ == "Gridliner")
        fills = [c.get_zorder() for c in ax.collections if hasattr(c, "levels")]
        assert grid.get_zorder() > max(fills)
    finally:
        plt.close(fig)


def test_with_no_stack_a_run_starts_from_its_field_coastlines_and_gridlines(viewer):
    stack = viewer.layer_stack(None, "skintemp")
    assert [(layer["kind"], layer.get("var")) for layer in stack["layers"]] == \
        [("contourf", "skintemp"), ("coastlines", None), ("gridlines", None)]


@pytest.mark.parametrize("look", ["matplotlib", "grads", "ferret"])
@pytest.mark.parametrize("side", ["bottom", "right"])
def test_a_run_s_figure_takes_each_look_and_colorbar_side(viewer, look, side):
    stack = {"figure": {"look": look, "colorbar": side, "title": "SST",
                        "subtitle": "a run"},
             "layers": [{"kind": "contourf", "var": "sst"},
                        {"kind": "contour", "var": "skintemp"}]}
    _png(viewer.plot("sst", 0, 0, "layers", (-60, 60, -30, 30), 500, 320,
                     layers=stack))


# ----------------------------------------------------------------- presets

PRESET = {"figure": {"projection": "Robinson", "title": "SST and wind"},
          "layers": [{"kind": "contourf", "var": "sst", "options": {"levels": 8}},
                     {"kind": "quiver", "u": "u10", "v": "v10"}]}


def test_a_preset_applies_unchanged_to_a_run_with_the_same_fields(viewer):
    assert viewer.bind_preset(json.dumps(PRESET)) == PRESET


def test_a_preset_is_renamed_only_where_it_must_be_on_a_run(viewer):
    upper = json.loads(json.dumps(PRESET).replace('"sst"', '"SST"'))     # SST finds sst
    got = viewer.bind_preset(upper, {"u10": "v10", "v10": "u10"})        # a mapping wins
    assert [got["layers"][0]["var"], got["layers"][1]["u"], got["layers"][1]["v"]] == \
        ["sst", "v10", "u10"]
    assert got["layers"][0]["options"] == PRESET["layers"][0]["options"]
    assert got["figure"] == PRESET["figure"]


def test_a_preset_names_every_field_the_run_lacks(viewer):
    from gmpas.layers import MissingVariables

    alien = json.loads(json.dumps(PRESET))
    alien["layers"][0]["var"], alien["layers"][1]["u"] = "t2m", "uwnd"
    with pytest.raises(MissingVariables) as err:
        viewer.bind_preset(alien)
    assert err.value.missing == ["t2m", "uwnd"]
    assert set(err.value.choices) >= {"sst", "u10", "v10"}


def test_the_page_binds_a_preset_to_a_run_over_http(viewer):
    import threading
    import urllib.parse
    import urllib.request

    from gmpas.viewer import PAGE, _handler, bind

    srv = bind(_handler(viewer, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        q = urllib.parse.urlencode({"stack": json.dumps(PRESET)})
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}"
                                    f"/api/layers/bind?{q}") as r:
            assert json.load(r)["stack"] == PRESET
    finally:
        srv.shutdown()


# ------------------------------------------------- a GIF of a run's layers

@pytest.fixture(scope="module")
def steps_run(tmp_path_factory):
    """Three steps of a run whose field drifts, so an open colour range would
    move from frame to frame."""
    from conftest import EARTH_RADIUS, write_mesh
    from gmpas.viewer import Viewer

    folder = tmp_path_factory.mktemp("steps")
    rng = np.random.default_rng(1)
    lon = rng.uniform(-180, 180, 400)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 400)))
    base = folder / "mesh.tmp"
    write_mesh(base, list(zip(lon, lat, strict=True)),
               areas=np.full(400, 0.85 * 4 * np.pi * EARTH_RADIUS ** 2 / 400))
    with xr.open_dataset(base) as ds:
        mesh = ds.load()
    base.unlink()
    for step in range(3):
        ds = mesh.copy(deep=True)
        ds["sst"] = (("Time", "nCells"), (lat + 10.0 * step)[None])
        ds["mslp"] = (("Time", "nCells"), (1000.0 + lon / 10 + step)[None])
        ds.to_netcdf(folder / f"history.2012-01-0{step + 1}_00.00.00.nc")
    v = Viewer(folder, nx=300, ny=150)
    yield v
    v.close()


def test_a_gif_of_a_runs_layers_has_a_frame_per_step(steps_run):
    from PIL import Image

    stack = {"layers": [{"kind": "contourf", "var": "sst"},
                        {"kind": "contour", "var": "mslp"}]}
    gif = steps_run.gif("sst", 0, (-90, 90, -45, 45), "viridis", None, None, None, None,
                        kind="layers", layers=stack)
    assert Image.open(io.BytesIO(gif)).n_frames == 3


def test_a_gif_freezes_a_runs_colour_ranges_and_contour_values(steps_run):
    import matplotlib.pyplot as plt

    from gmpas import layers as L
    from gmpas.viewer import _MeshOnGrid

    extent = (-90.0, 90.0, -45.0, 45.0)
    grid = _MeshOnGrid(steps_run, extent, 300, 150)
    stack = steps_run.layer_stack({"layers": [
        {"kind": "contourf", "var": "sst", "options": {"levels": 6}},
        {"kind": "contour", "var": "mslp"},
        {"kind": "contourf", "var": "sst", "options": {"levels": "0, 50, 300"}}]}, "sst")
    frozen = L.freeze_ranges(grid, stack, 0, extent)
    assert "vmin" in frozen["layers"][0]["options"]
    assert "vmin" not in frozen["layers"][2]["options"]        # explicit levels win
    levels = []
    for step in (0, 2):
        fig = plt.figure()
        try:
            ax = L.draw(grid, fig, frozen, step, 0, extent)
            levels.append([list(c.levels) for c in ax.collections if hasattr(c, "levels")])
        finally:
            plt.close(fig)
    assert levels[0] == levels[1]


def test_a_gif_of_layers_needs_more_than_one_step(viewer):
    with pytest.raises(ValueError, match="only one step"):
        viewer.gif("sst", 0, (-60, 60, -30, 30), "viridis", None, None, None, None,
                   kind="layers")


def test_a_gif_of_a_plot_not_drawn_per_step_is_refused(steps_run):
    with pytest.raises(ValueError, match="not drawn per step"):
        steps_run.gif("sst", 0, (-60, 60, -30, 30), "viridis", None, None, None, None,
                      kind="hovmoller")

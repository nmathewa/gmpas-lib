"""A figure of layers on an MPAS run: fields and winds over one another.

Each layer is the field sampled onto the view's pixels as the fast map samples
it -- the cell under each pixel -- and drawn by `gmpas.layers` on that grid.
"""

from __future__ import annotations

import io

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

    # Natural Earth fetches are network I/O; features are drawn from what the
    # environment already has
    monkeypatch.setattr(L, "_ensure_natural_earth", lambda *a: None)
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

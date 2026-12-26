"""Layer stacks: what a stack may say, and how it is bound and drawn on a run.

A stack arrives from the page or a preset as untrusted JSON: every key,
option and name is checked and refused by name, never passed through. A
preset made for one run binds to another by field name, and a GIF of layers
keeps the same colour ranges and contour values on every frame.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr

from gmpas import layers as L

pytest.importorskip("cartopy", reason="layers are drawn on a map")

SPATIAL = ["t", "u", "v", "z"]


COUNTS = {name: 3 for name in SPATIAL}


@pytest.mark.parametrize("stack, message", [
    ({"layers": [{"kind": "exec"}]}, "kind 'exec'"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"transform": 1}}]},
     "unknown option"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"cmap": "__import__"}}]},
     "not a known colormap"),
    ({"layers": [{"kind": "coastlines", "options": {"color": "red; x"}}]}, "not a colour"),
    ({"layers": [{"kind": "contour", "var": "t", "options": {"label_fmt": "%s%n"}}]},
     "printf number format"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"hatches": "abc"}}]},
     "hatch patterns"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"levels": "5, 3"}}]},
     "must increase"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"levels": 1}}]},
     "count of levels"),
    ({"layers": [{"kind": "contourf", "var": "__class__"}]}, "not a map variable"),
    ({"layers": [{"kind": "quiver", "u": "u"}]}, "v=None"),
    ({"layers": [{"kind": "contourf", "var": "t", "level": 3}]}, "out of range"),
    ({"layers": [{"kind": "coastlines", "opacity": 2}]}, "outside"),
    ({"layers": [{"kind": "coastlines", "__proto__": 1}]}, "unknown key"),
    ({"layers": [{"kind": "coastlines"}] * (L.MAX_LAYERS + 1)}, "at most"),
    ({"figure": {"projection": "Foo"}, "layers": []}, "projection"),
    ({"layers": [], "extra": 1}, "unknown stack key"),
    ("{not json", "not valid JSON"),
])
def test_a_bad_stack_is_refused_by_name(stack, message):
    with pytest.raises(ValueError, match=message):
        L.clean(stack, SPATIAL, COUNTS)


def test_options_are_coerced_to_their_types():
    stack = L.clean(json.dumps({"layers": [
        {"kind": "contourf", "var": "t", "opacity": "0.5", "level": "2",
         "options": {"levels": "0, 10, 20", "vmin": "1", "colorbar": "false",
                     "hatches": "//, , .."}},
        {"kind": "contour", "var": "z", "options": {"levels": "12", "colors": "red, blue"}},
    ]}), SPATIAL, COUNTS)
    fill, lines = stack["layers"]
    assert fill["opacity"] == 0.5 and fill["level"] == 2
    assert fill["options"] == {"levels": [0.0, 10.0, 20.0], "vmin": 1.0, "colorbar": False,
                               "hatches": ["//", None, ".."]}
    assert lines["options"] == {"levels": 12, "colors": ["red", "blue"]}
    assert isinstance(stack, L.Stack)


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


PRESET = {"figure": {"projection": "Robinson", "title": "SST and wind"},
          "layers": [{"kind": "contourf", "var": "sst", "options": {"levels": 8}},
                     {"kind": "quiver", "u": "u10", "v": "v10"}]}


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

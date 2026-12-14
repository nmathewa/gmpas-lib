"""Rendering: palettes, colour levels, the rasterizer, projections and layers.

Every pixel gmpas draws is a cell's own value, never a blend, and a frame
nobody set an option on is the frame it always was. The static demo's
JavaScript re-implementation of `ViewIndex` is compared with Python pixel for
pixel (attention.md, "the two rasterizers"): if it fails, fix the drift and
never relax the test.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import threading
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from conftest import EARTH_RADIUS, write_mesh
from gmpas import RASTER_THRESHOLD, MpasMesh, cell_field, rasterize, should_raster
from gmpas import colour as C
from gmpas import layers as L
from gmpas import palettes as P
from gmpas import projection as PR
from gmpas.palettes import encode, grads, spk
from gmpas.raster import grid_points, target_grid

pytest.importorskip("cartopy", reason="needs the `plot` extra")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _rgb255(cmap, x):
    return [round(v * 255) for v in cmap(x)[:3]]


def _decode(png: bytes):
    from PIL import Image

    im = Image.open(io.BytesIO(png))
    pal = np.asarray(im.getpalette()[:768], dtype=np.uint8).reshape(256, 3)
    return im, np.asarray(im)[::-1], pal                # row 0 = south


@pytest.fixture
def regional(tmp_path):
    """Four cells: any wide view has pixels off the mesh."""
    from gmpas.viewer import Viewer

    run = tmp_path / "run"
    run.mkdir()
    write_mesh(run / "history.2012-02-25_00.00.00.nc",
               [(0.0, 0.0), (10.0, 0.0), (5.0, 8.0), (-6.0, 4.0)])
    v = Viewer(run, nx=80, ny=60)
    yield v
    v.series.close()


@pytest.fixture(scope="module")
def globe(tmp_path_factory):
    """500 random cells wide enough to meet: `sst` is each cell's latitude,
    `skintemp` its longitude, (u10, v10) a uniform wind."""
    import xarray as xr

    from gmpas.viewer import Viewer

    folder = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(0)
    lon = rng.uniform(-180, 180, 500)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, 500)))
    mesh = folder / "mesh.nc"
    write_mesh(mesh, list(zip(lon, lat, strict=True)),
               areas=np.full(500, 0.85 * 4 * np.pi * EARTH_RADIUS ** 2 / 500))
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


# ------------------------------------------------------------------ palettes


def test_ferret_palettes_parse_as_ferret_draws_them():
    """.spk: percent positions interpolate, a repeated position is a hard
    step, ends pad, a by-level palette is one colour per level (#113)."""
    from matplotlib.colors import ListedColormap

    cmap = spk.parse("RGB_Mapping Percent\n0 0 0 0\n100 100 0 100\n", "t")
    assert _rgb255(cmap, 0.5) == pytest.approx([128, 0, 128], abs=1), "percent blend"
    cmap = spk.parse("! a comment\n 0.  100. 0. 0.   ! red\n100.  0. 0. 100.\n", "t")
    assert _rgb255(cmap, 0.0) == [255, 0, 0], "no header means percent; comments skipped"
    cmap = spk.parse("0 100 0 0\n50 100 0 0\n50 0 0 100\n100 0 0 100\n", "t")
    assert (_rgb255(cmap, 0.49), _rgb255(cmap, 0.51)) == ([255, 0, 0], [0, 0, 255]), \
        "a repeated position is a hard step"
    cmap = spk.parse("20 100 0 0\n80 0 0 100\n", "t")
    assert (_rgb255(cmap, 0.0), _rgb255(cmap, 1.0)) == ([255, 0, 0], [0, 0, 255]), \
        "ends pad with their end colours"
    cmap = spk.parse("RGB_Mapping By_level\n\n2 0 100 0\n1 100 0 0\n3 0 0 100\n", "t")
    assert isinstance(cmap, ListedColormap) and \
        [_rgb255(cmap, i) for i in range(3)] == [[255, 0, 0], [0, 255, 0], [0, 0, 255]], \
        "by level: never blended"
    folder = resources.files("gmpas.palettes") / "ferret"
    notice = (folder / "NOTICE.txt").read_text()
    for stem in P.FERRET:
        assert spk.parse((folder / f"{stem}.spk").read_text(errors="replace"),
                         stem).N >= 2, stem
        assert f"{stem}.spk" in notice, f"{stem} missing from NOTICE.txt"


@pytest.mark.parametrize("text, error", [
    ("RGB_Mapping By_Value\n0 0 0 0\n30 100 0 0\n", spk.SpkByValue),
    ("0 1 2\n", "position red green blue"),
    ("RGB_Mapping Sideways\n0 0 0 0\n", "unknown RGB_Mapping"),
    ("! nothing\n", "no colours"),
])
def test_a_palette_ferret_would_not_read_is_refused(text, error):
    """By-value palettes and malformed files say what is wrong."""
    if isinstance(error, str):
        with pytest.raises(ValueError, match=error):
            spk.parse(text, "t")
    else:
        with pytest.raises(error):
            spk.parse(text, "t")


def test_the_grads_colours_are_grads_own():
    """From GrADS src/gxdb.c: the 13-colour rainbow and the 16-colour table."""
    cmap = grads.rainbow()
    assert [tuple(_rgb255(cmap, i)) for i in range(13)] == [
        (160, 0, 200), (130, 0, 220), (30, 60, 255), (0, 160, 255), (0, 200, 200),
        (0, 210, 140), (0, 220, 0), (160, 230, 50), (230, 220, 50), (230, 175, 45),
        (240, 130, 40), (250, 60, 60), (240, 0, 130)]
    reds = [0, 255, 250, 0, 30, 0, 240, 230, 240, 160, 160, 0, 230, 0, 130, 170]
    greens = [0, 255, 60, 220, 60, 200, 0, 220, 130, 0, 230, 160, 175, 210, 0, 170]
    blues = [0, 255, 60, 0, 255, 200, 130, 50, 40, 200, 50, 255, 45, 140, 220, 170]
    assert list(grads.COLORS) == list(zip(reds, greens, blues, strict=True))


def test_the_picker_offers_every_palette_common_first(regional, monkeypatch):
    """Every name resolves in matplotlib, none twice, viridis first; cmocean
    is offered only when installed; registering twice is harmless."""
    from matplotlib import colormaps

    P.register()
    P.register()
    meta = regional.describe()
    assert list(meta["palettes"]) == ["common", "matplotlib", "cmocean", "ferret", "grads"]
    assert meta["cmaps"][0] == "viridis"
    assert meta["palettes"]["common"][:2] == ["viridis", "RdBu_r"]
    assert len(meta["cmaps"]) == len(set(meta["cmaps"])), "a palette offered twice"
    assert set(meta["ramps"]) == set(meta["cmaps"])
    assert [n for n in meta["cmaps"] if n not in colormaps] == []
    assert {"bands", "reverse", "under_color", "over_color", "missing_color"} <= \
        set(meta["colour_options"])
    monkeypatch.setattr(P, "_import_cmocean", lambda: None)
    assert P.groups()["cmocean"] == []
    assert not [n for n in C.picker()["common"] if n.startswith("cmo.")]
    with pytest.raises(ValueError, match="not a known colormap"):
        P.get("__import__")


def test_a_frame_with_no_colour_options_is_what_it_always_was():
    """The default MPAS colours, pinned by hash of the decoded pixels and
    palette (not PNG bytes, which differ between zlib builds)."""
    from gmpas.viewer import CMAPS, _palette, _png, ramp

    assert CMAPS == ["viridis", "plasma", "magma", "cividis", "turbo", "RdBu_r",
                     "coolwarm", "BrBG", "Blues", "Spectral_r"]
    assert hashlib.sha256(bytes(_palette("viridis"))).hexdigest() == \
        "ac9aa2d5507749ec59799cacb5975a9dc5fd0a11fad50ef73e4345c32207559d"
    joined = "|".join(",".join(ramp(name)) for name in CMAPS)
    assert hashlib.sha256(joined.encode()).hexdigest() == \
        "beb9a95aab563128fb0be9f80f518a4572d6e6447bfff40f34b958732c8a16d1"
    field = np.linspace(-0.5, 1.5, 40 * 30).reshape(30, 40)
    field[3, 5] = np.nan
    golden = {
        ("viridis", 0.0, 1.0, 1):
            "050374c9c4f068e73555905cd08814579a8971cdbcda318cc2bad7feeedbb151",
        ("RdBu_r", -1.0, 2.0, 6):
            "e3e3f5be0e901a7bdd215e90ca3b96db4a21649dcd57e38f8fbe6183601e115e",
    }
    from PIL import Image

    for (cmap, lo, hi, compress), want in golden.items():
        im = Image.open(io.BytesIO(_png(field, cmap, lo, hi, compress)))
        h = hashlib.sha256()
        h.update(im.mode.encode())
        h.update(np.asarray(im).tobytes())
        h.update(bytes(im.getpalette()[:768]))
        h.update(str(im.info.get("transparency")).encode())
        assert h.hexdigest() == want, f"{cmap} frame changed"


# ------------------------------------------------------- the colour encoder


def _matplotlib_rgb(values, opts, lo, hi):
    from matplotlib.cm import ScalarMappable

    cmap, norm, _ = P.scale(opts, lo, hi)
    return np.round(ScalarMappable(norm=norm, cmap=cmap).to_rgba(values)[..., :3] * 255)


@pytest.mark.parametrize("opts, exact", [
    ({"cmap": "viridis"}, False),
    ({"cmap": "ferret.rnb2", "reverse": True}, False),
    ({"cmap": "grads.rainbow", "norm": "power", "gamma": 0.4}, False),
    ({"cmap": "viridis", "norm": "log"}, False),
    ({"cmap": "grads.rainbow"}, True),                        # short listed palette
    ({"cmap": "grads.rainbow", "bands": 13, "extend": "both"}, True),
])
def test_the_page_paints_what_matplotlib_would(opts, exact):
    """Continuous ramps within a quantisation step (12/255: 252 palette steps
    against matplotlib's 256); listed palettes and bands exactly."""
    lo, hi = (1.0, 100.0) if opts.get("norm") == "log" else (0.0, 13.0)
    values = np.linspace(lo, hi - 1e-9, 400).reshape(20, 20)
    png, spec = encode.png(values, opts, lo, hi)
    _, idx, pal = _decode(png)
    ours, reference = pal[idx].astype(float), _matplotlib_rgb(values, opts, lo, hi)
    if exact:
        assert np.array_equal(ours, reference)
    else:
        assert np.abs(ours - reference).max() <= 12
    if "bands" in opts:
        png, spec = encode.png(np.array([[13.0]]), opts, 0.0, 13.0)
        assert _decode(png)[1][0, 0] == 12, "the maximum belongs in the last band"
        assert len(spec["stops"]) == 13 and spec["edges"][-1] == 13.0


def test_off_mesh_stays_clear_and_missing_takes_its_colour(regional):
    """Reserved indices for under, over, missing and off grid; a colour for
    missing data never paints the empty space around a regional mesh."""
    field = np.array([[-5.0, 0.0, 2.5, 5.0, 7.5, 10.0, 12.0, np.nan]])
    outside = np.zeros(field.shape, bool)
    outside[0, 6] = True
    png, _ = encode.png(field, {"cmap": "viridis", "missing_color": "red"}, 0.0, 10.0,
                        outside=outside)
    im, idx, pal = _decode(png)
    assert im.mode == "P" and im.info["transparency"] == encode.CLEAR
    assert (idx[0, 0], idx[0, 6], idx[0, 7]) == (encode.UNDER, encode.CLEAR,
                                                 encode.MISSING)
    assert tuple(pal[encode.MISSING]) == (255, 0, 0)
    png, _ = encode.png(field, {"cmap": "viridis"}, 0.0, 10.0)
    assert _decode(png)[1][0, 7] == encode.CLEAR, "no missing colour: transparent"

    png, _, _ = regional.frame("areaCell", 0, 0, (-30.0, 40.0, -20.0, 30.0), "viridis",
                               None, None, 80, 60, colour={"missing_color": "red"})
    _, idx, _ = _decode(png)
    assert idx[0, 0] == encode.CLEAR and (idx < encode.DATA).any()
    assert not (idx == encode.MISSING).any()


# ------------------------------------------------------------------ levels


@pytest.mark.parametrize("text, lo, hi, want", [
    ("(,,2.5)", 0.3, 28.9, [2.5 * k for k in range(13)]),
    ("(-25,0,5)(0,25,1)", 0.0, 1.0, [-25, -20, -15, -10, -5, *range(0, 26)]),
    ("(-inf)(0)(1)(2)(5)(10)(inf)", 0.0, 1.0, [0, 1, 2, 5, 10]),
    (" ( -INF ) (0, 10, 2.5) ", 0.0, 1.0, [0, 2.5, 5, 7.5, 10]),
    ("(0,10,3)", 0.0, 1.0, [0, 3, 6, 9]),
])
def test_colour_levels_are_ferret_expressions(text, lo, hi, want):
    """Multiples rounded outwards, segments sharing a level once, open
    ends; parsed, never evaluated."""
    e = P.level_edges(P.parse_levels(text), lo, hi)
    assert [*e[:-1].tolist(), float(np.nextafter(e[-1], -np.inf))] == want
    assert np.array_equal(P.level_edges(P.parse_levels("6"), 0.0, 30.0),
                          P.band_edges(0.0, 30.0, 6)), "a count is equal steps"
    assert P.extend_of({"levels": "(0,1,0.5)(inf)", "extend": "min"}) == "both"


@pytest.mark.parametrize("call, why", [
    (lambda: P.parse_levels("__import__('os')"), "not understood"),
    (lambda: P.parse_levels("(0,10,0)"), "above zero"),
    (lambda: P.parse_levels("(10,0,1)"), "hi above lo"),
    (lambda: P.parse_levels("(0)(inf)(5)"), "belongs at the end"),
    (lambda: P.parse_levels("300"), "between 1 and 252"),
    (lambda: P.level_edges(P.parse_levels("(5)(1)"), 0.0, 30.0), "must increase"),
    (lambda: P.level_edges(P.parse_levels("(,,0.001)"), 0.0, 30.0), "at most 252"),
    (lambda: C.clean({"levels": "(,,2)", "bands": 8}), "cannot be combined"),
    (lambda: C.clean({"levels": "(,,2)", "norm": "log"}), "set the steps"),
    (lambda: L.interval_levels(0.0, 1000.0, 0.5, 0.0), "the limit is 256"),
    (lambda: L.interval_levels(1.0, 9.0, 10.0, 100.5), "no level between"),
])
def test_impossible_levels_say_what_to_change(call, why):
    """Colour levels and contour intervals are refused by name (#90)."""
    with pytest.raises(ValueError, match=why):
        call()


def test_contour_intervals_sit_on_the_reference_value():
    """#90: levels are reference + k * interval, bounded by min/max_level."""
    levels = L.interval_levels(979.0, 1021.0, 4.0, 1000.0)
    assert levels[:3] == [980.0, 984.0, 988.0] and levels[-1] == 1020.0
    assert L.interval_levels(11.0, 29.0, 5.0, 1000.0) == [15.0, 20.0, 25.0]
    assert L.interval_levels(980.0, 1000.0, 10.0, 1000.0) == [980.0, 990.0, 1000.0]
    assert L.interval_levels(979.0, 1021.0, 4.0, 1000.0, min_level=1000.0,
                             max_level=1012.0) == [1000.0, 1004.0, 1008.0, 1012.0]


def test_centring_on_a_value_makes_the_range_symmetric(regional):
    """The fast map's `center` is the layers' rule; zero contour heavy only
    when asked, negatives dashed by default."""
    assert C.centred(-2.0, 6.0, {"center": 0}) == (-6.0, 6.0)
    assert C.centred(1.0, 3.0, {"center": 0}) == (-3.0, 3.0)
    assert C.centred(-2.0, 6.0, {"center": 1}) == (-4.0, 6.0)
    assert C.centred(-2.0, 6.0, {}) == (-2.0, 6.0)
    mid = float(np.median(regional.values("areaCell", 0, 0)))
    _, lo, hi = regional.frame("areaCell", 0, 0, (-30, 40, -20, 30), "RdBu_r", None,
                               None, 80, 60, colour=json.dumps({"center": mid}))
    assert lo + hi == pytest.approx(2 * mid)

    field = np.add.outer(np.linspace(-3, 3, 20), np.zeros(20))
    for options, heavy in (({"zero_bold": True, "highlight_linewidth": 2.5}, 2.5),
                           ({}, 1.0)):
        fig, ax = plt.subplots()
        artist = ax.contour(field, levels=[-2, -1, 0, 1, 2], colors="k", linewidths=1.0)
        opts = {k: v["default"] for k, v in L.LAYER_KINDS["contour"]["options"].items()}
        L._emphasise(artist, {**opts, **options}, False)
        widths = list(np.atleast_1d(artist.get_linewidth()))
        plt.close(fig)
        assert widths == [1.0, 1.0, heavy, 1.0, 1.0], options
    assert L.LAYER_KINDS["contour"]["options"]["negative_linestyles"]["default"] == "dashed"


# ---------------------------------------------------------------- the raster


def test_each_pixel_is_its_nearest_cells_own_value(simple_mesh):
    """Sampled, never interpolated, at pixel centres, for imshow origin lower."""
    lon, lat = target_grid((0.0, 10.0, 0.0, 5.0), nx=10, ny=5)
    assert lon == pytest.approx(np.arange(10) + 0.5)
    assert lat == pytest.approx(np.arange(5) + 0.5)

    values = np.array([10.0, 20.0, 30.0, 40.0])
    img, lon, lat = rasterize(simple_mesh, values, nx=200, ny=120)
    assert img.shape == (120, 200) and lat[0] < lat[-1]
    for cell, value in enumerate(values):
        i = int(np.abs(lat - simple_mesh.lat_cell[cell]).argmin())
        j = int(np.abs(lon - simple_mesh.lon_cell[cell]).argmin())
        assert img[i, j] == value, f"cell {cell}"
    assert set(np.unique(img[np.isfinite(img)])) <= set(values), "a value invented"


def test_off_mesh_pixels_are_blank_and_the_search_bound_changes_nothing(simple_mesh):
    """Far pixels must not smear a boundary cell; bounding the KD-tree search
    (132 s -> 0.56 s on a regional mesh at global extent) is a pure speed-up."""
    values = np.array([10.0, 20.0, 30.0, 40.0])
    img, _, _ = rasterize(simple_mesh, values, nx=200, ny=120)
    assert np.isnan(img).mean() > 0.9
    far, _, _ = rasterize(simple_mesh, values, (-60.0, -20.0, -60.0, -30.0), nx=40, ny=20)
    assert np.isnan(far).all()
    assert np.isfinite(rasterize(simple_mesh, values, nx=64, ny=32,
                                 mask_outside=False)[0]).all()

    for extent in [simple_mesh.extent, (-180.0, 180.0, -90.0, 90.0)]:
        got, _, _ = rasterize(simple_mesh, values, extent, nx=120, ny=70)
        dist, idx = simple_mesh.tree().query(grid_points(extent, 120, 70))
        radius = np.sqrt(simple_mesh.area_cell / np.pi) / simple_mesh.sphere_radius
        want = np.where(dist > 2.0 * radius[idx], np.nan, values[idx]).reshape(70, 120)
        assert np.array_equal(got, want, equal_nan=True), extent

    for extent, nx, ny in [((-40.0, 40.0, -30.0, 30.0), 137, 91),
                           ((-180.0, 180.0, -89.5, 89.5), 64, 33)]:
        lon, lat = target_grid(extent, nx, ny)
        lon2, lat2 = np.meshgrid(np.radians(lon), np.radians(lat))
        want = np.stack([np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2),
                         np.sin(lat2)], axis=-1).reshape(-1, 3)
        assert np.array_equal(grid_points(extent, nx, ny), want), "not to the bit"


def test_a_reduced_radius_run_is_masked_on_its_own_sphere(tmp_path):
    """~460 m cells on a planet 1/120 of Earth: measured against Earth's
    radius every cell would shrink below a pixel and the field go NaN."""
    mesh = MpasMesh.load(write_mesh(tmp_path / "small.nc", [(0.0, 0.0), (2.0, 0.0)],
                                    radius_deg=0.5, sphere_radius=EARTH_RADIUS / 120.0,
                                    areas=[6.7e5, 6.7e5]))
    img, lon, lat = rasterize(mesh, np.array([1.0, 2.0]), nx=64, ny=24)
    for cell, value in enumerate([1.0, 2.0]):
        i = int(np.abs(lat - mesh.lat_cell[cell]).argmin())
        j = int(np.abs(lon - mesh.lon_cell[cell]).argmin())
        assert img[i, j] == value, f"cell {cell}"


def test_the_viewer_and_a_figure_rasterize_alike(globe):
    """The page's ViewIndex and `rasterize` (figures) put the same cell under
    every pixel; with no colour options a frame is the old encoder's."""
    from gmpas.viewer import _png

    extent = (-60.0, 60.0, -30.0, 30.0)
    values = globe.values("sst", 0, 0)
    view = globe.view(extent, 160, 80).frame(values)
    fig, _, _ = rasterize(globe.mesh, values, extent, nx=160, ny=80)
    assert np.array_equal(view, fig, equal_nan=True)
    png, lo, hi = globe.frame("sst", 0, 0, extent, "viridis", None, None, 160, 80)
    assert png == _png(view, "viridis", lo, hi, 1)


def test_small_meshes_draw_polygons_and_large_ones_a_raster(simple_mesh, tmp_path):
    """The automatic choice, its overrides, and a dateline cell drawn twice."""
    from matplotlib.collections import PolyCollection

    fig, ax = cell_field(simple_mesh, np.arange(4.0), method="poly")
    assert len([c for c in ax.collections if isinstance(c, PolyCollection)]) == 1
    assert not ax.images
    plt.close(fig)
    fig, ax = cell_field(simple_mesh, np.arange(4.0), method="raster", nx=64, ny=32)
    assert len(ax.images) == 1
    plt.close(fig)
    assert not should_raster(simple_mesh, "auto")
    assert should_raster(simple_mesh, "raster") and not should_raster(simple_mesh, "poly")
    with pytest.raises(ValueError, match="auto"):
        should_raster(simple_mesh, "polygons")
    simple_mesh.cell_verts = np.zeros((RASTER_THRESHOLD, 6, 2))
    assert should_raster(simple_mesh, "auto")

    mesh = MpasMesh.load(write_mesh(tmp_path / "dateline.nc", [(180.0, 0.0), (100.0, 0.0)]))
    fig, ax = cell_field(mesh, np.array([1.0, 2.0]), method="poly")
    main, seam = (c.get_paths() for c in ax.collections if isinstance(c, PolyCollection))
    assert (len(main), len(seam)) == (2, 1), "only the wrapped cell is copied"
    plt.close(fig)


# -------------------------------------------------------------- projections


@pytest.mark.parametrize("extent, coverage, name", [
    ((-180, 180, -90, 90), None, "PlateCarree"),
    ((-180, 180, 60, 90), None, "NorthPolarStereo"),
    ((100, 160, -85, -65), None, "SouthPolarStereo"),
    ((0, 120, -40, 40), None, "Orthographic"),
    ((140, 155, -10, 5), None, "Mercator"),
    ((140, 155, -10, 35), None, "PlateCarree"),
    ((-10, 30, 35, 60), None, "LambertConformal"),
    ((170, -160, 30, 50), None, "LambertConformal"),        # across the antimeridian
    ((140, 155, -10, 5), 0.9, "PlateCarree"),               # a mesh's coverage wins
])
def test_the_auto_projection_rule(extent, coverage, name):
    """Lambert's parallels at 1/6 and 5/6 of the span, never across the
    equator; an antimeridian box centred on its own middle."""
    assert PR.auto_projection(extent, coverage)[0] == name
    _, params = PR.auto_projection((-10, 30, 30, 60))
    assert params["standard_parallels"] == pytest.approx((35.0, 55.0))
    assert min(PR.auto_projection((100, 130, -10, 45))[1]["standard_parallels"]) > 0
    assert abs(PR.auto_projection((170, -170, 30, 50))[1]["central_longitude"]) == \
        pytest.approx(180.0)


def test_a_pixel_off_the_map_is_not_a_cell():
    """The closed-form orthographic inverse is pyproj's to 1e-7 degrees, its
    disc is pi/4 of the box; EqualEarth's finite-but-wrong inverse outside the
    outline is caught by the round trip."""
    import cartopy.crs as ccrs

    crs = PR.make_crs("Orthographic", {"central_longitude": 30, "central_latitude": 40})
    rng = np.random.default_rng(0)
    x, y = rng.uniform(-5e6, 5e6, 500), rng.uniform(-5e6, 5e6, 500)
    lon, lat, on = PR._ortho_inverse(crs, x, y)
    ref = ccrs.PlateCarree().transform_points(crs, x, y)
    assert (on == np.isfinite(ref[:, 1])).all()
    assert np.allclose(lat[on], ref[on, 1], atol=1e-7)
    assert np.allclose(((lon[on] - ref[on, 0] + 180) % 360) - 180, 0.0, atol=1e-7)

    a = PR.make_crs("Orthographic").proj4_params["a"]
    _, on = PR.projected_points(PR.make_crs("Orthographic"),
                                (-1.2 * a, 1.2 * a, -1.2 * a, 1.2 * a), 60, 60)
    assert on.mean() == pytest.approx(np.pi / (4 * 1.2 ** 2), abs=0.03)
    ee = PR.make_crs("EqualEarth")
    assert not PR.projected_points(ee, (16.9e6, 17.1e6, 8.2e6, 8.4e6), 2, 2)[1].any()
    assert PR.projected_points(ee, (-1e6, 1e6, -1e6, 1e6), 4, 4)[1].all()


def test_a_projected_frame_holds_exact_cells_and_its_coasts_line_up(globe):
    """Every on-disc pixel is a cell's own value, the one under it; the
    coastline overlay puts a place on the same pixel as the raster."""
    import cartopy.crs as ccrs

    from gmpas.viewer import _projected_axes

    extent = (-60.0, 60.0, -30.0, 30.0)
    assert globe.frame("sst", 0, 0, extent, "viridis", None, None) == \
        globe.frame("sst", 0, 0, extent, "viridis", None, None, proj=None)

    proj = ("Orthographic", {"central_longitude": 10.0, "central_latitude": 20.0})
    crs = PR.make_crs(*proj)
    a = crs.proj4_params["a"]
    box = (-a, a, -a, a)
    img = globe.view(box, 100, 100, proj).frame(globe.values("sst", 0, 0))
    cells = set(np.asarray(globe.values("sst", 0, 0)).tolist())
    assert set(np.unique(img[np.isfinite(img)]).tolist()) <= cells, "a blended pixel"

    extent = PR.projected_extent(crs, (-60, 80, 30, 80))
    fig = plt.figure(figsize=(3, 2), dpi=100)
    try:
        ax = _projected_axes(fig, extent, crs)
        for lon, lat in ((10.0, 50.0), (-30.0, 60.0), (60.0, 40.0)):
            x, y = crs.transform_point(lon, lat, ccrs.PlateCarree())
            px, py = ax.transData.transform((x, y))
            assert px == pytest.approx((x - extent[0]) / (extent[1] - extent[0]) * 300,
                                       abs=0.5)
            assert py == pytest.approx((y - extent[2]) / (extent[3] - extent[2]) * 200,
                                       abs=0.5)
    finally:
        plt.close(fig)


# ------------------------------------------------------------------- layers


@pytest.mark.parametrize("stack, message", [
    ({"layers": [{"kind": "exec"}]}, "kind 'exec'"),
    ({"layers": [{"kind": "contourf", "var": "t", "options": {"cmap": "__import__"}}]},
     "not a known colormap"),
    ({"layers": [{"kind": "coastlines", "options": {"color": "red; x"}}]}, "not a colour"),
    ({"layers": [{"kind": "contour", "var": "t", "options": {"label_fmt": "%s%n"}}]},
     "printf number format"),
    ({"layers": [{"kind": "contourf", "var": "__class__"}]}, "not a map variable"),
    ({"layers": [{"kind": "contour", "var": "t", "options": {"interval": 4,
                                                             "levels": "980, 1000"}}]},
     "interval and levels"),
    ({"layers": [{"kind": "coastlines", "__proto__": 1}]}, "unknown key"),
    ({"layers": [{"kind": "coastlines"}] * (L.MAX_LAYERS + 1)}, "at most"),
    ("{not json", "not valid JSON"),
])
def test_a_bad_layer_stack_is_refused_by_name(stack, message):
    """A stack arrives from the network: parsed against a fixed schema."""
    with pytest.raises(ValueError, match=message):
        L.clean(stack, ["t"], {"t": 3})


def test_a_layer_is_the_cell_under_each_pixel(globe):
    """Layers sample the mesh as the fast map does, expressions included."""
    from gmpas.viewer import _MeshOnGrid

    extent = (-60.0, 60.0, -30.0, 30.0)
    grid = _MeshOnGrid(globe, extent, 400, 200)
    da = grid._cropped("sst", 0, 0, extent)
    assert da.dims == ("lat", "lon") and np.all(np.diff(da["lat"].values) > 0)
    lon, lat = np.meshgrid(da["lon"].values, da["lat"].values)
    want = np.asarray(globe.mesh.lat_cell)[
        globe.mesh.cell_of(lon.ravel(), lat.ravel())].reshape(da.shape)
    shown = np.isfinite(da.values)
    assert shown.mean() > 0.5
    np.testing.assert_allclose(da.values[shown], want[shown])
    plain = grid._cropped("skintemp", 0, 0, extent).values
    shifted = grid._cropped("skintemp - 273.15", 0, 0, extent).values
    np.testing.assert_allclose(shifted[shown], plain[shown] - 273.15)


@pytest.mark.parametrize("projection", ["PlateCarree", "Robinson", "Orthographic",
                                        "LambertConformal", "SouthPolarStereo"])
def test_every_layer_kind_draws_in_every_projection(globe, projection, monkeypatch):
    """Each kind once, and conic or polar maps from a global view or the far
    pole (corners once at inf); features offline are left out, not fatal."""
    from PIL import Image

    from gmpas import naturalearth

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
        for extent in ((-60, 60, -30, 30), (-179.5, 179.5, -90, 90), (-180, 179, -90, -60)):
            png = globe.plot("sst", 0, 0, "layers", extent, 320, 240,
                             layers={"figure": {"projection": projection},
                                     "layers": [layer, {"kind": "coastlines"}]})
            image = Image.open(io.BytesIO(png))
            assert len(image.convert("RGB").getcolors(1 << 20)) > 1, (kind, extent)


# --------------------------------------------- the demo's JavaScript raster

DEMO = Path(__file__).resolve().parent.parent / "docs" / "demo"
DATA = DEMO / "data" / "demo.nc"
#: the browser interpolates a 256-stop ramp, Python looks up 255 entries: a
#: few channel counts is the encoding; a wrong cell is an unrelated colour
CHANNEL_TOLERANCE = 12
HOME = "125.7,168.3,-24.3,20.23"


@lru_cache(maxsize=1)
def _site(tmp: str) -> Path:
    sys.path.insert(0, str(DEMO))
    import bake

    out = Path(tmp) / "site"
    bake.bake(DATA, out)
    return out


@pytest.fixture(scope="module")
def demo_page(tmp_path_factory):
    """The baked demo served under a subpath, as GitHub Pages serves it."""
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    if not DATA.exists():
        pytest.skip("the demo dataset is not present")
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    root = tmp_path_factory.mktemp("demo")
    site = _site(str(root))

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **k):
            super().__init__(*a, directory=str(root), **k)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            srv.shutdown()
            pytest.skip(f"no chromium: {exc}")
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/{site.name}/",
                wait_until="networkidle")
        pg.wait_for_function("() => document.querySelectorAll('#vars div').length > 0",
                             timeout=30000)
        pg.wait_for_function("() => { const d = document.querySelector('#data');"
                             "        return d && d.naturalWidth > 0; }", timeout=30000)
        yield pg
        browser.close()
    srv.shutdown()


def _demo_frames(pg, params):
    """The same frame from the page's shim and from the Python renderer."""
    from urllib.parse import urlencode

    from PIL import Image

    from gmpas.viewer import Viewer, _proj_params

    got = pg.evaluate(
        """async q => {
            const r = await fetch("api/frame?" + q);
            if (!r.ok) throw new Error((await r.json()).error);
            const buf = new Uint8Array(await (await r.blob()).arrayBuffer());
            let s = ""; for (const b of buf) s += String.fromCharCode(b);
            return btoa(s);
        }""", urlencode(params))
    browser = np.asarray(Image.open(io.BytesIO(base64.b64decode(got))).convert("RGBA"))
    viewer = Viewer(DATA, nx=1200, ny=700)
    try:
        q = {k: str(v) for k, v in params.items()}
        png, _, _ = viewer.frame(
            params["var"], 0, int(params["level"]),
            [float(v) for v in str(params["extent"]).split(",")], params["cmap"],
            float(params["vmin"]), float(params["vmax"]),
            nx=int(params["nx"]), ny=int(params["ny"]),
            proj=_proj_params(q, viewer) if "proj" in params else None)
    finally:
        viewer.close()
    return browser, np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))


def _home_query(name):
    from gmpas.viewer import Viewer

    viewer = Viewer(DATA, nx=1200, ny=700)
    try:
        home = viewer.projected_home(name)
    finally:
        viewer.close()
    q = {"proj": home["proj"], "extent": ",".join(repr(v) for v in home["extent"])}
    if home["plon"] is not None:
        q["plon"] = home["plon"]
    if home["plat"] is not None:
        q["plat"] = home["plat"]
    if home["psp"]:
        q["psp"] = ",".join(repr(v) for v in home["psp"])
    return q


@pytest.mark.parametrize("var, level, view", [
    ("cape", 0, {"extent": HOME}),
    ("cape", 0, {"extent": "140.0,155.0,-10.0,5.0"}),         # zoomed in
    ("t_isobaric", 3, {"extent": HOME}),                     # a level to reach
    *[("cape", 0, name) for name in ["auto", "Orthographic", "NorthPolarStereo",
                                     "SouthPolarStereo", "LambertConformal",
                                     "Mercator"]],
])
def test_the_demo_draws_what_the_server_would(demo_page, var, level, view):
    """attention.md §8: the shim's nearest-cell search and radius test agree
    with ViewIndex on which pixels are on the mesh (< 0.5 %) and on their
    colour (< 1 % beyond the encoding's tolerance). Never relax."""
    if isinstance(view, str):
        view = _home_query(view)
    lo, hi = (180.0, 300.0) if var == "t_isobaric" else (0.0, 100.0)
    params = {"var": var, "level": level, "cmap": "viridis", "vmin": lo, "vmax": hi,
              "nx": 420, "ny": 260, **view}
    mine, theirs = _demo_frames(demo_page, params)
    assert mine.shape == theirs.shape
    on_a, on_b = mine[..., 3] > 0, theirs[..., 3] > 0
    assert on_b.mean() > 0.2, "the reference frame is mostly empty"
    assert np.mean(on_a != on_b) < 0.005, "the JS nearest-cell search has drifted"
    gap = np.abs(mine[..., :3].astype(int) - theirs[..., :3].astype(int)).max(-1)
    assert np.mean(gap[on_a & on_b] > CHANNEL_TOLERANCE) < 0.01, "a different cell"


def test_edge_fields_are_drawn_on_the_faces(simple_mesh):
    """An edge field (MPAS's normal wind `u`) draws one segment per edge."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.collections import LineCollection

    from gmpas import edge_field

    fig, ax = edge_field(simple_mesh, np.arange(simple_mesh.n_edges, dtype=float))
    drawn = [c for c in ax.collections if isinstance(c, LineCollection)]
    assert len(drawn) == 1
    assert len(drawn[0].get_paths()) == simple_mesh.n_edges
    matplotlib.pyplot.close(fig)


def test_a_cell_field_passed_to_the_edge_plotter_is_caught(simple_mesh):
    """A field of the wrong length names the count it needed."""
    from gmpas import edge_field

    with pytest.raises(ValueError, match="24 edges"):
        edge_field(simple_mesh, np.array([1.0, 2.0, 3.0, 4.0]))

"""The viewer as its page meets it: every route, the frames it draws, the
caches and jobs behind them, and how the server says where to find it.

Each test guards something a user of `gmpas view` would notice. The page's
own JavaScript (the view box, `fit()`) is driven in a real browser by
test_page_interaction; what is here is the server side.
"""

from __future__ import annotations

import gzip
import io
import json
import threading
import time
import urllib.error
import urllib.request

import netCDF4
import numpy as np
import pytest
import xarray as xr
from PIL import Image

from conftest import write_mesh
from gmpas.viewer import PAGE, Viewer, _handler, bind

# a regional mesh: a 9 x 9 patch of cells one degree apart
PATCH = [(100.0 + i, float(j)) for i in range(9) for j in range(-4, 5)]
STEPS, LEVELS = 3, 4
BOX = "99,109,-5,5"


def _patch_run(folder, steps=STEPS):
    """The patch as a run of `steps` steps: `t2m` is cell + 100*step, exact to
    read back; `theta` on model levels; heights of its own (`zgrid`)."""
    folder.mkdir(parents=True, exist_ok=True)
    write_mesh(folder / "mesh.nc", PATCH)
    with xr.open_dataset(folder / "mesh.nc") as ds:
        full = ds.load()
    (folder / "mesh.nc").unlink()
    n = full.sizes["nCells"]
    cell = np.arange(n, dtype=float)
    step = 100.0 * np.arange(steps)[:, None]
    full["t2m"] = (("Time", "nCells"), cell[None, :] + step, {"units": "K"})
    full["theta"] = (("Time", "nCells", "nVertLevels"),
                     cell[None, :, None] + step[:, :, None]
                     + 1000.0 * np.arange(LEVELS)[None, None, :], {"units": "K"})
    full["zgrid"] = (("nCells", "nVertLevelsP1"),
                     1000.0 * np.arange(LEVELS + 1)[None, :] + cell[:, None],
                     {"units": "m"})
    full.to_netcdf(folder / "history.2012-02-01_00.00.00.nc")
    return folder


def _serve(viewer):
    srv = bind(_handler(viewer, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.headers, r.read()


def _poll(url, tries=300):
    """A job route answers 202 while it reads; the page polls until 200."""
    for _ in range(tries):
        status, headers, body = _get(url)
        if status != 202:
            return status, headers, body
        time.sleep(0.05)
    raise AssertionError(f"{url} never finished")


def _strict(body: bytes):
    """Parsed as a browser parses it: NaN and Infinity are not JSON."""
    def refuse(name):
        raise ValueError(f"{name} is not JSON")
    return json.loads(body, parse_constant=refuse)


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    run = _patch_run(tmp_path_factory.mktemp("patch") / "run")
    v = Viewer(run, nx=60, ny=40)
    srv, base = _serve(v)
    yield v, base, run
    srv.shutdown()
    v.close()


@pytest.fixture
def small_viewer(tmp_path):
    """A viewer over a tiny two-cell mesh, enough to exercise the plumbing."""
    run = tmp_path / "run"
    run.mkdir()
    write_mesh(run / "history.2012-02-25_00.00.00.nc", [(0.0, 0.0), (10.0, 0.0)])
    v = Viewer(run, nx=80, ny=50)
    yield v
    v.close()


# ------------------------------------------------------------------ routes

PNG = b"\x89PNG\r\n\x1a\n"
CELL_104_0 = 4 * 9 + 4          # PATCH index of (104 E, 0 N)


def _json_with(*keys):
    def check(body):
        got = _strict(body)
        missing = [k for k in keys if k not in got]
        assert not missing, f"no {missing} in {sorted(got)}"
    return check


def _png(body):
    assert body[:8] == PNG, body[:80]


def _probe(body):
    got = _strict(body)
    # t2m at step 1 is cell + 100, read straight off the file
    assert got["cell"] == CELL_104_0 and got["value"] == CELL_104_0 + 100.0, got


def _extreme(body):
    got = _strict(body)
    assert got["value"] == len(PATCH) - 1 + 100.0, got


def _profile(body):
    got = json.dumps(_strict(body))
    # theta at the cell, step 0, every level: cell + 1000 * level
    for level in range(LEVELS):
        assert repr(CELL_104_0 + 1000.0 * level) in got, (level, got[:300])


ROUTES = [
    ("page", "/", lambda b: b"<!doctype html>" in b.lower() or pytest.fail(b[:80])),
    ("status", "/api/status", _json_with("scanning", "steps", "labels")),
    ("meta", "/api/meta", _json_with("variables")),
    ("frame", f"/api/frame?var=t2m&time=1&level=0&extent={BOX}&nx=40&ny=30", _png),
    ("frame on a level", f"/api/frame?var=theta&time=0&level=2&extent={BOX}", _png),
    ("overlay", f"/api/overlay?extent={BOX}&nx=40&ny=30", _png),
    ("probe", "/api/probe?lon=104&lat=0&var=t2m&time=1", _probe),
    ("extreme", f"/api/extreme?var=t2m&time=1&level=0&extent={BOX}&what=max", _extreme),
    ("profile", "/api/profile?lon=104&lat=0&var=theta&time=0", _profile),
    ("series", "/api/series?lon=104&lat=0&var=t2m", _json_with("state")),
    ("hovmoller", f"/api/plot?kind=hovmoller&var=t2m&extent={BOX}", _png),
    ("figure", f"/api/export/figure?var=t2m&time=1&extent={BOX}", _png),
    ("section", f"/api/export/figure?kind=section&var=theta&extent={BOX}"
                "&s0lon=101&s0lat=0&s1lon=107&s1lat=0", _png),
    ("hist", f"/api/export/figure?kind=hist&var=t2m&extent={BOX}", _png),
    ("gif", f"/api/export/gif?var=t2m&extent={BOX}&nx=40&ny=30",
     lambda b: b[:4] == b"GIF8" or pytest.fail(b[:40])),
    ("netcdf", f"/api/export/netcdf?var=t2m&extent={BOX}&nx=20&ny=10",
     lambda b: b[:4] in (b"\x89HDF", b"CDF\x01", b"CDF\x02") or pytest.fail(b[:40])),
    ("script", "/api/script?text=t2m", _json_with()),
]


@pytest.mark.parametrize("name, path, check", ROUTES, ids=[r[0] for r in ROUTES])
def test_every_route_the_page_calls_answers(served, name, path, check):
    """Each request the page makes answers 200 with what the page reads from
    it; a probe and an extreme are the file's own numbers, exactly."""
    _, base, _ = served
    status, _, body = _poll(base + path)
    assert status == 200, f"{name}: {status}"
    check(body)


def test_a_click_off_a_regional_mesh_is_off_it(served):
    """A click 40 degrees off a regional mesh reported the nearest edge cell's
    value as if it were there; it is no cell and no value, and a profile
    there says so in words; a section leaving it draws (reviewer findings)."""
    _, base, _ = served
    out = _strict(_get(base + "/api/probe?lon=60&lat=0&var=t2m&time=0")[2])
    assert out["cell"] == -1 and out["value"] is None
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(base + "/api/profile?lon=60&lat=0&var=theta&time=0")
    assert err.value.code == 400 and "outside the mesh" in err.value.read().decode()

    # a section running off a mesh that carries `zgrid` failed to draw; the
    # part off the mesh is blank and the rest is drawn
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gmpas import native
    from gmpas.series import Series

    s = Series(served[2])
    try:
        da = native.cross_section(s, "theta", 0, (90.0, 0.0), (120.0, 0.0))
        off = da["cell"].values < 0
        assert off.any() and (~off).any()
        fig, ax = plt.subplots()
        native.draw_section(ax, da)
        fig.canvas.draw()
        plt.close(fig)
    finally:
        s.close()


def test_the_page_is_sent_whole_and_gzipped_only_when_asked(small_viewer):
    """The page and /api/meta are ~140 KiB and cross an SSH tunnel on a
    cluster (#132): gzip when asked, never for PNG frames, never for a client
    that did not ask or refused with q=0; and no page holds a stray control
    character."""
    from gmpas.viewer import _dressed

    srv, base = _serve(small_viewer)
    page = _dressed(PAGE).encode()
    try:
        _, h, body = _get(base + "/", {"Accept-Encoding": "gzip, deflate"})
        assert h["Content-Encoding"] == "gzip" and gzip.decompress(body) == page
        assert "Accept-Encoding" in h["Vary"]
        for accept in ("identity", "gzip;q=0"):
            _, h, body = _get(base + "/", {"Accept-Encoding": accept})
            assert h["Content-Encoding"] is None and body == page, accept
        _, h, png = _get(base + "/api/frame?var=areaCell&time=0&level=0"
                                "&extent=-20,30,-10,10&nx=40&ny=20",
                         {"Accept-Encoding": "gzip"})
        assert h["Content-Encoding"] is None and png[:4] == b"\x89PNG"
    finally:
        srv.shutdown()

    # the pages are Python strings: a `\\1` meant for a JavaScript regex
    # becomes a control character instead, silently, and breaks the page
    import re

    from gmpas.dashboard import _PREPARING
    from gmpas.prep.layout import page as prep_page

    for text in (PAGE, prep_page("x"), _PREPARING):
        assert not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", text)


# ------------------------------------------------------------------ frames


def test_a_frame_is_drawn_as_asked(small_viewer):
    """Frames come at the viewer's size or the one asked (the pan margin), as
    palette PNGs whose off-mesh pixels let the map through; an explicit range
    is used verbatim (animations fix it), a constant one is widened, and the
    compression level changes size only."""
    v = small_viewer

    def rgba(png):
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))

    png, _, _ = v.frame("areaCell", 0, 0, v.home, "viridis", None, None)
    with Image.open(io.BytesIO(png)) as im:
        assert im.size == (80, 50), "the viewer's own size"
        assert im.mode == "P" and im.info.get("transparency") == 255, "palette PNG"
    png, _, _ = v.frame("areaCell", 0, 0, v.home, "viridis", None, None, nx=112, ny=70)
    assert Image.open(io.BytesIO(png)).size == (112, 70), "a size asked for"

    off, _, _ = v.frame("areaCell", 0, 0, (-170.0, -160.0, -80.0, -70.0),
                        "viridis", 0.0, 1.0)
    assert (rgba(off)[..., 3] == 0).all(), "off the mesh is transparent"

    assert v.frame("areaCell", 0, 0, v.home, "viridis", -5.0, 12.5)[1:] == (-5.0, 12.5)
    _, lo, hi = v.frame("areaCell", 0, 0, v.home, "viridis", 3.0, 3.0)
    assert hi > lo, "a degenerate range is widened"

    fast = v.frame("areaCell", 0, 0, v.home, "viridis", 0.0, 1.0, compress=1)[0]
    small = v.frame("areaCell", 0, 0, v.home, "viridis", 0.0, 1.0, compress=9)[0]
    assert np.array_equal(rgba(fast), rgba(small)), "compression is lossless"


def test_a_frame_says_the_range_of_data_it_was_drawn_from():
    """The key marks the data's own min and max (Ferret's KEYMARK), taken from
    the raster in hand; reporting it leaves the frame's bytes alone."""
    v = Viewer("docs/demo/data/demo.nc", nx=200, ny=120)
    srv, base = _serve(v)
    try:
        ext = v.home
        _, h, _ = _get(f"{base}/api/frame?var=mslp&time=0&level=0&extent="
                       f"{','.join(map(str, ext))}&nx=200&ny=120")
        dlo, dhi = (float(x) for x in h["X-Data-Range"].split(","))
        img = v.view(ext, 200, 120).frame(v.values("mslp", 0, 0))
        assert (dlo, dhi) == (float(np.nanmin(img)), float(np.nanmax(img)))
        lo, hi = (float(x) for x in h["X-Range"].split(","))
        assert dlo <= lo < hi <= dhi
        meta: dict = {}
        plain = v.frame("mslp", 0, 0, ext, "viridis", None, None, 200, 120)
        assert plain == v.frame("mslp", 0, 0, ext, "viridis", None, None, 200, 120,
                                meta=meta)
    finally:
        srv.shutdown()
        v.close()


def test_the_exports_are_full_plots_and_honest_grids(served, tmp_path, capsys):
    """A figure has axes and a colorbar (not the bare raster); a netCDF says
    it is nearest-cell sampling, not a conservative remap, at source
    precision; a GIF has every step, the steps differ, and 3000 of them at
    the browser's size (4.6 GB) are announced before they are drawn."""
    v = served[0]
    png = v.figure("t2m", 0, 0, v.home, "viridis", None, None, style="notebook")
    assert Image.open(io.BytesIO(png)).size == (900, 500)

    out = tmp_path / "x.nc"
    out.write_bytes(v.netcdf("t2m", 0, 0, v.home, 40, 25))
    with xr.open_dataset(out) as ds:
        assert ds.sizes == {"lat": 25, "lon": 40}
        assert ds["t2m"].dtype == np.float32
        assert "NOT area-conservative" in ds.attrs["method"]
        assert ds.attrs["mesh_cells"] == len(PATCH)

    gif = v.gif("t2m", 0, v.home, "viridis", 0.0, 400.0, 60, 40, fps=5)
    with Image.open(io.BytesIO(gif)) as im:
        frames = []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(np.asarray(im.convert("RGB")))
    assert len(frames) == STEPS
    assert not np.array_equal(frames[0], frames[-1])

    # every GIF frame stays in memory until written (#78): a large one is
    # announced first, and one too big to hold is refused before drawing
    from gmpas.viewer import GIF_WARN_BYTES, _say_big_gif

    _say_big_gif(600, 1680, 980)
    assert capsys.readouterr().err == ""
    _say_big_gif(3000, 1680, 980)
    err = capsys.readouterr().err
    assert "3,000 frames at 1680x980" in err and "4.6 GB" in err
    assert f"const GIF_WARN_BYTES={GIF_WARN_BYTES};" in PAGE
    with pytest.raises(ValueError, match="most is"):
        _say_big_gif(2000, 8192, 8192)


# ----------------------------------------------------------- what is a step


def test_a_lowercase_time_dimension_drives_time_not_the_slider(tmp_path):
    """`theta(time, nCells, nVertLevels)` over two files was reported static,
    its slider drove `time`, and its levels were out of reach (#123). The
    steps walk `time`, the slider the levels."""
    run = tmp_path / "run"
    run.mkdir()
    mesh = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0)])
    for i in range(2):
        vals = np.arange(3 * 2 * 4, dtype="f4").reshape(3, 2, 4) + i
        xr.Dataset({"theta": (("time", "nCells", "nVertLevels"), vals)}).to_netcdf(
            run / f"history.2012-02-25_{i:02d}.00.00.nc")

    v = Viewer(run, mesh_path=str(mesh), nx=20, ny=20)
    try:
        # files after the first are counted in the background
        deadline = time.time() + 30
        while v.series.scanning and time.time() < deadline:
            time.sleep(0.02)
        row = next(r for r in v.describe()["variables"] if r["name"] == "theta")
        assert (row["static"], row["dim"], row["levels"], row["pinned"]) == \
            (False, "nVertLevels", 4, [])
        assert len(v.series) == 6
        assert v.values("theta", 5, 0) == pytest.approx(vals[2, :, 0])
        assert v.values("theta", 0, 0) == pytest.approx(vals[0, :, 0] - 1.0)
    finally:
        v.close()


def test_a_second_stacking_axis_is_pinned_and_each_pinning_read_apart(tmp_path):
    """Two free axes: the slider takes the first and the rest are held at 0
    and said so, rather than the field vanishing; and the values cache keeps
    two pinnings apart (it served January for every month)."""
    from gmpas.series import Series

    run = tmp_path / "run"
    run.mkdir()
    mesh = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0)])
    vals = np.arange(2 * 5 * 12, dtype="f4").reshape(2, 5, 12)
    xr.Dataset({"o3clim": (("nCells", "nOznLevels", "nMonths"), vals)}).to_netcdf(
        run / "history.2012-02-25_00.00.00.nc")

    v = Viewer(run, mesh_path=str(mesh), nx=20, ny=20)
    try:
        row = next(r for r in v.describe()["variables"] if r["name"] == "o3clim")
        assert (row["dim"], row["levels"], row["pinned"]) == ("nOznLevels", 5, ["nMonths"])
        assert v.values("o3clim", 0, 3) == pytest.approx(vals[:, 3, 0])
    finally:
        v.close()
    s = Series(run, mesh_path=str(mesh))
    try:
        assert s.values("o3clim", step=0, level=3, sel={"nMonths": 0}) == \
            pytest.approx(vals[:, 3, 0])
        assert s.values("o3clim", step=0, level=3, sel={"nMonths": 6}) == \
            pytest.approx(vals[:, 3, 6])
    finally:
        s.close()


# --------------------------------------------------- caches and concurrency


def test_the_view_cache_is_keyed_on_size_and_bounded_by_bytes(small_viewer):
    """Panning asks for one extent at two sizes, and an index built for the
    other size came back; and the cache grew for the life of the server.
    It is keyed on size, bounded by bytes, and never holds one entry bigger
    than the whole budget."""
    from gmpas.cache import BuildCache

    v, box = small_viewer, small_viewer.home
    a, b = v.view(box, 80, 50), v.view(box, 112, 70)
    assert a is not b and (a.idx.size, b.idx.size) == (80 * 50, 112 * 70)
    assert v.view(box, 80, 50) is a

    v._views = BuildCache(budget=50_000)
    for i in range(6):
        v.view(box, 80 + i, 50)
    assert v._views.nbytes <= 50_000 and len(v._views) < 6

    v._views = BuildCache(budget=100)
    view = v.view(box, 80, 50)
    assert len(v._views) == 0 and view.idx.size == 80 * 50


def test_a_slow_build_holds_up_no_other_request():
    """The cache lock was held through a KD-tree build, so every request in
    the process waited behind it (#70); and N requests for one key share a
    single build rather than each doing it."""
    from gmpas.cache import BuildCache

    cache = BuildCache(budget=1_000_000)
    started = threading.Event()
    builds = []

    def slow():
        builds.append(1)
        started.set()
        time.sleep(0.5)
        return b"slow"

    threads = [threading.Thread(target=lambda: cache.get("slow", slow))
               for _ in range(4)]
    for t in threads:
        t.start()
    assert started.wait(2.0)
    began = time.perf_counter()
    cache.get("other", lambda: b"fast")
    assert time.perf_counter() - began < 0.25
    for t in threads:
        t.join()
    assert builds == [1]


def test_a_new_read_cancels_the_superseded_one_but_not_an_export():
    """A superseded read queued instead of being cancelled (#69); an export
    still waiting on its result keeps its read from being cancelled."""
    from gmpas.jobs import Cancelled, Jobs

    def slow(started, release):
        def work(progress, cancel, publish=None):
            started.set()
            for i in range(3):
                assert release.wait(5), "release never came"
                if cancel.is_set():
                    raise Cancelled()
                progress(i + 1, 3)
            return np.arange(4.0)
        return work

    def quick(progress, cancel, publish=None):
        return np.zeros(1)

    jobs = Jobs()
    started, release = threading.Event(), threading.Event()
    state = jobs.progress("first", 3, slow(started, release))
    assert state["state"] == "running", "the page is answered at once"
    assert started.wait(5)
    jobs.progress("second", 1, quick)
    release.set()
    for _ in range(200):
        if jobs.running() == 0:
            break
        time.sleep(0.01)
    assert jobs.peek("first") is None, "the superseded read was cancelled"

    started, release, out = threading.Event(), threading.Event(), {}
    export = threading.Thread(target=lambda: out.update(
        value=jobs.result("third", 3, slow(started, release))))
    export.start()
    assert started.wait(5)
    jobs.progress("fourth", 1, quick)
    release.set()
    export.join(10)
    assert np.array_equal(out["value"], np.arange(4.0)), "the export finished"
    jobs.stop(timeout=10)
    assert jobs.running() == 0


def test_a_failed_read_is_remembered_not_retried_on_every_poll():
    """The page polls twice a second; a read that raises must not run again
    per poll, and the export call raises what the read raised."""
    from gmpas.jobs import Jobs

    jobs, runs = Jobs(), []

    def work(progress, cancel, publish=None):
        runs.append(1)
        raise ValueError("no such band")

    for _ in range(50):
        state = jobs.progress("k", 1, work)
        if state["state"] == "error":
            break
        time.sleep(0.02)
    assert state["state"] == "error" and "no such band" in state["error"]
    jobs.progress("k", 1, work)
    assert len(runs) == 1
    with pytest.raises(ValueError, match="no such band"):
        jobs.result("k", 1, work)


def test_concurrent_reads_do_not_corrupt_each_other(tmp_path, monkeypatch):
    """An animation and a click read on two request threads; one's LRU
    eviction closed a file the other was reading, which came back as NaN or
    a neighbour's value rather than an error. Each file holds its own exact
    constant, and a 2-file LRU forces eviction on nearly every read."""
    import gmpas.series as series_mod

    monkeypatch.setattr(series_mod, "LRU_SIZE", 2)
    run = tmp_path / "run"
    run.mkdir()
    n_files = 10
    for i in range(n_files):
        fp = run / f"history.2012-02-{i + 1:02d}_00.00.00.nc"
        write_mesh(fp, [(0.0, 0.0), (5.0, 0.0), (0.0, 5.0)])
        with xr.open_dataset(fp) as d:
            ds = d.load()
        ds["fld"] = (("Time", "nCells"), np.full((1, 3), i * 1000.0, dtype="f8"))
        ds.to_netcdf(fp, mode="w")

    v = Viewer(run, nx=20, ny=20)
    errors = []

    def hammer(step):
        try:
            for _ in range(30):
                got = v.series.values("fld", step=step, level=0)
                if not np.array_equal(got, np.full(3, step * 1000.0)):
                    errors.append(f"step {step}: got {got}")
        except Exception as exc:
            errors.append(f"step {step}: {type(exc).__name__}: {exc}")

    try:
        threads = [threading.Thread(target=hammer, args=(i % n_files,))
                   for i in range(32)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
    finally:
        v.close()


# --------------------------------------------------------------- coastlines


def test_coastlines_stay_at_their_own_latitudes_past_a_pole():
    """Frames are drawn 1.4x wider than the window, so a global view asks
    for latitudes past 90; the coastlines were clamped and stretched 1.4x
    too tall, sliding off the data by a different amount at each zoom (the
    server half of #65/#67/#68)."""
    from gmpas.viewer import _overlay

    nx, ny, lat_max = 400, 300, 126.0
    png = _overlay((-252.0, 252.0, -lat_max, lat_max), nx, ny)
    ink = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 0
    rows = np.where(ink.any(axis=1))[0]
    top = lat_max - (rows.min() + 0.5) / ny * 2 * lat_max
    bottom = lat_max - (rows.max() + 0.5) / ny * 2 * lat_max
    assert abs(top) <= 90.0 and abs(bottom) <= 90.0
    assert top > 60.0 and bottom < -60.0       # not squashed either


@pytest.mark.parametrize("span, on_disk, scale", [
    (360.0, {"10m", "50m"}, "50m"),        # the globe: 110m lost islands
    (360.0, set(), "110m"),                # 50m not on disk: the floor
    (6.0, {"10m", "50m"}, "10m"),
    (6.0, {"50m"}, "50m"),                 # 10m missing: the next coarser one
    (6.0, set(), "110m"),                  # nothing finer: never a download
])
def test_the_coastline_scale_follows_the_zoom_without_a_download(monkeypatch, span,
                                                                  on_disk, scale):
    """Finer coastlines as the view narrows, only from what is on disk: an
    offline compute node must not fail or stall a request on a download."""
    import cartopy.io

    import gmpas.viewer as V

    def no_network(*a, **k):
        raise AssertionError("the overlay tried to download")

    monkeypatch.setattr(cartopy.io.Downloader, "acquire_resource", no_network)
    monkeypatch.setattr(V, "_coast_on_disk", lambda s: s in on_disk)
    assert V.coast_scale(span) == scale, (span, sorted(on_disk))
    if not on_disk:
        assert V._overlay((144.0, 150.0, -5.0, 1.0), 200, 200)[:4] == b"\x89PNG"


# --------------------------------------------------- reaching the server


def test_a_busy_port_moves_on_but_a_named_one_does_not():
    """Another viewer already on 8765 must not block this one; but a port
    named outright has a tunnel pointing at it, so it fails rather than
    moving somewhere the tunnel cannot reach."""
    from http.server import BaseHTTPRequestHandler

    held = bind(BaseHTTPRequestHandler, 0)
    port = held.server_address[1]
    try:
        moved = bind(BaseHTTPRequestHandler, port)
        assert moved.server_address[1] > port
        moved.server_close()
        with pytest.raises(OSError, match="cannot bind"):
            bind(BaseHTTPRequestHandler, port, strict=True)
    finally:
        held.server_close()


REACH = [
    # host, environment, must appear, must not appear
    ("login node, loopback", "127.0.0.1", {},
     "ssh -N -L 8765:localhost:8765 someone@dec1042.hpc.example.edu", "<host>"),
    ("login node, all interfaces", "0.0.0.0", {},
     "ssh -N -L 8765:localhost:8765 someone@dec1042.hpc.example.edu", "<login-node>"),
    ("one address", "100.84.154.3", {},
     "ssh -N -L 8765:100.84.154.3:8765 someone@dec1042.hpc.example.edu",
     "8765:localhost:8765"),
    ("PBS job", "0.0.0.0", {"PBS_JOBID": "1.desched1", "PBS_O_HOST": "login.example.org"},
     "ssh -N -L 8765:dec1042:8765 someone@login.example.org", "<login-node>"),
    ("Slurm job", "0.0.0.0",
     {"SLURM_JOB_ID": "99", "SLURM_SUBMIT_HOST": "head.example.org"},
     "ssh -N -L 8765:dec1042:8765 someone@head.example.org", "<login-node>"),
    ("job, no submit host", "0.0.0.0", {"PBS_JOBID": "1"},
     "ssh -N -L 8765:dec1042:8765 someone@<login-node>", "8765:localhost:8765"),
    ("job bound to loopback", "127.0.0.1", {"PBS_JOBID": "1", "PBS_O_HOST": "derecho7"},
     "--host 0.0.0.0", "ssh -N -L"),
]


@pytest.mark.parametrize("name, host, env, want, never", REACH, ids=[r[0] for r in REACH])
def test_the_banner_prints_a_tunnel_that_lands(monkeypatch, name, host, env, want, never):
    """The banner's ssh command is complete and can work from where the
    server runs: a login node directly, a PBS or Slurm job through the host
    it was submitted from, and a job bound to loopback is told the one thing
    that helps instead of a tunnel that cannot land."""
    import getpass
    import socket

    from gmpas.viewer import reach_lines

    monkeypatch.setattr(socket, "gethostname", lambda: "dec1042")
    monkeypatch.setattr(getpass, "getuser", lambda: "someone")
    monkeypatch.setattr(socket, "getfqdn", lambda *a: "dec1042.hpc.example.edu")
    for var in ("PBS_JOBID", "PBS_O_HOST", "SLURM_JOB_ID", "SLURM_SUBMIT_HOST"):
        monkeypatch.delenv(var, raising=False)
    for k, val in env.items():
        monkeypatch.setenv(k, val)
    text = "\n".join(reach_lines(host, 8765))
    assert want in text, f"{name}: {text}"
    assert never not in text, f"{name}: {text}"


def test_the_ssh_target_is_a_name_that_reaches_this_machine(monkeypatch):
    """getfqdn() can answer `localhost` or a loopback alias from /etc/hosts:
    the short name is used then; a name that merely does not resolve here
    is kept, since login nodes resolve from outside."""
    import socket

    from gmpas import viewer

    monkeypatch.setattr(socket, "gethostname", lambda: "dec1042")
    monkeypatch.setattr(socket, "getfqdn", lambda *a: "localhost")
    assert viewer.ssh_target() == "dec1042"

    monkeypatch.setattr(socket, "getfqdn", lambda *a: "dec1042.example.dom")
    monkeypatch.setattr(viewer, "_loopback_only", lambda name, timeout=1.0: True)
    assert viewer.ssh_target() == "dec1042"

    monkeypatch.setattr(viewer, "_loopback_only", lambda name, timeout=1.0: False)
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no")))
    assert viewer.ssh_target() == "dec1042.example.dom"


def test_a_browser_is_opened_only_when_it_can_show_the_page(monkeypatch, capsys):
    """A headless session is told so, with the URL; a terminal browser
    (elinks would seize the terminal the server logs to) is refused, never
    launched; one that will not start is reported; one that works stays
    quiet. Nothing else in gmpas launches a browser past these guards."""
    import pathlib
    import webbrowser

    import gmpas
    from gmpas.viewer import can_open_browser, open_in_browser

    url = "http://127.0.0.1:8765"
    monkeypatch.setattr("sys.platform", "linux")
    for k in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"):
        monkeypatch.delenv(k, raising=False)
    ok, why = can_open_browser()
    assert not ok and "DISPLAY" in why
    open_in_browser(url, delay=0)
    err = capsys.readouterr().err
    assert "not opening a browser" in err and url in err

    opened = []

    def controller(name, answer):
        class C:
            def open(self, u, *a, **k):
                if answer is None:
                    raise AssertionError("a terminal browser must never be launched")
                opened.append(u)
                return answer
        C.name = name
        return C()

    for name, answer, said in [("/usr/bin/elinks", None, "terminal browser"),
                               ("firefox", False, "did not start"),
                               ("firefox", True, "")]:
        monkeypatch.setenv("BROWSER", name)
        chosen = controller(name, answer)
        monkeypatch.setattr(webbrowser, "get", lambda *a, c=chosen, **k: c)
        open_in_browser(url, delay=0).join()
        err = capsys.readouterr().err
        assert (said in err) if said else err == "", (name, answer, err)
    assert opened == [url, url]

    root = pathlib.Path(gmpas.__file__).parent
    users = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.py")
                   if "webbrowser" in p.read_text())
    assert users == ["viewer.py"]


# ----------------------------------------------------------------- dashboard


def test_one_address_serves_the_run_and_its_mesh(tmp_path):
    """`gmpas view run/` serves the run and its mesh on one port: the root
    opens the run, each has its own page and API under its own prefix, `/mesh`
    becomes `/mesh/` so relative requests reach the right viewer, and an
    unknown prefix is a 404, not a traceback."""
    from http.client import HTTPConnection

    from gmpas.dashboard import build, router

    run = tmp_path / "run"
    run.mkdir()
    write_mesh(run / "history.2012-01-01_00.00.00.nc",
               [(float(i) * 3.0, 0.0) for i in range(12)])
    sources, _ = build(str(run), nx=40, ny=30)
    srv = bind(router(sources), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert [s.slug for s in sources] == ["run", "mesh"]
        with urllib.request.urlopen(base + "/") as r:
            assert r.geturl() == base + "/run/"
        mesh = json.loads(_get(base + "/mesh/api/meta")[2])
        assert mesh["cells"] == 12
        assert "variables" in json.loads(_get(base + "/run/api/meta")[2])
        conn = HTTPConnection("127.0.0.1", srv.server_address[1])
        conn.request("GET", "/mesh")
        resp = conn.getresponse()
        assert (resp.status, resp.getheader("Location")) == (301, "/mesh/")
        conn.close()
        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(base + "/nope/api/meta")
        assert exc.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_page_is_up_while_the_mesh_is_still_being_built(tmp_path, monkeypatch):
    """A 42M-cell mesh took 230 s to build its cache, and the page waited for
    it. Now the page says it is preparing, every API answers 503 rather than
    hanging, and a build that fails says why on the page."""
    import gmpas.viewer
    from gmpas.dashboard import build, router

    write_mesh(tmp_path / "history.2012-01-01_00.00.00.nc", [(0.0, 0.0), (10.0, 0.0)])
    go = threading.Event()
    real = gmpas.viewer.Viewer

    made = []

    class Slow(real):
        def __init__(self, *a, **k):
            assert go.wait(10)
            super().__init__(*a, **k)
            made.append(self)

    def fetch(url):
        try:
            status, _, body = _get(url)
            return status, body
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def served(viewer_class):
        monkeypatch.setattr(gmpas.viewer, "Viewer", viewer_class)
        sources, banner = build(str(tmp_path), nx=40, ny=30, background=True)
        srv = bind(router(sources), 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}", banner

    srv, base, banner = served(Slow)
    try:
        assert "background" in banner
        code, page = fetch(base + "/run/")
        assert code == 200 and b"preparing" in page
        code, body = fetch(base + "/run/api/meta")
        assert code == 503 and b"still preparing" in body
        go.set()
        for _ in range(200):
            if json.loads(fetch(base + "/run/api/warm")[1])["ready"]:
                break
            time.sleep(0.05)
        code, meta = fetch(base + "/run/api/meta")
        assert code == 200 and json.loads(meta)["cells"] == 2
        # the first map's search tree is built before "ready", not on the
        # first frame: most of that frame's wait on a big mesh
        assert made[0].mesh._tree is not None
    finally:
        go.set()
        srv.shutdown()

    def broken(*a, **k):
        raise OSError("disk full")

    srv, base, _ = served(broken)
    try:
        for _ in range(200):
            state = json.loads(fetch(base + "/run/api/warm")[1])
            if state["error"]:
                break
            time.sleep(0.05)
        assert "disk full" in state["error"] and not state["ready"]
        code, body = fetch(base + "/run/api/meta")
        assert code == 503 and b"disk full" in body
    finally:
        srv.shutdown()


def test_the_values_are_the_files_own(served):
    """The numbers behind every frame are the file's own: a whole field at a
    step and a level, read with netCDF4, equal to the viewer's exactly; and
    the derive box takes a number and any case (`mslp + 1` read `1` as a
    field, `Q2` missed `q2`)."""
    v, _, run = served
    with netCDF4.Dataset(next(run.glob("history.*.nc"))) as nc:
        theta = nc["theta"][2, :, 3]
        t2m = nc["t2m"][1, :]
    np.testing.assert_array_equal(v.values("theta", 2, 3), theta)
    np.testing.assert_array_equal(v.values("t2m", 1, 0), t2m)
    np.testing.assert_allclose(v.values("t2m / 100", 1, 0), t2m / 100)
    np.testing.assert_allclose(v.values("2*T2M", 1, 0), 2 * t2m)
    np.testing.assert_array_equal(v.values("T2m", 1, 0), t2m)


def test_a_frame_its_page_gave_up_on_is_not_read(small_viewer, monkeypatch):
    """Dragging the time slider leaves a queue of requests nobody waits for:
    each used to read its step from disk ahead of the one that is wanted."""
    import socket

    from gmpas import jobs

    srv, base = _serve(small_viewer)
    drawn, ended = [], []
    real = small_viewer.view

    def view(*a, **k):
        go.wait(20)                 # the line: every frame waits here
        try:
            got = real(*a, **k)
            jobs.check_wanted()
            drawn.append(1)
            return got
        finally:
            ended.append(1)

    go = threading.Event()
    monkeypatch.setattr(small_viewer, "view", view)
    var = small_viewer.describe()["variables"][0]["name"]
    path = f"/api/frame?var={var}&time=0&extent=0,10,0,10&nx=40&ny=30"
    host, port = srv.server_address[:2]
    try:
        left = [socket.create_connection((host, port)) for _ in range(4)]
        for c in left:
            c.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
        got = []
        waits = threading.Thread(target=lambda: got.append(_get(base + path)))
        waits.start()
        time.sleep(0.3)
        for c in left:
            c.close()
        time.sleep(0.2)
        go.set()
        waits.join(20)
        for _ in range(100):
            if len(ended) == 5:
                break
            time.sleep(0.05)
        assert len(ended) == 5 and len(drawn) == 1 and len(got) == 1
    finally:
        srv.shutdown()

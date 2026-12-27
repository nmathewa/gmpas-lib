"""Reading MPAS output: pairing with a mesh, which axis is which, multi-file
runs, and that every read path hands back the file's own numbers.

attention.md §1 (time/lat/lon), §2 (multi-file runs and workers) and §9
(missing values) are the areas these guard: each broke more than once, and
each failure drew a believable map from the wrong numbers.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from conftest import write_diag, write_mesh
from gmpas import field_label, open_data, open_mpas, plottable, select, spatial_dim
from gmpas.data import detect_kind, time_axis
from gmpas.series import Series

TWO = [(0.0, 0.0), (10.0, 0.0)]
FOUR = [(0.0, 0.0), (10.0, 0.0), (5.0, 8.0), (-6.0, 4.0)]


def _settled(series, seconds=30.0):
    """Wait for the background step count: until it lands, every file after
    the first counts as one step, so len() is provisional."""
    deadline = time.time() + seconds
    while series.scanning and time.time() < deadline:
        time.sleep(0.02)
    assert not series.scanning, "the background scan never finished"
    return series


def _run(tmp_path, n_files, n_times=1, name="run"):
    """History files, mesh in each, `fld` = file index on every cell."""
    run = tmp_path / name
    run.mkdir()
    for i in range(n_files):
        path = run / f"history.2012-02-25_{i:02d}.00.00.nc"
        write_mesh(path, TWO)
        with xr.open_dataset(path) as ds:
            full = ds.load()
        full["fld"] = (("Time", "nCells"), np.zeros((n_times, 2)) + i)
        full.to_netcdf(path, mode="w")
    return run


@pytest.fixture
def theta_run(tmp_path):
    """Six daily files of float32 theta(Time, nCells, nVertLevels) whose value
    encodes (step, cell, level), with a _FillValue on cell 3 throughout."""
    base = write_mesh(tmp_path / "mesh.nc", FOUR)
    folder = tmp_path / "run"
    folder.mkdir()
    with xr.open_dataset(base) as mesh:
        mesh = mesh.load()
    for step in range(6):
        ds = mesh.copy(deep=True)
        theta = (100 * step + np.arange(4)[:, None] + np.arange(3)[None, :] / 10.0)
        theta[3] = -9999.0
        ds["theta"] = (("Time", "nCells", "nVertLevels"), theta[None].astype("f4"),
                       {"units": "K"})
        ds["theta"].encoding["_FillValue"] = np.float32(-9999.0)
        ds["plev"] = (("nVertLevels",), np.array([85000.0, 70000.0, 50000.0]),
                      {"units": "Pa"})
        ds.to_netcdf(folder / f"history.2012-02-{step + 1:02d}_00.00.00.nc")
    return folder


# ------------------------------------------------------------ the mesh


def test_output_is_paired_with_its_mesh(tmp_path, simple_mesh_file):
    """Found beside the data by cell count, named with -m, or carried in the
    file itself."""
    diag = write_diag(tmp_path / "diag.2019-09-01_00.00.00.nc", 4, 24)
    for args, why in (((diag,), "beside it"), ((diag, simple_mesh_file), "named"),
                      ((simple_mesh_file,), "carried in the file")):
        ds, mesh = open_data(*args)
        assert mesh.n_cells == 4 and mesh.path == simple_mesh_file, why
        ds.close()

    ds = open_mpas(diag)
    assert "4 cells" in repr(ds.mpas), "the accessor reports the mesh it found"
    with pytest.raises(KeyError, match="mslp"):
        ds.mpas.plot("no_such_field")
    ds.close()


def test_output_without_its_mesh_says_what_to_pass(tmp_path, simple_mesh_file):
    """A mesh of the wrong size is never silently used."""
    (tmp_path / "wrong").mkdir()
    write_mesh(tmp_path / "wrong" / "other.mesh.nc", [(0.0, 0.0)])      # 1 cell
    diag = write_diag(tmp_path / "wrong" / "diag.nc", 4, 24)
    with pytest.raises(KeyError, match="mesh_path"):
        open_data(diag)
    with pytest.raises(FileNotFoundError, match="No such data file"):
        open_data(tmp_path / "absent.nc")

    (tmp_path / "sub").mkdir()
    ds = open_mpas(write_diag(tmp_path / "sub" / "lonely.nc", 4, 24))
    with pytest.raises(ValueError, match="use_mesh"):
        _ = ds.mpas.mesh
    assert ds.mpas.use_mesh(simple_mesh_file).mesh.n_cells == 4
    ds.close()


# ----------------------------------------------------- which axis is which


def test_the_time_axis_is_known_by_its_evidence():
    """Issue 123: `time` from ncrcat/CDO was read as a vertical level. CF
    attributes where there is a coordinate, else the name; `Time` exactly or a
    lower-case name in TIME_NAMES -- `t`, `TIME`, `Temp` are not time."""
    def field(dim, coord=None):
        coords = {dim: coord} if coord is not None else {}
        return xr.DataArray(np.zeros((2, 4), "f4"), dims=(dim, "nCells"),
                            coords=coords, name="fld")

    cases = [
        (field("Time"), "Time", "MPAS's own spelling"),
        (field("time"), "time", "a bare lower-case record dimension (no coordinate)"),
        (field("time", pd.date_range("2020", periods=2)), "time", "a datetime coordinate"),
        (field("time", xr.Variable("time", [0.0, 6.0],
                                   {"units": "hours since 2020-01-01"})),
         "time", "numeric with units since, as ncrcat writes it"),
        (field("valid_time"), "valid_time", "ERA5's spelling"),
        (field("xtime"), "xtime", "MPAS's xtime"),
        (field("t"), None, "`t` is a plausible variable-specific axis"),
        (field("TIME"), None, "TIME in caps could be a vertical axis"),
        (field("Temp"), None, "not a time name"),
    ]
    for da, want, why in cases:
        assert time_axis(da) == want, why


def test_selection_takes_time_and_level_from_the_axes_the_field_has():
    """Time and level are indexed by role, whatever the level axis is called
    or wherever it sits; two stacking axes are refused rather than indexed
    together (o3clim: level *and* month); an index out of range names the
    dimension and its size."""
    vals = np.arange(2 * 4 * 5, dtype="f4").reshape(2, 4, 5)
    ds = xr.Dataset({
        "theta": (("time", "nCells", "nIsoLevels"), vals),
        "o3clim": (("nCells", "nOznLevels", "nMonths"),
                   np.arange(4 * 5 * 12, dtype="f4").reshape(4, 5, 12)),
    })
    np.testing.assert_array_equal(select(ds.theta, time=1, level=2), vals[1, :, 2])
    np.testing.assert_array_equal(select(ds.theta, time=-1, level=0), vals[-1, :, 0])
    np.testing.assert_array_equal(select(ds.theta, time=0, sel={"time": 1}), vals[0, :, 0])

    with pytest.raises(ValueError, match="nOznLevels, nMonths"):
        select(ds.o3clim, level=3)
    np.testing.assert_array_equal(select(ds.o3clim, level=3, sel={"nMonths": 2}),
                                  ds.o3clim.values[:, 3, 2])
    with pytest.raises(IndexError, match="time=7"):
        select(ds.theta, time=7)
    with pytest.raises(IndexError, match="nMonths=99"):
        select(ds.o3clim, level=0, sel={"nMonths": 99})
    with pytest.raises(KeyError, match="nMonth"):
        select(ds.theta, sel={"nMonth": 2})


def test_mpas_and_lat_lon_files_are_told_apart(tmp_path):
    """`gmpas view` decides for itself (#131: a NEMO file drawn as an 11°
    box, a CORDEX rotated pole 45° off). A 2-D lat/lon grid is asked about,
    never drawn as if regular."""
    lat, lon = np.linspace(-89.5, 89.5, 20), np.linspace(0.5, 359.5, 40)
    lat2, lon2 = np.repeat(lat[:, None], 40, 1), np.repeat(lon[None, :], 20, 0)
    when = pd.date_range("2024-01-01", periods=2)
    files = {
        "history.2012-01-01_00.00.00.nc": lambda p: write_mesh(p, TWO),
        "era5.nc": lambda p: xr.Dataset(
            {"t": (("valid_time", "latitude", "longitude"), np.zeros((2, 20, 40)))},
            coords={"valid_time": when, "latitude": lat, "longitude": lon}).to_netcdf(p),
        "cordex.nc": lambda p: xr.Dataset(
            {"tas": (("time", "rlat", "rlon"), np.zeros((2, 20, 40)))},
            coords={"time": when, "rlat": lat / 3, "rlon": lon / 3,
                    "lat": (("rlat", "rlon"), lat2, {"units": "degrees_north"}),
                    "lon": (("rlat", "rlon"), lon2, {"units": "degrees_east"})}
        ).to_netcdf(p),
        "nemo.nc": lambda p: xr.Dataset(
            {"sst": (("time_counter", "y", "x"), np.zeros((2, 20, 40)))},
            coords={"nav_lat": (("y", "x"), lat2), "nav_lon": (("y", "x"), lon2)}
        ).to_netcdf(p),
        "points.nc": lambda p: xr.Dataset(
            {"v": (("n",), np.zeros(10))},
            coords={"lat": ("n", np.linspace(-9, 9, 10)),
                    "lon": ("n", np.linspace(0, 9, 10))}).to_netcdf(p),
    }
    want = {"history.2012-01-01_00.00.00.nc": ("mpas", "MPAS output · 2 cells"),
            "era5.nc": ("generic", "regular lat/lon grid · 20 x 40"),
            "cordex.nc": ("ask", "curvilinear"),
            "nemo.nc": ("ask", "curvilinear"),
            "points.nc": ("ask", "")}
    for name, write in files.items():
        write(tmp_path / name)
        kind, why = detect_kind(str(tmp_path / name))
        assert kind == want[name][0] and want[name][1] in why, f"{name}: {kind}, {why}"

    write_mesh(tmp_path / "x1.mesh.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    diag = write_diag(tmp_path / "diag.2012-01-01_00.00.00.nc", 3, 9)
    assert detect_kind(str(diag))[1].endswith("mesh x1.mesh.nc (beside it)")


def test_fields_are_grouped_and_labelled_by_what_they_are(tmp_path, simple_mesh_file):
    """By the element they live on; labelled from long_name and units, with
    MPAS's TeX and CF run-on exponents shown as exponents, the attribute left
    alone; a name the file does not explain comes from MPAS's registry."""
    from gmpas import variables
    from gmpas.data import pretty_units

    ds, _ = open_data(write_diag(tmp_path / "diag.nc", 4, 24))
    groups = plottable(ds)
    assert (groups["nCells"], groups["nEdges"], groups["nVertices"]) == \
        (["mslp", "theta"], ["u"], ["vorticity"])
    assert spatial_dim(ds.u) == "nEdges"
    assert field_label(ds.mslp) == "mean sea level pressure [Pa]"
    ds.close()
    run = open_mpas(tmp_path / "diag.nc", mesh=str(simple_mesh_file))
    with pytest.raises(NotImplementedError, match="dual triangle mesh"):
        run.mpas.plot("vorticity")
    run.close()
    with pytest.raises(ValueError, match="cannot be drawn"):
        spatial_dim(xr.DataArray(np.zeros(3), dims=("Time",), name="t_index"))

    for units, shown in [("J kg^{-1}", "J kg⁻¹"), ("m^2 s^{-2}", "m² s⁻²"),
                         ("kg m-2 s-1", "kg m⁻² s⁻¹"), ("K", "K"),
                         ("days since 1900-01-01", "days since 1900-01-01"),
                         ("1e-3", "1e-3")]:
        assert pretty_units(units) == shown, units

    da = xr.DataArray(np.zeros(3), dims="nCells", name="precipw")
    label = field_label(da, variables.filled("precipw", {}, "mpas"))
    assert label.startswith("precipitable water [") and "kg" in label
    assert variables.lookup("u", model="") is None, "MPAS's u is not a lat/lon u"


# ------------------------------------------------------------ the run


def test_run_files_are_ordered_by_the_time_in_their_names():
    """MPAS writes the valid time in the name: read without opening a file,
    ordered by time not by text, nonsense stamps refused, the mesh beside the
    output and macOS `._` sidecars not taken for steps."""
    from gmpas.series import _data_files, label_of, order, parse_time

    for name, want in {"history.2012-02-25_12.00.00.nc": "2012-02-25 12:00",
                       "history.2012-02-25_12.00.nc": "2012-02-25 12:00",
                       "history.2012-02-25T12:30:45.nc": "2012-02-25 12:30:45",
                       "output.nc": "output"}.items():
        assert label_of(Path(name)) == want, name
    for name in ("run.2012-02-30_12.00.00.nc", "run.2012-02-25_25.00.00.nc"):
        assert parse_time(Path(name)) is None, name

    names = [Path("run.2012-03-09_00.00.00.nc"), Path("b.2012-03-01_06.00.00.nc"),
             Path("z.nc"), Path("a.2012-03-01_00.00.00.nc")]
    assert [p.name for p in order(names)] == [
        "a.2012-03-01_00.00.00.nc", "b.2012-03-01_06.00.00.nc",
        "run.2012-03-09_00.00.00.nc", "z.nc"]
    kept = _data_files(Path(n) for n in ["diag.2012-02-25_00.00.00.nc",
                                          "x1.40962.static.nc", "x1.40962.init.nc"])
    assert [p.name for p in kept] == ["diag.2012-02-25_00.00.00.nc"]


def test_a_run_counts_every_step_of_every_file(tmp_path):
    """The axis is usable at once, one step per unscanned file, and every
    step it shows then is a real one; once counted it holds them all."""
    run = _run(tmp_path, n_files=4, n_times=3)
    s = Series(run, background_scan=True)
    try:
        first = list(s.steps)
        assert len(first) == 3 + 3, "file 0 is open already; the rest count one"
        settled = list(_settled(s).steps)
        assert len(settled) == 12
        assert all(step in settled for step in first), "nothing shown was wrong"
        assert [t.hour for t in s.times] == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    finally:
        s.close()


def test_a_lowercase_time_runs_across_files(tmp_path):
    """Issue 123 at the viewer: theta(time, nCells, nVertLevels) in two files
    walks 6 steps of `time`, and the slider drives the vertical, not time."""
    from gmpas.viewer import Viewer

    run = tmp_path / "run"
    run.mkdir()
    mesh = write_mesh(tmp_path / "m.nc", TWO)
    vals = np.arange(3 * 2 * 4, dtype="f4").reshape(3, 2, 4)
    for i in range(2):
        xr.Dataset({"theta": (("time", "nCells", "nVertLevels"), vals + i)}).to_netcdf(
            run / f"history.2012-02-25_{i:02d}.00.00.nc")
    v = Viewer(run, mesh_path=str(mesh), nx=20, ny=20)
    try:
        _settled(v.series)
        row = next(r for r in v.describe()["variables"] if r["name"] == "theta")
        assert (row["static"], row["dim"], row["levels"], row["pinned"]) == \
            (False, "nVertLevels", 4, [])
        assert len(v.series) == 6
        np.testing.assert_array_equal(v.values("theta", 5, 0), vals[2, :, 0] + 1)
        np.testing.assert_array_equal(v.values("theta", 0, 3), vals[0, :, 3])
    finally:
        v.close()


def test_files_that_spell_time_differently_are_one_run(tmp_path):
    """#139: `time` in some files and `valid_time` in others (ncrcat output
    beside ERA5-style output) dropped steps."""
    run = tmp_path / "run"
    run.mkdir()
    mesh = write_mesh(tmp_path / "m.nc", TWO)
    for i, name in enumerate(["time", "valid_time", "time"]):
        xr.Dataset({"t2m": ((name, "nCells"),
                            np.arange(4, dtype="f4").reshape(2, 2) + 10 * i)}).to_netcdf(
            run / f"history.2012-02-25_{i:02d}.00.00.nc")
    s = Series(run, mesh_path=str(mesh))
    try:
        assert len(s) == 6
        got = [s.values("t2m", step=k).tolist() for k in range(6)]
        assert got == [[0, 1], [2, 3], [10, 11], [12, 13], [20, 21], [22, 23]]
    finally:
        s.close()


def test_the_pooled_scan_counts_what_the_serial_one_does(tmp_path, monkeypatch):
    """A count off by one file shifts every later frame to the wrong time.
    One file the workers cannot read costs its own steps (one), no more."""
    from gmpas import series as S

    run = _run(tmp_path, n_files=40, n_times=3)
    monkeypatch.setattr(S, "PARALLEL_MIN_FILES", 4)
    monkeypatch.setattr(S, "SCAN_PROBE_FILES", 2)
    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: False)
    serial = S.Series(run)
    want = (dict(serial._counts), list(serial.steps), list(serial.labels))
    serial.close()

    ran = []
    real = S.Series._scan_parallel
    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: True)
    monkeypatch.setattr(S.Series, "_scan_parallel",
                        lambda self, *a: ran.append(real(self, *a)) or ran[-1])
    pooled = S.Series(run)
    try:
        assert ran == [True], "the pooled scan did not run, so this proves nothing"
        assert (pooled._counts, list(pooled.steps), list(pooled.labels)) == want
    finally:
        pooled.close()

    broken = sorted(run.glob("history.*.nc"))[-1]
    broken.write_bytes(b"not a netCDF file at all")
    s = S.Series(run)
    try:
        assert s._counts[broken] == 1 and len(s) == 39 * 3 + 1
    finally:
        s.close()


def test_an_unreadable_file_is_left_out_and_named(tmp_path, capsys):
    """A half-written newest file is normal on HPC: the rest is served, and
    the file left out is named on stderr, never dropped in silence. Nothing
    readable at all is still an error."""
    run = _run(tmp_path, n_files=3)
    bad = sorted(run.glob("*.nc"))[0]
    bad.write_bytes(b"CDF\x01 truncated")
    s = Series(run)
    try:
        assert bad not in s.files and len(s.files) == 2
    finally:
        s.close()
    assert bad.name in capsys.readouterr().err

    for f in run.glob("*.nc"):
        f.write_bytes(b"not netcdf")
    with pytest.raises(OSError, match="no readable file"):
        Series(run)


def test_the_values_cache_is_bounded_by_bytes(tmp_path):
    """Capped at 64 entries it held ~20 GB of 41M-cell fields and killed a
    Derecho login node. A field bigger than the budget is returned, not kept;
    closing releases everything. Every Series shares one netCDF lock (two
    locks let HDF5 be entered twice: SIGSEGV, no traceback)."""
    from gmpas import netcdf

    run = _run(tmp_path, n_files=6, n_times=3)
    s, other = Series(run), Series(run)
    try:
        assert s._lock is other._lock is netcdf.LOCK
        s._values_budget = 200
        for step in range(len(s)):
            s.values("fld", step=step)
        assert 0 < s._values_bytes <= 200
        assert s._values_bytes == sum(v.nbytes for v in s._values.values())
        s._values_budget = 1
        s._values.clear()
        s._values_bytes = 0
        assert s.values("fld", step=0) is not None and not s._values
    finally:
        s.close()
        other.close()
    assert s._values_bytes == 0 and not s._values


# ------------------------------------------- the file's own numbers


def test_every_read_path_gives_the_files_own_values(theta_run):
    """The map, the click and the series read float32 theta exactly as
    netCDF4 does, at every level -- not nearly."""
    from gmpas.viewer import Viewer

    v = Viewer(theta_run, nx=40, ny=30)
    try:
        _settled(v.series)
        files = sorted(theta_run.glob("history.*.nc"))
        for step, path in enumerate(files):
            with netCDF4.Dataset(path) as nc:
                want = nc["theta"][0].filled(np.nan)
            for level in range(3):
                got = v.values("theta", step, level)
                np.testing.assert_array_equal(got, want[:, level].astype(got.dtype),
                                              err_msg=f"step {step} level {level}")
        lon, lat = float(v.series.mesh.lon_cell[1]), float(v.series.mesh.lat_cell[1])
        probe = v.probe(lon, lat, "theta", 4, 2)
        with netCDF4.Dataset(files[4]) as nc:
            assert probe["value"] == float(nc["theta"][0, 1, 2])

        slow = [float(v.values("theta", s, 2)[1]) for s in range(6)]
        assert v.series.at_cell("theta", 1, 2).tolist() == slow
        assert v.series.at_cell("theta", 1, 2, workers=4).tolist() == slow, \
            "pooled point series differs from the serial one"
    finally:
        v.close()


def test_a_fill_value_reads_as_missing_on_every_path(theta_run):
    """§9 (#121): numpy hands back the 0.0 under a netCDF4 mask, and zero is
    a believable anomaly. The map, the series and the click all say missing."""
    from gmpas.viewer import Viewer

    v = Viewer(theta_run, nx=40, ny=30)
    try:
        _settled(v.series)
        assert np.isnan(v.values("theta", 0, 0)[3]), "the map"
        assert np.isnan(v.series.at_cell("theta", 3, 0)).all(), "the series"
        lon, lat = float(v.series.mesh.lon_cell[3]), float(v.series.mesh.lat_cell[3])
        got = v.series_at_point(lon, lat, "theta", 0, blocking=True)
        assert got["values"] == [None] * 6, "the chart"
    finally:
        v.close()


def test_a_point_series_tolerates_one_bad_file_and_bad_indices(theta_run):
    """One unreadable file blanks its own step only, and is named (#121); a
    cell or level out of range says which and where."""
    from gmpas.viewer import Viewer

    v = Viewer(theta_run, nx=40, ny=30)
    try:
        _settled(v.series)
        bad = sorted(theta_run.glob("history.*.nc"))[3]
        bad.write_bytes(b"")
        problems = []
        series = v.series.at_cell("theta", 1, 0, problems=problems, workers=1)
        assert np.isnan(series[3]) and np.isfinite(np.delete(series, 3)).all()
        assert problems and bad.name in problems[0]
        with pytest.raises(IndexError, match="cell 99 is outside nCells=4"):
            v.series.at_cell("theta", 99, 0)
        with pytest.raises(KeyError, match="not a dimension"):
            v.series.at_cell("theta", 1, 0, sel={"nMonths": 1})
    finally:
        v.close()


def test_a_profile_is_the_cells_own_column(theta_run):
    """The profile at a cell is netCDF4's column there, on the file's own
    pressure levels, at the step asked for."""
    from gmpas import native

    s = _settled(Series(theta_run, background_scan=True))
    try:
        p = native.profile(s, "theta", 2, 1)
        with netCDF4.Dataset(sorted(theta_run.glob("history.*.nc"))[2]) as nc:
            want = nc["theta"][0, 1, :]
        np.testing.assert_array_equal(np.asarray(p["values"]),
                                      np.asarray(want, dtype=np.float64))
        assert p["dim"] == "nVertLevels"
    finally:
        s.close()


def test_mpas_output_in_zarr_is_said_not_read(tmp_path):
    """Core reads MPAS from netCDF only; a Zarr store of it is refused by
    name rather than misread."""
    pytest.importorskip("zarr")
    xr.Dataset({"t2m": (("Time", "nCells"), np.zeros((1, 4)))}).to_zarr(
        tmp_path / "mpas.zarr", zarr_format=3)
    with pytest.raises(ValueError, match="MPAS output from netCDF files, not Zarr"):
        detect_kind(tmp_path / "mpas.zarr")


def test_worker_processes_start_only_where_they_can(tmp_path, monkeypatch):
    """A worker re-imports the main script: without a __main__ guard its top
    level would run once per worker, and a daemonic render worker may not
    have children. Both read in-process instead."""
    import multiprocessing as mp
    import types

    from gmpas import series

    assert series.can_spawn() is True
    with monkeypatch.context() as m:
        m.setattr(mp, "current_process", lambda: type("D", (), {"daemon": True})())
        assert series.can_spawn() is False

    script = tmp_path / "analysis.py"
    main = types.ModuleType("__main__")
    main.__file__ = str(script)
    monkeypatch.setitem(sys.modules, "__main__", main)
    try:
        for text, safe in (('if __name__ == "__main__":\n    run()\n', True),
                           ("import gmpas\nrun()\n", False)):
            script.write_text(text)
            series._main_is_safe_to_rerun.cache_clear()
            assert series._main_is_safe_to_rerun() is safe, text
    finally:
        series._main_is_safe_to_rerun.cache_clear()


def test_the_worker_count_comes_from_the_environment(monkeypatch):
    """#6: an HPC job sets the reader count; a junk value falls back to the
    machine's own count, and one worker means no pool."""
    import os

    from gmpas import series as S

    monkeypatch.setenv(S.SERIES_WORKERS_ENV, "3")
    assert S.series_workers() == 3
    monkeypatch.setenv(S.SERIES_WORKERS_ENV, "not a number")
    assert S.series_workers() == max(1, min(S.SERIES_WORKERS, os.cpu_count() or 1))
    monkeypatch.setenv(S.SERIES_WORKERS_ENV, "1")
    assert S.series_workers() == 1


def test_a_mesh_of_another_size_is_refused(tmp_path):
    """A cell index into the wrong mesh draws a believable map of the wrong
    places: refused before that mesh is built, and per file in a mixed run."""
    data = write_diag(tmp_path / "history.2012-01-01_00.00.00.nc", 2, 12)
    right = write_mesh(tmp_path / "two.nc", TWO)
    wrong = write_mesh(tmp_path / "four.nc", FOUR)
    with pytest.raises(ValueError, match=r"2 cells but the mesh four\.nc has 4"):
        Series(data, wrong)

    write_diag(tmp_path / "history.2012-01-02_00.00.00.nc", 4, 24)
    s = Series(sorted(tmp_path.glob("history.*.nc")), right)
    try:
        assert s.values("mslp", 0).shape == (2,)
        with pytest.raises(ValueError, match="has 4 cells but the mesh two.nc has 2"):
            s.values("mslp", len(s) - 1)
    finally:
        s.close()


def _with_xtime(path, stamps, n_cells=2):
    write_diag(path, n_cells, 6 * n_cells, n_times=len(stamps))
    with netCDF4.Dataset(path, "a") as nc:
        nc.createDimension("StrLen", 64)
        v = nc.createVariable("xtime", "S1", ("Time", "StrLen"))
        v[:] = np.array([list(t.ljust(64)) for t in stamps], dtype="S1")
    return path


@pytest.mark.parametrize("pooled", [False, True])
def test_steps_of_one_file_carry_their_own_times(tmp_path, monkeypatch, pooled):
    """Several steps in one file are dated by `xtime`, not by the name they
    share; where a time cannot be read, the whole file keeps "+i"."""
    from gmpas import series as S

    monkeypatch.setattr(S, "SCAN_PROBE_FILES", 1)
    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: pooled)
    mesh = write_mesh(tmp_path / "mesh.nc", TWO)
    a = _with_xtime(tmp_path / "history.2012-01-01_00.00.00.nc",
                    [f"2012-01-01_{h:02d}:00:00" for h in (0, 6, 12)])
    b = _with_xtime(tmp_path / "history.2012-01-02_00.00.00.nc",
                    ["2012-01-02_00:00:00", "2012-01-02_06:00:30"])
    c = _with_xtime(tmp_path / "history.2012-01-03_00.00.00.nc",
                    ["2012-01-03_00:00:00", "0000-00-00_00:00:00"])
    s = Series([a, b, c], mesh)
    try:
        assert s.labels == [
            "2012-01-01 00:00", "2012-01-01 06:00", "2012-01-01 12:00",
            "2012-01-02 00:00", "2012-01-02 06:00:30",
            "2012-01-03 00:00 +0", "2012-01-03 00:00 +1"]
        assert [str(t) for t in s.times[1:5]] == [
            "2012-01-01 06:00:00", "2012-01-01 12:00:00",
            "2012-01-02 00:00:00", "2012-01-02 06:00:30"]
    finally:
        s.close()


def test_a_mesh_file_is_no_time_step(tmp_path):
    """However the folder is named -- itself, a glob, or the list a shell makes
    of one -- its grid file is not one of the steps. Files that are all grids,
    and an init file asked for by name, are still opened."""
    from gmpas.series import expand

    names = ["output_a.nc", "output_b.nc", "x1.4.grid.nc"]
    for n in names:
        (tmp_path / n).touch()
    want = names[:2]
    assert [p.name for p in expand([tmp_path])] == want
    assert [p.name for p in expand([str(tmp_path / "*.nc")])] == want
    assert [p.name for p in expand([tmp_path / n for n in names])] == want
    assert [p.name for p in expand([tmp_path / "x1.4.grid.nc"])] == ["x1.4.grid.nc"]
    (tmp_path / "x1.4.init.nc").touch()
    both = expand([tmp_path / "x1.4.init.nc", tmp_path / names[0]])
    assert {p.name for p in both} == {"x1.4.init.nc", "output_a.nc"}

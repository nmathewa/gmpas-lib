"""Pairing output with a mesh, and reducing a field to one value per element."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from conftest import write_diag, write_mesh
from gmpas import field_label, open_data, open_mpas, plottable, select, spatial_dim


@pytest.fixture
def diag_beside_mesh(tmp_path, simple_mesh_file):
    """A diagnostics file with no mesh information, next to its mesh."""
    return write_diag(tmp_path / "diag.2019-09-01_00.00.00.nc",
                      n_cells=4, n_edges=24)


# -------------------------------------------------------------------- pairing


def test_mesh_is_found_beside_the_data_by_matching_cell_count(diag_beside_mesh):
    ds, mesh = open_data(diag_beside_mesh)
    assert mesh.n_cells == 4
    assert mesh.path.name == "simple.mesh.nc"
    ds.close()


def test_explicit_mesh_path_wins(diag_beside_mesh, simple_mesh_file):
    ds, mesh = open_data(diag_beside_mesh, simple_mesh_file)
    assert mesh.n_cells == 4
    ds.close()


def test_a_file_carrying_its_own_mesh_needs_no_second_file(simple_mesh_file):
    ds, mesh = open_data(simple_mesh_file)
    assert mesh.path == simple_mesh_file
    ds.close()


def test_unpairable_data_says_what_to_pass(tmp_path):
    """A mesh with the wrong cell count must not be silently accepted."""
    write_mesh(tmp_path / "other.mesh.nc", [(0.0, 0.0)])          # 1 cell
    diag = write_diag(tmp_path / "diag.nc", n_cells=4, n_edges=24)

    with pytest.raises(KeyError, match="mesh_path"):
        open_data(diag)


def test_missing_data_file_is_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="No such data file"):
        open_data(tmp_path / "absent.nc")


# ------------------------------------------------------------------ selection


def test_time_and_level_are_indexed_away(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)

    assert select(ds.mslp, time=1).shape == (4,)
    assert select(ds.theta, time=2, level=3).shape == (4,)
    ds.close()


def test_selection_picks_the_right_slice(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)

    assert select(ds.mslp, time=2) == pytest.approx(ds.mslp.values[2])
    assert select(ds.theta, time=1, level=2) == pytest.approx(
        ds.theta.values[1, 2]
    )
    ds.close()


def test_negative_indices_work_like_numpy(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)
    assert select(ds.mslp, time=-1) == pytest.approx(ds.mslp.values[-1])
    ds.close()


def test_out_of_range_index_names_the_dimension_and_size(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)
    with pytest.raises(IndexError, match="Time=7"):
        select(ds.mslp, time=7)
    with pytest.raises(IndexError, match="nVertLevels=9"):
        select(ds.theta, level=9)
    ds.close()


def test_a_time_dimension_not_named_Time_is_still_time(tmp_path):
    """Issue 123: `time` from ncrcat/CDO/xarray was read as a stacking axis.

    The consequence was quiet: the field sorted as mesh furniture, the level
    slider drove the time axis, and the real vertical axis sat pinned at 0
    with no way to reach it. The axis is recognised the way the --generic
    path already recognises one -- CF attributes where there is a coordinate,
    the name where there is not -- so every read path sees a time axis here.
    """
    vals = np.arange(2 * 4 * 5, dtype="f4").reshape(2, 4, 5)
    ds = xr.Dataset({
        "theta": (("time", "nCells", "nVertLevels"), vals),
        "time": (("time",), np.array(["2020-01-01", "2020-01-02"],
                                     dtype="datetime64[ns]")),
    })

    from gmpas.data import level_dims, time_axis

    assert time_axis(ds.theta) == "time"
    assert level_dims(ds.theta) == ["nVertLevels"]
    # `time` is indexed by the `time` argument, `level` drives the vertical
    assert select(ds.theta, time=1, level=2) == pytest.approx(vals[1, :, 2])


def test_a_time_dimension_with_units_since_is_time_without_a_datetime_dtype():
    """`hours since 2020-01-01` is how ncrcat writes it: numeric values, the
    time declared in the coordinate's units string."""
    ds = xr.Dataset({
        "theta": (("time", "nCells"), np.zeros((3, 4), "f4")),
        "time": (("time",), np.array([0., 6., 12.]),
                 {"units": "hours since 2020-01-01"}),
    })

    from gmpas.data import time_axis

    assert time_axis(ds.theta) == "time"


def test_a_bare_lowercase_time_record_dimension_is_time():
    """MPAS history output has no time coordinate at all -- the name is all
    there is, and `time` is one of the spellings that means it."""
    da = xr.DataArray(np.zeros((3, 4)), dims=("time", "nCells"), name="fld")

    from gmpas.data import time_axis

    assert time_axis(da) == "time"
    assert time_axis(xr.DataArray(np.zeros((3, 4)), dims=("Time", "nCells"))) \
        == "Time"


def test_a_dimension_named_t_is_not_taken_for_time():
    """`t` is a plausible variable-specific axis, and a name list that grabs
    it is exactly what the level_dims docstring warns against. `TIME` in
    caps is likewise left as a stacking axis: case matters in the fallback,
    because a guess at that spelling is how `time` was once misread."""
    from gmpas.data import time_axis

    for spelling in ("t", "TIME", "Temp"):
        da = xr.DataArray(np.zeros((3, 4)), dims=(spelling, "nCells"),
                          name="fld")
        assert time_axis(da) is None, spelling


def test_time_argument_takes_the_time_axis_not_sel(tmp_path):
    """`sel` naming the time axis is dropped rather than honoured twice.

    After the fix a lowercase-time field could have its time axis named in
    `sel`, which would have meant two ways to say one index -- and the two
    disagreeing is a silent wrong frame. `time` is the only way.
    """
    vals = np.arange(2 * 4, dtype="f4").reshape(2, 4)
    ds = xr.Dataset({"fld": (("time", "nCells"), vals)})

    # sel={"time": 1} is ignored: time=0 wins, the first step is returned
    assert select(ds.fld, time=0, sel={"time": 1}) == pytest.approx(vals[0])


def test_a_custom_vertical_dimension_is_indexed_like_any_other(tmp_path):
    """A build writing temperature_isobaric(Time, nCells, nIsoLevels).

    The axis is not one of the model core's, and the levels come last rather
    than in the middle, so this pins that neither the name nor the position
    is what makes a stacking axis.
    """
    vals = np.arange(2 * 4 * 5, dtype="f4").reshape(2, 4, 5)
    ds = xr.Dataset({
        "temperature_isobaric": (("Time", "nCells", "nIsoLevels"), vals),
        "iso_levels": (("nIsoLevels",), np.array([1000., 850., 700., 500., 250.], "f4")),
    })

    for k in range(5):
        assert select(ds.temperature_isobaric, time=1, level=k) == pytest.approx(
            vals[1, :, k]
        )


def test_two_stacking_axes_are_refused_rather_than_indexed_together(tmp_path):
    """o3clim is ozone by level *and* by month; one index cannot mean both."""
    ds = xr.Dataset({
        "o3clim": (("nCells", "nOznLevels", "nMonths"),
                   np.arange(4 * 5 * 12, dtype="f4").reshape(4, 5, 12)),
    })

    with pytest.raises(ValueError, match="nOznLevels, nMonths"):
        select(ds.o3clim, level=3)


def test_sel_pins_the_axes_level_does_not_vary(tmp_path):
    vals = np.arange(4 * 5 * 12, dtype="f4").reshape(4, 5, 12)
    ds = xr.Dataset({"o3clim": (("nCells", "nOznLevels", "nMonths"), vals)})

    # pin the month, and `level` means the level
    assert select(ds.o3clim, level=3, sel={"nMonths": 2}) == pytest.approx(vals[:, 3, 2])
    # pin the level, and the same `level` argument means the month
    assert select(ds.o3clim, level=7, sel={"nOznLevels": 4}) == pytest.approx(
        vals[:, 4, 7]
    )
    # or name every axis and leave `level` unused
    assert select(ds.o3clim, sel={"nOznLevels": 1, "nMonths": 7}) == pytest.approx(
        vals[:, 1, 7]
    )


def test_sel_on_a_dimension_the_field_does_not_have_is_an_error():
    ds = xr.Dataset({"theta": (("nCells", "nVertLevels"), np.zeros((4, 3), "f4"))})

    with pytest.raises(KeyError, match="nMonth"):
        select(ds.theta, sel={"nMonth": 2})


def test_out_of_range_sel_names_the_dimension_and_size():
    ds = xr.Dataset({
        "o3clim": (("nCells", "nOznLevels", "nMonths"), np.zeros((4, 5, 12), "f4")),
    })

    with pytest.raises(IndexError, match="nMonths=99"):
        select(ds.o3clim, level=0, sel={"nMonths": 99})


# ------------------------------------------------------------------- grouping


def test_variables_are_grouped_by_the_element_they_live_on(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)
    groups = plottable(ds)

    assert groups["nCells"] == ["mslp", "theta"]
    assert groups["nEdges"] == ["u"]
    assert groups["nVertices"] == ["vorticity"]
    ds.close()


def test_spatial_dim_identifies_the_element(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)
    assert spatial_dim(ds.mslp) == "nCells"
    assert spatial_dim(ds.u) == "nEdges"
    ds.close()


def test_a_field_on_no_mesh_element_cannot_be_drawn():
    da = xr.DataArray(np.zeros(3), dims=("Time",), name="t_index")
    with pytest.raises(ValueError, match="cannot be drawn"):
        spatial_dim(da)


def test_label_uses_long_name_and_units_when_present(diag_beside_mesh):
    ds, _ = open_data(diag_beside_mesh)
    assert field_label(ds.mslp) == "mean sea level pressure [Pa]"
    assert field_label(ds.theta) == "theta [K]"
    ds.close()


# ------------------------------------------------------------------- accessor


def test_accessor_attaches_the_mesh_and_reports_it(diag_beside_mesh):
    ds = open_mpas(diag_beside_mesh)
    assert ds.mpas.mesh.n_cells == 4
    assert "4 cells" in repr(ds.mpas)
    ds.close()


def test_accessor_without_a_mesh_says_how_to_attach_one(tmp_path):
    path = write_diag(tmp_path / "lonely.nc", n_cells=4, n_edges=24)
    ds = open_mpas(path)

    with pytest.raises(ValueError, match="use_mesh"):
        _ = ds.mpas.mesh
    ds.close()


def test_use_mesh_attaches_one_after_the_fact(tmp_path, simple_mesh_file):
    sub = tmp_path / "sub"
    sub.mkdir()
    ds = open_mpas(write_diag(sub / "lonely.nc", n_cells=4, n_edges=24))
    ds.mpas.use_mesh(simple_mesh_file)

    assert ds.mpas.mesh.n_cells == 4
    ds.close()


def test_vertex_fields_are_refused_with_a_reason(diag_beside_mesh):
    ds = open_mpas(diag_beside_mesh)
    with pytest.raises(NotImplementedError, match="dual triangle mesh"):
        ds.mpas.plot("vorticity")
    ds.close()


def test_unknown_variable_lists_what_is_available(diag_beside_mesh):
    ds = open_mpas(diag_beside_mesh)
    with pytest.raises(KeyError, match="mslp"):
        ds.mpas.plot("no_such_field")
    ds.close()


# ------------------------------------------------------- multi-file series


def _run_dir(tmp_path, n_files, n_times=1):
    """A directory of MPAS-style history files, mesh in the first."""
    from conftest import write_mesh

    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    for i in range(n_files):
        path = run / f"history.2012-02-25_{i:02d}.00.00.nc"
        write_mesh(path, [(0.0, 0.0), (10.0, 0.0)])
        if n_times > 1:
            with xr.open_dataset(path) as ds:
                extra = ds.load()
            extra["fld"] = (("Time", "nCells"),
                            np.zeros((n_times, 2)) + i)
            extra.to_netcdf(path, mode="w")
    return run


def test_a_background_scan_serves_before_it_finishes(tmp_path):
    """The provisional axis is one step per file, available immediately."""
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=5)
    s = Series(run, background_scan=True)
    try:
        assert len(s) == 5              # usable at once, no waiting
        assert [step[1] for step in s.steps] == [0] * 5
    finally:
        s.close()


def test_the_provisional_axis_is_a_subset_never_wrong(tmp_path):
    """Every provisional step maps to a real timestep, so no frame is bogus.

    Files here hold 3 steps each. Before the scan lands the axis shows one
    per file; afterwards it shows all of them. What it showed first was
    correct, just incomplete.
    """
    import time

    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=4, n_times=3)

    provisional = Series(run, background_scan=True)
    try:
        first_view = list(provisional.steps)
        for _ in range(200):
            if not provisional.scanning:
                break
            time.sleep(0.02)
        settled = list(provisional.steps)
    finally:
        provisional.close()

    # file 0 is already open for the mesh, so its 3 steps are known exactly;
    # the other three files are assumed to hold one each until scanned
    assert len(first_view) == 3 + 3
    assert len(settled) == 12            # 3 per file once counted
    for step in first_view:
        assert step in settled           # nothing shown was ever wrong


def test_an_eager_series_counts_everything_up_front(tmp_path):
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=4, n_times=3)
    s = Series(run)                      # default: no background scan
    try:
        assert not s.scanning
        assert len(s) == 12
    finally:
        s.close()


def test_a_single_file_is_counted_immediately(tmp_path):
    """One file needs no scan -- it is already open for the mesh."""
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=1, n_times=3)
    s = Series(run, background_scan=True)
    try:
        assert not s.scanning
        assert len(s) == 3
    finally:
        s.close()


# ------------------------------------- counting the steps in worker processes


def test_the_parallel_scan_counts_exactly_what_the_serial_one_does(tmp_path,
                                                                   monkeypatch):
    """A faster count that is off by one file is a wrong time axis, which is
    every frame after it attributed to the wrong moment."""
    from gmpas import series as S

    run = _run_dir(tmp_path, n_files=40, n_times=3)

    monkeypatch.setattr(S, "PARALLEL_MIN_FILES", 4)
    monkeypatch.setattr(S, "SCAN_PROBE_FILES", 2)
    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: False)
    serial = S.Series(run)
    try:
        expected_steps, expected_labels = list(serial.steps), list(serial.labels)
        expected_counts = dict(serial._counts)
    finally:
        serial.close()

    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: True)
    ran = []
    real = S.Series._scan_parallel

    def spy(self, todo, counts, workers):
        got = real(self, todo, counts, workers)
        ran.append(got)
        return got

    monkeypatch.setattr(S.Series, "_scan_parallel", spy)
    parallel = S.Series(run)
    try:
        # otherwise a silent fallback to serial would make this test agree
        # with itself and prove nothing
        assert ran == [True], "the parallel scan did not actually run"
        assert parallel._counts == expected_counts
        assert list(parallel.steps) == expected_steps
        assert list(parallel.labels) == expected_labels
        assert len(parallel) == 120
    finally:
        parallel.close()


def test_a_file_the_workers_cannot_read_still_counts_as_one_step(tmp_path,
                                                                 monkeypatch):
    """Same forgiveness the serial scan has: one bad file in a run of
    thousands costs its own steps and no more."""
    from gmpas import series as S

    run = _run_dir(tmp_path, n_files=40, n_times=3)
    broken = sorted(run.glob("history.*.nc"))[-1]
    broken.write_bytes(b"not a netCDF file at all")

    monkeypatch.setattr(S, "PARALLEL_MIN_FILES", 4)
    monkeypatch.setattr(S, "SCAN_PROBE_FILES", 2)
    monkeypatch.setattr(S.Series, "_worth_a_pool", lambda *a, **k: True)
    s = S.Series(run)
    try:
        assert s._counts[broken] == 1
        assert len(s) == 39 * 3 + 1
    finally:
        s.close()


def test_whether_to_use_workers_is_measured_not_assumed():
    """The same file count is the right and the wrong answer depending on
    what an open costs, which differs tenfold between a local disk and a
    parallel filesystem. So the decision is arithmetic on a measurement."""
    from gmpas.series import POOL_START_SECONDS, Series

    decide = Series._worth_a_pool.__get__(_FakeSeries(warm=False), Series)

    many = list(range(600))
    # a local NVMe: ~1.2 ms an open, so 600 files are over before eight
    # processes have finished starting
    assert decide(list(range(200)), 0.0012, 8) is False
    # a parallel filesystem: a metadata round trip an open, and the pool
    # pays for itself inside forty files
    assert decide(list(range(40)), 0.020, 8) is True
    assert decide(many, 0.0012, 8) is True          # enough of them, even so
    # nothing to divide
    assert decide(list(range(3)), 0.020, 8) is False
    assert decide(many, 0.020, 1) is False          # one worker is no pool
    # already warm: there is nothing left to pay for, so the only question is
    # whether there is enough work to share
    warm = Series._worth_a_pool.__get__(_FakeSeries(warm=True), Series)
    assert warm(list(range(40)), 0.0012, 8) is True
    assert POOL_START_SECONDS > 0


class _FakeSeries:
    """Just enough Series for `_worth_a_pool`, which reads only this."""

    def __init__(self, warm):
        self.readers = type("R", (), {"is_warm": warm})()


def test_a_warm_pool_is_a_flag_not_a_method(tmp_path):
    """`ReaderPool.warm(workers)` starts the workers; `is_warm` says whether
    they are up. They were briefly the same name, and a bound method is
    always truthy -- which silently told every scan the pool was free."""
    from gmpas.series import ReaderPool

    pool = ReaderPool(idle=0)
    assert pool.is_warm is False
    with pool.lease(2):
        assert pool.is_warm is True
    assert pool.is_warm is False


def test_a_render_worker_does_not_try_to_spawn_its_own(tmp_path, monkeypatch):
    """`gmpas plot -j 8` renders in daemonic Pool workers, and a daemonic
    process may not have children -- it raises rather than running slowly."""
    import multiprocessing as mp

    from gmpas.series import Series, can_spawn

    assert can_spawn() is True                   # the main process may

    class Daemonic:
        daemon = True

    monkeypatch.setattr(mp, "current_process", lambda: Daemonic())
    assert can_spawn() is False
    decide = Series._worth_a_pool.__get__(_FakeSeries(warm=False), Series)
    assert decide(list(range(600)), 0.020, 8) is False


# ------------------------------------------------- the axis from filenames


def test_timestamps_are_read_from_filenames(tmp_path):
    """MPAS puts the valid time in the name, so no file need be opened."""
    from gmpas.series import label_of, parse_time

    cases = {
        "history.2012-02-25_12.00.00.nc": "2012-02-25 12:00",
        "history.2012-02-25_12.00.nc": "2012-02-25 12:00",     # no seconds
        "history.2012-02-25T12:30:45.nc": "2012-02-25 12:30:45",
        "diag.2019-09-01_00.00.00.nc": "2019-09-01 00:00",
    }
    for name, expected in cases.items():
        assert parse_time(Path(name)) is not None, name
        assert label_of(Path(name)) == expected


def test_a_name_without_a_time_falls_back_to_the_stem(tmp_path):
    from gmpas.series import label_of, parse_time

    assert parse_time(Path("output.nc")) is None
    assert label_of(Path("output.nc")) == "output"


def test_something_that_only_looks_like_a_stamp_is_rejected():
    """Don't build a time axis out of a coincidence."""
    from gmpas.series import parse_time

    assert parse_time(Path("run.2012-02-30_12.00.00.nc")) is None   # no Feb 30
    assert parse_time(Path("run.2012-02-25_25.00.00.nc")) is None   # hour 25


def test_files_are_ordered_chronologically_not_alphabetically():
    """Text order is only chronological by luck of MPAS's zero padding."""
    from gmpas.series import order

    names = [Path("run.2012-03-09_00.00.00.nc"),
             Path("b.2012-03-01_06.00.00.nc"),
             Path("a.2012-03-01_00.00.00.nc")]
    assert [p.name for p in order(names)] == [
        "a.2012-03-01_00.00.00.nc",
        "b.2012-03-01_06.00.00.nc",
        "run.2012-03-09_00.00.00.nc",
    ]


def test_undated_files_fall_back_to_name_order():
    from gmpas.series import order

    names = [Path("z.nc"), Path("a.2012-03-01_00.00.00.nc"), Path("m.nc")]
    assert [p.name for p in order(names)] == ["a.2012-03-01_00.00.00.nc",
                                             "m.nc", "z.nc"]


def test_a_series_exposes_its_times_without_reading_files(tmp_path):
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=3)
    s = Series(run, background_scan=True)
    try:
        assert s.dated
        assert [t.hour for t in s.times] == [0, 1, 2]
    finally:
        s.close()


# --------------------------------------------------- the values cache budget


def test_the_values_cache_is_bounded_by_bytes_not_entries(tmp_path):
    """The regression that killed a Derecho login node.

    The cache was capped at 64 *entries*, which is ~130 MB of small-mesh
    fields but ~20 GB of 41M-cell ones. Scrubbing a long series therefore
    grew without any bound that scaled with the mesh. The budget is in bytes
    now, so the same walk stays inside it whatever the field size.
    """
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=6, n_times=3)
    s = Series(run)
    try:
        s._values_budget = 200            # bytes: room for a couple of fields
        for step in range(len(s)):
            s.values("fld", step=step)
        assert s._values_bytes <= s._values_budget
        assert s._values_bytes == sum(v.nbytes for v in s._values.values())
    finally:
        s.close()


def test_a_field_larger_than_the_whole_budget_is_not_cached(tmp_path):
    """Caching it would evict everything and still be evicted next read."""
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=2, n_times=2)
    s = Series(run)
    try:
        s._values_budget = 1              # smaller than any real field
        got = s.values("fld", step=0)
        assert got is not None            # still returned to the caller
        assert not s._values                # but nothing retained
        assert s._values_bytes == 0
    finally:
        s.close()


def test_closing_a_series_releases_the_cached_fields(tmp_path):
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=2, n_times=2)
    s = Series(run)
    s.values("fld", step=0)
    assert s._values_bytes > 0
    s.close()
    assert s._values_bytes == 0
    assert not s._values


def test_the_values_budget_honours_its_environment_override(monkeypatch):
    from gmpas.series import VALUES_CACHE_BYTES, VALUES_CACHE_ENV, values_budget

    monkeypatch.setenv(VALUES_CACHE_ENV, "64")
    assert values_budget() == 64 * 1024 * 1024

    # an unparseable value must not take the viewer down on startup
    monkeypatch.setenv(VALUES_CACHE_ENV, "not-a-number")
    assert values_budget() == VALUES_CACHE_BYTES

    monkeypatch.delenv(VALUES_CACHE_ENV)
    assert values_budget() == VALUES_CACHE_BYTES


# --------------------------------------------- files that are not really data


def test_an_applestore_sidecar_is_not_mistaken_for_output(tmp_path):
    """`._history....nc` is a resource fork, and it sorted first.

    A run directory that has been through a Mac carries one of these beside
    every real file. They share the timestamp `order()` sorts on, and break
    the tie in their own favour, so the sidecar became `files[0]` -- the one
    file the constructor opens -- and the viewer died on it before serving
    anything.
    """
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=2)
    real = sorted(run.glob("history.*.nc"))
    for path in real:
        (path.parent / f"._{path.name}").write_bytes(b"Mac OS X\x00\x02" * 8)

    s = Series(run)
    try:
        assert [p.name for p in s.files] == [p.name for p in real]
    finally:
        s.close()


def test_an_explicitly_named_sidecar_is_still_honoured(tmp_path):
    """Filtering applies to globbing, not to a path somebody typed.

    Deciding that a named file was not meant is worse than any error opening
    it produces -- the user can see the name they gave.
    """
    from gmpas.series import expand

    run = _run_dir(tmp_path, n_files=1)
    sidecar = run / "._history.2012-02-25_00.00.00.nc"
    sidecar.write_bytes(b"Mac OS X\x00\x02")

    assert expand(sidecar) == [sidecar]


def test_an_unreadable_file_is_skipped_rather_than_fatal(tmp_path, capsys):
    """A half-written file is a normal state on HPC, not a corrupt run.

    A model still writing its newest history file, or a transfer still in
    flight, used to take the whole viewer down with a netCDF traceback
    instead of serving the files that were fine.
    """
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=3)
    truncated = sorted(run.glob("*.nc"))[0]
    truncated.write_bytes(b"CDF\x01 truncated")   # right suffix, no contents

    s = Series(run)
    try:
        assert truncated not in s.files
        assert len(s.files) == 2
    finally:
        s.close()

    err = capsys.readouterr().err
    assert truncated.name in err                  # never dropped in silence


def test_a_directory_of_nothing_readable_still_says_so(tmp_path):
    """Skipping the unreadable is not the same as pretending it worked."""
    import pytest

    from gmpas.series import Series

    run = tmp_path / "run"
    run.mkdir()
    for i in range(2):
        (run / f"history.2012-02-25_{i:02d}.00.00.nc").write_bytes(b"not netcdf")

    with pytest.raises(OSError, match="no readable file"):
        Series(run)


def test_every_series_shares_one_netcdf_lock(tmp_path):
    """The hazard is HDF5's, not any object's, so the lock cannot be per-object.

    Two Series in one process -- which is what a dashboard holds -- used to
    take different locks and enter the C library together. That does not
    corrupt a frame, it kills the process with SIGSEGV and no traceback.
    """
    from gmpas import netcdf
    from gmpas.series import Series

    run = _run_dir(tmp_path, n_files=2)
    a, b = Series(run), Series(run)
    try:
        assert a._lock is b._lock is netcdf.LOCK
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("dim, coord, is_time", [
    ("Time", None, True),
    ("time", None, True),
    ("valid_time", None, True),
    ("t", None, False),                     # a bare t, T or TIME is not guessed at
    ("T", None, False),
    ("TIME", None, False),
    ("record", None, False),
    ("t", {"units": "hours since 2000-01-01"}, True),           # evidence beats the name
    ("record", {"units": "days since 2000-01-01", "calendar": "noleap"}, True),
    ("lev", {"axis": "Z"}, False),
])
def test_both_viewers_agree_on_which_dimension_is_time(tmp_path, dim, coord, is_time):
    """The MPAS reader and --generic had two definitions; `t` was time in one
    and a level in the other, so one file read two ways."""
    from gmpas import data
    from gmpas_grid import viewer as generic

    coords = {} if coord is None else {dim: (dim, [0.0, 1.0, 2.0], coord)}
    ds = xr.Dataset({"v": ((dim, "x"), np.zeros((3, 2)))}, coords=coords)
    ds.to_netcdf(tmp_path / "f.nc")
    with xr.open_dataset(tmp_path / "f.nc") as ds:
        mpas = data.is_time_dim(ds["v"], dim)
        gen = generic._is_time(ds, dim)
    import netCDF4
    with netCDF4.Dataset(tmp_path / "f.nc") as nc:
        scan = generic._nc_is_time(nc, dim)
    assert (mpas, gen, scan) == (is_time,) * 3


@pytest.mark.parametrize("units, shown", [
    ("J kg^{-1}", "J kg⁻¹"),            # MPAS writes TeX exponents
    ("m^2 s^{-2}", "m² s⁻²"),
    ("m**-1", "m⁻¹"),
    ("kg m-2 s-1", "kg m⁻² s⁻¹"),       # CF run-on exponents
    ("K", "K"),
    ("percent", "percent"),
    ("days since 1900-01-01", "days since 1900-01-01"),
    ("YYYY-MM-DD_hh:mm:ss", "YYYY-MM-DD_hh:mm:ss"),
    ("1e-3", "1e-3"),
])
def test_units_read_as_units_on_a_label(units, shown):
    from gmpas.data import pretty_units

    assert pretty_units(units) == shown
    da = xr.DataArray(np.zeros(2), dims=("nCells",), name="x",
                      attrs={"units": units, "long_name": "x"})
    assert field_label(da) == f"x [{shown}]"
    assert da.attrs["units"] == units           # the attribute is left alone

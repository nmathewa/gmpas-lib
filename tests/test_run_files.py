"""Which files of a run directory are its time axis, and files whose times
repeat each other."""

from __future__ import annotations

from pathlib import Path

from gmpas.series import _data_files


def _names(names):
    return [p.name for p in _data_files(Path(n) for n in names)]


def test_the_mesh_beside_the_output_is_not_a_time_step():
    assert _names(["history.2020-01-28_00.00.00.nc", "x1.41943042.grid.nc"]) == \
        ["history.2020-01-28_00.00.00.nc"]
    assert _names(["diag.2012-02-25_00.00.00.nc", "x1.40962.static.nc",
                   "x1.40962.init.nc", "init.nc", "mesh.nc"]) == \
        ["diag.2012-02-25_00.00.00.nc"]


def test_a_directory_of_mesh_files_alone_is_kept():
    assert _names(["x1.40962.init.nc"]) == ["x1.40962.init.nc"]


def test_files_without_times_in_their_names_are_all_kept():
    assert _names(["era5_t.nc", "era5_u.nc", "grid.nc"]) == \
        ["era5_t.nc", "era5_u.nc", "grid.nc"]



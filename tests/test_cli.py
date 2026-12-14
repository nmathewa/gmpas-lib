"""The `gmpas` command: what it answers, what it draws, and how it fails.

A failure is a one-line `gmpas:` message with what to do next, never a
traceback, unless GMPAS_DEBUG asks for one.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from conftest import write_diag, write_mesh
from gmpas import naturalearth, timing
from gmpas.cli import build_parser, main


def test_bare_gmpas_shows_the_commands_examples_and_environment(capsys):
    """The bare command is a question, not a mistake."""
    assert main([]) == 0
    out = capsys.readouterr().out
    for want in ("usage: gmpas", "info", "plot", "view", "examples:",
                 "--all-steps", "GMPAS_CACHE_DIR"):
        assert want in out, f"bare `gmpas` does not mention {want!r}"


def test_version_is_reported_and_an_unknown_command_fails(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "gmpas" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main(["frobnicate"])
    assert exc.value.code != 0


def test_info_reports_the_mesh_and_a_missing_file_is_one_line(
        simple_mesh_file, tmp_path, capsys):
    assert main(["info", str(simple_mesh_file)]) == 0
    out = capsys.readouterr().out
    assert "cells     : 4" in out and "regional" in out

    assert main(["info", str(tmp_path / "absent.nc")]) == 1
    err = capsys.readouterr().err
    assert "gmpas:" in err and "Traceback" not in err


def test_a_directory_or_several_paths_read_as_one_series(tmp_path, capsys):
    """A directory means every .nc directly inside it, sorted; an unquoted
    glob arrives already expanded; and `plot` keeps paths and variable apart."""
    run = tmp_path / "run"
    run.mkdir()
    files = [str(write_mesh(run / f"history.2012-02-25_{h}.00.00.nc", [(0.0, 0.0)]))
             for h in ("00", "06", "12")]

    assert main(["info", str(run), "--limit", "0"]) == 0
    assert "3 steps across 3 files" in capsys.readouterr().out
    assert main(["info", *files[:2], "--limit", "0"]) == 0
    assert "2 steps across 2 files" in capsys.readouterr().out

    args = build_parser().parse_args(["plot", *files, "areaCell", "-o", "x.png"])
    assert args.path == files and args.var == "areaCell"


def test_plot_draws_with_each_of_the_viewers_own_palettes(tmp_path):
    """The page offers cmocean, Ferret and GrADS palettes; `gmpas plot`
    takes the same names."""
    path = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (5.0, 5.0)])
    for cmap in ("cmo.thermal", "ferret.rnb2", "grads.rainbow"):
        out = tmp_path / f"{cmap}.png"
        assert main(["plot", str(path), "areaCell", "--cmap", cmap, "-o", str(out),
                     "--cache-dir", str(tmp_path / "c")]) == 0, cmap
        assert out.read_bytes()[:4] == b"\x89PNG", cmap


def _seen_limits(monkeypatch):
    """Record the vmin/vmax each cell_field call is given, and draw nothing."""
    import matplotlib.pyplot as plt

    import gmpas.plot

    seen = []

    def fake(mesh, values, **kw):
        seen.append((kw.get("vmin"), kw.get("vmax")))
        return plt.figure(), None

    monkeypatch.setattr(gmpas.plot, "cell_field", fake)
    return seen


def test_a_fixed_colour_range_reaches_the_plot_and_every_step(
        tmp_path, simple_mesh_file, monkeypatch):
    """The point of --vmin/--vmax: every frame of a sequence on one scale."""
    one = write_diag(tmp_path / "one.nc", n_cells=4, n_edges=24, n_times=1)
    many = write_diag(tmp_path / "many.nc", n_cells=4, n_edges=24, n_times=3)
    seen = _seen_limits(monkeypatch)
    mesh = ["--mesh", str(simple_mesh_file)]

    assert main(["plot", str(one), "mslp", *mesh, "--vmin", "990", "--vmax", "1030",
                 "-o", str(tmp_path / "a.png")]) == 0
    assert main(["plot", str(one), "mslp", *mesh, "-o", str(tmp_path / "b.png")]) == 0
    assert main(["plot", str(many), "mslp", *mesh, "--all-steps", "-j", "1",
                 "--vmin", "-1", "--vmax", "1",
                 "-o", str(tmp_path / "f_{step:02d}.png")]) == 0
    assert seen == [(990.0, 1030.0), (None, None)] + [(-1.0, 1.0)] * 3


def test_plot_arguments_that_cannot_work_are_refused(tmp_path, simple_mesh_file, capsys):
    """--all-steps needs a {step} in the name (a format spec counts), and an
    empty or upside-down colour range draws nothing."""
    diag = write_diag(tmp_path / "diag.nc", n_cells=4, n_edges=24)

    assert main(["plot", str(diag), "mslp", "--all-steps", "-o", "out.png"]) == 1
    assert "{step}" in capsys.readouterr().err
    args = build_parser().parse_args(["plot", str(diag), "mslp", "--all-steps",
                                      "-o", "f_{step:04d}.png"])
    assert "{step" in args.out

    assert main(["plot", str(diag), "mslp", "--mesh", str(simple_mesh_file),
                 "--vmin", "5", "--vmax", "5", "-o", str(tmp_path / "x.png")]) == 1
    assert "--vmin" in capsys.readouterr().err
    assert not (tmp_path / "x.png").exists()


def test_a_missing_plot_dependency_names_the_fix(capsys, tmp_path, simple_mesh_file,
                                                 monkeypatch):
    diag = write_diag(tmp_path / "diag.nc", n_cells=4, n_edges=24)
    real_import = __import__

    def blocked(name, *args, **kwargs):
        if name == "matplotlib":
            raise ModuleNotFoundError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    assert main(["plot", str(diag), "mslp", "--mesh", str(simple_mesh_file),
                 "-o", str(tmp_path / "out.png")]) == 1
    err = capsys.readouterr().err
    assert "gmpas:" in err and "pip install --upgrade gmpas" in err


def _numpy_mix_error():
    """The shape the failure takes in the wild: matplotlib built for NumPy 1.x."""
    try:
        try:
            raise AttributeError("_ARRAY_API not found")
        except AttributeError as inner:
            raise ImportError("numpy.core.multiarray failed to import") from inner
    except ImportError as exc:
        return exc


def _raising(exc):
    def broken(args):
        raise exc
    return broken


def test_a_numpy_1_and_2_mix_is_one_message_not_a_traceback(monkeypatch, capsys):
    """#153: a pip --user copy beside system matplotlib died in a wall of
    tracebacks naming neither copy."""
    import gmpas.cli as cli

    monkeypatch.delenv("GMPAS_DEBUG", raising=False)
    monkeypatch.setattr(cli, "_info", _raising(_numpy_mix_error()))
    assert cli.main(["info", "x.nc"]) == 1
    err = capsys.readouterr().err
    assert "built for NumPy 1.x was loaded under NumPy 2.x" in err
    for name in ("python :", "gmpas  :", "numpy  :", "python -m pip install",
                 "PYTHONNOUSERSITE", "which -a gmpas", "GMPAS_DEBUG"):
        assert name in err, f"the message does not name {name!r}"
    assert "Traceback" not in err


def test_debug_and_unrelated_import_errors_keep_their_traceback(monkeypatch):
    """GMPAS_DEBUG=1 shows the real error; an import error that is not the
    NumPy mix is never dressed up as one."""
    import gmpas.cli as cli

    monkeypatch.setenv("GMPAS_DEBUG", "1")
    monkeypatch.setattr(cli, "_info", _raising(_numpy_mix_error()))
    with pytest.raises(ImportError, match="multiarray"):
        cli.main(["info", "x.nc"])

    monkeypatch.delenv("GMPAS_DEBUG")
    monkeypatch.setattr(cli, "_info", _raising(
        ImportError("cannot import name 'thing' from 'somewhere'")))
    with pytest.raises(ImportError, match="thing"):
        cli.main(["info", "x.nc"])


def test_a_command_in_a_fresh_process_and_a_closed_pipe(tmp_path):
    """A start-up crash once passed every in-process test; `gmpas info | head`
    must end quietly, not with a BrokenPipe traceback."""
    path = write_mesh(tmp_path / "mesh.nc", [(0.0, 0.0), (10.0, 0.0)])
    code = (f"import sys; from gmpas.cli import main; "
            f"sys.exit(main(['info', {str(path)!r}]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "cells     : 2" in out.stdout

    piped = subprocess.run(f"{sys.executable!s} -c \"{code}\" | head -c 1", shell=True,
                           capture_output=True, text=True, executable="/bin/bash")
    assert "Broken pipe" not in piped.stderr and "Traceback" not in piped.stderr, \
        piped.stderr


def test_a_coastline_not_on_disk_is_not_taken_to_be_there(tmp_path, monkeypatch):
    """cartopy's pre_downloaded_path names where a file would be, whether or
    not it is there; reading it as "there" made every scale look on disk."""
    import cartopy

    monkeypatch.setitem(cartopy.config, "pre_existing_data_dir", tmp_path / "none")
    monkeypatch.setitem(cartopy.config, "data_dir", tmp_path / "empty")
    assert naturalearth.on_disk("physical", "coastline", "10m") is False


def test_offline_a_plot_is_drawn_without_coastlines_and_says_so_once(
        tmp_path, monkeypatch, capsys):
    """An HPC node with no internet: the figure is drawn, the warning once."""
    monkeypatch.setattr(naturalearth, "on_disk", lambda *a: False)
    monkeypatch.setattr(naturalearth, "_fetch", lambda *a: "offline")
    monkeypatch.setattr(naturalearth, "_failed", {})
    monkeypatch.setattr(naturalearth, "_warned", False)
    assert naturalearth.pick("physical", "coastline", "10m") is None
    mesh = write_mesh(tmp_path / "m.nc", [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)])
    out = tmp_path / "m.png"
    assert main(["plot", str(mesh), "areaCell", "-o", str(out)]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"
    assert capsys.readouterr().err.count("not available here (offline)") == 1


def test_fetch_coastlines_says_what_it_got_and_fails_on_a_gap(monkeypatch, capsys):
    """Run once where there is internet, before an offline node needs them."""
    import io

    there = {("physical", "coastline", "110m")}
    monkeypatch.setattr(naturalearth, "on_disk", lambda c, n, s: (c, n, s) in there)
    monkeypatch.setattr(naturalearth, "_fetch",
                        lambda c, n, s, wait: "" if s != "10m" else "refused")
    said = io.StringIO()
    assert naturalearth.fetch_all(out=said) == len(naturalearth.LAYERS)
    for line in ("coastlines 110m: there already", "coastlines 50m: fetched",
                 "coastlines 10m: failed: refused"):
        assert line in said.getvalue(), f"no {line!r}"

    monkeypatch.setattr(naturalearth, "fetch_all", lambda: 2)
    assert main(["fetch-coastlines"]) == 1
    assert "2 layer(s) could not be fetched" in capsys.readouterr().err
    monkeypatch.setattr(naturalearth, "fetch_all", lambda: 0)
    assert main(["fetch-coastlines"]) == 0


def test_gmpas_timing_names_the_load_stages_on_stderr_or_in_a_file(
        tmp_path, capsys, monkeypatch):
    """These labels are how a slow run on a real mesh gets attributed; losing
    one should fail here. A -j 32 pool can send them to a file instead."""
    from gmpas.mesh import MpasMesh

    path = write_mesh(tmp_path / "mesh.nc", [(0.0, 0.0), (10.0, 0.0)])
    monkeypatch.setenv("GMPAS_TIMING", "1")
    timing.refresh()
    timing.reset()
    try:
        MpasMesh.load(path).tree()
        err = capsys.readouterr().err
        for label in ("mesh.signature", "mesh.build", "mesh.cache_load",
                      "mesh.tree_build"):
            assert label in err, f"lost the {label} timing point"

        log = tmp_path / "timing.log"
        monkeypatch.setenv("GMPAS_TIMING_FILE", str(log))
        timing.refresh()
        with timing.step("series.scan", files=3000):
            pass
        assert "series.scan" in log.read_text()
    finally:
        monkeypatch.delenv("GMPAS_TIMING")
        monkeypatch.delenv("GMPAS_TIMING_FILE", raising=False)
        timing.refresh()
        timing.reset()

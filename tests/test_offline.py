"""An HPC node with no internet: a plot is drawn without coastlines rather
than failing, and a layer not on disk is never taken to be there."""

from __future__ import annotations

from gmpas import naturalearth


def test_a_coastline_not_on_disk_is_not_taken_to_be_there(tmp_path, monkeypatch):
    """cartopy's pre_downloaded_path names where a file would be, whether or
    not it is there; reading it as "there" made every scale look on disk."""
    import cartopy

    monkeypatch.setitem(cartopy.config, "pre_existing_data_dir", tmp_path / "none")
    monkeypatch.setitem(cartopy.config, "data_dir", tmp_path / "empty")
    assert naturalearth.on_disk("physical", "coastline", "10m") is False


def test_offline_a_plot_is_drawn_without_coastlines_and_says_so_once(
        tmp_path, monkeypatch, capsys):
    from conftest import write_mesh
    from gmpas.cli import main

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

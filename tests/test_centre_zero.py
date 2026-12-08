"""Centring the fast map's colours on a value, and a heavier zero contour.

Anomalies, differences, w and u/v are read against 0: the colormap's middle
has to sit at 0, or the eye reads "warm" where the field is merely above the
frame's 2nd percentile. `center` is the layer option of the same name brought
to the fast map. Off by default, so nobody's frames change unasked.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from gmpas import colour as _colour
from gmpas import layers as L
from gmpas.viewer import Viewer

EXTENT = (-40, 60, 20, 70)


@pytest.fixture
def mpas(tmp_path):
    from conftest import write_mesh

    run = tmp_path / "run"
    run.mkdir()
    write_mesh(run / "history.2012-02-25_00.00.00.nc",
               [(0.0, 0.0), (10.0, 0.0), (5.0, 8.0), (-6.0, 4.0)])
    v = Viewer(run, nx=80, ny=60)
    yield v
    v.series.close()


def test_center_makes_the_mpas_range_symmetric(mpas):
    field = mpas.values("areaCell", 0, 0)
    mid = float(np.median(field))
    _, lo, hi = mpas.frame("areaCell", 0, 0, (-30, 40, -20, 30), "RdBu_r", None, None,
                           80, 60, colour=json.dumps({"center": mid}))
    assert lo + hi == pytest.approx(2 * mid)


def test_the_centring_rule_is_the_layers_rule():
    assert _colour.centred(-2.0, 6.0, {"center": 0}) == (-6.0, 6.0)
    assert _colour.centred(1.0, 3.0, {"center": 0}) == (-3.0, 3.0)
    assert _colour.centred(-2.0, 6.0, {"center": 1}) == (-4.0, 6.0)
    assert _colour.centred(-2.0, 6.0, {}) == (-2.0, 6.0)


# ---------------------------------------------------------------- contours


def _contour(field, **options):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        artist = ax.contour(field, levels=[-2, -1, 0, 1, 2], colors="k", linewidths=1.0)
        opts = {k: v["default"] for k, v in L.LAYER_KINDS["contour"]["options"].items()}
        opts.update(options)
        L._emphasise(artist, opts, False)
        return list(np.atleast_1d(artist.get_linewidth())), list(artist.levels)
    finally:
        plt.close(fig)


FIELD = np.add.outer(np.linspace(-3, 3, 20), np.zeros(20))


def test_the_zero_contour_is_drawn_heavy_when_asked():
    widths, levels = _contour(FIELD, zero_bold=True, highlight_linewidth=2.5)
    zero = levels.index(0)
    assert widths[zero] == 2.5
    assert all(w == 1.0 for i, w in enumerate(widths) if i != zero)


def test_the_zero_contour_is_ordinary_by_default():
    widths, _ = _contour(FIELD)
    assert all(w == 1.0 for w in widths)


def test_negative_contours_are_dashed_by_default():
    """Already so (negative_linestyles="dashed"); pinned here with the zero line,
    since together they are the Ferret/GrADS convention."""
    assert L.LAYER_KINDS["contour"]["options"]["negative_linestyles"]["default"] == "dashed"

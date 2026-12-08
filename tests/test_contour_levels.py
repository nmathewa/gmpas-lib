"""Contour levels by interval, and every Nth line emphasised (#90, #91)."""

from __future__ import annotations

import numpy as np
import pytest

from gmpas import layers as L

LAT = np.arange(60, 19.5, -2.0)
LON = np.arange(0, 60, 2.0)

SPATIAL = ["mslp"]
COUNTS = {"mslp": 1}


def _clean(kind, options):
    return L.clean({"layers": [{"kind": kind, "var": "mslp", "options": options}]},
                   SPATIAL, COUNTS)


# ------------------------------------------------- levels from an interval


def test_an_interval_puts_levels_on_the_reference_value():
    levels = L.interval_levels(979.0, 1021.0, 4.0, 1000.0)
    assert levels[:3] == [980.0, 984.0, 988.0]
    assert 1000.0 in levels and levels[-1] == 1020.0


def test_a_reference_outside_the_data_still_sets_where_the_levels_fall():
    assert L.interval_levels(11.0, 29.0, 5.0, 1000.0) == [15.0, 20.0, 25.0]


def test_the_range_ends_are_levels_when_they_land_on_one():
    assert L.interval_levels(980.0, 1000.0, 10.0, 1000.0) == [980.0, 990.0, 1000.0]


def test_min_and_max_level_bound_the_set():
    levels = L.interval_levels(979.0, 1021.0, 4.0, 1000.0, min_level=1000.0,
                               max_level=1012.0)
    assert levels == [1000.0, 1004.0, 1008.0, 1012.0]


@pytest.mark.parametrize("args, message", [
    (dict(lo=0.0, hi=1000.0, interval=0.5, reference=0.0), "the limit is 256"),
    (dict(lo=1.0, hi=9.0, interval=10.0, reference=100.5), "no level between"),
    (dict(lo=0.0, hi=100.0, interval=5.0, reference=0.0, min_level=90.0,
          max_level=95.0), None),
])
def test_an_impossible_interval_says_what_to_change(args, message):
    if message is None:
        assert L.interval_levels(**args) == [90.0, 95.0]
        return
    with pytest.raises(ValueError, match=message):
        L.interval_levels(**args)


# -------------------------------------------------------------- validation


@pytest.mark.parametrize("options, message", [
    ({"interval": 4, "levels": "980, 1000"}, "interval and levels"),
    ({"interval": 0}, "must be above zero"),
    ({"interval": 4, "min_level": 1010, "max_level": 1000}, "must be above min_level"),
    ({"min_level": 1000}, "applies to interval levels"),
    ({"max_level": 1000}, "applies to interval levels"),
])
def test_contradictory_level_options_are_refused_by_name(options, message):
    with pytest.raises(ValueError, match=message):
        _clean("contour", options)


def test_highlighting_is_a_line_option_only():
    with pytest.raises(ValueError, match="unknown option"):
        _clean("contourf", {"highlight_every": 5})


# ------------------------------------------------------------ highlighting


# ----------------------------------------------------------------- labels



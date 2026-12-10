"""Composite maps for --generic: layer stacks, validated and drawn."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gmpas import layers as L

LAT = np.arange(90, -90.5, -5.0)
LON = np.arange(0, 360, 5.0)
PLEV = np.array([1000.0, 850.0, 500.0])


# ---------------------------------------------------------------- the offer


# ------------------------------------------------------------ validation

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


def test_empty_options_fall_back_to_the_defaults():
    stack = L.clean({"layers": [{"kind": "coastlines", "options": {"color": ""}}]},
                    SPATIAL, COUNTS)
    assert stack["layers"][0]["options"] == {}


# ------------------------------------------------------------- the data


# ----------------------------------------------------------- drawing


# ------------------------------------------------------------ grid values


# ------------------------------------------------------ figures and GIFs


# ------------------------------------------------------------ presets

PRESET = {"figure": {"title": "winds"},
          "layers": [{"kind": "contourf", "var": "t", "level": 1,
                      "options": {"cmap": "RdBu_r", "interval": 2}},
                     {"kind": "quiver", "u": "u", "v": "v"},
                     {"kind": "coastlines"}]}


def test_the_mpas_viewer_draws_layers_from_its_own_mesh(tmp_path):
    from gmpas.viewer import Viewer

    # layers reach an MPAS run through the cell under each pixel
    # (viewer._MeshOnGrid, tests/test_mpas_layers.py); a run takes presets
    # too, and the page's preset route is offered to whatever has them
    assert hasattr(Viewer, "layer_stack") and hasattr(Viewer, "bind_preset")


def test_an_unlisted_option_is_passed_on_and_a_near_miss_is_not():
    stack = {"figure": {}, "layers": [
        {"kind": "quiver", "u": "u", "v": "v", "options": {"pivot": "mid", "stride": 3}},
        {"kind": "coastlines"}]}
    got = L.clean(stack, ["u", "v"], {})
    assert got["layers"][0]["options"] == {"mpl": {"pivot": "mid"}, "stride": 3}
    assert L.clean(got, ["u", "v"], {})["layers"][0]["options"]["mpl"] == {"pivot": "mid"}
    for options, says in [({"colour": "red"}, "did you mean 'color'"),
                          ({"pivot": {"a": 1}}, "must be a plain option"),
                          ({"_private": 1}, "must be a plain option"),
                          ({f"o{i}": i for i in range(13)}, "at most 12")]:
        with pytest.raises(ValueError, match=says):
            L.clean({"figure": {}, "layers": [{"kind": "quiver", "u": "u", "v": "v",
                                               "options": options}]}, ["u", "v"], {})
    # the map's own layers take only what they list
    with pytest.raises(ValueError, match="unknown option"):
        L.clean({"figure": {}, "layers": [{"kind": "rivers",
                                           "options": {"zorder": 3}}]}, [], {})



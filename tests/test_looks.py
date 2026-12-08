"""Layer colour options and the GrADS/Ferret looks (#92, #93, #94, #96, #112)."""

from __future__ import annotations

import numpy as np
import pytest

from gmpas import layers as L

LAT = np.arange(60, 19.5, -2.0)
LON = np.arange(0, 60, 2.0)

SPATIAL = ["t", "u", "v"]
COUNTS = {"t": 1, "u": 1, "v": 1}


# ------------------------------------------------------------- validation


@pytest.mark.parametrize("options, message", [
    ({"bands": 10, "norm": "log"}, "bands and norm=log"),
    ({"gamma": 0.5}, "gamma applies to norm=power"),
    ({"center": 260, "norm": "power"}, "center and norm=power"),
    ({"bands": 1}, "outside"),
    ({"cmap": "ferret.nonexistent"}, "not a known colormap"),
    ({"over_color": "not-a-colour"}, "not a colour"),
    ({"colorbar_format": "%s"}, "printf number format"),
])
def test_contradictory_or_bad_colour_options_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        L.clean({"layers": [{"kind": "pcolormesh", "var": "t", "options": options}]},
                SPATIAL, COUNTS)


def test_bands_and_missing_colour_are_pixel_layer_options_only():
    with pytest.raises(ValueError, match="unknown option"):
        L.clean({"layers": [{"kind": "contourf", "var": "t", "options": {"bands": 5}}]},
                SPATIAL, COUNTS)


@pytest.mark.parametrize("name", ["cmo.thermal", "ferret.rnb2", "grads.rainbow", "viridis"])
def test_every_palette_family_is_accepted(name):
    if name.startswith("cmo."):
        pytest.importorskip("cmocean")
    L.clean({"layers": [{"kind": "imshow", "var": "t", "options": {"cmap": name}}]},
            SPATIAL, COUNTS)


# --------------------------------------------------------------- colours


# ----------------------------------------------------------------- looks



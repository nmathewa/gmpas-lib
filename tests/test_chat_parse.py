"""Requests read by code, with no model (gmpas_chat.parse).

The reader answers only when every content word of a request is placed, and
hands the request on whenever two readings fit; these tests hold both halves:
what it reads, and what it must not guess at."""

from __future__ import annotations

import pytest

import gmpas_chat as chat
from gmpas_chat import parse

LEVELS = [1000.0, 925.0, 850.0, 700.0, 500.0, 250.0]
TIMES = ["2012-02-13 00:00", "2012-02-13 06:00", "2012-02-13 12:00", "2012-02-13 18:00",
         "2012-02-14 00:00", "2012-02-14 06:00"]


def _var(name, label, units="K", levels=None, dim="pressure_level", level_units="hPa"):
    v = {"name": name, "label": f"{label} [{units}]", "units": units, "spatial": True,
         "levels": len(levels) if levels else 1,
         "kinds": ["map", "contour", "hist", "series", "hovmoller", "layers"]}
    if levels:
        v.update(level_values=levels, level_units=level_units, dim=dim)
    return v


#: ERA5-like: surface fields, fields on pressure levels, a field per level.
META = {
    "file": "era5.nc", "steps": len(TIMES), "labels": TIMES,
    "home": [140.0, 155.0, -10.0, 5.0],
    "cmaps": ["viridis", "RdBu_r", "cmo.thermal", "cmo.rain", "cmo.ice"],
    "projections": ["auto", "Mercator", "Robinson", "NorthPolarStereo"],
    "colour_options": {"reverse": {}, "norm": {}, "levels": {}},
    "variables": [
        _var("t2m", "2 metre temperature"),
        _var("d2m", "2 metre dewpoint temperature"),
        _var("skt", "Skin temperature"),
        _var("msl", "Mean sea level pressure", "Pa"),
        _var("tp", "Total precipitation", "m"),
        _var("blh", "Boundary layer height", "m"),
        _var("u10", "10 metre U wind component", "m s**-1"),
        _var("v10", "10 metre V wind component", "m s**-1"),
        _var("t", "Temperature", levels=LEVELS),
        _var("u", "U component of wind", "m s**-1", levels=LEVELS),
        _var("v", "V component of wind", "m s**-1", levels=LEVELS),
        _var("relhum_700hPa", "Relative humidity at 700 hPa", "%"),
    ],
}
VIEW = "var = t2m\ntime = 1\nlevel = 0\nregion = 140, 155, -10, 5\n"


def script(text, meta=META, current=VIEW):
    return parse.read(text, meta, current)["script"]


# ------------------------------------------------------------------- fields

@pytest.mark.parametrize("text, var", [
    ("sea level pressure", "msl"),            # the words of a label
    ("dew point", "d2m"),                     # spelt apart
    ("prcipitation", "tp"),                   # a typo
    ("PBL height", "blh"),                    # a short form
    ("boundary layer depth", "blh"),          # a word that means the same
    ("rain", "tp"),
    ("skt", "skt"),                           # the file's own name
])
def test_a_field_is_read_from_its_name_or_label(text, var):
    assert script(text) == f"var = {var}\n"


def test_words_that_two_labels_hold_are_handed_on():
    # 2 metre temperature, 2 metre dewpoint temperature, 10 metre winds
    got = parse.read("2 metre", META, VIEW)
    assert got["script"] is None and got["leftover"] == ["2", "metre"]
    # unless one label is those words exactly: Temperature, not Skin temperature
    assert script("temperature") == "var = t\n"


def test_a_part_of_a_whole_is_taken_only_when_named():
    mpas = {**META, "variables": [
        _var("rainnc", "Accumulated grid scale precipitation", "mm"),
        _var("rainc", "Accumulated convective precipitation", "mm")]}
    assert script("total precipitation", mpas) is None
    assert script("grid scale precipitation", mpas) == "var = rainnc\n"


def test_a_word_left_over_hands_the_request_on():
    got = parse.read("sst trend around Japan", META, VIEW)
    assert got["script"] is None
    assert "trend" in got["leftover"]


# ------------------------------------------------------------------- levels

def test_a_level_is_picked_by_its_value():
    assert script("temperature at 850 hPa") == "var = t.sel(pressure_level=850)\nlevel =\n"


def test_a_bare_number_is_a_level_only_when_the_file_has_it():
    assert script("temperature at 500") == "var = t.sel(pressure_level=500)\nlevel =\n"
    assert script("temperature at 600") is None      # not a level, nor anything else


def test_a_level_in_pa_is_picked_in_the_file_s_own_unit():
    pa = {**META, "variables": [_var("ta", "Air Temperature", levels=[85000.0, 50000.0],
                                     dim="plev", level_units="Pa")]}
    assert script("temperature at 850 hPa", pa) == "var = ta.sel(plev=85000)\nlevel =\n"


def test_a_level_that_is_not_one_of_the_file_s_is_handed_on():
    assert parse.read("temperature at 300 hPa", META, VIEW)["script"] is None


def test_a_field_written_per_level_is_found_by_its_number():
    assert script("relative humidity at 700 hPa") == "var = relhum_700hPa\n"


def test_a_level_alone_applies_to_the_field_on_screen():
    view = "var = t\ntime = 0\nlevel = 0\n"
    assert script("now 250 hPa", current=view) == \
        "var = t.sel(pressure_level=250)\nlevel =\n"
    assert script("now 250 hPa") is None              # t2m has no levels


def test_wind_speed_is_the_two_components_of_one_wind():
    assert script("10 m wind speed") == "var = hypot(u10, v10)\n"
    assert script("wind speed at 250 hPa") == (
        "var = hypot(u.sel(pressure_level=250), v.sel(pressure_level=250))\nlevel =\n")


# --------------------------------------------------------- places and looks

def test_a_place_is_a_view_of_its_region():
    assert script("skt over Japan") == 'var = skt\nview(region="japan")\n'


def test_a_palette_by_its_short_name_only_beside_a_palette_word():
    assert script("thermal palette") == "cmap = cmo.thermal\n"
    assert script("rain") == "var = tp\n"             # not cmo.rain
    assert script("sea ice") is None                  # not cmo.ice, and no such field


def test_colour_range_options_and_projection():
    assert script("colour range 295 to 305 K") == "vmin = 295\nvmax = 305\n"
    assert script("reverse the colours") == "reverse = true\n"
    assert script("skin temperature, red to blue, Mercator") == (
        "var = skt\nproj = Mercator\ncmap = RdBu_r\n")


# -------------------------------------------------------------------- times

@pytest.mark.parametrize("text, step", [
    ("18:00", "3"), ("06 UTC on 14 February", "5"), ("noon", "2"),
    ("midnight on the 14th", "4"), ("the first time step", "0"), ("the last hour", "-1"),
    ("six hours later", "2"), ("next hour", None), ("go back one step", "0"),
])
def test_a_time_is_a_label_an_end_or_a_step_from_the_one_on_screen(text, step):
    want = f"time = {step}\n" if step is not None else None
    assert script(text) == want                       # "next hour" is no step here


def test_a_time_that_names_two_steps_is_handed_on():
    assert script("06 UTC") is None                   # the 13th and the 14th


def test_a_past_view_needs_the_history():
    assert script("undo that") is None
    assert script("go back to the first map") is None


# ------------------------------------------------------- inside chat.ask

def _refuse_post(cfg, messages):
    raise AssertionError("no model should be asked")


def test_a_request_read_whole_is_answered_with_no_model(monkeypatch, tmp_path):
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(tmp_path / "absent.conf"))
    record = {}
    got = chat.ask("temperature at 850 hPa", META, VIEW, post=_refuse_post, record=record)
    assert got["parsed"] and got["direct"]
    assert got["state"] == {"var": "t", "level": 2}
    assert record["parsed"] is True
    assert 'ds["t"]' in got["ran"] and ".sel(pressure_level=850)" in got["ran"]


def test_with_no_model_a_request_not_read_says_what_was_not_placed(monkeypatch,
                                                                  tmp_path):
    monkeypatch.setenv("GMPAS_CHAT_CONFIG", str(tmp_path / "absent.conf"))
    with pytest.raises(chat.ChatError, match="no model is configured") as err:
        chat.ask("temperature trend", META, VIEW)
    assert "trend" in str(err.value) and err.value.kind == "said"


def test_a_request_not_read_whole_goes_to_the_model():
    seen = []

    def post(cfg, messages):
        seen.append(messages)
        return "var = skt"
    cfg = {"url": "http://nowhere", "model": "stand-in", "timeout": 5.0, "log": "off"}
    got = chat.ask("skin temperature, but warmer looking", META, VIEW, cfg=cfg, post=post)
    assert seen and not got.get("parsed")


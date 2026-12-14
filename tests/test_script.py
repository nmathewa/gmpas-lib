"""The script language, the derive grammar under it, and the transcript.

A script is text someone typed -- or something else wrote -- read into
settings for the map (gmpas/script.py); the expressions in it go through the
fixed grammar of gmpas/derive.py and are never run as Python (#141). What it
refuses matters as much as what it reads, so each refusal is checked for
naming what the file does have. The numbers are checked against numpy and
xarray: a reduction to atol=1e-12, the transcript to rtol=1e-12.
"""

from __future__ import annotations

import builtins
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from conftest import write_mesh
from gmpas import derive, places, script, transcript

META = {
    "variables": [{"name": "t2m", "levels": 1}, {"name": "u", "levels": 4},
                  {"name": "v", "levels": 4}],
    "steps": 3,
    "labels": ["2012-01-01 00:00", "2012-01-01 06:00", "2012-01-01 12:00"],
    "cmaps": ["viridis", "RdBu_r"],
    "projections": ["auto", "Orthographic", "Mercator"],
    "colour_options": {"levels": {}},
}
KINDS = {**META,
         "kind_labels": {k: k for k in ("map", "contourf", "contour", "hist", "series",
                                        "layers")},
         "layer_schema": {"kinds": {}},
         "variables": [{**v, "spatial": True,
                        "kinds": ["map", "contourf", "contour", "hist", "series",
                                  "layers"]}
                       for v in META["variables"]]}
LEVELS = {**META, "variables": [
    {"name": "t", "levels": 3, "level_values": [1000.0, 850.0, 500.0],
     "level_units": "hPa", "spatial": True, "kinds": ["map", "layers"]},
    {"name": "u", "levels": 3, "level_values": [1000.0, 850.0, 500.0],
     "spatial": True, "kinds": ["map", "layers"]},
    {"name": "t2m", "levels": 1, "spatial": True, "kinds": ["map", "layers"]}],
    "layer_schema": {"kinds": {}}, "kind_labels": {"map": "map", "layers": "layers"}}
MONTHLY = {**META, "time_statistics": True, "steps": 36,
           "labels": [f"{y}-{m:02d}-01 00:00" for y in (2011, 2012, 2013)
                      for m in range(1, 13)]}


def _refusals(call, cases, exc=script.ScriptError):
    """Every case is refused with a message matching its pattern; the
    failures are listed one per row, so a table says which row broke."""
    wrong = []
    for text, says in cases:
        try:
            call(text)
        except exc as err:
            said = err.args[0] if err.args else str(err)
            if not re.search(says, str(said)):
                wrong.append(f"{text!r}: said {said!r}, wanted /{says}/")
        else:
            wrong.append(f"{text!r}: was accepted, wanted /{says}/")
    assert not wrong, "\n".join(wrong)


# ------------------------------------------------------------- the two forms

def test_the_line_form_reads_as_plain_settings():
    """`key = value` lines, comments of both kinds, and an empty value clears."""
    got = script.parse("""
        # a comment
        ! and a Ferret one
        var    = qv
        time   = -1
        level  = 2
        cmap   = RdBu_r   # after a value too
        vmin   = -5
        vmax   = 5e0
        levels = (-inf)(-25,0,5)(0,25,1)(inf)
        reverse = true
        proj   = Mercator
        region = 90, 150, -15, 15
    """)
    assert got == {"var": "qv", "time": -1, "level": 2, "cmap": "RdBu_r",
                   "vmin": -5.0, "vmax": 5.0, "proj": "Mercator",
                   "region": [90.0, 150.0, -15.0, 15.0],
                   "colour": {"levels": "(-inf)(-25,0,5)(0,25,1)(inf)",
                              "reverse": True}}
    cleared = script.parse("vmin =\nlevels =\nproj =\n")
    assert cleared == {"vmin": None, "proj": None, "colour": {"levels": None}}
    assert script.resolve(cleared, META)["proj"] == ""


def test_the_python_form_is_the_same_settings_as_the_line_form():
    """xarray-style calls and the line form come out as one state."""
    python = script.parse(
        "# 850 hPa wind speed\n"
        "spd = hypot(u, v)\n"
        'view(region=(90, 150, -15, 15), proj="Mercator")\n'
        'shade(spd.isel(time=2, level=3), cmap="viridis", vmin=0, vmax=20.5,\n'
        '      levels="(0,20,2)(inf)", reverse=True)\n')
    lines = script.parse("var = hypot(u, v)\ntime = 2\nlevel = 3\ncmap = viridis\n"
                         "vmin = 0\nvmax = 20.5\nlevels = (0,20,2)(inf)\nreverse = true\n"
                         "proj = Mercator\nregion = 90, 150, -15, 15\n")
    assert python == {**lines, "kind": "map"}
    # an expression alone is shown, as xarray shows it
    assert script.parse("t2m - 273.15") == {"var": "t2m - 273.15"}
    assert script.parse("u.isel(time=1, level=2)") == {"var": "u", "time": 1, "level": 2}


def test_a_state_written_back_reads_the_same():
    """format() then parse() is a round trip: `from view` on the page."""
    state = script.parse("var = hypot(u, qv)\ntime = 2\nvmin = -2.5\nvmax = 40\n"
                         "proj = Orthographic\nplon = 120.25\nplat = -10\n"
                         "box = -1000000, 1000000, -500000.5, 500000\n"
                         "levels = (,,2.5)\nreverse = true\nextend = both\n")
    assert script.parse(script.format(state)) == state
    keys = script.keys()
    assert set(script.KEYS) <= set(keys) and all(keys.values())


# ------------------------------------------------------------------- picks

def test_a_step_and_a_level_are_picked_by_number_label_or_value():
    """isel by number, sel by time label, sel by level value; a pressure in
    either unit; the nearest level is the one xarray's method="nearest" takes."""
    assert script.parse("shade(t2m.isel(time=-1))")["time"] == -1
    assert script.resolve(script.parse('shade(t2m.sel(time="2012-01-01 06:00"))'),
                          META)["time"] == 1
    assert script.read('time = "2012-01-01 06:00"', LEVELS)[1]["time"] == 1
    assert script.resolve(script.parse("shade(t.sel(level=850))"), LEVELS)["level"] == 1
    assert script.read("var = t\nlevel = 500 mb", LEVELS)[1]["level"] == 2
    near = script.read("var = t\nlevel = 860 hPa", LEVELS)[1]
    assert near["level"] == 1 and "nearest, 850 hPa" in near["notes"][0]
    pa = {"steps": 1, "labels": ["x"], "variables": [
        {"name": "t", "levels": 3, "level_values": [100000, 85000, 70000],
         "level_units": "Pa"}]}
    assert script.resolve(script.parse("var = t\nlevel = 850 hPa"), pa)["level"] == 1
    for values in ([1000.0, 850.0, 500.0], [500.0, 850.0, 1000.0]):
        meta = {**LEVELS, "variables": [{**LEVELS["variables"][0],
                                         "level_values": values}]}
        da = xr.DataArray(np.arange(3), dims="p", coords={"p": values})
        for want in (925.0, 600.0, 675.0, 990.0):
            got = script.read(f"var = t.sel(level={want:g})", meta)[1]["level"]
            assert values[got] == float(da.sel(p=want, method="nearest").p), \
                (values, want)


def test_the_files_own_axis_names_pick_as_in_xarray():
    """ERA5 writes valid_time and pressure_level; those names pick too (#123)."""
    meta = {**LEVELS, "time_dim": "valid_time",
            "variables": [{**v, "dim": "pressure_level"} if v.get("level_values") else v
                          for v in LEVELS["variables"]]}
    got = script.read("var = t.sel(pressure_level=500).isel(valid_time=1)", meta)[1]
    assert (got["var"], got["level"], got["time"]) == ("t", 2, 1)
    assert script.read("var = t.sel(pressure_level=500)", meta)[0] == \
        "var = t.sel(pressure_level=500)"


def test_a_place_is_picked_by_name_or_by_lat_lon():
    """The gazetteer, names found in a request, a box moved into the file's
    longitudes, and `.sel(lat=, lon=)` as the point read."""
    (box, label), = places.lookup("United States")
    assert label == "United States of America (country)" and box[0] < -120
    assert [n for n, _ in places.find("rain over Turkey")] == ["turkey"]
    assert places.find("a turkey sandwich") == []
    assert places.find("zoom to new britain")[0][0] == "new britain"
    home360 = {"variables": [{"name": "tas", "levels": 1}], "steps": 1, "labels": ["x"],
               "cmaps": ["viridis"], "projections": ["auto"],
               "colour_options": {"levels": {}}, "home": [1.25, 358.75, -88.75, 88.75]}
    for text in ('view(region="United States")', "region = United States"):
        assert script.read(text, home360)[1]["region"] == [235.3, 293.0, 25.1, 49.4]
    assert script.read("region = -100, -80, 20, 30", home360)[1]["region"] == \
        [260.0, 280.0, 20.0, 30.0]
    got = script.read('t2m.sel(lat=-6.25, lon=147.5, method="nearest")', LEVELS)[1]
    assert got == {"var": "t2m", "point": [147.5, -6.25], "panel": "mark"}


# ---------------------------------------------------------------- refusals

def test_what_does_not_parse_says_which_line_and_why():
    """Each refusal names its line and, where there is one, the right word."""
    _refusals(script.parse, [
        ("var qv", "line 1: expected key = value"),
        ("var = qv\nspeed = 3", "line 2: unknown key 'speed'"),
        ("cmapp = viridis", "unknown key 'cmapp'"),
        ("vmin = nan", "line 1: vmin must be finite"),
        ("level = 1.5", "line 1: level takes a whole number"),
        ("region = 150, 90, -15, 15", "line 1: region: the first of each pair"),
        ("cmap = a\ncmap = b", "line 2: cmap is already set on line 1"),
        ("levels = 10\nnorm = log", "levels and norm=log cannot be combined"),
        ("shade(t2m, cmpa='viridis')", "has no cmpa; did you mean cmap"),
        ("veiw(proj='Mercator')", r"veiw\(\) is not understood; did you mean view"),
        ("shade(t2m.isel(step=1))", "takes time and level, not step"),
        ("shade(u.isel(time=1) - v.isel(time=2))", "picked at one time, not 1 and 2"),
        ("spd = hypot(u, v)\nshade(t2m)", "line 1: spd is set and never used"),
        ("shade(t2m)\nx = = 3", "line 2: invalid syntax"),
        ("t2m.max()\nu.min()", "line 2: one question to a script"),
        ("mark(lon=1, lat=95)", "latitudes run from -90 to 90"),
        ("level = high", "a pressure such as 500 hPa"),
        ("shade(" + "+".join(["t"] * 1500) + ")", "nested too deeply"),
        ("#" * (script.MAX_TEXT + 1), "too long"),
        # reductions over time
        ("shade(t2m.sel(month=12))", "picks several time steps.*reduce them"),
        ("shade(t2m.mean())", "reduces over time and says so"),
        ("shade(t2m.sel(month=13).mean('time'))", "takes 1 to 12"),
        ("shade(t2m.sel(season='winter').mean('time'))", "DJF, MAM, JJA or SON"),
        ("shade(t2m.sel(hour=24).mean('time'))", "takes 0 to 23"),
        ("shade(t2m.mean('time').mean('time'))", "reduced over time once"),
    ])


def test_what_the_file_does_not_have_is_refused_naming_what_it_has():
    """Checked against the file: the message names the valid values."""
    _refusals(lambda text: script.resolve(script.parse(text), META), [
        ("var = nope", "var: "),
        ("shade(tm2)", "'tm2' is not a variable.*did you mean t2m"),
        ("var =", "var cannot be cleared"),
        ("time = 3", "time: step 3 is outside this run's 3 step"),
        ("time = noon", "time: no step is labelled"),
        ("shade(u.isel(level=9))", "level: 9 is outside u's 4 level"),
        ("cmap = jetty", "cmap: 'jetty' is not one of"),
        ("shade(t2m, cmap='viridsi')", "did you mean viridis"),
        ("proj = Robinson", "proj: 'Robinson' is not one of lonlat, auto"),
    ])
    _refusals(lambda text: script.read(text, LEVELS), [
        ("var = t.sel(level=1100)", "1100 is outside t's levels: 1000, 850, 500 hPa"),
        ("var = t2m.sel(level=850)", "t2m lists no level values"),
        ("var = u\nlevel = 500 mb", "no units"),
        ("var = t.sel(level=85000)", r"in hPa: 85000 Pa is t.sel\(level=850\)"),
        ("var = t - t.sel(level=850)", "mixed"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text), MONTHLY), [
        ("shade(t2m.sel(year=1999).mean('time'))", "no time step matches"),
        ('shade(t2m.sel(time="2012"))', "'2012' is 12 steps.*reduce them"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text), KINDS), [
        ("profile(u, lon=1, lat=2)", "kind: u has no 'profile' plot"),
        ("contourf(t2m)\nvectors(u, w)", r"layers: layer 2 \(quiver\): v='w' is not"),
        ("contourf(t2m)\nrivers(colour='blue')", r"layer 2 \(rivers\): unknown option"),
    ])
    with pytest.raises(script.ScriptError, match="not a place gmpas knows"):
        script.read('view(region="atlantis")', LEVELS)


def test_python_is_read_never_run(monkeypatch):
    """Code that is not the script is refused, and nothing reaches eval or
    exec on the way: the script and derive both parse, never run (#141)."""
    def tripwire(*_a, **_k):
        raise AssertionError("eval/exec was called")
    monkeypatch.setattr(builtins, "eval", tripwire)
    monkeypatch.setattr(builtins, "exec", tripwire)
    _refusals(script.parse, [(text, ".") for text in (
        "import os",
        "shade(__import__('os').system('true'))",
        "shade(t2m.__class__)",
        "x = open('/etc/passwd').read()\nshade(x)",
        "shade(lambda: 1)",
        "shade(t2m); exec('1')",
        "shade(u ** 2)",
    )])
    _refusals(lambda e: derive.parse(e, ["q", "t2m"]), [
        ("__import__('os')", "not a recognised derived expression"),
        ("q ** 2", "not a recognised derived expression"),
        ("1 + 2", "names no variable"),
    ], exc=KeyError)
    started = time.perf_counter()
    with pytest.raises(KeyError, match="at most"):
        derive.parse("1" * 20000 + "." + "1" * 20000 + "x", ["t"])
    assert time.perf_counter() - started < 0.1
    assert script.parse("shade(hypot(u, v) - 1)")["var"] == "hypot(u, v) - 1"


# ----------------------------------------------------------- the grammar

def test_each_derived_form_reads_to_its_plan():
    """The derive box's forms; a typed name matches the file case-blind."""
    names = ["q", "t2m", "u", "v", "2m_temp"]
    for expr, plan in [
            ("Q*1000", ("binary", "*", "q", 1000.0)),
            ("1000 * q", ("binary", "*", 1000.0, "q")),
            ("q-1e-3", ("binary", "-", "q", 1e-3)),
            ("u - v", ("binary", "-", "u", "v")),
            ("2m_temp / 2", ("binary", "/", "2m_temp", 2.0)),
            ("hypot(U, v)", ("hypot", "u", "v")),
            ("diff(Q)", ("diff", "q"))]:
        assert derive.parse(expr, names) == plan, expr
    assert derive.parse("Q", ["q", "Q"]) == ("field", "Q")
    field = np.array([1.0, np.nan, 3.0], dtype="f4")
    out = derive.evaluate(derive.parse("q * 2", names), 0, lambda name, step: field)
    np.testing.assert_array_equal(out, [2.0, np.nan, 6.0])
    assert out.dtype == field.dtype


def test_layers_questions_and_marks_are_read():
    """Calls that draw name the plot; several make a figure of layers; a
    question (max/argmin) changes nothing shown; mark() puts it on the map."""
    got = script.parse(
        'contourf(t2m.isel(time=1), cmap="RdBu_r", levels=[270, 280, 290])\n'
        'contour(u.isel(time=1, level=2), colors="black")\n'
        'vectors(u.isel(time=1, level=3), v.isel(time=1, level=3), stride=4)\n')
    assert (got["kind"], got["var"], got["time"]) == ("layers", "t2m", 1)
    assert [x["kind"] for x in got["layers"]["layers"]] == \
        ["contourf", "contour", "quiver", "coastlines", "gridlines"]
    assert script.resolve(got, KINDS)["kind"] == "layers"
    assert script.parse("hist(u.isel(level=1))") == {"var": "u", "level": 1, "kind": "hist"}
    assert script.parse("u.isel(time=1, level=2).argmin()") == \
        {"ask": {"what": "min", "var": "u", "time": 1, "level": 2}}
    assert script.parse("mark(t2m.isel(time=1).max())")["ask"]["mark"] is True
    assert script.parse("var.max()", shown="t2m")["ask"] == {"what": "max", "var": "t2m"}



def test_a_figure_resolves_its_levels_panels_and_questions_against_the_file():
    """What `resolve` makes of a script on one file: a level by value in a
    layer and in a question, a lone contourf becoming a one-layer figure
    where that is the page's only way, a series or profile read in the point
    panel, and a question spelled as the file spells its field."""
    got = script.resolve(script.parse(
        "contourf(t.sel(level=850))\ncontour(u.sel(level=500))"), LEVELS)
    assert [x["level"] for x in got["layers"]["layers"][:2]] == [1, 2]
    got = script.resolve(script.parse("shade((t - u).sel(level=500).isel(time=1))"),
                         LEVELS)
    assert (got["var"], got["level"], got["time"]) == ("t - u", 2, 1)
    assert script.resolve(script.parse("t.sel(level=1000).max()"),
                          LEVELS)["ask"]["level"] == 0
    assert script.resolve(script.parse("T2M.sel(time='2012-01-01 06:00').max()"),
                          META)["ask"] == {"what": "max", "var": "t2m", "time": 1}

    only_layers = {**KINDS, "variables": [{**v, "kinds": ["map", "layers"]}
                                          for v in KINDS["variables"]]}
    got = script.resolve(script.parse('contourf(u.isel(level=2), cmap="RdBu_r")'),
                         only_layers)
    first = got["layers"]["layers"][0]
    assert (got["kind"], first["kind"], first["var"], first["level"]) == \
        ("layers", "contourf", "u", 2)
    assert first["options"] == {"cmap": "RdBu_r"}

    panel = {**only_layers, "point_panel": True}
    got = script.resolve(script.parse("series(t2m, lon=147.4, lat=-2)"), panel)
    assert (got["kind"], got["panel"], got["point"]) == ("map", "series", [147.4, -2.0])
    got = script.resolve(script.parse("profile(u.isel(time=1), lon=10, lat=5)"), panel)
    assert (got["kind"], got["panel"], got["time"]) == ("map", "profile", 1)


def test_a_plot_the_file_or_page_cannot_draw_is_refused_by_name():
    """resolve's refusals: each says which plot, field or level, and why."""
    one_step = {**KINDS, "steps": 1, "labels": KINDS["labels"][:1]}
    panel = {**KINDS, "point_panel": True,
             "variables": [{**v, "kinds": ["map", "layers"]} for v in KINDS["variables"]]}
    _refusals(lambda text: script.resolve(script.parse(text), one_step), [
        ("series(t2m, lon=147, lat=-2)", "series: this file has one time step"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text), KINDS), [
        ("profile(t2m, lon=147, lat=-2)", "profile: t2m has one level"),
        ("contourf(t2m)\nview(proj='Mercator')", "is drawn on the lonlat map"),
        ("contourf(t2m)\ncontour(u.isel(level=7))", "layers: .*level 7 is out of range"),
        ("rivers()", "a figure draws a field, and this one names none"),
        ("contourf(t2m)\nfigure(projection='Peters')", "figure: projection='Peters'"),
        ("u.isel(level=9).max()", "level: 9 is outside u's level"),
        ("t2m.isel(time=7).max()", "time: step 7 is outside"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text), panel), [
        ("series(t2m)", "series: say where"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text),
                                          {**KINDS, "layer_schema": None}), [
        ("contourf(t2m)\nvectors(u, v)", "one field at a time"),
    ])
    _refusals(lambda text: script.resolve(script.parse(text), LEVELS), [
        ("shade(t.sel(level=1100))",
         "level: 1100 is outside t's levels: 1000, 850, 500 hPa"),
        ("vectors(u.sel(level=850), u.sel(level=500))\nshade(t)",
         "u and v are drawn at one level"),
    ])


def test_a_figure_the_script_cannot_build_is_refused_on_its_line():
    """The layer calls' own refusals, said as the script is read."""
    _refusals(script.parse, [
        ("contourf(t2m)\nhist(u)", r"hist\(\) is a plot of its own"),
        ("vectors(u)", r"vectors\(\) takes u and v"),
        ("vectors(u.isel(level=1), v.isel(level=2))", "u and v are drawn at one level"),
        ("contourf(t2m.isel(time=0))\ncontour(u.isel(time=1))", "one time step"),
        ("contourf(t2m)\nrivers('blue')", r"rivers\(\) takes options by name"),
        ("section(t2m)", r"section\(\) is not in the script yet"),
        ("series(t2m, lon=147)", "takes both lon and lat"),
        ("t2m.mean()", r"\.mean\(\) is not in the script yet"),
        ("var = t2m\nvar = u\nshade(t2m)", "line 2: var is already set on line 1"),
        ("view(region=(1, 2, 3, 4))\nview(region=(1, 2, 3, 5))\nshade(u)",
         "region is already set"),
        ("view = 3\nshade(t2m)", "view is a word of the script"),
        ("view(center=3)", r"view\(\) has no center"),
    ])
    # a call that draws wins over a line saying the same another way
    got = script.parse('var = t2m\ntime = 0\nshade(u.isel(time=2), cmap="RdBu_r")\n')
    assert (got["var"], got["time"], got["cmap"]) == ("u", 2, "RdBu_r")

def test_a_reduction_over_time_has_one_spelling():
    """Season, months, date slices, anomalies: each spelt one way however typed."""
    got = script.resolve(script.parse('shade(t2m.sel(season="djf").mean("time"))'),
                         MONTHLY)
    assert got == {"var": "t2m.sel(season='DJF').mean('time')", "kind": "map"}
    for text, var in [
            ('shade(t2m.sel(month=[6, 7, 8]).max(dim="time"))',
             "t2m.sel(month=[6, 7, 8]).max('time')"),
            ('shade(t2m.sel(time=slice("2012-12", "2013-02")).min("time"))',
             "t2m.sel(time=slice('2012-12', '2013-02')).min('time')"),
            ('clim = t2m.sel(month=12).mean("time")\nshade(t2m - clim)',
             "t2m - t2m.sel(month=12).mean('time')"),
            ('var = t2m.sel(month=12).mean("time")-273.15',
             "t2m.sel(month=12).mean('time') - 273.15")]:
        assert script.resolve(script.parse(text), MONTHLY)["var"] == var, text
    derived = script.resolve(script.parse('shade((t2m - u).mean("time"))'),
                             {**MONTHLY, "reduce_expressions": True})
    assert derived["var"] == "(t2m - u).mean('time')"


def test_the_steps_a_pick_takes_are_xarrays():
    """A date matches as far as given, a date slice includes both ends, a
    number slice does not, a season is its calendar months."""
    labels = MONTHLY["labels"]

    def picked(text, labels=labels):
        return [labels[s] for s in
                derive.steps_for(derive.reduced(text, ["sst"])[3], labels)]

    assert picked("sst.sel(time='2012-12').mean('time')") == ["2012-12-01 00:00"]
    assert len(picked("sst.sel(time='2012').mean('time')")) == 12
    assert picked("sst.sel(time=slice('2012-12', '2013-02')).mean('time')") == \
        ["2012-12-01 00:00", "2013-01-01 00:00", "2013-02-01 00:00"]
    assert picked("sst.isel(time=slice(0, 3)).mean('time')") == labels[:3]
    assert picked("sst.sel(season='DJF', year=2012).mean('time')") == \
        ["2012-01-01 00:00", "2012-02-01 00:00", "2012-12-01 00:00"]
    _refusals(lambda t: derive.steps_for(derive.reduced(t, ["sst"])[3], ["s0", "s1"]),
              [("sst.sel(month=1).mean('time')", "carry no dates")], exc=KeyError)


def test_an_hour_is_the_hour_of_each_steps_label():
    """`.sel(hour=)` picks by each step's own label, no local-time shift."""
    hours = [f"2012-02-0{d} {h:02d}:00" for d in (1, 2, 3) for h in range(0, 24, 3)]

    def picked(text):
        return [hours[s] for s in
                derive.steps_for(derive.reduced(text, ["sst"])[3], hours)]

    assert picked("sst.sel(hour=6).mean('time')") == \
        ["2012-02-01 06:00", "2012-02-02 06:00", "2012-02-03 06:00"]
    assert picked("sst.sel(hour=[3, 6], time='2012-02-02').mean('time')") == \
        ["2012-02-02 03:00", "2012-02-02 06:00"]
    with pytest.raises(KeyError, match=r"no time step matches .sel\(hour=5\)"):
        picked("sst.sel(hour=5).mean('time')")


def test_accumulate_skips_missing_values_as_numpy_does():
    """mean/max/min over steps equal nanmean/nanmax/nanmin at atol=1e-12."""
    rng = np.random.default_rng(0)
    steps = [rng.normal(size=(4, 5)) for _ in range(6)]
    for s in steps:
        s[rng.random(s.shape) < 0.2] = np.nan
    stack = np.stack(steps)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for how, ref in (("mean", np.nanmean), ("max", np.nanmax), ("min", np.nanmin)):
            np.testing.assert_allclose(derive.accumulate(how, steps), ref(stack, axis=0),
                                       rtol=0, atol=1e-12, equal_nan=True, err_msg=how)
    assert not np.isnan(steps[0]).all()                     # inputs not written to


# -------------------------------------------------------- on an MPAS run

MONTHS = 6


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Six monthly history files, 2012-01..06; `t` differs by cell and step,
    one cell is missing in March, and the wind turns from step to step."""
    folder = tmp_path_factory.mktemp("run")
    centres = [(lon, lat) for lon in (-20.0, 0.0, 20.0) for lat in (-10.0, 0.0, 10.0)]
    base = folder / "mesh.tmp"
    write_mesh(base, centres)
    with xr.open_dataset(base) as ds:
        mesh = ds.load()
    base.unlink()
    rng = np.random.default_rng(3)
    n = mesh.sizes["nCells"]
    for m in range(MONTHS):
        ds = mesh.copy(deep=True)
        t = 280.0 + 10.0 * m + rng.normal(0, 3, n)
        if m == 2:
            t[4] = np.nan
        ds["t"] = (("Time", "nCells"), t[None], {"units": "K"})
        ds["u"] = (("Time", "nCells"), (m - 2.0) * np.ones((1, n)), {"units": "m s-1"})
        ds["v"] = (("Time", "nCells"), rng.normal(0, 4, (1, n)), {"units": "m s-1"})
        ds.to_netcdf(folder / f"history.2012-{m + 1:02d}-01_00.00.00.nc")
    return folder


@pytest.fixture(scope="module")
def truth(run):
    parts = []
    for path in sorted(run.glob("history.*.nc")):
        with xr.open_dataset(path) as ds:
            parts.append(ds[["t", "u", "v"]].load())
    return xr.concat(parts, dim="Time")


@pytest.fixture
def viewer(run):
    from gmpas.viewer import Viewer

    v = Viewer(run, nx=60, ny=40)
    while v.series.scanning:
        time.sleep(0.05)
    yield v
    v.close()


def test_a_reduction_on_a_run_is_xarrays(viewer, truth):
    """mean/max/min over Time, and picks of months, seasons and slices, equal
    xarray on the joined files at atol=1e-12; a missing cell is skipped."""
    t = truth.t
    for text, steps in [
            ("t.mean('time')", range(MONTHS)),
            ("t.max('time')", range(MONTHS)),
            ("t.min('time')", range(MONTHS)),
            ("t.sel(season='MAM').max('time')", [2, 3, 4]),
            ("t.sel(time=slice('2012-02', '2012-04')).mean('time')", [1, 2, 3]),
            ("t.isel(time=slice(0, 3)).mean('time')", [0, 1, 2])]:
        how = text.rsplit(".", 1)[1].split("(")[0]
        want = getattr(t.isel(Time=list(steps)), how)("Time").values
        np.testing.assert_allclose(viewer.values(text, 0, 0), want, rtol=0, atol=1e-12,
                                   err_msg=text)
    rest = np.delete(t.isel(nCells=4).values, 2)
    assert viewer.values("t.mean('time')", 0, 0)[4] == pytest.approx(rest.mean(),
                                                                     abs=1e-12)
    with pytest.raises(ValueError, match="no time step matches"):
        viewer.values("t.sel(month=11).mean('time')", 0, 0)


def test_an_anomaly_is_one_field_to_the_map_a_click_and_a_question(viewer, truth):
    """The step minus the mean, the same in values, probe and extreme."""
    expr = "t - t.mean('time')"
    want = (truth.t.isel(Time=3) - truth.t.mean("Time")).values
    np.testing.assert_allclose(viewer.values(expr, 3, 0), want, rtol=0, atol=1e-12)
    cell = 7
    lon, lat = float(viewer.mesh.lon_cell[cell]), float(viewer.mesh.lat_cell[cell])
    click = viewer.probe(lon, lat, expr, 3, 0)
    assert click["cell"] == cell and click["value"] == pytest.approx(want[cell])
    assert viewer.extreme(expr, 3, 0, viewer.home, "max")["value"] == \
        pytest.approx(np.nanmax(want))


def test_a_derived_field_is_computed_at_each_step_then_reduced(viewer, truth):
    """The mean of a wind speed, not the speed of the mean wind."""
    speed = np.hypot(truth.u, truth.v)
    np.testing.assert_allclose(viewer.values("hypot(u, v).mean('time')", 0, 0),
                               speed.mean("Time").values, rtol=1e-6, atol=1e-6)
    of_mean = np.hypot(truth.u.mean("Time"), truth.v.mean("Time")).values
    assert (viewer.values("hypot(u, v).mean('time')", 0, 0) > of_mean + 0.1).all()
    _refusals(lambda text: script.read(text, viewer.describe()), [
        ('var = hypot(u.isel(time=0), v).mean("time")', "picks its steps after"),
        ('var = diff(t).mean("time")', r"diff\(\) is not reduced over time"),
    ])


def test_a_script_on_a_run_is_read_and_drawn(viewer):
    """Line form, xarray form and the file's own `Time` all draw a frame."""
    meta = viewer.describe()
    for text, want in [
            ("var = t\ntime = 2", {"var": "t", "time": 2}),
            ("var = t.isel(Time=1)", {"var": "t", "time": 1}),
            ("var = t.mean('Time')", {"var": "t.mean('time')"}),
            ('shade(np.hypot(ds["u"], ds.v).mean("time"))',
             {"var": "hypot(u, v).mean('time')"}),
            ("var = t - 273.15", {"var": "t - 273.15"})]:
        _, state = script.read(text, meta, "t")
        assert {k: state.get(k) for k in want} == want, text
        png, _, _ = viewer.frame(state["var"], int(state.get("time") or 0), 0,
                                 viewer.home, "viridis", None, None)
        assert png[:4] == b"\x89PNG", text


def test_a_big_reduction_is_asked_about_then_built_as_a_job(viewer, monkeypatch):
    """Over REDUCE_ASK_BYTES the viewer asks first, then runs it once."""
    from gmpas import viewer as module

    monkeypatch.setattr(module, "REDUCE_ASK_BYTES", 1)
    expr = "t.min('time')"
    asked = viewer.reduce_progress(expr, 0)
    assert asked["state"] == "ask" and asked["steps"] == MONTHS
    with pytest.raises(ValueError, match="runs once it is confirmed"):
        viewer.values(expr, 0, 0)
    state = viewer.reduce_progress(expr, 0, go=True)
    deadline = time.time() + 30
    while state["state"] != "done" and time.time() < deadline:
        time.sleep(0.05)
        state = viewer.reduce_progress(expr, 0)
    assert state["state"] == "done"
    assert np.isfinite(viewer.values(expr, 0, 0)).all()


def test_the_script_route_checks_and_refuses_as_the_users_mistake(viewer):
    """/api/script answers 200 with checked settings, 400 with the line."""
    from gmpas.viewer import PAGE, _handler, bind

    srv = bind(_handler(viewer, PAGE), 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/api/script?"

    def get(text):
        try:
            with urllib.request.urlopen(base + urllib.parse.urlencode({"text": text})) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())
    try:
        assert get("var = T\ncmap = viridis\n") == (200, {"var": "t", "cmap": "viridis"})
        status, got = get("var = t\nvmin = low\n")
        assert status == 400 and got["error"].startswith("line 2: vmin takes a number")
    finally:
        srv.shutdown()


def test_the_command_line_refuses_a_script_that_does_not_parse(run, tmp_path, capsys):
    """`gmpas view --script` stops before serving, naming the bad key."""
    from gmpas import cli

    bad = tmp_path / "view.txt"
    bad.write_text("var = t\nspeed = 3\n")
    assert cli.main(["view", str(run), "--script", str(bad)]) != 0
    assert "unknown key 'speed'" in capsys.readouterr().err
    assert script.startup() == ""


# -------------------------------------------------------------- transcript

TIMES = pd.date_range("2011-11-16", periods=18, freq="MS") + pd.Timedelta(days=15)
PLEV = [1000.0, 850.0, 500.0]
TMETA = {"file": "synthetic.nc", "time_dim": "valid_time",
         "labels": [t.strftime("%Y-%m-%d %H:%M") for t in TIMES],
         "lat_dim": "latitude", "lon_dim": "longitude",
         "variables": [{"name": n, "levels": 3, "dim": "pressure_level",
                        "level_values": PLEV, "level_units": "hPa"} for n in "tuv"]}


@pytest.fixture(scope="module")
def era():
    rng = np.random.default_rng(3)
    shape = (len(TIMES), len(PLEV), 4, 5)

    def field(base):
        data = base + rng.normal(0, 3, shape)
        data[rng.random(shape) < 0.05] = np.nan
        return (("valid_time", "pressure_level", "latitude", "longitude"), data)
    return xr.Dataset({"t": field(280.0), "u": field(5.0), "v": field(-2.0)},
                      coords={"valid_time": TIMES, "pressure_level": PLEV,
                              "latitude": [-6.0, -4.0, -2.0, 0.0],
                              "longitude": [146.0, 147.0, 148.0, 149.0, 150.0]})


def _gmpas_value(ds, expr, step, level):
    """What gmpas computes: derive.evaluate, one step and level at a time."""
    plan = derive.parse(expr, ["t", "u", "v"])

    def read(name, s):
        return ds[name].isel(valid_time=s, pressure_level=level).values

    def reduce(term):
        _, name, how, picks, _ = term
        steps = derive.steps_for(picks, TMETA["labels"])
        if derive.derived(term):
            return derive.accumulate(how, (derive.evaluate(name, s, read) for s in steps))
        return derive.accumulate(how, (read(name, s) for s in steps))
    return derive.evaluate(plan, step, read, reduce)


def test_the_transcript_reads_the_same_numbers(era):
    """Each form the transcript writes, run as xarray, equals gmpas at rtol=1e-12."""
    for expr in ["t - 273.15", "hypot(u, v)", "diff(t)", "t.mean('time')",
                 "t.sel(season='DJF').mean('time')", "t.sel(hour=0).mean('time')",
                 "t.sel(time=slice('2012-02', '2012-05')).mean('time')",
                 "t - t.sel(month=12).mean('time')",
                 "hypot(u, v).sel(month=[1, 2]).mean('time') - 1"]:
        for step, level in [(0, 0), (5, 1), (17, 2)]:
            code, _ = transcript.field(expr, TMETA, time=step, level=level)
            got = eval(code, {"ds": era, "np": np, "xr": xr})   # synthetic data only
            np.testing.assert_allclose(np.asarray(got),
                                       _gmpas_value(era, expr, step, level),
                                       equal_nan=True, rtol=1e-12,
                                       err_msg=f"{expr} at {step}, {level}")


def test_the_transcript_says_what_it_shows():
    """The xarray line, the label and level in a comment, a place on a mesh."""
    text = transcript.spell({"var": "hypot(u, v)", "time": 5, "level": 1}, TMETA)
    assert text == ('ds = xr.open_dataset("synthetic.nc")\n'
                    'np.hypot(ds["u"], ds["v"]).isel(valid_time=5)'
                    '.sel(pressure_level=850)   # 2012-05-16 00:00; 850 hPa\n')
    mpas = {**TMETA, "lat_dim": "", "lon_dim": ""}
    assert "the nearest cell to 147.4E, 2.6S" in transcript.spell(
        {"var": "t", "point": [147.4, -2.6]}, mpas)
    assert transcript.spell({"var": "nope"}, TMETA) == ""


# ------------------------------------------------------------------- MetPy

def test_metpy_calls_are_read_and_their_units_checked():
    """MetPy spellings read as one call; a field with no units is refused;
    the transcript says where a unit came from."""
    pytest.importorskip("metpy")
    meta = {"variables": [{"name": n, "levels": 1, "units": "m s-1"} for n in "uv"],
            "steps": 1, "labels": ["x"], "cmaps": ["viridis"], "projections": ["auto"],
            "colour_options": {"levels": {}}}
    for text in ("mpcalc.wind_speed(u, v)", "metpy.calc.wind_speed(ds['u'], ds.v)",
                 "wind_speed(u, v)"):
        assert script.read(text, meta)[1] == {"var": "mpcalc.wind_speed(u, v)"}, text
    with pytest.raises(KeyError, match="u has no units"):
        derive.check_units(derive.parse("mpcalc.wind_speed(u, v)", ["u", "v"]),
                           lambda a: "")
    tmeta = {"file": "h.nc", "time_dim": "Time", "variables": [
        {"name": "theta", "levels": 1, "units": "K",
         "units_source": "MPAS core_atmosphere registry"},
        {"name": "pressure", "levels": 1, "units": "Pa", "units_source": ""}]}
    line = transcript.spell({"var": "mpcalc.potential_temperature(pressure, theta)"},
                            tmeta).splitlines()[1]
    assert 'ds["theta"].assign_attrs(units="K")' in line
    assert "theta in K, from the MPAS core_atmosphere registry" in line

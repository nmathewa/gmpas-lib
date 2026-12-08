"""MetPy calculations in scripts and chat: MetPy computes them, with units;
gmpas reads the fields, checks each argument measures what it is for, and
writes the same call in the transcript."""

from __future__ import annotations

import pytest

pytest.importorskip("metpy")

from gmpas import derive, script, transcript  # noqa: E402

LEVELS = [1000.0, 850.0, 500.0]


def test_xarray_and_metpy_spellings_are_read():
    meta = {"variables": [{"name": n, "levels": 1, "units": "m s-1"} for n in "uv"],
            "steps": 1, "labels": ["x"], "cmaps": ["viridis"], "projections": ["auto"],
            "colour_options": {"levels": {}}}
    for text in ("mpcalc.wind_speed(u, v)", "metpy.calc.wind_speed(ds['u'], ds.v)",
                 "wind_speed(u, v)"):
        assert script.read(text, meta)[1] == {"var": "mpcalc.wind_speed(u, v)"}
    assert script.read("np.hypot(ds.u, ds['v'])", meta)[1] == {"var": "hypot(u, v)"}


def test_units_from_the_tables_are_said_in_the_transcript():
    meta = {"file": "h.nc", "time_dim": "Time", "variables": [
        {"name": "theta", "levels": 1, "units": "K",
         "units_source": "MPAS core_atmosphere registry"},
        {"name": "pressure", "levels": 1, "units": "Pa", "units_source": ""}]}
    line = transcript.spell({"var": "mpcalc.potential_temperature(pressure, theta)"},
                            meta).splitlines()[1]
    assert line.startswith('mpcalc.potential_temperature(ds["pressure"], '
                           'ds["theta"].assign_attrs(units="K"))')
    assert "theta in K, from the MPAS core_atmosphere registry" in line and "in K" in line


def test_a_field_with_no_units_anywhere_is_refused():
    plan = derive.parse("mpcalc.wind_speed(u, v)", ["u", "v"])
    with pytest.raises(KeyError, match="u has no units"):
        derive.check_units(plan, lambda a: "")

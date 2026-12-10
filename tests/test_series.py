"""When a Series may start worker processes."""

from __future__ import annotations

import pytest


@pytest.mark.parametrize("text, safe", [
    ('if __name__ == "__main__":\n    run()\n', True),
    ("import gmpas\nrun()\n", False),
])
def test_workers_start_only_where_the_main_script_can_be_imported_again(
        tmp_path, monkeypatch, text, safe):
    """A worker imports the main script again: one without the guard would
    run its top level once per worker, so its reads stay in this process."""
    import sys
    import types

    from gmpas import series

    script = tmp_path / "analysis.py"
    script.write_text(text)
    main = types.ModuleType("__main__")
    main.__file__ = str(script)
    monkeypatch.setitem(sys.modules, "__main__", main)
    series._main_is_safe_to_rerun.cache_clear()
    try:
        assert series._main_is_safe_to_rerun() is safe
        main.__file__ = "<stdin>"
        series._main_is_safe_to_rerun.cache_clear()
        assert series._main_is_safe_to_rerun() is False
        del main.__file__
        series._main_is_safe_to_rerun.cache_clear()
        assert series._main_is_safe_to_rerun() is True        # interactive
    finally:
        series._main_is_safe_to_rerun.cache_clear()

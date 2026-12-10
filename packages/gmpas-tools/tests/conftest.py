"""Core gmpas's shared test helpers and fixtures (tests/conftest.py on this
branch, from main), for the add-on's own tests."""

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[3] / "tests" / "conftest.py"
_spec = importlib.util.spec_from_file_location("gmpas_core_conftest", _path)
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
globals().update({k: v for k, v in vars(_core).items() if not k.startswith("__")})

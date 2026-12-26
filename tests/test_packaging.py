"""What ends up in the things people install, and the version they report.

An exclude pattern that matches nothing fails silently, and the first sign
is a release already on PyPI: a bare `docs/demo/data` was exactly that. The
version is written in two places that nothing links, so a release could ship
a CLI reporting the previous one.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

import gmpas

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
CITATION = ROOT / "CITATION.cff"
#: Zenodo's concept DOI, which always resolves to the newest release. A
#: version DOI goes stale, and one of those (21987068) answers 410.
CONCEPT_DOI = "10.5281/zenodo.21987067"
#: The sdist is a few hundred KB of source; near a megabyte means data crept in.
SDIST_BUDGET = 1_500_000


def _build(kind: str, out: Path) -> Path:
    try:
        subprocess.run([sys.executable, "-m", "build", f"--{kind}", "-o", str(out),
                        str(ROOT)], check=True, capture_output=True, timeout=600)
    except FileNotFoundError:                       # pragma: no cover
        pytest.skip("no python -m build")
    except subprocess.CalledProcessError as exc:    # pragma: no cover
        if b"No module named build" in exc.stderr:
            pytest.skip("the build module is not installed")
        raise AssertionError(exc.stderr.decode()[-2000:]) from None
    made = list(out.iterdir())
    assert len(made) == 1, made
    return made[0]


@pytest.mark.skipif(not PYPROJECT.exists(), reason="installed without the source tree")
def test_the_two_version_strings_agree_and_are_a_release_number():
    tomllib = pytest.importorskip("tomllib")
    assert gmpas.__version__ == tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", gmpas.__version__), gmpas.__version__


@pytest.mark.skipif(not CITATION.exists(), reason="installed without the source tree")
def test_the_citation_names_this_version_and_the_concept_doi():
    text = CITATION.read_text()
    assert re.search(rf"^version: {re.escape(gmpas.__version__)}$", text, re.M), \
        "CITATION.cff names a different version"
    assert re.search(rf"^doi: {re.escape(CONCEPT_DOI)}$", text, re.M)
    assert f"doi.org/{CONCEPT_DOI}" in (ROOT / "README.md").read_text()


@pytest.mark.slow
def test_the_sdist_carries_source_and_tests_but_not_the_demo_data(tmp_path):
    sdist = _build("sdist", tmp_path)
    with tarfile.open(sdist) as tar:
        names = [m.name.split("/", 1)[1] for m in tar.getmembers()]

    heavy = [n for n in names if n.startswith(("docs/demo/data", "docs/demo/site"))]
    assert not heavy, f"the demo's data is in the sdist: {heavy}"
    size = sdist.stat().st_size
    assert size < SDIST_BUDGET, f"sdist is {size / 1e6:.2f} MB"
    # the demo's scripts stay, so it is still readable from a release tarball
    assert "docs/demo/bake.py" in names and "docs/demo/shim.js" in names
    assert sum(1 for n in names if n.startswith("src/gmpas/")) > 30
    # the tests travel with the source, helpers included
    assert "tests/conftest.py" in names
    assert sum(1 for n in names if re.fullmatch(r"tests/test_\w+\.py", n)) >= 5
    assert not [n for n in names if n.startswith("packages/")], "an add-on rode along"


@pytest.mark.slow
def test_the_wheel_is_the_viewer_alone_with_its_data_files(tmp_path):
    """The Ferret palettes and py.typed are not Python, so they ship only if
    the packaging says so; no add-on and no demo rides along."""
    with zipfile.ZipFile(_build("wheel", tmp_path)) as zf:
        names = zf.namelist()
    assert sum(1 for n in names if n.endswith(".spk")) > 20
    assert any(n.endswith("palettes/ferret/NOTICE.txt") for n in names)
    assert "gmpas/py.typed" in names
    assert not [n for n in names if "demo" in n]
    tops = {n.split("/", 1)[0] for n in names}
    assert "gmpas" in tops
    assert not tops & {"ncvista", "ncchat", "gmpas_tools"}

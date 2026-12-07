"""The version is written in two places; they must not drift apart.

`gmpas --version` reads `gmpas.__version__`, while the wheel and the sdist take
theirs from `pyproject.toml`. Nothing links the two, so a release can ship a
package whose own CLI reports the previous version -- which is only ever
noticed afterwards.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gmpas

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def _declared_version() -> str:
    try:
        import tomllib
    except ModuleNotFoundError:                      # py3.10
        pytest.skip("tomllib needs Python 3.11+")
    return tomllib.loads(PYPROJECT.read_text())["project"]["version"]


@pytest.mark.skipif(not PYPROJECT.exists(),
                    reason="installed without the source tree")
def test_the_two_version_strings_agree():
    assert gmpas.__version__ == _declared_version()


ADDONS = ("grid", "chat", "tools")


@pytest.mark.skipif(not PYPROJECT.exists(),
                    reason="installed without the source tree")
def test_gmpas_and_its_addons_are_one_release():
    """Four packages, one version: each add-on, the gmpas it requires, and
    the add-on gmpas's extra pins. A release that bumped three of the four
    would install a mix nobody tested."""
    import tomllib

    core = tomllib.loads(PYPROJECT.read_text())["project"]
    version = core["version"]
    extras = core["optional-dependencies"]
    for name in ADDONS:
        addon = tomllib.loads((PYPROJECT.parent / "packages" / f"gmpas-{name}" /
                               "pyproject.toml").read_text())["project"]
        assert addon["version"] == version, name
        assert f"gmpas=={version}" in addon["dependencies"], name
        assert extras[name] == [f"gmpas-{name}=={version}"], name


def test_the_version_is_a_release_number():
    assert re.fullmatch(r"\d+\.\d+\.\d+", gmpas.__version__), gmpas.__version__


CITATION = PYPROJECT.parent / "CITATION.cff"
#: Zenodo's concept DOI: it always resolves to the newest release. A version
#: DOI goes stale with the next release, and one of those (21987068) was
#: deleted outright and answers 410.
CONCEPT_DOI = "10.5281/zenodo.21987067"


@pytest.mark.skipif(not CITATION.exists(), reason="installed without the source tree")
def test_the_citation_names_this_version_and_the_concept_doi():
    text = CITATION.read_text()
    assert re.search(rf"^version: {re.escape(gmpas.__version__)}$", text, re.M), \
        "CITATION.cff names a different version"
    assert re.search(rf"^doi: {re.escape(CONCEPT_DOI)}$", text, re.M)
    readme = (PYPROJECT.parent / "README.md").read_text()
    assert f"doi.org/{CONCEPT_DOI}" in readme

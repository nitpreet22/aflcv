"""Smoke test for the project definition: pyproject.toml parses and declares what the pipeline needs.

These checks keep the packaging honest: a light core, heavy vision dependencies in an extra.
"""

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def load_project():
    with PYPROJECT.open("rb") as file:
        return tomllib.load(file)["project"]


def declared_names(requirements):
    """Package names from requirement strings, e.g. "numpy>=1.26" -> "numpy"."""
    names = set()
    for requirement in requirements:
        name = requirement
        for separator in ("@", ">", "<", "=", "~", "!", "[", ";", " "):
            name = name.split(separator)[0]
        names.add(name.strip().lower())
    return names


def test_distribution_is_australian_football_analytics_and_needs_python_3_11():
    project = load_project()
    assert project["name"] == "australian-football-analytics"
    assert project["requires-python"] == ">=3.11"


def test_core_dependencies_stay_light():
    names = declared_names(load_project()["dependencies"])
    assert {"duckdb", "numpy", "pandas"} <= names
    assert "torch" not in names, "torch belongs in the cv extra so the data CLI installs quickly"


def test_vision_dependencies_are_in_the_cv_extra():
    names = declared_names(load_project()["optional-dependencies"]["cv"])
    assert {"opencv-python", "torch", "pyyaml"} <= names


def test_mplfooty_installs_from_pypi_not_git():
    plot_requirements = load_project()["optional-dependencies"]["plot"]
    mplfooty = [requirement for requirement in plot_requirements if requirement.startswith("mplfooty")]
    assert mplfooty and "git+" not in mplfooty[0]


def test_cli_entry_point_is_the_short_footylab_command():
    assert load_project()["scripts"]["footylab"] == "footylab.cli:main"


def test_no_dependency_is_a_direct_url_so_pypi_accepts_the_package():
    project = load_project()
    requirements = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        requirements += extra
    assert not [r for r in requirements if "@" in r or "://" in r or r.startswith("git+")]


def test_the_vision_extra_installs_rfdetr_from_pypi():
    assert "rfdetr" in declared_names(load_project()["optional-dependencies"]["cv"])

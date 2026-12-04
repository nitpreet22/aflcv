"""Which database file a command uses, including the names from before the rename to footylab."""

from __future__ import annotations

from pathlib import Path

from footylab.warehouse import resolve_db_path


def test_the_db_option_wins_over_everything(monkeypatch, tmp_path):
    monkeypatch.setenv("FOOTYLAB_DB", str(tmp_path / "env.duckdb"))
    assert resolve_db_path(str(tmp_path / "option.duckdb")) == tmp_path / "option.duckdb"


def test_footylab_db_then_the_old_aflcv_db_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("FOOTYLAB_DB", raising=False)
    monkeypatch.setenv("AFLCV_DB", str(tmp_path / "old.duckdb"))
    assert resolve_db_path(None) == tmp_path / "old.duckdb"
    monkeypatch.setenv("FOOTYLAB_DB", str(tmp_path / "new.duckdb"))
    assert resolve_db_path(None) == tmp_path / "new.duckdb"


def test_an_existing_warehouse_from_before_the_rename_is_still_found(monkeypatch, tmp_path):
    monkeypatch.delenv("FOOTYLAB_DB", raising=False)
    monkeypatch.delenv("AFLCV_DB", raising=False)
    monkeypatch.chdir(tmp_path)
    assert resolve_db_path(None) == Path("warehouse/footylab.duckdb")        # nothing yet: the new name
    (tmp_path / "warehouse").mkdir()
    (tmp_path / "warehouse" / "aflcv.duckdb").touch()
    assert resolve_db_path(None) == Path("warehouse/aflcv.duckdb")           # only the old file: use it
    (tmp_path / "warehouse" / "footylab.duckdb").touch()
    assert resolve_db_path(None) == Path("warehouse/footylab.duckdb")        # both: the new one

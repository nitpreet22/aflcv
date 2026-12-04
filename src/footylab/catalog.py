"""What is in the database: table status, schema descriptions and the match list."""

from __future__ import annotations

import duckdb

from footylab.warehouse import (
    COLUMN_DESCRIPTIONS,
    TABLE_DESCRIPTIONS,
    TABLE_SOURCES,
    MissingDataError,
    existing_tables,
    require_tables,
)


def table_status(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Row count per known table, or the command that loads it when it's missing."""
    tables = existing_tables(con)
    status = []
    for name, source in TABLE_SOURCES.items():
        rows = con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] if name in tables else None
        status.append({"table": name, "loaded": name in tables, "rows": rows, "loaded_by": source})
    return status


def describe_tables(con: duckdb.DuckDBPyConnection, only: str | None = None) -> list[dict]:
    """Columns, types and known meanings of loaded tables (all of them, or just `only`)."""
    tables = existing_tables(con)
    if only and only not in TABLE_SOURCES and only not in tables:
        raise MissingDataError(f"Unknown table '{only}'. Known tables: {', '.join(TABLE_SOURCES)}.")
    if only:
        require_tables(con, only)
    names = [only] if only else sorted(tables)
    described = []
    for name in names:
        column_rows = con.execute(
            """
            SELECT column_name, data_type FROM information_schema.columns
            WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position
            """,
            [name],
        ).fetchall()
        notes = COLUMN_DESCRIPTIONS.get(name, {})
        described.append(
            {
                "table": name,
                "description": TABLE_DESCRIPTIONS.get(name, ""),
                "columns": [
                    {"name": column, "type": data_type, "description": notes.get(column, "")}
                    for column, data_type in column_rows
                ],
            }
        )
    return described


def resolve_team(con: duckdb.DuckDBPyConnection, text: str) -> str:
    """The one team name `text` refers to: an exact (case-insensitive) name, or a part of exactly one.

    "melbourne" is Melbourne (exact) even though North Melbourne contains it; "gws" is GWS GIANTS.
    Raises ValueError listing the candidates when the text matches several teams or none.
    """
    require_tables(con, "matches")
    teams = sorted(
        name for (name,) in con.execute("SELECT home_squad FROM matches UNION SELECT away_squad FROM matches").fetchall()
    )
    exact = [team for team in teams if team.lower() == text.lower()]
    if exact:
        return exact[0]
    partial = [team for team in teams if text.lower() in team.lower()]
    if len(partial) == 1:
        return partial[0]
    if partial:
        raise ValueError(f"Team '{text}' matches {', '.join(partial)}; be more specific.")
    raise ValueError(f"No team matches '{text}'. Teams: {', '.join(teams)}")


def list_matches(
    con: duckdb.DuckDBPyConnection,
    *,
    team: str | None = None,
    season: int | None = None,
    round_number: int | None = None,
) -> list[dict]:
    """Matches, filtered by team (case-insensitive substring of home or away), season and round."""
    require_tables(con, "matches")
    conditions, parameters = [], []
    if team:
        conditions.append("(home_squad ILIKE ? OR away_squad ILIKE ?)")
        parameters += [f"%{team}%", f"%{team}%"]
    if season is not None:
        conditions.append("season = ?")
        parameters.append(season)
    if round_number is not None:
        conditions.append("round = ?")
        parameters.append(round_number)
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    cursor = con.execute(
        f"""
        SELECT match_id, match_date, round, venue_name, home_squad, home_score, away_squad, away_score
        FROM matches {where} ORDER BY match_date, match_id
        """,
        parameters,
    )
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]

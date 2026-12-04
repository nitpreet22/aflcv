"""Load a Champion Data transaction export (CSV) into the `events` and `matches` tables.

The export has one row per player involvement in a match event, 67 upper-case columns, `NA` for
missing values, two-digit-year dates (25-09-06) and person ids written as floats (1009399.0).
Columns keep their names, lower-cased; dates become DATE and person ids become BIGINT.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

# Person ids arrive as floats because the CSV writer treated them as nullable numbers.
PERSON_ID_COLUMNS = [
    "PERSON_ID", "AR_ID", "H1_ID", "H2_ID", "H3_ID", "A1_ID", "A2_ID", "A3_ID",
    "LAUNCH_PERSON_ID", "GUILTY_PERSON_ID", "PRESSURE_PLAYER_ID", "PRESSURE_PLAYER2_ID",
]
CHAIN_ID_COLUMNS = ["INITIAL_TRX_ID", "FINAL_TRX_ID"]
# Typed explicitly so a column that happens to be all NA in an export still loads as a number.
DOUBLE_COLUMNS = ["TRUEX", "TRUEY", "STDX", "STDY", "KICK_DISTANCE", "PRESSURE_POINTS"]
INTEGER_COLUMNS = [
    "MATCH_ID", "SEASON_ID", "GROUP_ROUND_NO", "HOME_SCORE", "AWAY_SCORE", "MATCH_TRX_ID", "SEQUENCE", "PERIOD",
    "PERIOD_SECS", "VENUE_LENGTH", "VENUE_WIDTH", "XY_FLIP",
]

MATCH_COLUMNS = """
    match_id, match_date, match_time, season_id AS season, group_round_no AS round, venue_name,
    home_squad, away_squad, home_score, away_score, venue_length, venue_width
"""


def _csv_source(csv_path: Path) -> str:
    """A read_csv() call with the types the export needs; detection alone reads ids as text."""
    doubles = {column: "DOUBLE" for column in PERSON_ID_COLUMNS + CHAIN_ID_COLUMNS + DOUBLE_COLUMNS}
    integers = {column: "BIGINT" for column in INTEGER_COLUMNS}
    types = {"MATCH_DATE": "VARCHAR", "MATCH_TIME": "VARCHAR", **doubles, **integers}
    types_sql = ", ".join(f"'{column}': '{sql_type}'" for column, sql_type in types.items())
    path_sql = str(csv_path).replace("'", "''")
    return f"read_csv('{path_sql}', header = true, nullstr = ['NA', ''], types = {{{types_sql}}})"


def _select_list(con: duckdb.DuckDBPyConnection, source: str) -> str:
    """Every source column, lower-cased, with the date and id conversions applied."""
    columns = [description[0] for description in con.execute(f"SELECT * FROM {source} LIMIT 0").description]
    expressions = []
    for column in columns:
        name = column.lower()
        if column == "MATCH_DATE":
            expressions.append(f'strptime("{column}", \'%y-%m-%d\')::DATE AS {name}')
        elif column in PERSON_ID_COLUMNS or column in CHAIN_ID_COLUMNS:
            expressions.append(f'"{column}"::BIGINT AS {name}')
        else:
            expressions.append(f'"{column}" AS "{name}"')
    return ",\n    ".join(expressions)


def load_transactions(con: duckdb.DuckDBPyConnection, csv_path: Path) -> dict[str, int]:
    """Replace `events` and `matches` with the contents of one transaction export.

    Returns row counts: {"events": ..., "matches": ...}.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"Transaction CSV not found: {csv_path}")
    source = _csv_source(csv_path)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE events AS
        SELECT {_select_list(con, source)}
        FROM {source}
        ORDER BY "MATCH_ID", "PERIOD", "PERIOD_SECS", "MATCH_TRX_ID", "SEQUENCE"
        """
    )
    con.execute(f"CREATE OR REPLACE TABLE matches AS SELECT DISTINCT {MATCH_COLUMNS} FROM events ORDER BY match_date, match_id")
    return {
        "events": con.execute("SELECT count(*) FROM events").fetchone()[0],
        "matches": con.execute("SELECT count(*) FROM matches").fetchone()[0],
    }

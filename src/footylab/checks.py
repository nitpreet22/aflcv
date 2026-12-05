"""Integrity checks on loaded data, run by `footylab data verify`.

Each check returns a dict with `name`, `passed` and enough detail to find the problem. They are
cheap enough to run after every load.
"""

from __future__ import annotations

import duckdb

from footylab.warehouse import existing_tables

MAX_EXAMPLES = 10

# A goal is 6 points; a behind or rushed behind is 1. A RUSH row's squad_name is the team
# credited with the point (checked against final scores), so every code counts for squad_name.
SCORES_FROM_EVENTS_SQL = """
WITH points AS (
    SELECT
        match_id,
        squad_name,
        6 * count(*) FILTER (WHERE statistic_code = 'GOAL')
          + count(*) FILTER (WHERE statistic_code IN ('BEHI', 'RUSH')) AS points
    FROM events
    WHERE statistic_code IN ('GOAL', 'BEHI', 'RUSH')
    GROUP BY match_id, squad_name
)
SELECT
    m.match_id, m.home_squad, m.home_score, coalesce(home.points, 0) AS home_points_from_events,
    m.away_squad, m.away_score, coalesce(away.points, 0) AS away_points_from_events
FROM matches AS m
LEFT JOIN points AS home ON home.match_id = m.match_id AND home.squad_name = m.home_squad
LEFT JOIN points AS away ON away.match_id = m.match_id AND away.squad_name = m.away_squad
WHERE coalesce(home.points, 0) <> m.home_score OR coalesce(away.points, 0) <> m.away_score
ORDER BY m.match_id
"""


def _rows_as_dicts(cursor: duckdb.DuckDBPyConnection) -> list[dict]:
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def check_scores_rebuild(con: duckdb.DuckDBPyConnection) -> dict:
    """Every match's final score equals its goals, behinds and rushed behinds in events."""
    mismatches = _rows_as_dicts(con.execute(SCORES_FROM_EVENTS_SQL))
    match_count = con.execute("SELECT count(*) FROM matches").fetchone()[0]
    return {
        "name": "scores_rebuild_from_events",
        "passed": not mismatches,
        "matches_checked": match_count,
        "mismatch_count": len(mismatches),
        "mismatch_examples": mismatches[:MAX_EXAMPLES],
    }


def check_event_key_unique(con: duckdb.DuckDBPyConnection) -> dict:
    """(match_id, match_trx_id, sequence) identifies exactly one events row."""
    duplicates = con.execute(
        """
        SELECT count(*) FROM (
            SELECT 1 FROM events GROUP BY match_id, match_trx_id, sequence HAVING count(*) > 1
        )
        """
    ).fetchone()[0]
    return {"name": "event_key_unique", "passed": duplicates == 0, "duplicate_keys": duplicates}


def check_stat_codes_cover_events(con: duckdb.DuckDBPyConnection) -> dict:
    """Every statistic_code used in events has an entry in stat_codes."""
    undocumented = [
        code
        for (code,) in con.execute(
            """
            SELECT DISTINCT e.statistic_code FROM events AS e
            ANTI JOIN stat_codes AS s ON s.code = e.statistic_code
            WHERE e.statistic_code IS NOT NULL
            ORDER BY 1
            """
        ).fetchall()
    ]
    return {"name": "stat_codes_cover_events", "passed": not undocumented, "undocumented_codes": undocumented}


def run_checks(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Run every check whose tables are loaded; report the others as skipped."""
    tables = existing_tables(con)
    results = []
    if {"events", "matches"} <= tables:
        results.append(check_scores_rebuild(con))
        results.append(check_event_key_unique(con))
    else:
        results.append({"name": "scores_rebuild_from_events", "passed": None, "skipped": "events not loaded"})
    if {"events", "stat_codes"} <= tables:
        results.append(check_stat_codes_cover_events(con))
    else:
        results.append({"name": "stat_codes_cover_events", "passed": None, "skipped": "events or stat_codes not loaded"})
    return results

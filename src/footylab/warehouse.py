"""The local DuckDB database that every footylab command reads from and writes to.

One file holds every table. Loading commands replace what they load, so running them again is
safe. The table and column descriptions here are what `footylab data schema` shows an agent.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

DEFAULT_DB_PATH = Path("warehouse/footylab.duckdb")
DB_PATH_ENV_VAR = "FOOTYLAB_DB"
# Before the rename to footylab the database was warehouse/aflcv.duckdb and the variable AFLCV_DB; both still work.
OLD_DB_PATH, OLD_DB_PATH_ENV_VAR = Path("warehouse/aflcv.duckdb"), "AFLCV_DB"


class MissingDataError(RuntimeError):
    """A command needs a database or table that hasn't been loaded yet."""


# Which command fills each table, for error messages and `footylab data status`.
TABLE_SOURCES = {
    "matches": "footylab data load-transactions",
    "events": "footylab data load-transactions",
    "attack_directions": "footylab data load-transactions",
    "chains": "footylab data load-transactions",
    "stat_codes": "footylab data load-codes",
    "tags": "footylab data load-tags",
    "tag_labels": "footylab data load-tags",
    "ground_tracks": "footylab ground calibrate",
}

TABLE_DESCRIPTIONS = {
    "matches": "One row per match: date, round, venue, teams, final scores and ground size.",
    "events": (
        "Champion Data transactions: one row per player involvement in a match event, keyed by "
        "(match_id, match_trx_id, sequence). One event can have several rows, e.g. a centre bounce "
        "has one row per squad and a ruck contest one row per player."
    ),
    "attack_directions": "Which way each team attacks each quarter: +1 towards +x, -1 towards -x (from logical zones).",
    "chains": (
        "One row per possession chain (built from events at load): team, start and end state, positions "
        "oriented so +x is the chain team's attacking goal (-80..80 m on a standard ground), disposals, "
        "outcome class, points to the chain team and the score margin when it started."
    ),
    "stat_codes": "What each statistic_code in events means (from the stat code spreadsheet and metadata JSON).",
    "tags": "SportsCode tagging instances: a coded time window on the match video timeline (seconds).",
    "tag_labels": "Labels attached to SportsCode instances, e.g. group 'QTR' text '1', group 'Exit Type' text 'Pop'.",
    "ground_tracks": (
        "Where the ground is in each camera's picture over time: a homography (ground metres -> pixels) per "
        "sampled moment of the match video, from the keypoint model, with source fit / interpolated / none."
    ),
}

# Only columns whose meaning was checked against the data are described; the rest are as exported.
COLUMN_DESCRIPTIONS = {
    "events": {
        "match_trx_id": "Event number within the match; several rows can share it.",
        "sequence": "Row number within one event (1, 2, ...).",
        "period": "Quarter, 1-4.",
        "period_secs": "Seconds since the start of the quarter (real elapsed time, includes stoppages).",
        "statistic_code": "What happened; look it up in stat_codes.",
        "squad_name": "Team of the player in this row. For RUSH (rushed behind) it is the team credited with the point.",
        "truex": "Ground x in metres from the centre, along the goal-to-goal axis, for this venue's size.",
        "truey": "Ground y in metres from the centre, across the ground.",
        "stdx": "x rescaled to a standard 160 x 141 m ground (range -80..80).",
        "stdy": "y rescaled to a standard 160 x 141 m ground (range -70.5..70.5).",
        "initial_trx_id": "match_trx_id of the event that started this row's possession chain.",
        "final_trx_id": "match_trx_id of the event that ended this row's possession chain.",
        "chain_squad": "Team in possession for the chain.",
        "initial_state": "How the chain started: CB centre bounce, BU ball up, TI throw in, KI kick in, PG possession gain.",
        "final_state": "How the chain ended, e.g. GOAL, BEHI, TO turnover, BU ball up, OOB out of bounds, RUSH, EOQ end of quarter.",
    },
    "chains": {
        "chain_id": "initial_trx_id of the chain; join events on (match_id, initial_trx_id).",
        "initial_state": "CB centre bounce, BU ball up, TI throw in, KI kick in, PG possession gain.",
        "initial_code": "statistic_code of the event that started the chain, e.g. CEBO, GELO, MAUN.",
        "start_x": "x of the first located row, oriented so the chain team attacks towards +80.",
        "end_x": "x of the last located row, same orientation.",
        "outcome": "goal, behind (incl. rushed by the opponent), turnover (TO, PC), stoppage (BU, OOB, ORUSH), end_of_quarter.",
        "points": "Points to the chain team: 6 goal, 1 behind or RUSH, -1 when it rushed a behind (ORUSH), else 0.",
        "margin_at_start": "Chain team's score minus the opponent's before the chain started.",
        "disposals": "Kicks and handballs by the chain team in the chain.",
        "disposals_to_inside_50": "Chain-team disposals up to and including the one that went inside 50 (NULL if none).",
        "hitout_won": "The chain team's ruck had the hitout that started play (stoppage chains).",
        "hitout_player": "Ruck credited with the hitout, either team.",
        "clearance_player": "Chain-team player credited with the clearance.",
        "scorer": "Chain-team player who kicked the goal or behind.",
        "players": "Chain-team players with a row in the chain, comma-separated.",
        "pressured_disposals": "Chain-team disposals made with a named opponent applying pressure.",
    },
    "tags": {
        "source_sha256": "Content hash of the XML file; identical files are loaded once.",
        "start_s": "Window start, seconds on the match video timeline.",
        "end_s": "Window end, seconds on the match video timeline.",
    },
}


def resolve_db_path(cli_value: str | None) -> Path:
    """Choose the database file: --db wins, then $FOOTYLAB_DB, then warehouse/footylab.duckdb. From before the
    rename, $AFLCV_DB is still read, and an existing warehouse/aflcv.duckdb is used when there's no
    warehouse/footylab.duckdb."""
    if cli_value:
        return Path(cli_value)
    for variable in (DB_PATH_ENV_VAR, OLD_DB_PATH_ENV_VAR):
        if os.environ.get(variable):
            return Path(os.environ[variable])
    if not DEFAULT_DB_PATH.exists() and OLD_DB_PATH.exists():
        return OLD_DB_PATH
    return DEFAULT_DB_PATH


def connect(db_path: Path, *, read_only: bool) -> duckdb.DuckDBPyConnection:
    """Open the database. Read-only opens fail with MissingDataError when nothing was loaded yet."""
    if read_only:
        if not db_path.exists():
            raise MissingDataError(
                f"No database at {db_path}. Load data first, e.g. `footylab data load-transactions <csv>`."
            )
        return duckdb.connect(str(db_path), read_only=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def existing_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'").fetchall()
    return {name for (name,) in rows}


def require_tables(con: duckdb.DuckDBPyConnection, *names: str) -> None:
    """Raise MissingDataError naming the command that loads each missing table."""
    missing = [name for name in names if name not in existing_tables(con)]
    if missing:
        hints = "; ".join(f"{name}: run `{TABLE_SOURCES.get(name, 'footylab data')}`" for name in missing)
        raise MissingDataError(f"Missing table(s) {', '.join(missing)}. {hints}.")

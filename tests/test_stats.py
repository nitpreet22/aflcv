"""Stat definitions: which codes count, flags that must not double-count, and the CLI surface."""

from __future__ import annotations

import json

import duckdb
import pytest
from conftest import write_transactions

from footylab.cli import EXIT_OK, EXIT_USAGE, main
from footylab.ingest.transactions import load_transactions
from footylab.stats import STATS, EventFilter, player_stats, resolve_stats, team_stats

PAT = {"PERSON_ID": "1009399.0", "FULLNAME": "Pat Home", "SQUAD_NAME": "Home FC", "OPP_SQUAD": "Away FC"}
SAM = {"PERSON_ID": "291975.0", "FULLNAME": "Sam Away", "SQUAD_NAME": "Away FC", "OPP_SQUAD": "Home FC"}


def _event(trx: int, code: str, player: dict, **extra) -> dict:
    return {"MATCH_TRX_ID": trx, "SEQUENCE": 1, "PERIOD_SECS": trx // 10, "STATISTIC_CODE": code, **player, **extra}


@pytest.fixture
def con(tmp_path):
    events = [
        _event(100, "KKLO", PAT),
        _event(101, "KKLA", PAT),  # flag on the long kick above: not a second kick
        _event(110, "KKGKE", PAT),
        _event(111, "KKGK", PAT),  # flag on the ground kick above
        _event(120, "KISH", PAT),  # kick-in without play-on: not a kick
        _event(130, "HBEF", PAT),
        _event(140, "MAUN", PAT, ZONE_LOGICAL_AFL="F50"),
        _event(141, "MKPO", PAT),  # flag: played on from the mark above
        _event(150, "MACO", PAT, ZONE_LOGICAL_AFL="AM"),
        _event(160, "CBHO", SAM),
        _event(170, "BUHO", SAM),
    ]
    connection = duckdb.connect()
    load_transactions(connection, write_transactions(tmp_path / "trx.csv", home_score=0, away_score=0, events=events))
    return connection


def _one_player(con, name: str, stat_names: list[str]) -> dict:
    rows = player_stats(con, EventFilter(player=name), resolve_stats(stat_names), per_match=False)
    assert len(rows) == 1
    return rows[0]


def test_flag_codes_and_kick_ins_without_play_on_are_not_counted_as_kicks(con):
    pat = _one_player(con, "pat", ["kicks", "handballs", "disposals"])

    assert (pat["kicks"], pat["handballs"], pat["disposals"]) == (2, 1, 3)


def test_marks_skip_play_on_flags_and_marks_inside_50_use_the_logical_zone(con):
    pat = _one_player(con, "pat", ["marks", "contested_marks", "marks_inside_50"])

    assert (pat["marks"], pat["contested_marks"], pat["marks_inside_50"]) == (2, 1, 1)


def test_hitouts_add_centre_bounce_ball_up_and_throw_in_hitouts(con):
    assert _one_player(con, "sam", ["hitouts"])["hitouts"] == 2


def test_team_stats_carry_the_opponents_counts(con):
    rows = team_stats(con, EventFilter(team="Home FC"), resolve_stats(["hitouts", "kicks"]), per_match=True)

    assert len(rows) == 1
    assert (rows[0]["kicks"], rows[0]["hitouts"], rows[0]["hitouts_against"]) == (2, 0, 2)


def test_per_game_averages_divide_by_games_played(tmp_path):
    second_match = tmp_path / "second.csv"
    write_transactions(second_match, events=[_event(100, "KKLO", PAT), _event(110, "KKSH", PAT), _event(120, "KKIN", PAT)])
    con = duckdb.connect()
    load_transactions(con, second_match)
    # The same player's long kick again in a second match.
    con.execute("INSERT INTO events SELECT * REPLACE (match_id + 1 AS match_id) FROM events WHERE statistic_code = 'KKLO'")
    con.execute("INSERT INTO matches SELECT * REPLACE (match_id + 1 AS match_id) FROM matches")

    rows = player_stats(con, EventFilter(player="pat"), resolve_stats(["kicks"]), per_match=False, per_game=True)

    assert (rows[0]["games"], rows[0]["kicks"]) == (2, 2.0)  # 4 kicks over 2 games


def test_team_text_resolves_to_one_team_and_ambiguity_lists_the_candidates(con):
    from footylab.catalog import resolve_team

    con.execute("INSERT INTO matches SELECT * REPLACE ('Home FC Reserves' AS home_squad) FROM matches")

    assert resolve_team(con, "home fc") == "Home FC"  # exact wins over the longer name
    assert resolve_team(con, "away") == "Away FC"
    with pytest.raises(ValueError, match="Home FC, Home FC Reserves"):
        resolve_team(con, "home")


def test_every_stat_names_its_codes_and_how_it_was_verified():
    for stat in STATS.values():
        assert stat.codes and stat.description and stat.verified


def test_cli_rejects_an_unknown_stat_with_the_valid_names(capsys, tmp_path, con):
    exit_code = main(["stats", "player", "--stats", "kiks", "--db", str(tmp_path / "unused.duckdb")])

    assert exit_code == EXIT_USAGE
    assert "Valid: kicks" in capsys.readouterr().err


def test_cli_player_stats_sort_and_limit(tmp_path, capsys):
    db = str(tmp_path / "footylab.duckdb")
    main(["data", "load-transactions", str(write_transactions(tmp_path / "trx.csv")), "--db", db])
    capsys.readouterr()

    exit_code = main(["stats", "player", "--stats", "goals,behinds", "--sort", "goals", "--limit", "1", "--json", "--db", db])

    rows = json.loads(capsys.readouterr().out)
    assert exit_code == EXIT_OK
    assert [(row["player"], row["goals"], row["behinds"]) for row in rows] == [("Pat Home", 1, 0)]

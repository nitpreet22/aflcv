"""Loading transactions, stat codes and SportsCode tags, and the checks that run on them."""

from __future__ import annotations

import json

import duckdb
from conftest import write_transactions

from footylab import checks
from footylab.cli import EXIT_CHECK_FAILED, EXIT_MISSING_DATA, EXIT_OK, main
from footylab.ingest.sportscode import load_tags
from footylab.ingest.stat_codes import load_stat_codes
from footylab.ingest.transactions import load_transactions


def test_transactions_load_with_lowercase_columns_dates_and_integer_person_ids(transactions_csv):
    con = duckdb.connect()
    counts = load_transactions(con, transactions_csv)

    assert counts == {"events": 5, "matches": 1}
    goal = con.execute("SELECT match_date, person_id, truex FROM events WHERE statistic_code = 'GOAL'").fetchone()
    assert str(goal[0]) == "2025-03-16"
    assert goal[1] == 1009399 and isinstance(goal[1], int)
    assert goal[2] == 62.5
    assert con.execute("SELECT count(*) FROM events WHERE person_id IS NULL").fetchone()[0] == 3, "NA becomes NULL"


def test_scores_rebuild_from_goals_behinds_and_rushed_behinds(transactions_csv):
    con = duckdb.connect()
    load_transactions(con, transactions_csv)

    result = checks.check_scores_rebuild(con)

    assert result["passed"] is True
    assert result["matches_checked"] == 1


def test_score_check_reports_a_match_whose_final_score_disagrees(tmp_path):
    con = duckdb.connect()
    load_transactions(con, write_transactions(tmp_path / "wrong.csv", home_score=8))

    result = checks.check_scores_rebuild(con)

    assert result["passed"] is False
    assert result["mismatch_examples"][0]["home_score"] == 8
    assert result["mismatch_examples"][0]["home_points_from_events"] == 7


def test_stat_code_name_prefers_metadata_and_covers_both_sources(stat_code_files):
    xlsx, metadata = stat_code_files
    con = duckdb.connect()

    load_stat_codes(con, xlsx_path=xlsx, json_path=metadata)

    names = dict(con.execute("SELECT code, name FROM stat_codes").fetchall())
    assert names == {"BEHI": "Behind", "CEBO": "Centre Bounce", "GOAL": "Goal", "RUSH": "Rushed Behind"}


def test_utf16_sportscode_xml_loads_instances_and_labels(sportscode_xml_utf16):
    con = duckdb.connect()

    result = load_tags(con, sportscode_xml_utf16, match_id=900001)

    assert (result["tags"], result["tag_labels"]) == (2, 1)
    assert con.execute("SELECT start_s, code FROM tags WHERE instance_id = 1").fetchone() == (46.43, "Centre Bounces")
    assert con.execute("SELECT label_group, label_text FROM tag_labels").fetchone() == ("QTR", "1")


def test_loading_the_same_tag_content_twice_replaces_instead_of_duplicating(sportscode_xml_utf16, tmp_path):
    copy = tmp_path / "same_content_other_name.xml"
    copy.write_bytes(sportscode_xml_utf16.read_bytes())
    con = duckdb.connect()

    load_tags(con, sportscode_xml_utf16, match_id=900001)
    second = load_tags(con, copy, match_id=900001)

    assert second["replaced_earlier_load"] is True
    assert con.execute("SELECT count(*) FROM tags").fetchone()[0] == 2


def test_cli_loads_verifies_and_lists_matches_as_json(transactions_csv, stat_code_files, tmp_path, capsys):
    db = str(tmp_path / "footylab.duckdb")
    xlsx, metadata = stat_code_files

    assert main(["data", "load-transactions", str(transactions_csv), "--db", db]) == EXIT_OK
    assert main(["data", "load-codes", "--xlsx", str(xlsx), "--json-file", str(metadata), "--db", db]) == EXIT_OK
    capsys.readouterr()
    assert main(["data", "verify", "--db", db, "--json"]) == EXIT_OK
    verify = json.loads(capsys.readouterr().out)
    assert main(["matches", "list", "--team", "home", "--json", "--db", db]) == EXIT_OK
    matches = json.loads(capsys.readouterr().out)

    assert all(check["passed"] for check in verify)
    assert matches == [{"match_id": 900001, "match_date": "2025-03-16", "round": 1, "venue_name": "Test Oval",
                        "home_squad": "Home FC", "home_score": 7, "away_squad": "Away FC", "away_score": 1}]


def test_cli_verify_exits_4_when_a_check_fails(tmp_path, capsys):
    db = str(tmp_path / "footylab.duckdb")
    main(["data", "load-transactions", str(write_transactions(tmp_path / "wrong.csv", away_score=5)), "--db", db])

    assert main(["data", "verify", "--db", db]) == EXIT_CHECK_FAILED


def test_cli_without_a_database_exits_3_and_says_what_to_run(tmp_path, capsys):
    exit_code = main(["matches", "list", "--db", str(tmp_path / "missing.duckdb")])

    assert exit_code == EXIT_MISSING_DATA
    assert "footylab data load-transactions" in capsys.readouterr().err


def test_schema_for_an_unknown_table_names_the_known_tables(transactions_csv, tmp_path, capsys):
    db = str(tmp_path / "footylab.duckdb")
    main(["data", "load-transactions", str(transactions_csv), "--db", db])

    assert main(["data", "schema", "--table", "nope", "--db", db]) == EXIT_MISSING_DATA
    assert "Known tables: matches, events" in capsys.readouterr().err

"""The match report page, rendered from a hand-made gathered report (no database needed)."""

from __future__ import annotations

import datetime

from footylab import report

HOME, AWAY = "Melbourne", "GWS GIANTS"


def gathered(players=None) -> dict:
    return {
        "match_id": 1, "label": "match", "teams": [HOME, AWAY],
        "info": {"date": datetime.date(2025, 3, 16), "round": 1, "venue": "MCG", "home": HOME, "away": AWAY,
                 "home_score": 74, "away_score": 77},
        "shape": {HOME: {"all": {"minutes": 120.0, "centroid_m": -2.0, "metres_per_player_minute": 144.0}}},
        "ball_zone": [{"team": AWAY, "phase": "with the ball", "ball_in": "DM", "transactions": 50, "centroid_m": -9.0,
                       "length_m": 55.0, "width_m": 45.0},
                      {"team": HOME, "phase": "without the ball", "ball_in": "DM", "transactions": 40, "centroid_m": -30.0,
                       "length_m": 52.0, "width_m": 40.0}],
        "turnovers": [{"team": AWAY, "turnovers_lost": 81, "turnovers_won": 87},
                      {"team": HOME, "turnovers_lost": 87, "turnovers_won": 81}],
        "contests": [], "setups": [{"kind": "centre bounce", "team": HOME, "count": 26, "clearance_won": 0.38}],
        "players": players if players is not None else [], "paths": {},
    }


def test_the_page_has_the_score_a_dot_per_shape_and_the_method_notes():
    page = report.render(gathered())

    assert "<title>Melbourne v GWS GIANTS</title>" in page
    assert "Melbourne 74" in page and "GWS GIANTS 77" in page
    assert page.count("<circle") == 2                      # one dot per team / phase / zone row
    assert "10 of 26" in page                              # 0.38 of 26 centre-bounce clearances, rounded
    assert "How these numbers are made" in page
    assert "<script" not in page                           # a static page: it opens from disk


def test_tables_list_the_home_team_first():
    page = report.render(gathered())
    turnovers = page[page.index("After a turnover"):page.index("Numbers and pressure")]

    assert turnovers.index(HOME) < turnovers.index(AWAY)


def test_players_get_their_heatmaps_and_names_are_escaped():
    player = {"team": HOME, "number": "5", "player": "C. <b>Petracca</b>", "minutes_seen": 26.0, "share_of_window": 0.2,
              "metres_per_minute": 150.0, "high_speed_per_minute": 30.0, "median_up_m": 5.0}

    page = report.render(gathered([player]), heatmaps={(HOME, "5"): "heatmaps/melbourne-5.png"})

    assert "src='heatmaps/melbourne-5.png'" in page
    assert "<b>Petracca</b>" not in page and "&lt;b&gt;Petracca&lt;/b&gt;" in page


def test_without_number_reads_the_players_section_says_how_to_get_them():
    page = report.render(gathered([]))

    assert "No players are named" in page and "footylab objects numbers" in page

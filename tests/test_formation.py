"""Centre-bounce starting zones and counts (Laws of Australian Football 2025, Law 13.1, Diagram 2)."""

from footylab.objects.formation import (goal_square_of, goal_square_required, in_ten_metre_circle, players_per_team,
                                     ruck_team_end, zone_of)

LENGTH, WIDTH = 160.0, 141.0  # the MCG


def test_positions_fall_in_the_laws_zones():
    assert zone_of(0, 0, LENGTH, WIDTH) == "centre_square"
    assert zone_of(24, -24, LENGTH, WIDTH) == "centre_square"
    assert zone_of(0, -40, LENGTH, WIDTH) == "near_wing"     # straight out from the square's side
    assert zone_of(-20, 50, LENGTH, WIDTH) == "far_wing"
    assert zone_of(-70, 0, LENGTH, WIDTH) == "L_arc"         # 10 m out from the L goal
    assert zone_of(31, 0, LENGTH, WIDTH) == "R_arc"          # 49 m from the R goal line's centre
    assert zone_of(29, 0, LENGTH, WIDTH) == "between"        # 51 m out: outside the arc, past the square
    assert zone_of(0, 72, LENGTH, WIDTH) == "outside"        # past the boundary at the wing (half width 70.5)


def test_goal_squares_and_the_ten_metre_circle():
    assert goal_square_of(-78, 2, LENGTH) == "L"
    assert goal_square_of(75, -3, LENGTH) == "R"
    assert goal_square_of(-70, 0, LENGTH) is None            # 10 m out: past the kick-off line
    assert goal_square_of(-78, 4, LENGTH) is None            # wider than the goal posts
    assert in_ten_metre_circle(3, -3) and not in_ten_metre_circle(4, 4)


def test_the_six_six_six_counts_add_up_to_a_team_of_18_since_2019():
    counts = players_per_team(2025)
    assert counts == {"L_arc": 6, "R_arc": 6, "centre_square": 4, "near_wing": 1, "far_wing": 1, "between": 0}
    assert sum(counts.values()) == 18
    assert players_per_team(2018)["centre_square"] == 4 and players_per_team(2018)["L_arc"] is None
    assert goal_square_required(2025) and not goal_square_required(2026) and not goal_square_required(2018)


def test_a_ruck_defends_the_end_on_their_side_of_the_centre_line():
    assert ruck_team_end(-1.2) == "L" and ruck_team_end(0.8) == "R"

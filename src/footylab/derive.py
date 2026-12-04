"""Tables derived from `events` after every transaction load: attack directions and chains.

Coordinates in the export are fixed to the ground, not to the team in possession. Teams change
ends each quarter, so the direction a team attacks in a quarter is read from its own logical zones:
rows in its forward half (F50, AM) sit at the opposite sign of x to rows in its defensive half
(D50, DM). On 2025 data this agrees with 99.98% of rows and opponents always attack opposite ways.

A chain is the run of play from `initial_trx_id` to `final_trx_id` while one team (chain_squad)
has the ball. Chain end states as exported, and the outcome class each maps to:

  GOAL -> goal (6 points to the chain team)
  BEHI, RUSH -> behind (1 point to the chain team; RUSH is the opponent rushing it)
  TO (turnover), PC (possession change in a contest) -> turnover
  BU (ball up), OOB (out of bounds), ORUSH (the chain team rushed a behind: 1 point to the
  opponent) -> stoppage
  EOQ -> end_of_quarter
"""

from __future__ import annotations

import duckdb

from footylab.stats import HANDBALL_CODES, KICK_CODES

ATTACK_DIRECTIONS_SQL = """
CREATE OR REPLACE TABLE attack_directions AS
SELECT match_id, period, squad_name AS team,
       sign(sum(stdx * CASE WHEN zone_logical_afl IN ('F50', 'AM') THEN 1 ELSE -1 END))::INTEGER AS attack_sign
FROM events
WHERE stdx IS NOT NULL AND squad_name IS NOT NULL AND zone_logical_afl IN ('F50', 'AM', 'D50', 'DM')
GROUP BY ALL
"""

OUTCOME_BY_FINAL_STATE = {
    "GOAL": "goal", "BEHI": "behind", "RUSH": "behind", "TO": "turnover", "PC": "turnover",
    "BU": "stoppage", "OOB": "stoppage", "ORUSH": "stoppage", "EOQ": "end_of_quarter",
}
POINTS_BY_FINAL_STATE = {"GOAL": 6, "BEHI": 1, "RUSH": 1, "ORUSH": -1}


def _sql_map(mapping: dict, default: str) -> str:
    cases = " ".join(f"WHEN '{key}' THEN {value!r}" if isinstance(value, str) else f"WHEN '{key}' THEN {value}"
                     for key, value in mapping.items())
    return f"CASE final_state {cases} ELSE {default} END"


def _chains_sql() -> str:
    disposal_codes = ", ".join(f"'{code}'" for code in KICK_CODES + HANDBALL_CODES)
    return f"""
CREATE OR REPLACE TABLE chains AS
WITH chain_rows AS (
    SELECT * FROM events WHERE initial_trx_id IS NOT NULL
),
summary AS (
    SELECT match_id, initial_trx_id AS chain_id, any_value(final_trx_id) AS final_trx_id,
           any_value(chain_squad) AS team, any_value(initial_state) AS initial_state,
           any_value(final_state) AS final_state, any_value(zone_logical_initial) AS start_zone,
           any_value(final_zone_logical) AS final_zone, min(period) AS period,
           min(period_secs) AS start_secs, max(period_secs) AS end_secs,
           count(DISTINCT match_trx_id) AS events,
           count(*) FILTER (WHERE statistic_code IN ({disposal_codes}) AND squad_name = chain_squad) AS disposals,
           bool_or(statistic_code = 'IN50' AND squad_name = chain_squad) AS reached_inside_50,
           any_value(launch_player) AS launch_player,
           bool_or(statistic_code IN ('CBHO', 'BUHO', 'TIHO') AND squad_name = chain_squad) AS hitout_won,
           any_value(fullname) FILTER (WHERE statistic_code IN ('CBHO', 'BUHO', 'TIHO')) AS hitout_player,
           any_value(fullname) FILTER (
               WHERE statistic_code IN ('CBCL', 'BUCL', 'TICL') AND squad_name = chain_squad) AS clearance_player,
           any_value(fullname) FILTER (WHERE statistic_code IN ('GOAL', 'BEHI') AND squad_name = chain_squad) AS scorer,
           string_agg(DISTINCT fullname, ', ' ORDER BY fullname) FILTER (WHERE squad_name = chain_squad) AS players,
           -- chain-team rows with a named opponent pressuring (levels Corralling, Closing, Physical,
           -- Chasing; 'Set' and 'None' have no pressure player)
           count(*) FILTER (
               WHERE statistic_code IN ({disposal_codes}) AND pressure_player_id IS NOT NULL AND squad_name = chain_squad
           ) AS pressured_disposals
    FROM chain_rows GROUP BY match_id, initial_trx_id
),
running AS (  -- chain-team disposals so far at every row, in match order
    SELECT match_id, initial_trx_id AS chain_id, statistic_code, squad_name, chain_squad,
           count(*) FILTER (WHERE statistic_code IN ({disposal_codes}) AND squad_name = chain_squad) OVER (
               PARTITION BY match_id, initial_trx_id ORDER BY match_trx_id, sequence ROWS UNBOUNDED PRECEDING
           ) AS disposals_so_far
    FROM chain_rows
),
entries AS (  -- disposals the chain team needed to get the ball inside 50 (the entry kick included)
    SELECT match_id, chain_id, min(disposals_so_far) AS disposals_to_inside_50
    FROM running WHERE statistic_code = 'IN50' AND squad_name = chain_squad GROUP BY ALL
),
first_event AS (  -- the code of the event that started the chain
    SELECT match_id, match_trx_id AS chain_id, arg_min(statistic_code, sequence) AS initial_code
    FROM chain_rows WHERE match_trx_id = initial_trx_id GROUP BY ALL
),
last_event AS (
    SELECT match_id, initial_trx_id AS chain_id, arg_max(statistic_code, sequence) AS final_code
    FROM chain_rows WHERE match_trx_id = final_trx_id GROUP BY ALL
),
positions AS (  -- first and last located rows; some events (e.g. throw-ins) carry no position
    SELECT match_id, initial_trx_id AS chain_id,
           arg_min(stdx, match_trx_id * 100 + sequence) AS first_stdx,
           arg_min(stdy, match_trx_id * 100 + sequence) AS first_stdy,
           arg_max(stdx, match_trx_id * 100 + sequence) AS last_stdx,
           arg_max(stdy, match_trx_id * 100 + sequence) AS last_stdy
    FROM chain_rows WHERE stdx IS NOT NULL AND stdy IS NOT NULL GROUP BY ALL
),
scores AS (
    SELECT match_id, match_trx_id, squad_name, CASE statistic_code WHEN 'GOAL' THEN 6 ELSE 1 END AS points
    FROM events WHERE statistic_code IN ('GOAL', 'BEHI', 'RUSH')
),
margins AS (  -- chain team's score minus the opponent's before the chain started
    SELECT s.match_id, s.chain_id,
           coalesce(sum(CASE WHEN sc.squad_name = s.team THEN sc.points ELSE -sc.points END), 0) AS margin_at_start
    FROM summary AS s LEFT JOIN scores AS sc ON sc.match_id = s.match_id AND sc.match_trx_id < s.chain_id
    GROUP BY ALL
)
SELECT s.match_id, s.chain_id, s.final_trx_id, s.team,
       CASE WHEN s.team = m.home_squad THEN m.away_squad ELSE m.home_squad END AS opponent,
       s.team = m.home_squad AS is_home, s.period, s.start_secs, s.end_secs, s.end_secs - s.start_secs AS duration_s,
       s.initial_state, f.initial_code, s.start_zone,
       p.first_stdx * d.attack_sign AS start_x, p.first_stdy AS start_y,
       s.final_state, l.final_code, s.final_zone,
       p.last_stdx * d.attack_sign AS end_x, p.last_stdy AS end_y,
       s.events, s.disposals, s.reached_inside_50, n.disposals_to_inside_50, s.launch_player,
       s.hitout_won, s.hitout_player, s.clearance_player, s.scorer, s.players, s.pressured_disposals,
       {_sql_map(OUTCOME_BY_FINAL_STATE, "'other'")} AS outcome,
       {_sql_map(POINTS_BY_FINAL_STATE, "0")} AS points,
       g.margin_at_start
FROM summary AS s
JOIN matches AS m USING (match_id)
LEFT JOIN first_event AS f USING (match_id, chain_id)
LEFT JOIN last_event AS l USING (match_id, chain_id)
LEFT JOIN positions AS p USING (match_id, chain_id)
LEFT JOIN attack_directions AS d ON d.match_id = s.match_id AND d.period = s.period AND d.team = s.team
LEFT JOIN margins AS g USING (match_id, chain_id)
LEFT JOIN entries AS n USING (match_id, chain_id)
ORDER BY s.match_id, s.chain_id
"""


def build_derived_tables(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Rebuild attack_directions and chains from events and matches; returns row counts."""
    con.execute(ATTACK_DIRECTIONS_SQL)
    con.execute(_chains_sql())
    return {
        "attack_directions": con.execute("SELECT count(*) FROM attack_directions").fetchone()[0],
        "chains": con.execute("SELECT count(*) FROM chains").fetchone()[0],
    }

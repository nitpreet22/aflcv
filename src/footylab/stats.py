"""Player and team statistics counted from transaction codes.

Every stat is a count of `events` rows whose statistic_code is in a set, optionally limited to a
zone. The code sets were checked against the official per-player stats (via AFL Tables) for four
2025 matches (184 player-games); `verified` says how far each definition was checked.

Some codes are flags on another row rather than separate actions, and must not be counted
twice: KKGK (ground kick) and KKLA (kick long to advantage) sit beside a kick code, and MKPO (mark
play on) beside a mark code. Kick-ins without play-on (KISH, KILO, KILA, KIIN, KICL) aren't
kicks in official stats; after a play-on (KISE) the kick is coded as an ordinary kick.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb

from footylab.warehouse import require_tables


@dataclass(frozen=True)
class StatDefinition:
    name: str
    description: str
    codes: tuple[str, ...]
    zone_logical: str | None = None  # limit to events.zone_logical_afl, e.g. 'F50'
    verified: str = "matched official stats for all 184 players in four 2025 matches"


KICK_CODES = (
    "KKSH", "KKLO", "KKIN", "KKCL", "KKBW", "KKGKE", "KKGKI", "KKGKC",  # kicks in play
    "KBSH", "KBLO", "KBIN", "KBCL", "KBBW",  # kicks from a boundary restart
)
HANDBALL_CODES = ("HBEF", "HBIN", "HBCL", "HBBE")
MARK_CODES = ("MAUN", "MACO", "MAOL", "MAPA")
CONTESTED_POSSESSION_CODES = (
    "GEHA", "GEHC", "GELO", "GELC", "GERU",  # hardball and looseball gets, crumbs, ruck hard gets
    "MACO", "MAPA",  # contested and pack marks
    "FRFO", "FRFBB",  # free kicks won in a contest
    "KNONC", "GATHH",  # contested knock-ons, gathers from a hitout
)
UNCONTESTED_POSSESSION_CODES = ("HBRE", "MAUN", "MAOL", "GATH", "OGATH", "FRFOB")

STATS: dict[str, StatDefinition] = {
    stat.name: stat
    for stat in [
        StatDefinition("kicks", "Kicks, excluding kick-ins without play-on.", KICK_CODES),
        StatDefinition("handballs", "Handballs.", HANDBALL_CODES),
        StatDefinition("disposals", "Kicks plus handballs.", KICK_CODES + HANDBALL_CODES),
        StatDefinition("marks", "Marks of every kind.", MARK_CODES),
        StatDefinition("contested_marks", "Contested and pack marks.", ("MACO", "MAPA")),
        StatDefinition("marks_inside_50", "Marks in the forward 50.", MARK_CODES, zone_logical="F50"),
        StatDefinition("goals", "Goals.", ("GOAL",)),
        StatDefinition("behinds", "Behinds kicked (rushed behinds are team-only).", ("BEHI",)),
        StatDefinition("goal_assists", "Goal assists.", ("GOAS",)),
        StatDefinition("hitouts", "Ruck hitouts at centre bounces, ball-ups and throw-ins.", ("CBHO", "BUHO", "TIHO")),
        StatDefinition("tackles", "Tackles, including tackles on disposal and run-down tackles.",
                       ("TACK", "TACKY", "TACKD", "RDTAD", "RDTDK")),
        StatDefinition("inside_50s", "Disposals into the forward 50.", ("IN50",)),
        StatDefinition("rebound_50s", "Disposals out of the defensive 50.", ("RE50",)),
        StatDefinition("clearances", "Clearances from centre bounces, ball-ups and throw-ins.", ("CBCL", "BUCL", "TICL")),
        StatDefinition("frees_for", "Free kicks awarded.", ("FRFO", "FRFNO", "FRFOB", "FRFBB")),
        StatDefinition("frees_against", "Free kicks conceded.", ("FRAG", "FRABB")),
        StatDefinition("contested_possessions", "Possessions won in a contest.", CONTESTED_POSSESSION_CODES),
        StatDefinition("uncontested_possessions", "Possessions won without a contest.", UNCONTESTED_POSSESSION_CODES),
        StatDefinition(
            "clangers", "Errors: clanger kicks and handballs, frees and 50 m penalties against, no-pressure errors, dropped marks.",
            ("KKCL", "HBCL", "KKGKC", "FRAG", "FR50", "NPER", "MADR"),
            verified="matched official stats for 170 of 184 players in four matches; official is 1 higher for the rest",
        ),
        StatDefinition("one_percenters", "Spoils, smothers, knock-ons, blocks, and pressure and other credits.",
                       ("SPOI", "SMOTH", "KNON", "KNONC", "BLOC", "PCRE", "CRED"),
                       verified="matched official stats for 183 of 184 players in four matches"),
        StatDefinition("bounces", "Running bounces.", ("BOUN",)),
        # Not in the official per-player tables; defined from the code names only.
        StatDefinition("centre_clearances", "Clearances from centre bounces.", ("CBCL",), verified="code names only"),
        StatDefinition("stoppage_clearances", "Clearances from ball-ups and throw-ins.", ("BUCL", "TICL"),
                       verified="code names only"),
        StatDefinition("hitouts_to_advantage", "Hitouts that went to a teammate's advantage.",
                       ("CBHAD", "BUHAD", "TIHAD"), verified="code names only"),
        StatDefinition("ruck_contests", "Ruck contests attended at centre bounces, ball-ups and throw-ins.",
                       ("CBVS", "BUVS", "TIVS"), verified="code names only"),
        StatDefinition("spoils", "Spoils.", ("SPOI",), verified="code names only"),
        StatDefinition("one_on_one_contests_defending", "One-on-one marking contests as the defender (any result).",
                       ("CNTSD",), verified="code names only"),
        StatDefinition("rushed_behinds", "Rushed behinds credited to the team (team stats only; no player).",
                       ("RUSH",), verified="rebuilds final scores for all 2025 matches"),
    ]
}

DEFAULT_STATS = ("disposals", "kicks", "handballs", "marks", "goals", "behinds", "tackles", "hitouts",
                 "clearances", "inside_50s", "contested_possessions")


def stat_catalogue() -> list[dict]:
    """Every stat with its codes, for `footylab stats list`."""
    return [
        {
            "stat": stat.name,
            "description": stat.description,
            "codes": ",".join(stat.codes),
            "zone_logical": stat.zone_logical or "",
            "verified": stat.verified,
        }
        for stat in STATS.values()
    ]


def resolve_stats(names: list[str] | None) -> list[StatDefinition]:
    """Look up stat names; unknown names raise ValueError listing the valid ones."""
    if not names:
        return [STATS[name] for name in DEFAULT_STATS]
    unknown = [name for name in names if name not in STATS]
    if unknown:
        raise ValueError(f"Unknown stat(s) {', '.join(unknown)}. Valid: {', '.join(STATS)}")
    return [STATS[name] for name in names]


def _count_expression(stat: StatDefinition, *, per_game: bool = False) -> str:
    """SQL counting a stat's rows in a group; per_game divides by the group's distinct matches."""
    codes = ", ".join(f"'{code}'" for code in stat.codes)
    condition = f"statistic_code IN ({codes})"
    if stat.zone_logical:
        condition += f" AND zone_logical_afl = '{stat.zone_logical}'"
    count = f"count(*) FILTER (WHERE {condition})"
    if per_game:
        return f"round({count} / count(DISTINCT e.match_id), 2) AS {stat.name}"
    return f"{count} AS {stat.name}"


@dataclass
class EventFilter:
    """Which matches and rows to count. Unset fields don't filter."""

    match_id: int | None = None
    season: int | None = None
    round_number: int | None = None
    team: str | None = None  # exact squad_name; resolve user text with catalog.resolve_team
    player: str | None = None  # case-insensitive substring of fullname, or an exact person_id

    def where_clause(self) -> tuple[str, list]:
        conditions, parameters = [], []
        if self.match_id is not None:
            conditions.append("e.match_id = ?")
            parameters.append(self.match_id)
        if self.season is not None:
            conditions.append("m.season = ?")
            parameters.append(self.season)
        if self.round_number is not None:
            conditions.append("m.round = ?")
            parameters.append(self.round_number)
        if self.team:
            conditions.append("e.squad_name = ?")
            parameters.append(self.team)
        if self.player:
            if self.player.isdigit():
                conditions.append("e.person_id = ?")
                parameters.append(int(self.player))
            else:
                conditions.append("e.fullname ILIKE ?")
                parameters.append(f"%{self.player}%")
        return (" AND ".join(conditions) or "TRUE"), parameters


def _rows(cursor: duckdb.DuckDBPyConnection) -> list[dict]:
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def player_stats(
    con: duckdb.DuckDBPyConnection,
    event_filter: EventFilter,
    stats: list[StatDefinition],
    *,
    per_match: bool,
    per_game: bool = False,
    sort_by: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """One row per player per match (per_match=True), or per player over all matching games:
    totals, or averages per game with per_game=True."""
    require_tables(con, "events", "matches")
    where, parameters = event_filter.where_clause()
    counts = ",\n            ".join(_count_expression(stat, per_game=per_game and not per_match) for stat in stats)
    if per_match:
        keys = "e.match_id, m.match_date, m.round, e.person_id, e.fullname AS player, e.squad_name AS team, e.opp_squad AS opponent"
        group = "e.match_id, m.match_date, m.round, e.person_id, e.fullname, e.squad_name, e.opp_squad"
        games = ""
    else:
        keys = "e.person_id, any_value(e.fullname) AS player, string_agg(DISTINCT e.squad_name, '/') AS team"
        group = "e.person_id"
        games = "count(DISTINCT e.match_id) AS games,"
    order = f"{sort_by} DESC, player" if sort_by else ("m.match_date, player" if per_match else "player")
    if sort_by and sort_by not in {stat.name for stat in stats}:
        raise ValueError(f"--sort {sort_by} must be one of the requested stats: {', '.join(s.name for s in stats)}")
    sql = f"""
        SELECT {keys}, {games}
            {counts}
        FROM events AS e JOIN matches AS m USING (match_id)
        WHERE e.person_id IS NOT NULL AND {where}
        GROUP BY {group}
        ORDER BY {order}
        {f'LIMIT {int(limit)}' if limit else ''}
    """
    return _rows(con.execute(sql, parameters))


def team_stats(
    con: duckdb.DuckDBPyConnection,
    event_filter: EventFilter,
    stats: list[StatDefinition],
    *,
    per_match: bool,
    per_game: bool = False,
) -> list[dict]:
    """One row per team per match, or per team over all matching games (totals, or per-game
    averages with per_game=True), with the opponent's numbers as <stat>_against."""
    require_tables(con, "events", "matches")
    team_filter = EventFilter(**{**vars(event_filter), "team": None, "player": None})
    where, parameters = team_filter.where_clause()
    counts = ",\n            ".join(_count_expression(stat) for stat in stats)
    names = [stat.name for stat in stats]
    per_team_match = f"""
        SELECT e.match_id, m.match_date, m.round, e.squad_name AS team, e.opp_squad AS opponent,
            {counts}
        FROM events AS e JOIN matches AS m USING (match_id)
        WHERE e.squad_name IS NOT NULL AND {where}
        GROUP BY ALL
    """
    against = ", ".join(f"o.{name} AS {name}_against" for name in names)
    joined = f"""
        WITH t AS ({per_team_match})
        SELECT t.*, {against}
        FROM t LEFT JOIN t AS o ON o.match_id = t.match_id AND o.team = t.opponent
    """
    team_condition, team_parameters = "TRUE", []
    if event_filter.team:
        team_condition, team_parameters = "team = ?", [event_filter.team]
    if per_match:
        sql = f"SELECT * FROM ({joined}) WHERE {team_condition} ORDER BY match_date, team"
    else:
        combine = "round(avg({0}), 2)" if per_game else "sum({0})"
        totals = ", ".join(
            f"{combine.format(name)} AS {name}, {combine.format(name + '_against')} AS {name}_against" for name in names
        )
        sql = f"""
            SELECT team, count(*) AS games, {totals}
            FROM ({joined}) WHERE {team_condition}
            GROUP BY team ORDER BY team
        """
    return _rows(con.execute(sql, parameters + team_parameters))

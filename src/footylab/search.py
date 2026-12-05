"""Finding possession chains: exact filters, free-text search, and "chains like this one".

A chain is referred to as "<match_id>:<chain_id>", e.g. "166431312:6300"; every result carries
that reference, so it can be passed straight to `footylab clips make --chains`.

- find_chains: exact filters on the chains table (start, outcome, zone, hitout won, inside 50
  within n disposals, players involved, ...) plus an optional raw SQL condition. Use this for
  anything with counts, order or zones; it is exact.
- text_search: BM25 over a one-line description of every chain (who, how it started, what
  happened, how it ended, event names). For fuzzy recall when the words don't map to a filter.
- similar_chains: nearest neighbours of one chain by start and end position, shape (duration,
  disposals, pressure), start/end state and the mix of events in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from footylab.warehouse import MissingDataError, existing_tables, require_tables

RESULT_COLUMNS = """
    c.match_id || ':' || c.chain_id AS chain, c.team, c.opponent, c.period,
    printf('%02d:%02d', c.start_secs // 60, c.start_secs % 60) AS clock, c.duration_s, c.initial_state, c.start_zone,
    c.outcome, c.final_zone AS end_zone, c.points, c.disposals, c.disposals_to_inside_50, c.pressured_disposals, c.hitout_player,
    c.clearance_player, c.scorer, round(c.start_secs + o.offset_s, 1) AS video_s
"""
FROM_CHAINS = """
FROM chains AS c
JOIN matches AS m USING (match_id)
LEFT JOIN sync_offsets AS o ON o.match_id = c.match_id AND o.period = c.period
"""

INITIAL_STATES = {"cb": "CB", "bu": "BU", "ti": "TI", "ki": "KI", "pg": "PG"}
OUTCOMES = ("goal", "behind", "turnover", "stoppage", "end_of_quarter", "score")
ZONES = ("D50", "DM", "AM", "F50", "CB")


def parse_chain_ref(ref: str) -> tuple[int, int]:
    try:
        match_id, chain_id = ref.split(":")
        return int(match_id), int(chain_id)
    except ValueError:
        raise ValueError(f"Chain reference '{ref}' should look like <match_id>:<chain_id>, e.g. 166431312:6300") from None


@dataclass
class ChainFilter:
    """Exact conditions on chains. Unset fields don't filter. `team` must be an exact squad name."""

    match_id: int | None = None
    season: int | None = None
    round_number: int | None = None
    team: str | None = None
    periods: list[int] = field(default_factory=list)
    starts: list[str] = field(default_factory=list)  # cb, bu, ti, ki, pg
    outcomes: list[str] = field(default_factory=list)  # goal, behind, turnover, stoppage, end_of_quarter, score
    start_zones: list[str] = field(default_factory=list)  # D50, DM, AM, F50, CB
    end_zones: list[str] = field(default_factory=list)  # where the chain ended, same zone names
    hitout_won: bool | None = None
    reached_inside_50: bool | None = None
    inside_50_within: int | None = None  # went inside 50 within this many chain-team disposals
    min_disposals: int | None = None
    max_disposals: int | None = None
    min_pressured: int | None = None  # at least this many chain-team disposals under pressure
    involving: str | None = None  # part of a chain-team player's name
    where: str | None = None  # raw SQL over chains (alias c) and matches (alias m)

    def where_clause(self) -> tuple[str, list]:
        conditions, parameters = ["c.team IS NOT NULL"], []

        def add(condition: str, *values) -> None:
            conditions.append(condition)
            parameters.extend(values)

        if self.match_id is not None:
            add("c.match_id = ?", self.match_id)
        if self.season is not None:
            add("m.season = ?", self.season)
        if self.round_number is not None:
            add("m.round = ?", self.round_number)
        if self.team:
            add("c.team = ?", self.team)
        if self.periods:
            add(f"c.period IN ({', '.join('?' for _ in self.periods)})", *self.periods)
        if self.starts:
            unknown = [start for start in self.starts if start.lower() not in INITIAL_STATES]
            if unknown:
                raise ValueError(f"Unknown start(s) {unknown}. Valid: {', '.join(INITIAL_STATES)}")
            states = [INITIAL_STATES[start.lower()] for start in self.starts]
            add(f"c.initial_state IN ({', '.join('?' for _ in states)})", *states)
        if self.outcomes:
            unknown = [outcome for outcome in self.outcomes if outcome not in OUTCOMES]
            if unknown:
                raise ValueError(f"Unknown outcome(s) {unknown}. Valid: {', '.join(OUTCOMES)}")
            expanded = {o for outcome in self.outcomes for o in (("goal", "behind") if outcome == "score" else (outcome,))}
            add(f"c.outcome IN ({', '.join('?' for _ in expanded)})", *sorted(expanded))
        for column, requested in (("c.start_zone", self.start_zones), ("c.final_zone", self.end_zones)):
            if requested:
                zones = [zone.upper() for zone in requested]
                unknown = [zone for zone in zones if zone not in ZONES]
                if unknown:
                    raise ValueError(f"Unknown zone(s) {unknown}. Valid: {', '.join(ZONES)}")
                add(f"{column} IN ({', '.join('?' for _ in zones)})", *zones)
        if self.hitout_won is not None:
            add("c.hitout_won = ?", self.hitout_won)
        if self.reached_inside_50 is not None:
            add("c.reached_inside_50 = ?", self.reached_inside_50)
        if self.inside_50_within is not None:
            add("c.disposals_to_inside_50 <= ?", self.inside_50_within)
        if self.min_disposals is not None:
            add("c.disposals >= ?", self.min_disposals)
        if self.max_disposals is not None:
            add("c.disposals <= ?", self.max_disposals)
        if self.min_pressured is not None:
            add("c.pressured_disposals >= ?", self.min_pressured)
        if self.involving:
            add("c.players ILIKE ?", f"%{self.involving}%")
        if self.where:
            conditions.append(f"({self.where})")
        return " AND ".join(conditions), parameters


def _sync_table_exists(con: duckdb.DuckDBPyConnection) -> None:
    """Results show video_s from sync_offsets. If no match was synced yet, stand in an empty
    temporary table (only then: a temporary table would hide a real one)."""
    if "sync_offsets" not in existing_tables(con):
        con.execute(
            "CREATE TEMP TABLE IF NOT EXISTS sync_offsets AS "
            "SELECT NULL::BIGINT AS match_id, NULL::INTEGER AS period, NULL::DOUBLE AS offset_s WHERE FALSE"
        )


def _records(cursor: duckdb.DuckDBPyConnection) -> list[dict]:
    columns = [description[0] for description in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def find_chains(con: duckdb.DuckDBPyConnection, chain_filter: ChainFilter, *, limit: int | None = 50) -> dict:
    """Chains matching every condition, in match order, with the total count before the limit."""
    require_tables(con, "chains", "matches")
    _sync_table_exists(con)
    where, parameters = chain_filter.where_clause()
    total = con.execute(f"SELECT count(*) {FROM_CHAINS} WHERE {where}", parameters).fetchone()[0]
    rows = _records(con.execute(
        f"SELECT {RESULT_COLUMNS} {FROM_CHAINS} WHERE {where} ORDER BY c.match_id, c.chain_id "
        f"{f'LIMIT {int(limit)}' if limit else ''}",
        parameters,
    ))
    return {"total": total, "returned": len(rows), "chains": rows}


# ---------------------------------------------------------------------------------------------
# Free-text search

STATE_WORDS = {"CB": "a centre bounce", "BU": "a ball-up", "TI": "a throw-in", "KI": "a kick-in",
               "PG": "a possession gain"}
ZONE_WORDS = {"D50": "defensive 50", "DM": "defensive midfield", "AM": "attacking midfield", "F50": "forward 50",
              "CB": "centre square"}
OUTCOME_WORDS = {"goal": "a goal", "behind": "a behind", "turnover": "a turnover", "stoppage": "a stoppage",
                 "end_of_quarter": "the end of the quarter"}


def describe_chain(chain: pd.Series, event_names: str, initial_event_name: str | None) -> str:
    """One plain-English line about a chain, used as its searchable text."""
    clock = f"{int(chain.start_secs) // 60:02d}:{int(chain.start_secs) % 60:02d}"
    zone = ZONE_WORDS.get(chain.start_zone, "midfield")
    start = STATE_WORDS.get(chain.initial_state, "play")
    parts = [f"Q{chain.period} {clock} {chain.team} v {chain.opponent}: {chain.team} chain from {start} in the {zone}"]
    if chain.initial_state == "PG" and initial_event_name:
        # A possession gain wins the ball back from the opponent in general play.
        parts.append(f"won the ball back (intercept): {initial_event_name}")
    if isinstance(chain.hitout_player, str):
        side = f"{chain.team} ruck" if chain.hitout_won else "the opposition ruck"
        parts.append(f"{side} {chain.hitout_player} won the hitout")
    if isinstance(chain.clearance_player, str):
        parts.append(f"{chain.clearance_player} cleared it")
    parts.append(f"{chain.disposals} disposals, {chain.pressured_disposals} under pressure")
    if isinstance(chain.final_zone, str) and chain.outcome in ("turnover", "stoppage"):
        parts.append(f"lost it in the {ZONE_WORDS.get(chain.final_zone, 'midfield')}"
                     if chain.outcome == "turnover" else f"stopped in the {ZONE_WORDS.get(chain.final_zone, 'midfield')}")
    if chain.reached_inside_50:
        parts.append(f"went inside 50 after {int(chain.disposals_to_inside_50)} disposals")
    ending = f"ended in {OUTCOME_WORDS.get(chain.outcome, chain.outcome)}"
    if isinstance(chain.scorer, str):
        ending += f" by {chain.scorer}"
    parts.append(ending)
    margin = int(chain.margin_at_start)
    parts.append("scores level" if margin == 0 else (f"leading by {margin}" if margin > 0 else f"trailing by {-margin}"))
    parts.append(f"events: {event_names}")
    if isinstance(chain.players, str):
        parts.append(f"players: {chain.players}")
    return "; ".join(parts) + "."


def build_text_index(con: duckdb.DuckDBPyConnection) -> dict:
    """(Re)build chain_text (one description per chain) and its BM25 full-text index."""
    require_tables(con, "chains", "events")
    # Event names read better than codes ("contested mark" vs "MACO"); fall back to codes without a dictionary.
    if "stat_codes" in existing_tables(con):
        names, join_codes = "coalesce(lower(s.name), e.statistic_code)", "LEFT JOIN stat_codes AS s ON s.code = e.statistic_code"
    else:
        names, join_codes = "e.statistic_code", ""
    events = con.execute(
        f"""
        SELECT e.match_id, e.initial_trx_id AS chain_id, string_agg(DISTINCT {names}, ', ') AS event_names,
               arg_min({names}, e.match_trx_id * 100 + e.sequence) AS initial_event_name
        FROM events AS e {join_codes}
        WHERE e.initial_trx_id IS NOT NULL AND e.squad_name = e.chain_squad
        GROUP BY ALL
        """
    ).df()
    chains = con.execute("SELECT * FROM chains WHERE team IS NOT NULL").df().merge(
        events, on=["match_id", "chain_id"], how="left"
    )
    chains["event_names"] = chains["event_names"].fillna("")
    documents = pd.DataFrame(
        {
            "doc_id": chains["match_id"].astype(str) + ":" + chains["chain_id"].astype(str),
            "match_id": chains["match_id"],
            "chain_id": chains["chain_id"],
            "description": [
                describe_chain(row, row.event_names, row.initial_event_name) for row in chains.itertuples(index=False)
            ],
        }
    )
    con.register("chain_documents", documents)
    con.execute("CREATE OR REPLACE TABLE chain_text AS SELECT * FROM chain_documents")
    con.unregister("chain_documents")
    _load_fts(con)
    con.execute("PRAGMA create_fts_index('chain_text', 'doc_id', 'description', overwrite = 1)")
    return {"chain_text": len(documents)}


def _load_fts(con: duckdb.DuckDBPyConnection) -> None:
    try:
        con.execute("INSTALL fts")
        con.execute("LOAD fts")
    except duckdb.Error as error:
        raise MissingDataError(f"DuckDB's full-text extension (fts) isn't available: {error}") from None


def text_search(con: duckdb.DuckDBPyConnection, query: str, chain_filter: ChainFilter, *, k: int = 20) -> dict:
    """Chains whose description best matches the query words (BM25), within the filter."""
    require_tables(con, "chains")
    if "chain_text" not in existing_tables(con):
        raise MissingDataError("No text index yet; run `footylab search index`.")
    _load_fts(con)
    _sync_table_exists(con)
    where, parameters = chain_filter.where_clause()
    rows = _records(con.execute(
        f"""
        WITH scored AS (
            SELECT match_id, chain_id, description, fts_main_chain_text.match_bm25(doc_id, ?) AS score
            FROM chain_text
        )
        SELECT round(t.score, 3) AS score, {RESULT_COLUMNS}, t.description
        {FROM_CHAINS} JOIN scored AS t ON t.match_id = c.match_id AND t.chain_id = c.chain_id
        WHERE t.score IS NOT NULL AND {where}
        ORDER BY t.score DESC LIMIT {int(k)}
        """,
        [query, *parameters],
    ))
    return {"query": query, "returned": len(rows), "chains": rows}


# ---------------------------------------------------------------------------------------------
# Similar chains

SIMILARITY_CATEGORICAL = ["initial_state", "outcome", "start_zone", "final_zone"]


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


def _chain_vectors(chains: pd.DataFrame, codes: pd.DataFrame) -> np.ndarray:
    """Three equally weighted blocks, each scaled to unit length: shape, states, and event mix."""
    shape = pd.DataFrame({
        "start_x": chains["start_x"], "abs_start_y": chains["start_y"].abs(), "end_x": chains["end_x"],
        "abs_end_y": chains["end_y"].abs(), "duration_s": chains["duration_s"].clip(upper=120),
        "disposals": chains["disposals"], "pressured_disposals": chains["pressured_disposals"],
        "reached_inside_50": chains["reached_inside_50"].astype(float),
    })
    shape = shape.fillna(shape.median())
    shape = (shape - shape.mean()) / shape.std(ddof=0).replace(0, 1)
    states = pd.get_dummies(chains[SIMILARITY_CATEGORICAL].fillna("unknown")).astype(float)
    # Event mix: TF-IDF weighted counts of the chain team's statistic codes.
    counts = codes.reindex(chains.index).fillna(0).to_numpy(dtype=float)
    document_frequency = (counts > 0).sum(axis=0)
    idf = np.log((1 + len(counts)) / (1 + document_frequency)) + 1
    blocks = [_unit_rows(shape.to_numpy()), _unit_rows(states.to_numpy()), _unit_rows(counts * idf)]
    return _unit_rows(np.hstack(blocks))


def similar_chains(
    con: duckdb.DuckDBPyConnection, ref: str, chain_filter: ChainFilter, *, k: int = 10
) -> dict:
    """The k chains most like `ref` (cosine similarity), among chains matching the filter."""
    require_tables(con, "chains", "events")
    _sync_table_exists(con)
    match_id, chain_id = parse_chain_ref(ref)
    where, parameters = chain_filter.where_clause()
    candidates = con.execute(
        f"SELECT c.* {FROM_CHAINS} WHERE ({where}) OR (c.match_id = ? AND c.chain_id = ?)",
        [*parameters, match_id, chain_id],
    ).df()
    target = candidates.index[(candidates["match_id"] == match_id) & (candidates["chain_id"] == chain_id)]
    if len(target) == 0:
        raise MissingDataError(f"No chain {ref} with a team in possession.")
    codes = con.execute(
        """
        SELECT e.match_id, e.initial_trx_id AS chain_id, e.statistic_code, count(*) AS n
        FROM events AS e JOIN chains AS c ON c.match_id = e.match_id AND c.chain_id = e.initial_trx_id
        WHERE e.squad_name = e.chain_squad GROUP BY ALL
        """
    ).df().pivot_table(index=["match_id", "chain_id"], columns="statistic_code", values="n", fill_value=0)
    keyed = candidates.set_index(["match_id", "chain_id"])
    code_matrix = codes.reindex(keyed.index).fillna(0).reset_index(drop=True)
    vectors = _chain_vectors(candidates, code_matrix)
    similarity = vectors @ vectors[target[0]]
    order = [index for index in np.argsort(-similarity) if index != target[0]][:k]
    refs = [(int(candidates.loc[i, "match_id"]), int(candidates.loc[i, "chain_id"])) for i in order]
    rows_by_ref = {}
    if refs:
        values = ", ".join("(?, ?)" for _ in refs)
        rows = _records(con.execute(
            f"SELECT {RESULT_COLUMNS} {FROM_CHAINS} WHERE (c.match_id, c.chain_id) IN ({values})",
            [value for pair in refs for value in pair],
        ))
        rows_by_ref = {row["chain"]: row for row in rows}
    results = []
    for index, (m_id, c_id) in zip(order, refs):
        row = rows_by_ref[f"{m_id}:{c_id}"]
        results.append({"similarity": round(float(similarity[index]), 3), **row})
    reference = _records(con.execute(
        f"SELECT {RESULT_COLUMNS} {FROM_CHAINS} WHERE c.match_id = ? AND c.chain_id = ?", [match_id, chain_id]
    ))[0]
    return {"reference": reference, "returned": len(results), "chains": results}

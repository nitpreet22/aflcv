"""Line up transaction times with the match video: one offset per quarter.

Club exports cut the breaks out of the video, so within a quarter the video runs in step with the
game clock: video_s = period_secs + offset(period). An offset is found by matching anchor moments
seen in both sources. The default anchors are centre bounces: chains that start with a centre
bounce or throw-up in the transactions, and "Centre Bounces" instances (with a QTR or Quarter
label) in the SportsCode tags.

The two lists don't pair one-to-one (a tagger can skip a bounce; a chain can restart), so each
quarter's offset is chosen by voting: every (tag, event) pair proposes an offset, and the one that
lines up the most anchors within the tolerance wins. Its median difference is the offset.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import duckdb

from footylab.warehouse import MissingDataError, require_tables

DEFAULT_TAG_CODE = "Centre Bounces"
QUARTER_LABEL_GROUPS = ("QTR", "Quarter")
MIN_MATCHED_ANCHORS = 2


@dataclass
class PeriodFit:
    period: int
    offset_s: float | None
    anchors_matched: int
    tag_anchors: int
    event_anchors: int
    max_residual_s: float | None


def tag_anchor_times(con: duckdb.DuckDBPyConnection, match_id: int, tag_code: str) -> dict[int, list[float]]:
    """Tag start times (video seconds) per quarter for one tag code."""
    require_tables(con, "tags", "tag_labels")
    groups = ", ".join(f"'{group}'" for group in QUARTER_LABEL_GROUPS)
    rows = con.execute(
        f"""
        SELECT DISTINCT TRY_CAST(l.label_text AS INTEGER) AS period, t.start_s
        FROM tags AS t
        JOIN tag_labels AS l USING (source_sha256, instance_id)
        WHERE t.match_id = ? AND t.code = ? AND l.label_group IN ({groups})
        ORDER BY 1, 2
        """,
        [match_id, tag_code],
    ).fetchall()
    times: dict[int, list[float]] = {}
    for period, start_s in rows:
        if period is not None:
            times.setdefault(period, []).append(start_s)
    return times


def centre_bounce_times(con: duckdb.DuckDBPyConnection, match_id: int) -> dict[int, list[float]]:
    """Game-clock seconds of every chain that starts with a centre bounce or throw-up, per quarter."""
    require_tables(con, "events")
    rows = con.execute(
        """
        SELECT DISTINCT period, period_secs FROM events
        WHERE match_id = ? AND match_trx_id = initial_trx_id AND statistic_code IN ('CEBO', 'CETU')
        ORDER BY 1, 2
        """,
        [match_id],
    ).fetchall()
    times: dict[int, list[float]] = {}
    for period, period_secs in rows:
        times.setdefault(period, []).append(float(period_secs))
    return times


def fit_offset(tag_times: list[float], event_times: list[float], tolerance_s: float) -> tuple[float | None, int, float | None]:
    """Vote for the offset (tag - event) that matches the most anchors; return (offset, matched, max residual)."""
    best: tuple[int, float, float] | None = None  # (matched, -spread, offset)
    for tag_time in tag_times:
        for event_time in event_times:
            candidate = tag_time - event_time
            differences = _matched_differences(tag_times, event_times, candidate, tolerance_s)
            spread = max(abs(d - candidate) for d in differences)
            score = (len(differences), -spread, candidate)
            if best is None or score[:2] > best[:2]:
                best = score
    if best is None or best[0] < MIN_MATCHED_ANCHORS:
        return None, (best[0] if best else 0), None
    differences = _matched_differences(tag_times, event_times, best[2], tolerance_s)
    offset = statistics.median(differences)
    return offset, len(differences), max(abs(d - offset) for d in differences)


def _matched_differences(tag_times: list[float], event_times: list[float], offset: float, tolerance_s: float) -> list[float]:
    """For each tag, the difference to its nearest event if that lies within tolerance of `offset`."""
    differences = []
    for tag_time in tag_times:
        nearest = min(event_times, key=lambda event_time: abs(tag_time - event_time - offset))
        if abs(tag_time - nearest - offset) <= tolerance_s:
            differences.append(tag_time - nearest)
    return differences


def fit_match(
    con: duckdb.DuckDBPyConnection, match_id: int, *, tag_code: str = DEFAULT_TAG_CODE, tolerance_s: float = 1.5
) -> list[PeriodFit]:
    tags = tag_anchor_times(con, match_id, tag_code)
    if not tags:
        raise MissingDataError(
            f"No '{tag_code}' tags with a quarter label for match {match_id}. Load them with "
            "`footylab data load-tags <xml> --match <id>`, or pick another --tag-code."
        )
    events = centre_bounce_times(con, match_id)
    fits = []
    for period in sorted(set(tags) | set(events)):
        tag_times, event_times = tags.get(period, []), events.get(period, [])
        offset, matched, residual = fit_offset(tag_times, event_times, tolerance_s) if tag_times and event_times else (None, 0, None)
        fits.append(PeriodFit(period, offset, matched, len(tag_times), len(event_times), residual))
    return fits


def save_fits(con: duckdb.DuckDBPyConnection, match_id: int, fits: list[PeriodFit], method: str) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS sync_offsets (
            match_id BIGINT, period INTEGER,
            offset_s DOUBLE,  -- match video seconds = period_secs + offset_s
            method VARCHAR, anchors_matched INTEGER, tag_anchors INTEGER, event_anchors INTEGER,
            max_residual_s DOUBLE, PRIMARY KEY (match_id, period)
        )
        """
    )
    con.execute("DELETE FROM sync_offsets WHERE match_id = ?", [match_id])
    for fit in fits:
        if fit.offset_s is not None:
            con.execute(
                "INSERT INTO sync_offsets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [match_id, fit.period, fit.offset_s, method, fit.anchors_matched, fit.tag_anchors,
                 fit.event_anchors, fit.max_residual_s],
            )


def period_offsets(con: duckdb.DuckDBPyConnection, match_id: int) -> dict[int, float]:
    """Saved offsets per quarter; MissingDataError if the match was never synced."""
    require_tables(con, "sync_offsets")
    offsets = dict(con.execute("SELECT period, offset_s FROM sync_offsets WHERE match_id = ?", [match_id]).fetchall())
    if not offsets:
        raise MissingDataError(f"Match {match_id} has no sync offsets; run `footylab sync fit --match {match_id}`.")
    return offsets

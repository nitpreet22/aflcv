"""Small synthetic inputs in the real export formats, so tests never need the licensed data."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from footylab.ingest.transactions import load_transactions
from footylab.media import find_ffmpeg
from footylab.sync import PeriodFit, save_fits
from footylab.videos import add_video
from footylab.warehouse import MissingDataError

TRANSACTION_COLUMNS = [
    "MATCH_ID", "MATCH_DATE", "MATCH_TIME", "SEASON_ID", "GROUP_ROUND_NO", "VENUE_NAME", "HOME_SQUAD",
    "HOME_SCORE", "AWAY_SQUAD", "AWAY_SCORE", "MATCH_TRX_ID", "SEQUENCE", "PERIOD", "PERIOD_SECS",
    "STATISTIC_CODE", "PERSON_ID", "FULLNAME", "SQUAD_NAME", "OPP_SQUAD", "AR_ID", "AR", "H1_ID", "H1",
    "H2_ID", "H2", "H3_ID", "H3", "A1_ID", "A1", "A2_ID", "A2", "A3_ID", "A3", "ZONE_LOGICAL_AFL",
    "ZONE_PHYSICAL_AFL", "TRUEX", "TRUEY", "VENUE_LENGTH", "VENUE_WIDTH", "STDX", "STDY", "XY_FLIP",
    "INITIAL_TRX_ID", "FINAL_TRX_ID", "CHAIN_SQUAD", "INITIAL_STATE", "FINAL_STATE", "ZONE_LOGICAL_INITIAL",
    "FINAL_ZONE_LOGICAL", "LAUNCH_PERSON_ID", "LAUNCH_PLAYER", "GUILTY_PERSON_ID", "GUILTY_PLAYER", "PARAM1",
    "PARAM2", "PARAM3", "PARAM4", "KICK_FOOT", "KICK_INTENT", "KICK_DISTANCE", "KICK_DIRECTION",
    "PRESSURE_LEVEL", "PRESSURE_PLAYER_ID", "PRESSURE_PLAYER", "PRESSURE_PLAYER2_ID", "PRESSURE_PLAYER2",
    "PRESSURE_POINTS",
]

# One match, Home FC 7 v Away FC 1: a Home goal, an Away behind, and a rushed behind credited to
# Home (squad_name is the credited team, as in the real export).
SAMPLE_EVENTS = [
    {"MATCH_TRX_ID": 100, "SEQUENCE": 1, "PERIOD_SECS": 0, "STATISTIC_CODE": "CEBO", "SQUAD_NAME": "Home FC"},
    {"MATCH_TRX_ID": 100, "SEQUENCE": 2, "PERIOD_SECS": 0, "STATISTIC_CODE": "CEBO", "SQUAD_NAME": "Away FC"},
    {"MATCH_TRX_ID": 120, "SEQUENCE": 1, "PERIOD_SECS": 31, "STATISTIC_CODE": "GOAL", "PERSON_ID": "1009399.0",
     "FULLNAME": "Pat Home", "SQUAD_NAME": "Home FC", "TRUEX": "62.5", "TRUEY": "-3.1"},
    {"MATCH_TRX_ID": 140, "SEQUENCE": 1, "PERIOD_SECS": 95, "STATISTIC_CODE": "BEHI", "PERSON_ID": "291975.0",
     "FULLNAME": "Sam Away", "SQUAD_NAME": "Away FC"},
    {"MATCH_TRX_ID": 160, "SEQUENCE": 1, "PERIOD_SECS": 140, "STATISTIC_CODE": "RUSH", "SQUAD_NAME": "Home FC"},
]


def write_transactions(
    path: Path, *, home_score: int = 7, away_score: int = 1, events: list[dict] | None = None
) -> Path:
    """Write a one-match export; `events` replaces SAMPLE_EVENTS (columns not given are NA)."""
    match = {
        "MATCH_ID": 900001, "MATCH_DATE": "25-03-16", "MATCH_TIME": "15:20:00", "SEASON_ID": 2025,
        "GROUP_ROUND_NO": 1, "VENUE_NAME": "Test Oval", "HOME_SQUAD": "Home FC", "HOME_SCORE": home_score,
        "AWAY_SQUAD": "Away FC", "AWAY_SCORE": away_score, "PERIOD": 1, "VENUE_LENGTH": 160,
        "VENUE_WIDTH": 141, "XY_FLIP": 1,
    }
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRANSACTION_COLUMNS, quoting=csv.QUOTE_NONNUMERIC, restval="NA")
        writer.writeheader()
        for event in SAMPLE_EVENTS if events is None else events:
            writer.writerow({**match, **event})
    return path


HOME = {"SQUAD_NAME": "Home FC", "OPP_SQUAD": "Away FC"}
AWAY = {"SQUAD_NAME": "Away FC", "OPP_SQUAD": "Home FC"}


def chain_row(trx: int, code: str, team: dict, chain: tuple[int, int, str, str, str], **extra) -> dict:
    """One export row inside a chain given as (initial_trx_id, final_trx_id, team, initial state, final state)."""
    initial, final, chain_team, initial_state, final_state = chain
    return {"MATCH_TRX_ID": trx, "SEQUENCE": 1, "PERIOD_SECS": trx // 100, "STATISTIC_CODE": code,
            "PERSON_ID": "1.0" if team is HOME else "2.0", "FULLNAME": "Pat Home" if team is HOME else "Sam Away",
            "INITIAL_TRX_ID": initial, "FINAL_TRX_ID": final, "CHAIN_SQUAD": chain_team,
            "INITIAL_STATE": initial_state, "FINAL_STATE": final_state, **team, **extra}


@pytest.fixture
def transactions_csv(tmp_path: Path) -> Path:
    return write_transactions(tmp_path / "trx.csv")


@pytest.fixture
def stat_code_files(tmp_path: Path) -> tuple[Path, Path]:
    """The spreadsheet describes CEBO, GOAL, BEHI; the JSON describes GOAL and RUSH."""
    xlsx = tmp_path / "codes.xlsx"
    pd.DataFrame({"Stat": ["CEBO", "GOAL", "BEHI"], "Description": ["Centre Bounce", "Goal kicked", "Behind"]}).to_excel(
        xlsx, index=False
    )
    metadata = tmp_path / "codes.json"
    metadata.write_text(json.dumps([{"id": 1, "code": "GOAL", "name": "Goal", "matchEvents": True},
                                    {"id": 2, "code": "RUSH", "name": "Rushed Behind", "matchEvents": True}]))
    return xlsx, metadata


SPORTSCODE_XML = """<file>
<ALL_INSTANCES>
<instance><ID>1</ID><start>46.43</start><end>56.43</end><code>Centre Bounces</code>
<label><group>QTR</group><text>1</text></label></instance>
<instance><ID>2</ID><start>60.0</start><end>75.5</end><code>Home FC Inside 50</code></instance>
</ALL_INSTANCES>
<ROWS></ROWS>
</file>
"""


@pytest.fixture
def sportscode_xml_utf16(tmp_path: Path) -> Path:
    """Club exports come as UTF-16 with a byte-order mark."""
    path = tmp_path / "tags.xml"
    path.write_bytes(SPORTSCODE_XML.encode("utf-16"))
    return path


def _ffmpeg_or_skip() -> str:
    try:
        return find_ffmpeg()
    except MissingDataError:
        pytest.skip("ffmpeg not available")


@pytest.fixture
def synced_match(tmp_path):
    """A 30 s test video registered as two angles, events at 5 s and 20 s, video 2 s ahead of the clock."""
    ffmpeg = _ffmpeg_or_skip()
    video = tmp_path / "angle.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=30",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    player = {"PERSON_ID": "290528.0", "FULLNAME": "Max Gawn", "SQUAD_NAME": "Home FC", "SEQUENCE": 1}
    events = [
        {**player, "MATCH_TRX_ID": 100, "PERIOD_SECS": 3, "STATISTIC_CODE": "CBHO"},
        {**player, "MATCH_TRX_ID": 200, "PERIOD_SECS": 18, "STATISTIC_CODE": "BUHO"},
    ]
    con = duckdb.connect()
    load_transactions(con, write_transactions(tmp_path / "trx.csv", events=events, home_score=0, away_score=0))
    save_fits(con, 900001, [PeriodFit(1, 2.0, 2, 2, 2, 0.0)], method="test")
    add_video(con, match_id=900001, angle="broadcast", path=video)
    add_video(con, match_id=900001, angle="side", path=video)
    return con, tmp_path

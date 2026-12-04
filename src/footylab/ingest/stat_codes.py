"""Load the statistic code dictionary into `stat_codes`.

Two sources describe the codes, and neither covers every code in the transactions on its own:
the spreadsheet (columns Stat, Description) and the metadata JSON (objects with code and name).
The table keeps both texts and a `name` that prefers the JSON's.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd


def _spreadsheet_codes(xlsx_path: Path) -> pd.DataFrame:
    sheet = pd.read_excel(xlsx_path)
    missing = {"Stat", "Description"} - set(sheet.columns)
    if missing:
        raise ValueError(f"{xlsx_path} lacks column(s) {sorted(missing)}; expected Stat and Description")
    codes = sheet.rename(columns={"Stat": "code", "Description": "spreadsheet_description"})
    codes["code"] = codes["code"].astype(str).str.strip()
    return codes[["code", "spreadsheet_description"]].drop_duplicates("code")


def _metadata_codes(json_path: Path) -> pd.DataFrame:
    entries = json.loads(json_path.read_text(encoding="utf-8"))
    rows = [{"code": entry["code"].strip(), "metadata_name": entry["name"]} for entry in entries]
    return pd.DataFrame(rows, columns=["code", "metadata_name"]).drop_duplicates("code")


def load_stat_codes(
    con: duckdb.DuckDBPyConnection, *, xlsx_path: Path | None, json_path: Path | None
) -> dict[str, int]:
    """Replace `stat_codes` from whichever sources are given. Returns {"stat_codes": rows}."""
    if xlsx_path is None and json_path is None:
        raise ValueError("Give at least one of --xlsx or --json")
    spreadsheet = _spreadsheet_codes(xlsx_path) if xlsx_path else pd.DataFrame(columns=["code", "spreadsheet_description"])
    metadata = _metadata_codes(json_path) if json_path else pd.DataFrame(columns=["code", "metadata_name"])
    codes = metadata.merge(spreadsheet, on="code", how="outer")
    codes["name"] = codes["metadata_name"].fillna(codes["spreadsheet_description"])
    codes = codes[["code", "name", "metadata_name", "spreadsheet_description"]].sort_values("code")

    con.register("stat_codes_frame", codes)
    con.execute("CREATE OR REPLACE TABLE stat_codes AS SELECT * FROM stat_codes_frame")
    con.unregister("stat_codes_frame")
    return {"stat_codes": len(codes)}

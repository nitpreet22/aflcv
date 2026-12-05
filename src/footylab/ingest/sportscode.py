"""Load SportsCode tagging exports (XML) into `tags` and `tag_labels`.

The export is `<file><ALL_INSTANCES><instance>...` where each instance has an ID, start and end
(seconds on the exported video timeline), a code, and any number of `<label>` (group, text)
pairs. Club exports are often UTF-16 with a byte-order mark. The XML doesn't say which match it
belongs to, so the caller passes the match id.

A file's rows are keyed by its content hash, so loading the same content twice (even under
another file name) replaces rather than duplicates it.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd


@dataclass
class TagInstance:
    instance_id: int
    start_s: float
    end_s: float
    code: str
    labels: list[tuple[str | None, str | None]] = field(default_factory=list)


def _decode(raw: bytes) -> str:
    """Decode by byte-order mark: UTF-16 (either byte order) or UTF-8."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    return raw.decode("utf-8-sig")


def parse_sportscode_xml(raw: bytes) -> list[TagInstance]:
    root = ET.fromstring(_decode(raw))
    instances = []
    for element in root.iter("instance"):
        instances.append(
            TagInstance(
                instance_id=int(element.findtext("ID")),
                start_s=float(element.findtext("start")),
                end_s=float(element.findtext("end")),
                code=(element.findtext("code") or "").strip(),
                labels=[(label.findtext("group"), label.findtext("text")) for label in element.findall("label")],
            )
        )
    return instances


def _create_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS tags (
            source_sha256 VARCHAR, source_file VARCHAR, match_id BIGINT,
            instance_id INTEGER, start_s DOUBLE, end_s DOUBLE, code VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS tag_labels (
            source_sha256 VARCHAR, instance_id INTEGER, label_group VARCHAR, label_text VARCHAR
        )
        """
    )


def load_tags(con: duckdb.DuckDBPyConnection, xml_path: Path, *, match_id: int) -> dict[str, object]:
    """Load one SportsCode XML for a match, replacing any earlier load of the same content."""
    raw = xml_path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    instances = parse_sportscode_xml(raw)

    tag_rows = pd.DataFrame(
        [(sha256, xml_path.name, match_id, i.instance_id, i.start_s, i.end_s, i.code) for i in instances],
        columns=["source_sha256", "source_file", "match_id", "instance_id", "start_s", "end_s", "code"],
    )
    label_rows = pd.DataFrame(
        [(sha256, i.instance_id, group, text) for i in instances for group, text in i.labels],
        columns=["source_sha256", "instance_id", "label_group", "label_text"],
    )

    _create_tables(con)
    already_loaded = con.execute("SELECT count(*) FROM tags WHERE source_sha256 = ?", [sha256]).fetchone()[0] > 0
    con.execute("BEGIN TRANSACTION")
    con.execute("DELETE FROM tags WHERE source_sha256 = ?", [sha256])
    con.execute("DELETE FROM tag_labels WHERE source_sha256 = ?", [sha256])
    con.register("tag_rows", tag_rows)
    con.register("label_rows", label_rows)
    con.execute("INSERT INTO tags SELECT * FROM tag_rows")
    con.execute("INSERT INTO tag_labels SELECT * FROM label_rows")
    con.execute("COMMIT")
    con.unregister("tag_rows")
    con.unregister("label_rows")
    return {
        "file": str(xml_path),
        "source_sha256": sha256,
        "replaced_earlier_load": already_loaded,
        "tags": len(tag_rows),
        "tag_labels": len(label_rows),
    }

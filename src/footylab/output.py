"""How commands print results: JSON for agents (--json), plain text for people.

Results go to stdout and messages to stderr, so `footylab ... --json | jq` always gets clean JSON.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from decimal import Decimal


def _json_default(value: object) -> object:
    if isinstance(value, (dt.date, dt.datetime, dt.time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return str(value)


def _is_table(result: object) -> bool:
    """A non-empty list of flat dicts prints as a text table."""
    return (
        isinstance(result, list)
        and bool(result)
        and all(isinstance(row, dict) and not any(isinstance(v, (dict, list)) for v in row.values()) for row in result)
    )


def _format_table(rows: list[dict]) -> str:
    columns = list(rows[0].keys())
    cells = [[("" if row.get(column) is None else str(row.get(column))) for column in columns] for row in rows]
    widths = [max(len(column), *(len(line[i]) for line in cells)) for i, column in enumerate(columns)]
    lines = ["  ".join(column.ljust(width) for column, width in zip(columns, widths))]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(line, widths)) for line in cells]
    return "\n".join(line.rstrip() for line in lines)


def _is_flat_dict(value: object) -> bool:
    return isinstance(value, dict) and not any(isinstance(v, (dict, list)) for v in value.values())


def _format_summary(result: dict) -> str | None:
    """A dict of scalars, flat records and lists of records (e.g. search results) as lines and tables;
    None when it holds anything deeper (it is then printed as JSON)."""
    lines = []
    for key, value in result.items():
        if _is_flat_dict(value):
            lines += [f"{key}:", _format_table([value])]
        elif _is_table(value):
            lines += [f"{key}:", _format_table(value)]
        elif isinstance(value, list) and not value:
            lines.append(f"{key}: (none)")
        elif isinstance(value, (dict, list)):
            return None
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


def emit(result: object, *, as_json: bool) -> None:
    if as_json:
        json.dump(result, sys.stdout, default=_json_default)
        sys.stdout.write("\n")
    elif _is_table(result):
        print(_format_table(result))
    elif isinstance(result, list) and not result:
        print("(no rows)")
    elif isinstance(result, dict) and (summary := _format_summary(result)) is not None:
        print(summary)
    else:
        print(json.dumps(result, default=_json_default, indent=2))


def message(text: str) -> None:
    """Progress or diagnostics for people; never part of the result."""
    print(text, file=sys.stderr)

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What ingest takes from the two fixture databases, recorded as text.

The golden fixture's catalog is pagila and chinook as ingest reads them: six
frames per database (:data:`FRAMES`), its name and its SQL dialect.
``recorded/<database>.json`` holds them as the connectors returned them
(``dev_tools/fixtures/record_catalog.py`` writes the files), and
:func:`load` gives them back as equal frames: same columns, dtypes, row order
and nulls. :class:`RecordedCatalog` replays one database to
``auto_ontology.catalog.ingest_catalog`` in place of a connector, so the
fixture is built without a source database.

The query history is recorded without rows. It is what the server ran in the
last day (for pagila, the sessions in ``pg_stat_activity``, the connector's
own among them), not a property of the fixture database, and none of it is in
the goldens.

The format, one row per line so that a change of the catalog reads as a diff::

    {"database_name": ..., "dialect": ...,
     "frames": {"tables": {"columns": [[name, dtype], ...], "rows": [[...], ...]}, ...}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

RECORDED_DIR = Path(__file__).resolve().parent / "recorded"

#: The fixture's databases, in the order the fixture ingests them.
DATABASES: tuple[str, ...] = ("pagila", "chinook")

#: The frames ingest takes from a source, in the order
#: ``catalog.extract.create_dataframe`` returns them, each with the columns
#: ingest reads from it.
FRAMES: dict[str, tuple[str, ...]] = {
    "tables": ("table_schema", "table_name"),
    "columns": (
        "table_schema",
        "table_name",
        "column_name",
        "data_type",
        "is_nullable",
    ),
    "views": ("table_schema", "table_name", "view_definition"),
    "queries": ("end_time", "query_text"),
    "pks": ("table_schema", "table_name", "column_name", "ordinal_position"),
    "fks": (
        "table_schema",
        "table_name",
        "column_name",
        "referenced_schema",
        "referenced_table",
        "referenced_column",
    ),
}

#: The frame whose rows are not recorded (see the module docstring).
QUERY_HISTORY = "queries"

#: The dtypes a recorded column may have, with the Python type of its cells.
#: An ``object`` cell is text or ``None``.
_CELL_TYPES: dict[str, type] = {"object": str, "bool": bool, "int64": int}


class RecordingError(ValueError):
    """A recording that does not hold what the fixture builder needs, or a
    frame the format cannot hold."""


@dataclass(frozen=True)
class RecordedCatalog:
    """One fixture database as ingest reads a source: the members of a
    connector that ``catalog.extract.create_dataframe`` and
    ``catalog.ingest.ingest_catalog`` use. Each getter returns a fresh frame,
    as a connector does."""

    database_name: str
    dialect: str
    frames: dict[str, pd.DataFrame]

    def get_tables(self) -> pd.DataFrame:
        return self.frames["tables"].copy()

    def get_columns(self) -> pd.DataFrame:
        return self.frames["columns"].copy()

    def get_views(self) -> pd.DataFrame:
        return self.frames["views"].copy()

    def get_queries(self) -> pd.DataFrame:
        return self.frames["queries"].copy()

    def get_pks(self) -> pd.DataFrame:
        return self.frames["pks"].copy()

    def get_fks(self) -> pd.DataFrame:
        return self.frames["fks"].copy()

    def close(self) -> None:
        pass


def path(database: str) -> Path:
    return RECORDED_DIR / f"{database}.json"


def _cell(value: Any, dtype: str, where: str) -> Any:
    """*value* as the format holds a cell of *dtype*.

    Raises :class:`RecordingError` for a value the loader could not give back
    as it is: a NaN, a number in a text column, a null in a typed column.
    """
    if dtype == "object" and value is None:
        return None
    expected = _CELL_TYPES[dtype]
    # numpy's scalars are not Python's: item() gives the bool or int itself.
    plain = value.item() if hasattr(value, "item") else value
    if type(plain) is not expected:
        raise RecordingError(
            f"{where}: {value!r} is a {type(value).__name__}, and a recorded "
            f"{dtype} column holds {expected.__name__} cells"
        )
    return plain


def describe(frame: pd.DataFrame, where: str) -> dict[str, Any]:
    """*frame* as the format holds it: its columns with their dtypes, and its
    rows in order.

    Raises :class:`RecordingError` for a dtype outside the format, a cell
    that is not of its column's type, or an index that is not the default
    one, which :func:`load` could not give back.
    """
    if not frame.index.equals(pd.RangeIndex(len(frame))):
        raise RecordingError(f"{where}: the frame has an index of its own")
    columns = [[str(name), str(dtype)] for name, dtype in frame.dtypes.items()]
    unknown = [pair for pair in columns if pair[1] not in _CELL_TYPES]
    if unknown:
        raise RecordingError(f"{where}: the format has no dtype for {unknown}")
    rows = [
        [
            _cell(value, dtype, f"{where}.{name} row {position}")
            for value, (name, dtype) in zip(row, columns)
        ]
        for position, row in enumerate(frame.itertuples(index=False, name=None))
    ]
    return {"columns": columns, "rows": rows}


def dumps(recording: dict[str, Any]) -> str:
    """*recording* as the text of its file: one row per line, the frames in
    the order of :data:`FRAMES`."""
    lines = [
        "{",
        f' "database_name": {json.dumps(recording["database_name"])},',
        f' "dialect": {json.dumps(recording["dialect"])},',
        ' "frames": {',
    ]
    for name in FRAMES:
        frame = recording["frames"][name]
        lines.append(f"  {json.dumps(name)}: {{")
        lines.append(f'   "columns": {json.dumps(frame["columns"])},')
        if frame["rows"]:
            lines.append('   "rows": [')
            rows = [json.dumps(row, ensure_ascii=False) for row in frame["rows"]]
            lines.extend(f"    {row}," for row in rows[:-1])
            lines.append(f"    {rows[-1]}")
            lines.append("   ]")
        else:
            lines.append('   "rows": []')
        lines.append("  }," if name != list(FRAMES)[-1] else "  }")
    lines += [" }", "}"]
    return "\n".join(lines) + "\n"


def _frame(recorded: Any, where: str) -> pd.DataFrame:
    if not isinstance(recorded, dict) or set(recorded) != {"columns", "rows"}:
        raise RecordingError(f"{where}: a frame is its columns and its rows")
    columns: list[list[str]] = recorded["columns"]
    unknown = [pair for pair in columns if pair[1] not in _CELL_TYPES]
    if unknown:
        raise RecordingError(f"{where}: the format has no dtype for {unknown}")
    ragged = [row for row in recorded["rows"] if len(row) != len(columns)]
    if ragged:
        raise RecordingError(
            f"{where}: {len(ragged)} row(s) do not have {len(columns)} cells"
        )
    for position, row in enumerate(recorded["rows"]):
        for value, (name, dtype) in zip(row, columns):
            _cell(value, dtype, f"{where}.{name} row {position}")
    return pd.DataFrame(
        {
            name: pd.Series([row[at] for row in recorded["rows"]], dtype=dtype)
            for at, (name, dtype) in enumerate(columns)
        },
        columns=[name for name, _ in columns],
    )


def parse(text: str, where: str) -> RecordedCatalog:
    """The catalog recorded in *text*.

    Raises :class:`RecordingError` when *text* lacks the name, the dialect,
    one of :data:`FRAMES` or one of the columns ingest reads from it, and for
    a frame that is not in the format. Nothing is defaulted: a frame recorded
    empty is a source that has none of it, a frame not recorded is an error.
    """
    recording = json.loads(text)
    for key in ("database_name", "dialect"):
        if not isinstance(recording.get(key), str) or not recording[key]:
            raise RecordingError(f"{where}: no {key}")
    recorded = recording.get("frames")
    if not isinstance(recorded, dict):
        raise RecordingError(f"{where}: no frames")
    frames: dict[str, pd.DataFrame] = {}
    for name, needed in FRAMES.items():
        if name not in recorded:
            raise RecordingError(
                f"{where}: no {name!r} frame, which the fixture builder needs"
            )
        frames[name] = _frame(recorded[name], f"{where} {name}")
        missing = [column for column in needed if column not in frames[name].columns]
        if missing:
            raise RecordingError(
                f"{where}: the {name!r} frame has no {missing}, which ingest reads"
            )
    extra = sorted(set(recorded) - set(FRAMES))
    if extra:
        raise RecordingError(f"{where}: frames nothing reads: {extra}")
    return RecordedCatalog(recording["database_name"], recording["dialect"], frames)


def load(database: str) -> RecordedCatalog:
    """The recorded catalog of *database*, one of :data:`DATABASES`.

    Raises :class:`RecordingError` when its file is missing, is the recording
    of another database, or does not hold what the builder needs
    (:func:`parse`).
    """
    file = path(database)
    if not file.is_file():
        raise RecordingError(
            f"{file} is missing: the golden fixture has no catalog of {database}"
        )
    catalog = parse(file.read_text(encoding="utf-8"), file.name)
    if catalog.database_name != database:
        raise RecordingError(
            f"{file.name} is the recording of {catalog.database_name!r}"
        )
    return catalog

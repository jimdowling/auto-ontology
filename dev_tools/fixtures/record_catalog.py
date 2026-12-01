# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Record what ingest takes from the fixture databases through the connectors.

Writes ``dev_tools/fixtures/recorded/<database>.json``
(:mod:`dev_tools.fixtures.recorded_catalog`) from the sources named in
``CONNECTION_STRINGS``, pagila and chinook. Run it when a fixture database
changes, and commit the files with the change::

    make ndb-up
    CONNECTION_STRINGS=... uv run --no-sync python -m dev_tools.fixtures.record_catalog

A recording that changes the catalog changes the goldens' fixture: the graph
it builds is compared with the connectors' in
``auto_ontology/dal/tests/test_golden_fixture.py``. This module goes with the
connectors; the recording stays.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from dev_tools.fixtures import recorded_catalog

if TYPE_CHECKING:
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger("dev_tools.fixtures.record_catalog")


def connection_strings() -> list[str]:
    """The sources named in ``CONNECTION_STRINGS``; exits when there is none."""
    raw = os.environ.get("CONNECTION_STRINGS", "")
    found = [cs.strip() for cs in raw.split(",") if cs.strip()]
    if not found:
        raise SystemExit("CONNECTION_STRINGS is empty: no source to read")
    return found


def record(connector: SQLDatabase) -> dict[str, Any]:
    """What ingest takes from *connector*, as the recording holds it: the
    frames of ``catalog.extract.create_dataframe``, after its table filter
    and its check, with the query history's rows dropped.

    Raises :class:`~dev_tools.fixtures.recorded_catalog.RecordingError` for a
    frame the format cannot hold.
    """
    from auto_ontology.catalog.extract import create_dataframe

    name = connector.database_name
    frames: dict[str, Any] = {}
    for frame_name, frame in zip(recorded_catalog.FRAMES, create_dataframe(connector)):
        if frame_name == recorded_catalog.QUERY_HISTORY:
            if len(frame):
                logger.info(
                    "%s: %s statement(s) of the server's history not recorded",
                    name,
                    len(frame),
                )
            # Without rows a connector's frame has object columns.
            frame = frame.iloc[0:0].astype(object)
        frames[frame_name] = recorded_catalog.describe(frame, f"{name} {frame_name}")
    return {"database_name": name, "dialect": connector.dialect, "frames": frames}


def record_all() -> dict[str, str]:
    """The text of each fixture database's recording, by database name, read
    from the sources in ``CONNECTION_STRINGS`` now."""
    from auto_ontology.connectors.registry import create_connector

    texts: dict[str, str] = {}
    for connection_string in connection_strings():
        connector = create_connector(connection_string)
        try:
            texts[connector.database_name] = recorded_catalog.dumps(record(connector))
        finally:
            connector.close()
    return texts


def main() -> None:
    texts = record_all()
    unexpected = sorted(set(texts) ^ set(recorded_catalog.DATABASES))
    if unexpected:
        raise SystemExit(
            f"CONNECTION_STRINGS must name {recorded_catalog.DATABASES}, "
            f"and differs by {unexpected}"
        )
    recorded_catalog.RECORDED_DIR.mkdir(exist_ok=True)
    for database, text in texts.items():
        file = recorded_catalog.path(database)
        changed = not file.is_file() or file.read_text(encoding="utf-8") != text
        file.write_text(text, encoding="utf-8")
        logger.info("%s %s", "wrote" if changed else "unchanged", file)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()

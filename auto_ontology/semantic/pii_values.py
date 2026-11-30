# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Withholding the values of a column from the moment it is tagged ``PII``.

Compilation leaves a PII column's values out of everything it samples, but it
only visits tables without a Term, so a table compiled before its column was
tagged keeps the values in the catalog and in the vectors rendered from it.
:func:`withhold_pii_column_values` closes both: it clears the catalog, and
then refreshes the vectors of the tagged columns and of what reads them
(:func:`auto_ontology.vectors.bound.refresh`), whose documents the cleared
catalog renders without the values. A vector whose new document does not
embed is deleted, never kept with the values it was embedded from: an object
missing from search until its next refresh is the failure that leaks nothing.

Called wherever a column can gain the tag -- after PII detection, on a hand
label, and after rules apply theirs -- and idempotent. Running it once over
the catalog is the backfill::

    uv run python -m auto_ontology.semantic.pii_values
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from auto_ontology.dal.pii import (
    clear_values_of_pii_columns,
    fetch_attributes_of_pii_columns,
    fetch_pii_column_ids,
)
from auto_ontology.vectors import bound as bound_vectors
from auto_ontology.vectors import render

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PiiWithholdingResult:
    """What one pass found still holding the values of PII columns."""

    columns_cleared: int = 0
    vectors_deleted: int = 0
    vectors_reembedded: int = 0


def withhold_pii_column_values(
    column_ids: list[str] | None = None,
) -> PiiWithholdingResult:
    """Clear the values of PII-tagged columns from the catalog and the vectors.

    Every tagged column, or only those among *column_ids*. The catalog is
    cleared first, so the vectors are rendered without the values.
    """
    columns_cleared = clear_values_of_pii_columns(column_ids)
    vectors_deleted, vectors_reembedded = withhold_pii_vectors(column_ids)
    result = PiiWithholdingResult(columns_cleared, vectors_deleted, vectors_reembedded)
    if columns_cleared or vectors_deleted or vectors_reembedded:
        logger.info(
            "Withheld PII values: %d column(s) cleared, %d vector(s) deleted, "
            "%d re-embedded",
            result.columns_cleared,
            result.vectors_deleted,
            result.vectors_reembedded,
        )
    return result


def withhold_pii_vectors(column_ids: list[str] | None = None) -> tuple[int, int]:
    """The vectors half of :func:`withhold_pii_column_values`, which reads
    the graph and writes none of it: what a writing request runs once its
    clearing of the catalog is accepted. Returns the vectors deleted and
    re-embedded; nothing without vectors bound."""
    columns = fetch_pii_column_ids(column_ids)
    attributes = [
        row["attribute_id"] for row in fetch_attributes_of_pii_columns(column_ids)
    ]
    found = bound_vectors.refresh(
        {render.COLUMN: columns, render.COLUMN_ATTRIBUTE: attributes},
        dependents=True,
        drop_failed=True,
    )
    if found is None:
        return 0, 0
    return found.deleted, found.embedded


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(withhold_pii_column_values())

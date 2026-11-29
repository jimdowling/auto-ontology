# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Index creation: a no-op, because the schema steps own the constraints.

Constraints, node keys and indexes are the ordered steps of
:mod:`auto_ontology.store.graph_schema`, applied when the store is first
published and by ``graph_schema.migrate()`` afterwards. Kept as a function
because ``write.populate_tabular_data`` calls it unconditionally.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def add_indices() -> None:
    """Do nothing. Indexes are created by the schema steps, not by ingestion."""
    logger.debug("add_indices: no-op; indexes come from the graph schema steps")

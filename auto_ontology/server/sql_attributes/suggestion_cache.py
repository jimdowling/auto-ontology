# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The description suggestions a model made for SQL attributes, in RonDB
(``sql_attribute_suggestion``, plan D14).

A suggestion is kept with a fingerprint of what it was made from, so a
suggestion is served only while its attribute's input is unchanged, and
nothing has to be cleared when the attribute or its Term changes. A slow
answer stored after a newer one is harmless for the same reason: the next
read finds its fingerprint stale and asks again.
"""

from __future__ import annotations

import hashlib
import json

from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.ops import upsert
from auto_ontology.dal.session import store


def fingerprint(*inputs: str) -> str:
    """The sha256, in hex, of what a suggestion is made from."""
    return hashlib.sha256(json.dumps(inputs).encode("utf-8")).hexdigest()


def cached(attribute_id: str, input_fingerprint: str) -> str | None:
    """The suggestion stored for ``attribute_id`` from the input
    ``input_fingerprint`` names, or ``None``."""
    table = s.sql_attribute_suggestion
    rows = store().query_read(
        select(table.c.suggestion).where(
            table.c.attribute_id == attribute_id,
            table.c.fingerprint == input_fingerprint,
        )
    )
    return rows[0]["suggestion"] if rows else None


def remember(attribute_id: str, input_fingerprint: str, suggestion: str) -> None:
    """Store ``suggestion`` for ``attribute_id``, made from the input
    ``input_fingerprint`` names, in place of what was stored for it."""
    table = s.sql_attribute_suggestion
    upsert(
        table,
        {
            "attribute_id": attribute_id,
            "fingerprint": input_fingerprint,
            "suggestion": suggestion,
        },
        key=["attribute_id"],
        set_=lambda inserted: {
            "fingerprint": inserted.fingerprint,
            "suggestion": inserted.suggestion,
        },
    )

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a decision on the entity columns refuses, whichever store holds them.

Defined here, not in either data-access module, so that a route catches one
class on RonDB (:mod:`auto_ontology.dal.entity_columns`) and on relate
(:mod:`auto_ontology.dal_graph.entity_columns`).
"""

from __future__ import annotations


class CertifiedForAnotherTerm(ValueError):
    """A person certified the column for another Term: a column names
    entities of one type. Nothing was written."""

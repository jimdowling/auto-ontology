# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a decision on the entity columns refuses, whichever store holds them,
and what the alias store raises when Hopsworks fails.

Defined here, not in either data-access module, so that a route catches one
class on RonDB (:mod:`auto_ontology.dal.entity_columns`) and on relate
(:mod:`auto_ontology.dal.entity_columns`).
"""

from __future__ import annotations


class CertifiedForAnotherTerm(ValueError):
    """A person certified the column for another Term: a column names
    entities of one type. Nothing was written."""


class AliasesUnavailable(RuntimeError):
    """The alias feature groups cannot be opened or read: the Hopsworks
    login, the feature store or its online database failed or refused. Never
    an absent group, which reads as no aliases."""


class DecidedMeanwhile(RuntimeError):
    """A spelling a person's merge or split was about to write was decided
    again after the decision read it, by another person or a resolve run.
    What the decision wrote before it found out stands."""

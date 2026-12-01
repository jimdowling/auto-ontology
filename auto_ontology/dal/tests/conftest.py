# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ``ontology`` fixture: a test's objects, built through the public
surface (:mod:`auto_ontology.dal.tests.builders`)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from auto_ontology.dal.tests.builders import Ontology, built


@pytest.fixture
def ontology() -> Iterator[Ontology]:
    """An empty :class:`~auto_ontology.dal.tests.builders.Ontology` on the
    test's graph. Skips without the store, which holds the graph's history."""
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set")
    yield from built()

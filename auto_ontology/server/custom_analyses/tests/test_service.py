# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for CustomAnalysis write orchestration."""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import patch

from auto_ontology.server.custom_analyses import service


def test_a_write_refreshes_the_analysis_vector_once_it_is_accepted() -> None:
    effects: list[Callable[[], object]] = []

    with (
        patch.object(service.graph_binding, "after_commit", effects.append),
        patch.object(service.bound_vectors, "refresh") as refresh,
    ):
        service._refresh_vector("analysis-1")
        refresh.assert_not_called()
        for effect in effects:
            effect()

    refresh.assert_called_once_with({"CustomAnalysis": ["analysis-1"]})

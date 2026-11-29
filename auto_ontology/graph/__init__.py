# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology as a relate graph, rebuilt from the store and published as one
read-only checkpoint in ``relate.db`` beside ``ontology.yaml``.

:mod:`auto_ontology.graph.model` maps tables to labels and relationship types,
:mod:`auto_ontology.graph.publish` is the single writer the graph job runs, and
:mod:`auto_ontology.graph.reader` opens what it published.
"""

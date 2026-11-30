# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reading the ontology graph from outside the app.

:mod:`auto_ontology.graph.reader` opens the checkpoint the history accepted,
or the project's copy of it. While the ontology is in RonDB, the graph job
rebuilds a projection of it, ``relate.db`` beside ``ontology.yaml``:
:mod:`auto_ontology.graph.model` maps tables to labels and relationship types
and :mod:`auto_ontology.graph.publish` writes it. Both go at the switch (S9).
"""

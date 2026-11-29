# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The data-access layer on the relate store, beside the one on RonDB.

Every module here has the name, the public functions, the signatures and the
return shapes of its counterpart: ``dal_graph.datasources`` of
``dal.datasources``, and ``dal_graph.catalog`` of the store half of
``auto_ontology.catalog`` (``catalog/store/`` and ``catalog/write.py``), whose
SQL lives outside ``dal/``; ``dal_graph.acronyms`` is the acronym half of
``dal.settings``, whose configurations and prompts stay in RonDB. Nothing
calls this package yet. Switching a
caller is an import change, plus ``carry()`` where it hands work to a thread.

The functions reach the store through :mod:`auto_ontology.store.context` and
:mod:`auto_ontology.store.cypher` only. A read never opens a transaction.
"""

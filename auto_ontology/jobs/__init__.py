# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology's pipeline steps, each run as a Hopsworks Python job.

``ingest`` reads the sources into the catalog, ``compile`` builds the semantic
layer, ``embed`` reconciles both vector collections with the store, ``reset``
removes a layer, ``import_model`` loads a model export, ``resolve`` resolves the
entities the certified entity columns name, and ``graph`` publishes the
ontology as a relate graph while the ontology is in RonDB. Each module's
``main(argv) -> int`` runs after :func:`auto_ontology.hopsworks.launch.bootstrap`
and returns the process exit code. Every step runs in a
:func:`~auto_ontology.jobs.runtime.pipeline`: it holds the pipeline lease for
its whole run and, with the ontology on relate, is the graph's writer and
publishes it itself, so the ``graph`` step does not run.
"""

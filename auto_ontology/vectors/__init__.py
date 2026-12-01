# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ontology's vectors, derived from the graph, in a relate store of their own (plan D17).

  schema     the vectors store's labels, properties and steps
  documents  what one vector is of: the document of an object, the embedding
             space it lives in, and the fingerprint that says whether a
             stored vector is current
  render     one renderer per kind, reading only the bound graph
  store      the vectors store behind a handle: the vectors, their
             fingerprints, the space and the graph checkpoint they were built
             for, and the exact filtered search
  reconcile  render, compare fingerprints, embed what changed, delete what is
             gone
  bound      the vectors of the calling context, bound with its graph, and
             what a writer calls once it wrote: refresh, reconcile
  serving    the app's vectors: a candidate refreshed by its edits,
             published on a debounce, following what the jobs publish
  remote     a chat worker's searches of the app's vectors, over a local
             socket

The adapter behind the vector seam is :mod:`auto_ontology.vdb.relate`. The
store's lineage is a second lineage of :mod:`auto_ontology.store`, named by
:func:`auto_ontology.hopsworks.ontology_store.vectors_lineage`; a job writes
it beside the graph's (:mod:`auto_ontology.jobs.runtime`).
"""

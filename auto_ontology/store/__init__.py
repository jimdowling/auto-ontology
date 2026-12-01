# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lineage of a relate store: immutable checkpoints, accepted by a history in RonDB.

A store has one writer at a time and any number of readers, and neither opens
anything in the store root:

  lease      the fenced lease that makes one process the writer
  history    ``ontology_checkpoint``: which checkpoint ids were accepted, in
             which order, and which one is the head
  files      the store root, on local disk or on HopsFS
  manifest   the publication manifest inside a checkpoint, and the check of a
             directory against it
  publish    register, upload, verify, accept
  checkout   a verified private copy of the head
  writer     the writer context: lease, disposable candidate, owner thread
  garbage    retention, and deletion in two steps
  installer  accepted generations on a reader's disk
  serving    the app's graph service: reads from the accepted snapshot, each
             write a candidate published and installed
  context    the graph that data-access code reaches, bound per request or
             per job
  graph_schema
             what each label stores, which nodes a delete takes with it, and
             the constraints and indexes as ordered steps
  cypher     what a data-access statement needs around it: batches, the
             natural-key merge, the owned-node delete, pages, the size guard,
             the provenance stamp
  provenance the five properties every node and relationship carries, the
             sources, and the block that overrides a binding's source
  restore    an old checkpoint published again, as a new epoch, and the
             generations whose checkpoint is gone marked lost
  faults     the fault scenarios of all of the above, run as cooperating
             processes or pods (``python -m auto_ontology.store.faults``)

Nothing here depends on the app or on the jobs; both call it.
"""

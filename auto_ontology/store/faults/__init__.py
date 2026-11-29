# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fault scenarios of the lineage, run as cooperating processes or pods.

    python -m auto_ontology.store.faults <scenario> --role <role>
        --store-root <directory> [--dataset-root <project-relative path>]
        --table-prefix <prefix> [--scratch <local directory>]
        [--lease-ttl <seconds>] [--poll-seconds <seconds>] [--wait-seconds <seconds>]
    python -m auto_ontology.store.faults plan

A scenario is a fresh lineage of its own: a store root, and a lease and a
history table under a table prefix nothing else uses. Its roles are separate
processes, on one machine or in pods that mount the store root independently,
and each one states what it expects and exits non-zero when something else
happened.

  plan     the scenarios, their roles, and what a driver has to do
  control  barriers and results: marker files beside the store root
  cli      the command line, and the process's tables and database
  runtime  what a role works with: the lineage, hooks, timings, the audit
  roles    the roles themselves

Beside ``<store-root>`` a scenario keeps ``control/``, where its roles raise
and await barriers, and ``results/``, with ``<role>.json`` from every role that
was not killed: ``ok``, ``error``, ``outcome`` and ``timings``.
"""

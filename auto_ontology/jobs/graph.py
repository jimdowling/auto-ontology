# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the ontology graph from the store and publish it beside ``ontology.yaml``.

The only writer of the graph (:mod:`auto_ontology.graph.publish`). It holds the
pipeline lease, so it never reads the store while another job writes it, and
waits for the lease rather than failing: the app and the other jobs start it
whenever the ontology changed, often while a job still runs. With the ontology
on relate the jobs publish the graph themselves and the launcher does not run
this one (:func:`auto_ontology.hopsworks.launch.job_modules`).
"""

from __future__ import annotations

import argparse
import logging

from auto_ontology.jobs.runtime import pipeline_lease

logger = logging.getLogger(__name__)

LEASE_WAIT_SECONDS = 1800


def main(argv: list[str]) -> int:
    argparse.ArgumentParser(prog="graph").parse_args(argv)

    from auto_ontology.graph.publish import publish
    from auto_ontology.hopsworks.config import graph_path, load

    with pipeline_lease(wait_seconds=LEASE_WAIT_SECONDS):
        publish(load().name, graph_path())
    return 0

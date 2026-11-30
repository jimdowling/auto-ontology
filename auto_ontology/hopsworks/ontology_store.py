# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a system's relate stores live, for the app and the jobs (plan D16).

  <system dir>/relate/graph/        the graph store's root: the accepted
                                    checkpoints, in the owner's home on HopsFS
  <system dir>/relate/vectors/      the vectors store's root (plan D17), beside
                                    it
  /workspace/.ontology/             the app's local directory: its accepted
                                    generations and its candidate
  $HOME/.ontology/<slug>/           a job's local directory: its candidate
  Resources/ontology/<slug>/graph/  the project's copy, which every member
                                    may read

The system directory is the directory of ``ontology.yaml``
(:func:`auto_ontology.hopsworks.config.config_path`). ``ONTOLOGY_STORE_ROOT``
names a local directory that stands in for ``<system dir>/relate``, and holds
the project's copy too, on a machine without HopsFS and in the tests.
"""

from __future__ import annotations

import os
from pathlib import Path

from auto_ontology.hopsworks.config import OntologyConfig, graph_path
from auto_ontology.store.files import FileStore, HopsworksFileStore, LocalFileStore
from auto_ontology.store.graph_schema import GRAPH_MODEL
from auto_ontology.store.lineage import Lineage
from auto_ontology.vectors.schema import VECTORS_MODEL

STORE_ROOT_VARIABLE = "ONTOLOGY_STORE_ROOT"
GRAPH = "graph"
VECTORS = "vectors"
#: Under ``/workspace``, which outlives a restart of the app's container and
#: not the pod.
APP_BASE = Path("/workspace/.ontology")

_HOPSFS = Path("/hopsfs")
_RELATE = "relate"
_PROJECT_COPY = "project-copy"


def _local_root() -> Path | None:
    root = os.environ.get(STORE_ROOT_VARIABLE)
    return Path(root) if root else None


def system_directory() -> Path:
    """The absolute directory of ``ontology.yaml``: under ``/hopsfs`` on
    Hopsworks, whether the process names its config by its path in the
    project (a job) or finds it in its working directory (the app)."""
    return graph_path().parent


def _project_relative(path: Path) -> str:
    """``path`` relative to the project, as the dataset API names it. Raises
    ``ValueError`` for a path outside the HopsFS mount."""
    if not path.is_relative_to(_HOPSFS):
        raise ValueError(
            f"{path} is not on the HopsFS mount {_HOPSFS}: set "
            f"{STORE_ROOT_VARIABLE} to keep the stores in a local directory"
        )
    return str(path.relative_to(_HOPSFS))


def _files(store: str) -> FileStore:
    local = _local_root()
    if local is not None:
        return LocalFileStore(local / store)
    root = system_directory() / _RELATE / store
    return HopsworksFileStore(root, _project_relative(root))


def graph_files() -> FileStore:
    """The graph store's root: ``<system dir>/relate/graph`` on HopsFS, or
    ``graph`` under ``ONTOLOGY_STORE_ROOT``.

    Raises ``ValueError`` when the system directory is not on the HopsFS
    mount and ``ONTOLOGY_STORE_ROOT`` is not set.
    """
    return _files(GRAPH)


def graph_lineage(config: OntologyConfig) -> Lineage:
    """The lineage of the system's graph store, named by the system's slug.

    Raises ``ValueError`` as :func:`graph_files` does.
    """
    return Lineage(
        system=config.name, store=GRAPH, files=graph_files(), model=GRAPH_MODEL
    )


def vectors_lineage(config: OntologyConfig) -> Lineage:
    """The lineage of the system's vectors store, ``<system dir>/relate/vectors``
    or ``vectors`` under ``ONTOLOGY_STORE_ROOT``, named by the system's slug.

    Raises ``ValueError`` as :func:`graph_files` does.
    """
    return Lineage(
        system=config.name, store=VECTORS, files=_files(VECTORS), model=VECTORS_MODEL
    )


def app_base() -> Path:
    """The app's local directory, ``base`` of its
    :class:`~auto_ontology.store.serving.GraphService`."""
    return APP_BASE


def job_base(config: OntologyConfig) -> Path:
    """A job's local directory, ``base`` of its
    :func:`~auto_ontology.store.writer.writer`: one per system, so two
    systems' jobs on one machine never share a candidate."""
    return Path.home() / ".ontology" / config.name


def project_copy_root(config: OntologyConfig) -> Path:
    """Where the project's copies of the graph go
    (:func:`auto_ontology.store.project_copy.publish`): through the HopsFS
    mount into ``Resources/ontology/<slug>/graph``, or ``project-copy`` under
    ``ONTOLOGY_STORE_ROOT``."""
    local = _local_root()
    if local is not None:
        return local / _PROJECT_COPY
    return _HOPSFS / "Resources" / "ontology" / config.name / GRAPH

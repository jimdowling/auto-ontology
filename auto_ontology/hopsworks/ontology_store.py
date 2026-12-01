# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a system's relate stores and its chat files live, for the app and the
jobs (plans D16, D50).

  <system dir>/relate/graph/        the graph store's root: the accepted
                                    checkpoints, in the owner's home on HopsFS
  <system dir>/relate/vectors/      the vectors store's root (plan D17), beside
                                    it
  <system dir>/chats/               the app's chat transcripts, and
  <system dir>/analytics/           the questions asked of it
                                    (:mod:`auto_ontology.infra.chat_files`)
  /workspace/.ontology/             the app's local directory: its accepted
                                    generations and its candidate
  $HOME/.ontology/<slug>/           a job's local directory: its candidate
  Resources/ontology/<slug>/graph/  the project's copy, which every member
                                    may read

The system directory is the directory of ``ontology.yaml``
(:func:`auto_ontology.hopsworks.config.config_path`). ``ONTOLOGY_STORE_ROOT``
names a local directory that stands in for ``<system dir>/relate``, and holds
the chat files and the project's copy too, on a machine without HopsFS and in
the tests.
"""

from __future__ import annotations

import os
from pathlib import Path

from auto_ontology.hopsworks.config import OntologyConfig, system_directory
from auto_ontology.infra.chat_files import DirectoryChatFiles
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
#: The dataset of a project that every member reads, where its copy is.
_PROJECT_DATASET = "Resources"


def _local_root() -> Path | None:
    root = os.environ.get(STORE_ROOT_VARIABLE)
    return Path(root) if root else None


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


def chat_files() -> DirectoryChatFiles:
    """The system's chat transcripts and the questions asked of it: ``chats``
    and ``analytics`` in the system directory on HopsFS, beside ``relate``,
    or under ``ONTOLOGY_STORE_ROOT``.

    Raises ``ValueError`` when the system directory is not on the HopsFS
    mount and ``ONTOLOGY_STORE_ROOT`` is not set, and when it is in
    ``Resources``, the dataset every member of the project reads: the files
    hold answers with data.
    """
    local = _local_root()
    if local is not None:
        return DirectoryChatFiles(local)
    root = system_directory()
    if Path(_project_relative(root)).parts[:1] == (_PROJECT_DATASET,):
        raise ValueError(
            f"{root} is in the project's {_PROJECT_DATASET} dataset, which every "
            "member reads: chat transcripts are kept in the system directory, "
            "which belongs in its owner's home"
        )
    return DirectoryChatFiles(root)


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
    return _HOPSFS / _PROJECT_DATASET / "ontology" / config.name / GRAPH

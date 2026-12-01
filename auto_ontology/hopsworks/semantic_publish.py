# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A database's ontology published as a Hopsworks semantic project.

:func:`publish_database` runs the steps of
:mod:`auto_ontology.hopsworks.semantic_bridge` for one database: upstream's
Ossie export, :func:`~auto_ontology.hopsworks.semantic_bridge.prepare`, Apache
Ossie's dbt converter, :func:`~auto_ontology.hopsworks.semantic_bridge.finish`
with the feature groups the tables are mounted as, and
:func:`~auto_ontology.hopsworks.semantic_bridge.publish`. It returns their
reports as one, a line for each thing changed or left out on the way. The
compile job runs :func:`publish_compiled` after its pass.

With a :class:`~auto_ontology.hopsworks.semantic_suggest.Suggester`, the
project also carries the questions the ontology suggested and members
certified, as saved queries (D26). The first publication carries the stored
ones whose metrics the new build still has; once it serves, the suggester
checks each against it and adds new ones, and the project is published again
when what it should carry changed.

Each database is a semantic project of its own, named after the system and
the database, with its ``semantic_manifest.json`` in
``<system directory>/semantic/<semantic project>``: a semantic project reads
one manifest, and a system can have several sources.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from auto_ontology.hopsworks.mount import Mounter, Table
from auto_ontology.hopsworks.semantic_bridge import (
    Binding,
    Suggestion,
    finish,
    prepare,
    project_name,
    publish,
    saved_query,
)
from auto_ontology.hopsworks.semantic_suggest import Suggester

logger = logging.getLogger(__name__)

SKIPPED = "skipped: "

_HOPSFS = PurePosixPath("/hopsfs")
#: Hopsworks' limit on the part of a catalog name after ``<project>__``.
_CATALOG_SUFFIX_LIMIT = 63
#: How long a new build may take to reach this process's view of the project:
#: the gateway keeps each caller's view for up to a minute.
SERVING_WAIT_SECONDS = 90.0
_SERVING_POLL_SECONDS = 5.0


@dataclass(frozen=True)
class Target:
    """The Hopsworks project a database is published in, as objects of the
    ``hopsworks`` client."""

    #: The Hopsworks project's name, which its Trino catalogs are named after.
    project: str
    feature_store: Any
    semantic_layer: Any
    datasets: Any
    trino_catalogs: Any
    #: The client's feature class, which a :class:`Mounter` is built with.
    feature: Callable[..., Any]
    #: The feature store ``ontology.yaml`` names; ``None`` for the project's own.
    feature_store_name: str | None = None


def login_target() -> Target:
    """The project of the process's Hopsworks login, with the feature store
    ``ontology.yaml`` names. Raises what the client raises."""
    from auto_ontology.hopsworks.client import feature_store, login
    from auto_ontology.hopsworks.config import load
    from auto_ontology.hopsworks.mounting import feature_class

    project = login()
    name = load().feature_store
    return Target(
        project=project.name,
        feature_store=feature_store(name),
        semantic_layer=project.get_semantic_layer_api(),
        datasets=project.get_dataset_api(),
        trino_catalogs=project.get_trino_catalog_api(),
        feature=feature_class(),
        feature_store_name=name,
    )


def system_directory() -> str:
    """The directory of ``ontology.yaml``, relative to the Hopsworks project.

    Raises ``ValueError`` when the config path does not name it, as a bare
    ``ontology.yaml`` in the working directory does: only a job names its
    config by its path in the project.
    """
    from auto_ontology.hopsworks.config import config_path

    path = PurePosixPath(config_path())
    if path.is_relative_to(_HOPSFS):
        path = path.relative_to(_HOPSFS)
    if str(path.parent) == ".":
        raise ValueError(f"the config path {config_path()} names no directory")
    return str(path.parent)


def export_ossie(database_name: str) -> str:
    """The Ossie semantic model of ``database_name`` as upstream's export
    writes it. Raises ``LookupError`` for a database the catalog does not
    have, and what the export raises."""
    from auto_ontology.dal.datasources import fetch_databases
    from auto_ontology.server.model_interchange.schemas import (
        ExportRequest,
        ModelFormat,
    )
    from auto_ontology.server.model_interchange.service import export_model

    ids = [str(db["id"]) for db in fetch_databases() if db["name"] == database_name]
    if not ids:
        raise LookupError(f"the catalog has no database {database_name!r}")
    return export_model(ExportRequest(databases=ids, format=ModelFormat.OSSIE))


def convert(ossie: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``ossie`` through Apache Ossie's dbt converter: the manifest, and a
    report line for each issue, worded as the converter's CLI prints it.
    Raises the converter's validation error for a model it cannot read."""
    from ossie import OssieSemanticModel
    from ossie_dbt.ossie_to_msi import OssieToMSIConverter

    # The CLI's own words, so a line reads as `ossie-dbt ossie-to-msi`
    # prints it. Private, and safe while the converter is pinned to a commit.
    from ossie_dbt.cli import _DROPPED_ISSUE_TYPES, _ISSUE_REASON

    result = OssieToMSIConverter().convert(OssieSemanticModel.model_validate(ossie))
    report = []
    for issue in result.issues:
        verb = (
            "was dropped"
            if issue.issue_type in _DROPPED_ISSUE_TYPES
            else "was converted with loss"
        )
        reason = _ISSUE_REASON.get(issue.issue_type, issue.issue_type.value)
        report.append(
            f"{issue.issue_type.value}: {issue.element_name} {verb} during "
            f"conversion because {reason}"
        )
    # A pydantic v1 model, whose JSON is .json() and not .model_dump_json().
    manifest = json.loads(result.output.json(by_alias=True, exclude_none=True))
    return manifest, report


def _semantic_layer_on(semantic_layer: Any) -> bool:
    """Whether the cluster serves the semantic layer, which answers every
    request with 404 while it is switched off."""
    try:
        semantic_layer.get_projects()
    except Exception as exc:
        if getattr(getattr(exc, "response", None), "status_code", None) == 404:
            return False
        raise
    return True


def catalog_name(project: str, data_source: str) -> str:
    """The name a Trino catalog made from ``data_source`` gets unless its
    creator chose another: ``create_trino_catalog()`` and the UI propose it
    (``TrinoCatalogTemplates.suggestedName`` in hopsworks-ee)."""
    suffix = re.sub(r"[^a-z0-9_]", "_", data_source.lower())
    if not suffix or not "a" <= suffix[0] <= "z":
        suffix = f"ds_{suffix}"
    return f"{project.lower()}__{suffix[:_CATALOG_SUFFIX_LIMIT]}"


def _serves(catalog: Mapping[str, Any]) -> bool:
    """Whether Trino serves ``catalog`` to every member, as the semantic
    layer requires (``SemanticBuildController.loaded`` in hopsworks-ee)."""
    status, operation = catalog.get("status"), catalog.get("operation")
    return (
        catalog.get("scope") != "PRIVATE"
        and status != "FAILED"
        and operation != "REMOVE"
        and (status == "SYNCED" or operation == "UPDATE")
    )


def _has_catalog(target: Target, data_source: str) -> bool:
    """Whether Trino serves a catalog of the project made from ``data_source``,
    the one the semantic layer reads a mounted table through.

    A catalog the listing says was made from a data source
    (``createdFromDataSource``) is matched on that, and on the feature store
    the data source is in (``createdFromFeaturestoreId``, ``target``'s) when
    the listing gives it, since two feature stores can each have a data
    source of the name; any other by the name such a catalog gets by default,
    which is all an older backend gives, so there a renamed catalog is not
    seen.
    """
    wanted = catalog_name(target.project, data_source)
    for catalog in target.trino_catalogs.get_catalogs() or []:
        made_from = catalog.get("createdFromDataSource")
        if made_from is not None:
            store_id = catalog.get("createdFromFeaturestoreId")
            matches = made_from == data_source and (
                store_id is None or store_id == target.feature_store.id
            )
        else:
            matches = catalog.get("name") == wanted
        if matches and _serves(catalog):
            return True
    return False


def _key(database_name: str, table: Table) -> str:
    """The table as the export's dataset names its source."""
    return ".".join(part for part in (database_name, table.schema, table.name) if part)


def _refused(error: Exception) -> bool:
    """Whether ``error`` is the client's ``SemanticBuildException``, which
    carries the build and its issues."""
    return hasattr(error, "build") and isinstance(getattr(error, "issues", None), list)


def _publish(
    target: Target, name: str, root: str, manifest: Mapping[str, Any]
) -> tuple[Any, list[str]]:
    """The build, or ``None`` and the report lines of a manifest the semantic
    layer refused. Raises any other error of the client."""
    with tempfile.TemporaryDirectory() as scratch:
        try:
            return (
                publish(
                    target.semantic_layer,
                    target.datasets,
                    name,
                    root,
                    manifest,
                    Path(scratch),
                ),
                [],
            )
        except Exception as error:
            if not _refused(error):
                raise
            headline = next(iter(str(error).splitlines()), "")
            return None, [
                f"semantic project {name} did not compile and serves its last "
                f"valid build, if it has one: {headline}",
                *(f"  {issue}" for issue in error.issues),
            ]


def _await_serving(project: Any, build: Any) -> str | None:
    """Wait until ``project`` answers from ``build``, at most
    :data:`SERVING_WAIT_SECONDS`; a report line when it did not."""
    waited = time.monotonic()
    while True:
        try:
            if project.serving().build_id == build.id:
                return None
        except Exception as error:
            return f"cannot tell which build answers: {error}"
        if time.monotonic() - waited >= SERVING_WAIT_SECONDS:
            return (
                f"build {build.id} was not answering after "
                f"{SERVING_WAIT_SECONDS:.0f} s; questions were checked against "
                "the build that was"
            )
        time.sleep(_SERVING_POLL_SECONDS)


def publish_database(
    database_name: str,
    target: Target,
    *,
    system: str,
    directory: str,
    export: Callable[[str], str] = export_ossie,
    suggester: Suggester | None = None,
) -> list[str]:
    """Publish the ontology of ``database_name`` as a semantic project of
    ``target``; returns the report.

    ``system`` is the system's slug and ``directory`` its directory, relative
    to the Hopsworks project. The semantic project, its folder and the
    manifest in it are created or replaced, and the project is compiled.

    Skips with a single report line, and changes nothing, when the semantic
    layer is switched off, when no source reads the database, when its data
    source has no Trino catalog that Trino serves (the semantic layer reads a
    mounted table only through one; none is created here), or when no table
    of it is mounted. A manifest that does not compile is reported with the
    compiler's issues, and the semantic project keeps serving its last valid
    build. Raises what the export, the converter and the client raise
    otherwise. Blocks while the semantic layer compiles, ten minutes at most
    each time.

    With ``suggester``, the manifest carries the suggested and certified
    questions as saved queries. When the stored ones make the manifest fail
    to compile, it is published again without them. After a valid build the
    suggester runs against it (:meth:`Suggester.run`), and the project is
    published again with what it returns when that differs; a refusal then
    leaves the first build serving.
    """
    from auto_ontology.connectors.sources import list_sources
    from auto_ontology.hopsworks.mounting import catalog_tables, data_source

    if not _semantic_layer_on(target.semantic_layer):
        return [f"{SKIPPED}the semantic layer is not switched on in this cluster"]
    source = next(
        (s["name"] for s in list_sources() if s["database_name"] == database_name),
        None,
    )
    if source is None:
        return [f"{SKIPPED}no source reads database {database_name}"]
    if not _has_catalog(target, source):
        return [
            f"{SKIPPED}data source {source} has no Trino catalog "
            f"{catalog_name(target.project, source)} that Trino serves, and the "
            "semantic layer reads a mounted table only through one"
        ]
    mounter = Mounter(
        target.feature_store,
        data_source(target.feature_store, source),
        target.feature,
        describe=False,
    )
    bindings = {}
    for found in catalog_tables(database_name):
        mount = mounter.find(found.table)
        if mount is not None:
            bindings[_key(database_name, found.table)] = Binding(
                mount.name, mount.version, mount.features, target.feature_store_name
            )
    if not bindings:
        return [f"{SKIPPED}no table of {database_name} is mounted as a feature group"]

    ossie = yaml.safe_load(export(database_name))
    report = prepare(ossie)
    converted, issues = convert(ossie)
    report += issues

    def finished(saved: list[Suggestion]) -> dict[str, Any]:
        """The manifest with ``saved`` as its saved queries; its report is
        the one already taken."""
        manifest = copy.deepcopy(converted)
        finish(manifest, ossie, bindings, saved_queries=[saved_query(q) for q in saved])
        return manifest

    manifest = copy.deepcopy(converted)
    report += finish(manifest, ossie, bindings)
    carried: list[Suggestion] = []
    if suggester is not None:
        metrics = {metric["name"] for metric in manifest.get("metrics") or []}
        for question in suggester.published(database_name):
            if set(question.metrics) <= metrics:
                carried.append(question)
            else:
                report.append(
                    f"saved query {question.name} left out: the project has no "
                    f"metric {', '.join(sorted(set(question.metrics) - metrics))}"
                )

    name = project_name(f"{system}_{database_name}")
    parent = f"{directory}/semantic"
    root = f"{parent}/{name}"
    if not target.datasets.exists(parent):
        target.datasets.mkdir(parent)
    if carried:
        build, refusal = _publish(target, name, root, finished(carried))
        if build is None:
            report += refusal
            report.append(
                f"publishing {name} again without its {len(carried)} saved queries"
            )
            carried = []
            build, refusal = _publish(target, name, root, manifest)
    else:
        build, refusal = _publish(target, name, root, manifest)
    if build is None:
        return report + refusal
    report.append(f"published as semantic project {name}, build {build.id}")
    if suggester is None:
        return report

    project = target.semantic_layer.get_project(name)
    waited = _await_serving(project, build)
    if waited is not None:
        report.append(waited)
    outcome = suggester.run(project, database_name)
    report += outcome.report
    wanted = [saved_query(q) for q in outcome.published]
    if wanted == [saved_query(q) for q in carried]:
        return report
    build, refusal = _publish(target, name, root, finished(outcome.published))
    if build is None:
        return report + refusal
    report.append(f"published again with {len(wanted)} saved queries, build {build.id}")
    return report


def publish_compiled(
    databases: Iterable[str], *, suggester: Suggester | None = None
) -> None:
    """Publish each of ``databases`` with the process's Hopsworks login and
    ``suggester`` (:func:`publish_database`), and log its report. Never
    raises: a database that fails is logged and the others go on."""
    databases = list(databases)
    if not databases:
        return
    try:
        from auto_ontology.hopsworks.config import load

        target = login_target()
        system = load().name
        directory = system_directory()
    except Exception:
        logger.exception("Cannot publish to the semantic layer")
        return
    for database_name in databases:
        try:
            report = publish_database(
                database_name,
                target,
                system=system,
                directory=directory,
                suggester=suggester,
            )
        except Exception:
            logger.exception(
                "Could not publish %s to the semantic layer", database_name
            )
            continue
        for line in report:
            logger.info("Semantic layer, %s: %s", database_name, line)

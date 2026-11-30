# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the entities that the certified entity columns name.

For every entity type (a Term) with certified NAMES links, the distinct values
of each linked column are read with their counts through the source's
connector, at most ``--max-values`` per column (said in the log when a column
has more), and resolved together (:func:`~auto_ontology.entities.engine.resolve_type`),
so two sources resolve into the same entities. The rows that changed are
written to the type's alias feature group, and the rows of spellings that are
gone are removed; a row a person decided is never written over or removed.

A column tagged ``PII`` is resolved only while the ``entity_resolution_pii``
switch is on; its values are then never embedded or shown to the model, and
the alias feature group carries the ``pii`` keyword. A row the run does not
resolve, a person's included, takes its column's tag as it is now. Each run
then reconciles the type's embeddings with its rows: a normalised form keeps
its embedding only while a row it keeps has the form and no row with the
form is personal data (:mod:`auto_ontology.entities.personal`), so the
embeddings of forms that became personal data, and of forms no row has any
more, go, whatever an earlier run left. The model sees a value with up to
three other text columns of one source row holding it, never a column tagged
``PII``.

The alias store is written only while the run holds the writer lease, which
is checked right before each write (``Resolver.fence``).

A Term that has an alias store and no certified column any more (its last
one rejected) has its store emptied, a person's decisions included.

Runs at the end of the compile job, after the semantic publication, in
compile's run (:func:`run_after_compile`), and as the ``<slug>-resolve`` job
in a run of its own (:mod:`.runtime`), which reads the graph and writes
nothing to it, so it publishes nothing. The exit code is non-zero when any
type failed.
"""

from __future__ import annotations

import argparse
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from auto_ontology.entities.aliases import (
    RAW_VALUE_LIMIT,
    AliasKey,
    AliasRow,
    AliasStore,
    ColumnRef,
    EntityType,
    source_name,
    term_key,
)
from auto_ontology.entities.engine import (
    Adjudicate,
    Alias,
    Embed,
    Report,
    resolve_type,
)
from auto_ontology.entities.pairs import METHOD_PERSON, Thresholds, thresholds_for
from auto_ontology.entities.personal import PersonalColumns, personal_columns
from auto_ontology.jobs.runtime import JOB_LEASE_WAIT_SECONDS, pipeline

if TYPE_CHECKING:
    from auto_ontology.connectors.base import SQLDatabase

logger = logging.getLogger(__name__)

#: Distinct values read per column and run, at most.
MAX_VALUES = 50_000
#: Other columns of a source row the model sees with a value, at most.
CONTEXT_COLUMNS = 3
#: Values per query for the model's source rows.
CONTEXT_BATCH = 500

_KEY_NAME = re.compile(r"(?i:(?:^|_)id)$|[a-z]I[dD]$")

#: ``(database, schema, table) -> (feature group, version)`` of the table's
#: mount, or ``None`` when it is not mounted. Raises when it cannot tell.
MountFinder = Callable[[str, str | None, str], tuple[str, int] | None]


def _native(value: Any) -> Any:
    """``value`` without the numpy scalar a driver's frame may wrap it in."""
    unwrap = getattr(value, "item", None)
    if callable(unwrap) and not isinstance(value, (str, bytes)):
        return unwrap()
    return value


def raw_text(value: Any) -> str | None:
    """A source value as the spelling the aliases store, or ``None`` for a
    value that names nothing: empty, or longer than :data:`RAW_VALUE_LIMIT`."""
    value = _native(value)
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    text = str(value).strip()
    if not text or len(text) > RAW_VALUE_LIMIT:
        return None
    return text


def read_values(
    connector: SQLDatabase,
    schema: str | None,
    table: str,
    column: str,
    limit: int,
) -> tuple[list[tuple[str, int, Any]], bool]:
    """The distinct values of ``column``, most frequent first:
    ``(spelling, rows, value as stored)``, and whether that is all of them.
    Raises what the connector raises."""
    from auto_ontology.utils.sql_identifiers import quoted_identifier

    quoted = quoted_identifier(column, getattr(connector, "dialect", None))
    frame = connector.execute(
        f"SELECT {quoted} AS entity_value, COUNT(*) AS entity_count "
        f"FROM {connector.qualify(schema, table)} WHERE {quoted} IS NOT NULL "
        f"GROUP BY {quoted} ORDER BY 2 DESC, 1 LIMIT {limit + 1}"
    )
    found: list[tuple[str, int, Any]] = []
    if frame is not None and not frame.empty:
        for value, count in frame.iloc[:, :2].itertuples(index=False):
            text = raw_text(value)
            if text is not None:
                found.append((text, int(count), _native(value)))
    complete = frame is None or len(frame) <= limit
    return found[:limit], complete


def context_columns(
    columns: Sequence[Mapping[str, Any]], entity_column: str, personal: set[str]
) -> list[str]:
    """Up to :data:`CONTEXT_COLUMNS` text columns of a table to show the model
    with a value of ``entity_column``: not it, not tagged ``PII``, not a key."""
    from auto_ontology.utils.column_types import is_text_type

    return [
        str(column["column_name"])
        for column in columns
        if column["column_name"] != entity_column
        and column["id"] not in personal
        and is_text_type(column.get("data_type"))
        and not _KEY_NAME.search(str(column["column_name"]))
    ][:CONTEXT_COLUMNS]


@dataclass
class ColumnRead:
    """The values one certified column holds this run."""

    ref: ColumnRef
    connector: Any
    values: list[tuple[str, int, Any]]
    complete: bool
    personal: bool
    context: list[str] = field(default_factory=list)

    @property
    def location(self) -> tuple[str, str | None, str, str]:
        ref = self.ref
        return (ref.database, ref.schema, ref.table, ref.column)

    def aliases(self) -> list[Alias]:
        return [
            Alias(self.ref, text, count, self.personal)
            for text, count, _ in self.values
        ]


class SourceRows:
    """The engine's ``context``: one source row of each value, with its
    columns of :attr:`ColumnRead.context`. Values of a column tagged ``PII``,
    or of a column with no such columns, get none."""

    def __init__(self, reads: Iterable[ColumnRead]) -> None:
        self._reads = {read.ref.key: read for read in reads}

    def __call__(self, aliases: Sequence[Alias]) -> dict[AliasKey, dict[str, str]]:
        found: dict[AliasKey, dict[str, str]] = {}
        by_column: dict[tuple[str, int, str], list[Alias]] = defaultdict(list)
        for alias in aliases:
            by_column[alias.ref.key].append(alias)
        for key, wanted in by_column.items():
            read = self._reads.get(key)
            if read is None or read.personal or not read.context:
                continue
            stored: dict[str, list[Any]] = defaultdict(list)
            for text, _, value in read.values:
                stored[text].append(value)
            values = [value for alias in wanted for value in stored.get(alias.raw, [])]
            for start in range(0, len(values), CONTEXT_BATCH):
                for text, row in _rows(read, values[start : start + CONTEXT_BATCH]):
                    found.setdefault((*key, text), row)
        return found


def _rows(read: ColumnRead, values: Sequence[Any]) -> list[tuple[str, dict[str, str]]]:
    import pandas as pd
    from sqlglot import exp

    from auto_ontology.utils.sql_identifiers import quoted_identifier

    connector = read.connector
    dialect = getattr(connector, "dialect", None)
    quoted = quoted_identifier(read.ref.column, dialect)
    others = [quoted_identifier(name, dialect) for name in read.context]
    literals = ", ".join(exp.convert(value).sql(dialect=dialect) for value in values)
    frame = connector.execute(
        f"SELECT * FROM (SELECT {quoted} AS entity_value, {', '.join(others)}, "
        f"ROW_NUMBER() OVER (PARTITION BY {quoted} ORDER BY {quoted}) AS entity_row "
        f"FROM {connector.qualify(read.ref.schema, read.ref.table)} "
        f"WHERE {quoted} IN ({literals})) ranked WHERE entity_row = 1"
    )
    rows: list[tuple[str, dict[str, str]]] = []
    if frame is None or frame.empty:
        return rows
    # By position: some engines answer with the column names upper-cased.
    for found in frame.iloc[:, : 1 + len(read.context)].itertuples(index=False):
        text = raw_text(found[0])
        if text is None:
            continue
        shown = {
            name: str(_native(value)).strip()
            for name, value in zip(read.context, found[1:], strict=True)
            if not pd.isna(value) and str(value).strip()
        }
        rows.append((text, shown))
    return rows


def _embeddable(rows: Iterable[AliasRow], personal: PersonalColumns) -> set[str]:
    """The normalised forms of ``rows`` that may have an embedding: those of
    a row that is not personal data, as ``personal`` tells, and of no row
    that is."""
    public: set[str] = set()
    private: set[str] = set()
    for row in rows:
        (private if personal(row) else public).add(row.normalized_value)
    return public - private


@dataclass
class Resolver:
    """Resolves every entity type with certified columns into ``store``.

    ``connector_for`` finds a catalog database's connector, ``mounted`` a
    table's feature group. ``embed`` and ``adjudicate`` may be ``None``:
    uncertain pairs then stay apart. ``thresholds`` are those of the model
    ``embed`` uses. ``fence`` runs right before each write
    of ``store`` and raises to stop the type's resolution
    (:func:`~auto_ontology.store.context.confirm_writer` in a job).
    """

    store: AliasStore
    connector_for: Callable[[str], Any]
    mounted: MountFinder
    embed: Embed | None = None
    adjudicate: Adjudicate | None = None
    thresholds: Thresholds = Thresholds()
    allow_pii: bool = False
    max_values: int = MAX_VALUES
    decided_by: str = "entity_resolution"
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    fence: Callable[[], None] = lambda: None

    def run(self, only: str | None = None) -> tuple[list[Report], int]:
        """Resolve every type, or only Term ``only``, then empty the alias
        stores of the Terms that have one and no certified column any more
        (:meth:`prune`); returns the reports and how many types failed. A
        type that fails is logged and the others go on."""
        from auto_ontology.dal.entity_columns import list_certified
        from auto_ontology.dal.pii import pii_tagged_column_ids
        from auto_ontology.jobs.embed import database_names

        links = [
            link
            for link in list_certified()
            if only is None or link["term_name"] == only
        ]
        reports: list[Report] = []
        failed = 0
        if links:
            personal = pii_tagged_column_ids([link["column_id"] for link in links])
            databases = set(database_names())
            by_type: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for link in links:
                by_type[(link["term_id"], link["term_name"])].append(link)
            for (term_id, term_name), group in sorted(
                by_type.items(), key=lambda i: i[0][1]
            ):
                try:
                    reports.append(
                        self.resolve(
                            EntityType(term_id, term_name), group, personal, databases
                        )
                    )
                except Exception:
                    failed += 1
                    logger.exception("Could not resolve the %s entities", term_name)
        else:
            logger.info("No certified entity columns%s", f" of {only}" if only else "")
        return reports, failed + self.prune({link["term_id"] for link in links}, only)

    def prune(self, certified: set[str], only: str | None = None) -> int:
        """Empty the alias store of every Term of the system, or of the Terms
        named ``only``, that has one and is none of the ``certified`` Term
        ids: its rows, a person's decisions included, since no column of it
        is certified any more, and the embeddings of their spellings. A
        deleted Term's store goes the same way. Returns how many stores could
        not be emptied, each logged."""
        keep = {term_key(term_id) for term_id in certified}
        try:
            stored = self.store.stored()
            if only is not None:
                from auto_ontology.dal.terms import fetch_all_terms

                named = {
                    term_key(term["id"])
                    for term in fetch_all_terms(search=only)
                    if term["name"] == only
                }
                stored = {key: name for key, name in stored.items() if key in named}
        except Exception:
            logger.exception("Could not list the alias stores to prune")
            return 1
        failed = 0
        for key, name in sorted(stored.items()):
            if key in keep:
                continue
            try:
                removed = self.store.clear(key)
            except Exception:
                failed += 1
                logger.exception("Could not empty the alias store %s", name)
                continue
            if removed:
                logger.info(
                    "Removed the %d aliases in %s: no column of its Term is certified",
                    removed,
                    name,
                )
        return failed

    def _ref(self, link: Mapping[str, Any]) -> ColumnRef:
        database, schema, table = (
            link["database_name"],
            link["schema_name"] or None,
            link["table_name"],
        )
        mount = self.mounted(database, schema, table)
        source, version = mount or (source_name(database, schema, table), 0)
        return ColumnRef(database, schema, table, link["column_name"], source, version)

    def _read(self, link: Mapping[str, Any], personal: bool) -> ColumnRead | None:
        from auto_ontology.dal.datasources import fetch_columns_for_table
        from auto_ontology.dal.pii import pii_tagged_column_ids

        where = f"{link['database_name']}.{link['table_name']}.{link['column_name']}"
        connector = self.connector_for(link["database_name"])
        if connector is None:
            logger.error("%s: no connector reads %s", where, link["database_name"])
            return None
        try:
            ref = self._ref(link)
            values, complete = read_values(
                connector, ref.schema, ref.table, ref.column, self.max_values
            )
        except Exception:
            logger.exception(
                "%s: its values could not be read; its aliases stay", where
            )
            return None
        if not complete:
            logger.warning(
                "%s has more than %d distinct values; the %d most frequent are "
                "resolved this run",
                where,
                self.max_values,
                self.max_values,
            )
        shown: list[str] = []
        if not personal:
            columns = (fetch_columns_for_table(link["table_id"]) or {}).get(
                "columns"
            ) or []
            tagged = pii_tagged_column_ids([column["id"] for column in columns])
            shown = context_columns(columns, link["column_name"], tagged)
        return ColumnRead(ref, connector, values, complete, personal, shown)

    def resolve(
        self,
        entity_type: EntityType,
        links: Sequence[Mapping[str, Any]],
        personal: set[str],
        databases: set[str],
    ) -> Report:
        """Resolve one type from its certified ``links``; ``personal`` are
        the column ids tagged ``PII``, ``databases`` the catalog's, whose
        rows of columns no longer linked are removed."""
        reads: list[ColumnRead] = []
        linked: set[tuple[str, str | None, str, str]] = set()
        for link in links:
            tagged = link["column_id"] in personal
            if tagged and not self.allow_pii:
                logger.info(
                    "%s.%s is personal data and entity_resolution_pii is off; "
                    "not resolved",
                    link["table_name"],
                    link["column_name"],
                )
                continue
            linked.add(
                (
                    link["database_name"],
                    link["schema_name"] or None,
                    link["table_name"],
                    link["column_name"],
                )
            )
            read = self._read(link, tagged)
            if read is not None:
                reads.append(read)

        previous = self.store.read(entity_type)
        resolution = resolve_type(
            entity_type.name,
            [alias for read in reads for alias in read.aliases()],
            previous=previous,
            embed=self.embed,
            adjudicate=self.adjudicate,
            context=SourceRows(reads),
            thresholds=self.thresholds,
            decided_at=self.now(),
            decided_by=self.decided_by,
        )
        current = {row.key for row in resolution.rows}
        complete = {read.location for read in reads if read.complete}
        stale = [
            row.key
            for row in previous
            if row.method != METHOD_PERSON
            and row.key not in current
            and (
                row.location[:4] in complete
                or (row.location[:4] not in linked and row.database_name in databases)
            )
        ]
        gone = set(stale)
        # A row this run did not resolve, a person's among them, takes its
        # column's tag as it is now.
        columns = personal_columns([entity_type.term_id])
        retagged = [
            replace(row, pii=now, embedding=None)
            for row in previous
            if row.key not in current
            and row.key not in gone
            and (now := columns.tagged_now(row)) is not None
            and now != row.pii
        ]
        kept = {row.key: row for row in previous if row.key not in gone}
        kept.update((row.key, row) for row in [*resolution.rows, *retagged])
        embeddable = _embeddable(kept.values(), columns)
        changed = [
            row if row.normalized_value in embeddable else replace(row, embedding=None)
            for row in [*resolution.changed, *retagged]
        ]
        # Before the rows change: a run cut short then leaves the next one the
        # rows that name these forms, which the vector listing may not reach.
        unwanted = (
            self.store.vector_keys(entity_type)
            | {row.normalized_value for row in previous if not row.pii}
        ) - embeddable
        if unwanted:
            self.fence()
            self.store.drop_vectors(entity_type, unwanted)
        written = 0
        if changed:
            self.fence()
            written = self.store.write(entity_type, changed)
        deleted = 0
        if stale:
            self.fence()
            deleted = self.store.delete(entity_type, stale)
        holds_pii = any(row.pii for row in kept.values())
        if written or deleted or holds_pii:
            self.store.mark_pii(entity_type, holds_pii)
        report = resolution.report
        logger.info(
            "Entities %s; %d alias rows written, %d removed",
            report.line(),
            written,
            deleted,
        )
        return report


def mount_finder() -> MountFinder:
    """Finds a table's feature group through its source's data source, as
    the process's Hopsworks login; finds none when ``ontology.yaml`` mounts
    no tables."""
    from auto_ontology.hopsworks.config import load

    config = load()
    if not config.mount_tables:
        return lambda database, schema, table: None

    from auto_ontology.dal.connections import list_connections
    from auto_ontology.hopsworks.client import feature_store
    from auto_ontology.hopsworks.mount import Mounter
    from auto_ontology.hopsworks.mounting import data_source, feature_class

    sources = {
        source["database_name"]: source["data_source"]
        for source in list_connections()
        if source.get("data_source")
    }
    store = feature_store(config.feature_store)
    mounters: dict[str, Mounter] = {}

    def find(database: str, schema: str | None, table: str) -> tuple[str, int] | None:
        name = sources.get(database)
        if name is None:
            return None
        if name not in mounters:
            mounters[name] = Mounter(
                store, data_source(store, name), feature_class(), describe=False
            )
        return mounters[name].listed_as(schema, table)

    return find


def _connector_for(database_name: str) -> Any:
    from auto_ontology.connectors import get_connectors

    key = database_name.casefold()
    return next(
        (
            connector
            for connector in get_connectors()
            if str(getattr(connector, "database_name", "")).casefold() == key
        ),
        None,
    )


def embed_names(
    texts: Sequence[str], *, timeout: float | None = None, retries: int | None = None
) -> list[list[float] | None]:
    """Embed normalised names as the alias rows' embeddings are made: as
    passages, with the configured embedder. ``timeout`` and ``retries`` are
    per request, defaulting to the embedder's. Raises the client's error."""
    from auto_ontology.utils.embedding import embed_texts, get_embed_params

    return embed_texts(
        list(texts), get_embed_params(), "passage", timeout=timeout, retries=retries
    )


def _ask(messages: list[Any], schema: type[Any]) -> Any:
    from auto_ontology.utils.llm_invoke import (
        get_llm_client,
        invoke_with_structured_output,
    )

    return invoke_with_structured_output(get_llm_client(), messages, schema)


def configured_resolver() -> Resolver:
    """A :class:`Resolver` on the system's feature store, connectors, embedder
    and model, as the process's Hopsworks login."""
    from auto_ontology.entities.adjudicate import ModelAdjudicator
    from auto_ontology.hopsworks.client import feature_store
    from auto_ontology.hopsworks.config import load
    from auto_ontology.hopsworks.entity_aliases import HopsworksAliasStore
    from auto_ontology.infra.feature_flags import is_entity_resolution_pii_enabled
    from auto_ontology.store.context import confirm_writer
    from auto_ontology.store.lease import default_holder
    from auto_ontology.utils.embedding import get_embed_params

    config = load()
    thresholds = thresholds_for(get_embed_params().model_name)
    if thresholds.embedding_same is None:
        logger.info(
            "No pair is merged on its embedding alone: no threshold was "
            "measured for the embedding model %s",
            get_embed_params().model_name,
        )
    return Resolver(
        store=HopsworksAliasStore(
            feature_store(config.feature_store),
            system=config.name,
            prefix=config.feature_group_stem,
            dimension=config.embedding.dimension,
        ),
        connector_for=_connector_for,
        mounted=mount_finder(),
        embed=embed_names,
        adjudicate=ModelAdjudicator(_ask),
        thresholds=thresholds,
        allow_pii=is_entity_resolution_pii_enabled(),
        decided_by=default_holder(),
        fence=confirm_writer,
    )


def run_after_compile(resolver: Callable[[], Resolver] = configured_resolver) -> None:
    """Resolve every type at the end of a compile run, in its binding.
    Never raises."""
    try:
        _, failed = resolver().run()
    except Exception:
        logger.exception("Entity resolution failed")
        return
    if failed:
        logger.error("Entity resolution failed for %d entity type(s)", failed)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="resolve")
    parser.add_argument("--entity-type", help="resolve only the Term of this name")
    parser.add_argument(
        "--max-values",
        type=int,
        default=MAX_VALUES,
        help="distinct values read per column",
    )
    args = parser.parse_args(argv)

    with pipeline("resolve", JOB_LEASE_WAIT_SECONDS):
        resolver = configured_resolver()
        resolver.max_values = args.max_values
        _, failed = resolver.run(args.entity_type)
    return 1 if failed else 0

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source tables as external feature groups, and their ``pii`` keyword.

Mounting a table creates an external feature group over it in the project's
feature store: a definition that reads the source, with no copy of its data.
With ``describe`` the cluster's Platform Intelligence model writes a
description for every column and for the table and proposes types, a key and an
event time; without it the feature group takes the source's comments.

A feature is named after its column either way, changed only as far as the
feature store's naming rule forces, and never by the name the model proposes:
whatever reads the feature group through the source, the semantic layer among
it, addresses a column by the feature's name. A feature also records the
source's column name as it is.

A feature group that already reads the table is reused, whoever made it, and
nothing in it is overwritten: once a table is mounted, its descriptions are
edited in Hopsworks and read from there. A column the source gained since is
appended.

Everything here takes the feature store and the data source as objects of the
``hopsworks`` client and imports nothing from it, so it runs wherever a caller
has them.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

#: What Hopsworks accepts as the name of a feature group or a feature.
NAME_LIMIT = 63
DESCRIPTION_LIMIT = 256
PII_KEYWORD = "pii"

_NOT_NAME = re.compile(r"[^a-z0-9_]+")
_HASH_LENGTH = 8


@dataclass(frozen=True)
class Column:
    name: str
    comment: str | None = None


@dataclass(frozen=True)
class Table:
    """A table of the source, as the catalog knows it."""

    schema: str | None
    name: str
    columns: tuple[Column, ...]
    #: The key the source declares. It wins over a suggested one.
    primary_key: tuple[str, ...] = ()


@dataclass(frozen=True)
class Mount:
    """The feature group a table is read through."""

    name: str
    version: int
    #: False when a feature group that already read the table was reused.
    created: bool
    #: Feature name by source column name.
    features: dict[str, str]


def valid_name(text: str, qualified: str | None = None) -> str:
    """``text`` as a feature group or feature name: lower case, letters,
    digits and underscores, starting with a letter, at most
    :data:`NAME_LIMIT` characters.

    A name that had to be cut ends in a hash of ``qualified``, by default of
    ``text``, so two long names that share a beginning stay apart.
    """
    name = _NOT_NAME.sub("_", text.strip().lower()).strip("_")
    if not name or not name[0].isalpha():
        name = f"t_{name}" if name else "t"
    if len(name) <= NAME_LIMIT:
        return name
    digest = hashlib.sha256((qualified or text).encode()).hexdigest()[:_HASH_LENGTH]
    return f"{name[: NAME_LIMIT - _HASH_LENGTH - 1].rstrip('_')}_{digest}"


def feature_group_name(table: Table, taken: Iterable[str]) -> str:
    """The name ``table`` is mounted under: its own when no feature group has
    it, else ``<schema>_<table>``, else that with a hash of the qualified name."""
    used = set(taken)
    qualified = f"{table.schema}.{table.name}" if table.schema else table.name
    candidates = [valid_name(table.name, qualified)]
    if table.schema:
        candidates.append(valid_name(f"{table.schema}_{table.name}", qualified))
    for candidate in candidates:
        if candidate not in used:
            return candidate
    digest = hashlib.sha256(qualified.encode()).hexdigest()[:_HASH_LENGTH]
    return f"{candidates[-1][: NAME_LIMIT - _HASH_LENGTH - 1].rstrip('_')}_{digest}"


def cut(text: str | None) -> str | None:
    """``text`` within the length Hopsworks allows a description, cut at a word."""
    if text is None:
        return None
    text = " ".join(text.split())
    if len(text) <= DESCRIPTION_LIMIT:
        return text or None
    kept = text[: DESCRIPTION_LIMIT - 3]
    return f"{kept[: kept.rfind(' ')] if ' ' in kept else kept}..."


def _feature_names(columns: Iterable[str], taken: Iterable[str] = ()) -> dict[str, str]:
    """A valid feature name of its own for every source column: the column's
    name made valid, with a number when two columns come to the same.
    ``taken`` are the names the feature group has already."""
    names: dict[str, str] = {}
    used = set(taken)
    for column in columns:
        own = name = valid_name(column)
        number = 2
        while name in used:
            suffix = f"_{number}"
            name = f"{own[: NAME_LIMIT - len(suffix)]}{suffix}"
            number += 1
        names[column] = name
        used.add(name)
    return names


def _features(feature_group: Any) -> dict[str, str]:
    """Feature name by the source column it reads."""
    return {
        getattr(found, "column_name", None) or found.name: found.name
        for found in feature_group.features
    }


def _reading(features: dict[str, str], columns: Iterable[Column]) -> dict[str, str]:
    """``features`` keyed by the table's own column names.

    A feature made without a column name reads the column of its own name,
    and feature names are lower case: ``customerid`` reads ``CustomerID``
    when no other column of the table spells it that way. A column whose
    name is taken exactly by another, as ``cust_id`` beside ``CUST_ID`` in a
    case-sensitive source, is not matched by case.
    """
    names = {column.name for column in columns}
    matched = dict(features)
    for column in names - set(features):
        candidates = [
            known
            for known in features
            if known.lower() == column.lower() and known not in names
        ]
        if len(candidates) == 1:
            matched[column] = matched.pop(candidates[0])
    return matched


def _schema(source: Any) -> str | None:
    """The schema of a data source's table as the catalog names it.

    A MySQL data source lists its tables with an empty ``group`` and lists
    a feature group over one with ``group`` ``None``, while the catalog files
    them under the database, which is MySQL's schema.
    """
    return getattr(source, "group", None) or getattr(source, "database", None) or None


def _reads(feature_group: Any, table: Table) -> bool:
    source = getattr(feature_group, "data_source", None)
    if source is None or getattr(source, "table", None) != table.name:
        return False
    return _schema(source) == (table.schema or None)


def _read_table(feature_group: Any) -> tuple[str | None, str] | None:
    """``(schema, table)`` of the source table ``feature_group`` reads."""
    source = getattr(feature_group, "data_source", None)
    name = getattr(source, "table", None)
    return (_schema(source), name) if name else None


class Mounter:
    """Mounts the tables of one data source in one feature store.

    ``feature`` builds a feature of the ``hopsworks`` client from ``name``,
    ``type``, ``description``, ``primary`` and ``column_name``; pass
    ``hsfs.feature.Feature``. With ``describe`` every table that is created, or
    gains a column, costs one call to the Platform Intelligence model, which is
    sent a preview of the table's rows.
    """

    def __init__(
        self,
        feature_store: Any,
        data_source: Any,
        feature: Callable[..., Any],
        *,
        describe: bool,
    ) -> None:
        self._feature_store = feature_store
        self._data_source = data_source
        self._feature = feature
        self._describe = describe
        self._tables: dict[tuple[str | None, str], Any] | None = None
        self._reading: list[Any] | None = None
        self._taken: set[str] | None = None

    def mount(self, table: Table) -> Mount:
        """The feature group ``table`` is read through, created when none
        reads it yet.

        Raises ``LookupError`` when the data source does not list the table,
        and what the client raises: a table whose description failed is not
        mounted, and is mounted by a later call.
        """
        existing = self._existing(table)
        if existing is None:
            return self._create(table)
        return self._extend(existing, table)

    def find(self, table: Table) -> Mount | None:
        """The feature group that already reads ``table``, or ``None``.

        Creates and changes nothing and asks no model; raises what the
        client raises.
        """
        existing = self._existing(table)
        if existing is None:
            return None
        features = _reading(_features(existing), table.columns)
        return Mount(existing.name, existing.version, False, features)

    def listed_as(self, schema: str | None, name: str) -> tuple[str, int] | None:
        """The name and version of the feature group the data source lists as
        reading table ``name``, or ``None`` when it lists none.

        For a table as a query names it: ``schema`` may be ``None``, and the
        case may differ from the source's. A table of exactly that name wins
        over one that matches ignoring case. Raises ``LookupError`` when the
        name fits more than one table. Lists the data source's feature groups
        once per Mounter and fetches none; raises what the client raises.
        """
        listing = self._listing()

        def matching(fold: Callable[[str], str]) -> list[Any]:
            return [
                fg
                for fg in listing
                if (read := _read_table(fg)) is not None
                and fold(read[1]) == fold(name)
                and (schema is None or fold(read[0] or "") == fold(schema))
            ]

        found = matching(str) or matching(str.casefold)
        tables = {_read_table(fg) for fg in found}
        if len(tables) > 1:
            raise LookupError(
                f"{schema}.{name} fits {len(tables)} tables the data source lists"
            )
        return (found[0].name, found[0].version) if found else None

    def _listing(self) -> list[Any]:
        if self._reading is None:
            self._reading = list(self._data_source.get_feature_groups())
        return self._reading

    def _existing(self, table: Table) -> Any | None:
        listed = next((fg for fg in self._listing() if _reads(fg, table)), None)
        if listed is None:
            return None
        # What the data source lists is fetched again by name: the client
        # hands an external feature group back from that listing as an
        # ordinary one, and the server refuses a change made through it.
        return self._feature_store.get_external_feature_group(
            listed.name, listed.version
        )

    def _source_table(self, table: Table) -> Any:
        if self._tables is None:
            self._tables = {
                (_schema(found), found.table): found
                for found in self._data_source.get_tables()
            }
        try:
            return self._tables[(table.schema or None, table.name)]
        except KeyError:
            raise LookupError(
                f"the data source does not list the table {table.schema}.{table.name}"
            ) from None

    def _proposed(
        self, source_table: Any, columns: Iterable[Column]
    ) -> tuple[dict[str, dict[str, str | None]], Any]:
        """What to create features from, by source column, and the model's
        answer: the source's own type and comment, and with ``describe`` the
        model's type and description over them. ``suggested`` is the name the
        model calls the column by, which its key and event time are given in."""
        preview = source_table.get_data()
        # The client returns no preview for some tables; the source's comments
        # still describe them, and the next run can ask the model.
        types = (
            {found.name: found.type for found in preview.features}
            if preview is not None
            else {}
        )
        proposed = {
            column.name: {
                "suggested": None,
                "type": types.get(column.name),
                "description": cut(column.comment),
            }
            for column in columns
        }
        inferred = None
        if self._describe and preview is not None:
            inferred = source_table.infer_metadata(preview_data=preview)
            for found in inferred.features:
                target = proposed.get(found.original_name)
                if target is None:
                    continue
                target["suggested"] = found.new_name
                target["type"] = found.type or target["type"]
                target["description"] = cut(found.description) or target["description"]
        return proposed, inferred

    def _create(self, table: Table) -> Mount:
        source_table = self._source_table(table)
        columns, inferred = self._proposed(source_table, table.columns)
        names = _feature_names(columns)

        key = [names[column] for column in table.primary_key if column in names]
        event_time = description = None
        if inferred is not None:
            # Two columns the model gave one name make that name ambiguous:
            # the first keeps it.
            suggested: dict[str, str] = {}
            for column, found in columns.items():
                if found["suggested"]:
                    suggested.setdefault(found["suggested"], names[column])
            wanted = list(inferred.suggested_primary_key)
            if not key and all(name in suggested for name in wanted):
                key = [suggested[name] for name in wanted]
            event_time = suggested.get(inferred.suggested_event_time)
            description = cut(inferred.suggested_description)

        if self._taken is None:
            self._taken = {fg.name for fg in self._feature_store.get_feature_groups()}
        name = feature_group_name(table, self._taken)
        feature_group = self._feature_store.create_external_feature_group(
            name=name,
            version=1,
            description=description or "",
            primary_key=key,
            event_time=event_time,
            data_source=source_table,
            features=[
                self._feature(
                    name=names[column],
                    type=found["type"],
                    description=found["description"],
                    primary=names[column] in key,
                    column_name=column,
                )
                for column, found in columns.items()
            ],
            statistics_config=False,
        )
        feature_group.save()
        self._taken.add(name)
        self._reading.append(feature_group)
        return Mount(name, 1, True, names)

    def _extend(self, feature_group: Any, table: Table) -> Mount:
        """Append the columns the feature group does not have, and touch
        nothing it has."""
        features = _reading(_features(feature_group), table.columns)
        added = [column for column in table.columns if column.name not in features]
        if added:
            proposal, _ = self._proposed(self._source_table(table), added)
            names = _feature_names(proposal, features.values())
            feature_group.append_features(
                [
                    self._feature(
                        name=names[column],
                        type=found["type"],
                        description=found["description"],
                        primary=False,
                        column_name=column,
                    )
                    for column, found in proposal.items()
                ]
            )
            features.update(names)
        return Mount(feature_group.name, feature_group.version, False, features)


def mark_pii(feature_group: Any, tagged: bool, ours: bool) -> bool:
    """Keep the feature group's ``pii`` keyword in step with the ontology.

    ``tagged`` says whether a column of the table is tagged as personal data,
    ``ours`` whether the ontology set the keyword earlier. Returns the new
    ``ours``. The keyword is added when a column is tagged and removed when
    none is any more, but only a keyword the ontology set: one a person set
    stays, and the other keywords are never touched.
    """
    keywords = list(feature_group.get_keywords())
    present = PII_KEYWORD in keywords
    if tagged:
        if present:
            return ours
        feature_group.set_keywords([*keywords, PII_KEYWORD])
        return True
    if present and ours:
        feature_group.set_keywords(
            [keyword for keyword in keywords if keyword != PII_KEYWORD]
        )
    return False

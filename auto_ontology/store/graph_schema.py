# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The graph schema of the ontology's relate store.

Three things a relational schema declared and a property graph does not:

  node models   which properties a label has, what a write does to each value
                (the bounds the SQL column types applied), which get a value
                at creation, and which are derived from others
  ownership     which nodes a delete takes with it (the foreign keys to a
                parent row that cascaded)
  steps         uniqueness constraints, node keys and indexes, applied in
                order and recorded on the ``Ontology`` node with
                :data:`GRAPH_MODEL`

Each group of the data-access layer owns a section: its node models, its
entries in :data:`OWNED`, and its steps, appended to :data:`STEPS`, between
``# region`` and ``# endregion`` lines. A label owned by several groups' nodes
collects every group's entries.

A natural key is a node key: ``Schema``, ``Table`` and ``Column`` are unique
by name within their parent, so a child keeps its parent's id as a property
beside the ``CONTAINS`` relationship from the parent.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import relate

from auto_ontology.dal.types import Bounded, BoundedJSONText, JSONList, new_id, utcnow
from auto_ontology.store import provenance
from auto_ontology.store.context import graph
from auto_ontology.store.errors import UnknownCheckpointError

#: Version of the labels, relationship types and properties below. Revision 4's
#: projection of the RonDB ontology, which the graph job published, was 1. A
#: renamed or removed label, type or property bumps it; a new step alone does
#: not.
GRAPH_MODEL = 2

ONTOLOGY_ID = "ontology"

Row = dict[str, Any]
Execute = Callable[[str, dict[str, Any] | None], Any]


def _unchanged(value: Any) -> Any:
    return value


def _text(length: int) -> Callable[[Any], Any]:
    bound = Bounded(length)
    return lambda value: bound.process_bind_param(value, None)


def _json_text(length: int) -> Callable[[Any], Any]:
    bound = BoundedJSONText(length)
    return lambda value: bound.process_bind_param(value, None)


def _string_list(length: int, keep: str = "first") -> Callable[[Any], Any]:
    bound = JSONList(length, keep=keep)

    def encode(value: Any) -> Any:
        encoded = bound.process_bind_param(value, None)
        return None if encoded is None else json.loads(encoded)

    return encode


def _json(length: int | None = None) -> Callable[[Any], Any]:
    def encode(value: Any) -> Any:
        if value is None:
            return None
        encoded = value if isinstance(value, str) else json.dumps(value)
        if length is not None and len(encoded) > length:
            raise ValueError(
                f"JSON value of {len(encoded)} characters exceeds the "
                f"property's {length}"
            )
        return encoded

    return encode


def _from_json(value: Any) -> Any:
    return None if value is None else json.loads(value)


def _integer(value: Any) -> Any:
    return None if value is None else int(value)


def _number(value: Any) -> Any:
    return None if value is None else float(value)


def _boolean(value: Any) -> Any:
    return None if value is None else bool(value)


def md5_hex(text: str) -> str:
    """The value MySQL's ``md5()`` gave for *text* stored as utf8mb4."""
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass(frozen=True)
class Property:
    """One property of a label.

    ``encode`` is applied to a value on its way into the store and ``decode``
    on its way out. ``default`` is the value a new node gets when none is
    given: a constant, or a callable for one made per node.
    """

    name: str
    encode: Callable[[Any], Any] = _unchanged
    decode: Callable[[Any], Any] = _unchanged
    default: Any = None


@dataclass(frozen=True)
class NodeModel:
    """What a label stores.

    ``properties`` are the node's row: what a read of the whole node returns,
    in this order, with ``None`` for the absent ones. ``extra`` are stored and
    read by name only. ``derived`` are computed from the row at every write
    that changes their source, and never returned as part of it.

    The provenance names (:data:`~auto_ontology.store.provenance.PROPERTIES`)
    are the store's: a model that declares one raises ``ValueError``.
    """

    label: str
    properties: tuple[Property, ...]
    #: The natural key, enforced by a node key or a uniqueness constraint.
    key: tuple[str, ...]
    #: ``(parent label, property holding the parent's id)``.
    parent: tuple[str, str] | None = None
    extra: tuple[Property, ...] = ()
    derived: Mapping[str, tuple[str, Callable[[Any], Any]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        declared = {p.name for p in (*self.properties, *self.extra)} | set(self.derived)
        reserved = sorted(declared & set(provenance.PROPERTIES))
        if reserved:
            raise ValueError(
                f"{self.label} declares {', '.join(reserved)}: every node "
                "carries the provenance properties, which the store writes"
            )

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.properties)

    def property(self, name: str) -> Property:
        """The stored property *name*. Raises ``KeyError`` for an unknown one."""
        for candidate in (*self.properties, *self.extra):
            if candidate.name == name:
                return candidate
        raise KeyError(f"{self.label} has no property {name!r}")

    def stored(self, values: Mapping[str, Any]) -> Row:
        """*values* as the store holds them: unknown names dropped, each value
        encoded, and every derived property whose source is among them added.

        A ``None`` stays ``None``, which removes the property when written.
        """
        known = {p.name: p for p in (*self.properties, *self.extra)}
        out = {
            name: known[name].encode(value)
            for name, value in values.items()
            if name in known
        }
        for name, (source, derive) in self.derived.items():
            if source in out:
                out[name] = None if out[source] is None else derive(out[source])
        return out

    def created(self, values: Mapping[str, Any]) -> Row:
        """:meth:`stored` plus the defaults of every property not given, or
        given as ``None``, and a fresh ``id`` when there is none. A callable
        default is called once per call, so properties sharing one (a
        ``created_at`` and an ``updated_at``) get one value."""
        out = self.stored(values)
        called: dict[Callable[[], Any], Any] = {}
        for candidate in self.properties:
            if out.get(candidate.name) is None and candidate.default is not None:
                default = candidate.default
                if callable(default):
                    if default not in called:
                        called[default] = default()
                    default = called[default]
                out[candidate.name] = default
        return {name: value for name, value in out.items() if value is not None}

    def row(self, stored: Mapping[str, Any]) -> Row:
        """The node's row from its stored properties, decoded, absent ones
        ``None``."""
        return {p.name: p.decode(stored.get(p.name)) for p in self.properties}


@dataclass(frozen=True)
class Step:
    """One schema change: statements that are safe to run again."""

    id: str
    statements: tuple[str, ...]


# ---------------------------------------------------------------------------
# Catalog group: Database -> Schema -> Table -> Column, and Sql
# ---------------------------------------------------------------------------

DATABASE = "Database"
SCHEMA = "Schema"
TABLE = "Table"
COLUMN = "Column"
SQL = "Sql"

_ID = Property("id", default=new_id)
_CERTIFIED = Property("description_certified", encode=_boolean, default=False)

_CATALOG_MODELS = (
    NodeModel(
        DATABASE,
        (
            _ID,
            Property("name"),
            Property("connection", encode=_json(), decode=_from_json),
            Property("dialect"),
            Property("description"),
            _CERTIFIED,
            Property("imported_id"),
            Property("owner_id"),
            Property("created", default=utcnow),
            Property("pulled"),
        ),
        key=("name",),
        # The operation that removed the database's source, while its catalog
        # waits for the reset job (``connectors.sources.pending_removals``).
        extra=(Property("removal"),),
    ),
    NodeModel(
        SCHEMA,
        (
            _ID,
            Property("database_id"),
            Property("name"),
            Property("description", encode=_text(2000)),
            _CERTIFIED,
            Property("imported_id"),
            Property("owner_id"),
        ),
        key=("database_id", "name"),
        parent=(DATABASE, "database_id"),
    ),
    NodeModel(
        TABLE,
        (
            _ID,
            Property("schema_id"),
            Property("name"),
            Property("description", encode=_text(1500)),
            _CERTIFIED,
            Property("owner_id"),
            Property("pk", encode=_string_list(1000)),
            Property("table_type"),
            Property("is_junction_table", encode=_boolean, default=False),
            Property("imported_id"),
        ),
        key=("schema_id", "name"),
        parent=(SCHEMA, "schema_id"),
        # The case-insensitive lookups by table name read an index on this.
        derived={"name_lower": ("name", str.lower)},
    ),
    NodeModel(
        COLUMN,
        (
            _ID,
            Property("table_id"),
            Property("name"),
            Property("description", encode=_text(1500)),
            _CERTIFIED,
            Property("data_type", encode=_text(512)),
            Property("sample_values", encode=_json_text(800)),
            Property("format"),
            Property("is_unique", encode=_boolean),
            Property("distinct_ratio", encode=_number),
            Property("is_nullable", encode=_boolean),
            Property("ordinal_position", encode=_integer),
            Property("pii_processed", encode=_boolean, default=False),
            Property("imported_id"),
        ),
        key=("table_id", "name"),
        parent=(TABLE, "table_id"),
        # Was the table ``catalog_column_values``, apart only for NDB's row size.
        extra=(Property("distinct_values", encode=_json_text(3000)),),
    ),
    NodeModel(
        SQL,
        (
            _ID,
            Property("sql_full_query"),
            Property("query_count", encode=_integer, default=0),
            Property("created", default=utcnow),
            Property("last_seen"),
            Property("total_counter", encode=_integer, default=0),
            Property("last_query_timestamp"),
            Property("nodes_count", encode=_integer),
            Property("join_count", encode=_integer, default=0),
            Property("union_count", encode=_integer, default=0),
        ),
        key=("sql_hash",),
        derived={"sql_hash": ("sql_full_query", md5_hex)},
    ),
)

#: The catalog group's relationship types are
#: ``auto_ontology.catalog.constants.Edges``. These two the store's own
#: helpers write.
CONTAINS = "CONTAINS"
FOREIGN_KEY = "FOREIGN_KEY"

#: ``refs`` of a column ``JOIN`` or ``UNION``: the newest references are kept
#: when the list outgrows what the SQL column held.
encode_refs = _string_list(3000, keep="last")
#: ``join_columns`` of a table ``JOIN``, stored as JSON text.
encode_join_columns = _json(3000)
decode_join_columns = _from_json

_CATALOG_OWNED: dict[str, tuple[tuple[str, str], ...]] = {
    DATABASE: ((CONTAINS, SCHEMA),),
    SCHEMA: ((CONTAINS, TABLE),),
    TABLE: ((CONTAINS, COLUMN),),
}


def _unique(name: str, label: str, prop: str) -> str:
    return (
        f"CREATE CONSTRAINT {name} IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.{prop} IS UNIQUE"
    )


def _node_key(name: str, label: str, *props: str) -> str:
    key = ", ".join(f"n.{prop}" for prop in props)
    return (
        f"CREATE CONSTRAINT {name} IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE ({key}) IS NODE KEY"
    )


def _index(name: str, label: str, prop: str) -> str:
    return f"CREATE INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.{prop})"


_CATALOG_STEPS = (
    Step(
        "catalog-1",
        (
            _unique("ontology_id", "Ontology", "id"),
            _unique("database_id", DATABASE, "id"),
            _node_key("database_key", DATABASE, "name"),
            _unique("schema_id", SCHEMA, "id"),
            _node_key("schema_key", SCHEMA, "database_id", "name"),
            _unique("table_id", TABLE, "id"),
            _node_key("table_key", TABLE, "schema_id", "name"),
            _index("table_name_lower", TABLE, "name_lower"),
            _unique("column_id", COLUMN, "id"),
            _node_key("column_key", COLUMN, "table_id", "name"),
            _unique("sql_id", SQL, "id"),
            _node_key("sql_key", SQL, "sql_hash"),
        ),
    ),
)

# region access
# ---------------------------------------------------------------------------
# Access group: Zone and ZONE_OF, Group, its HAS_MEMBER Accounts
# ---------------------------------------------------------------------------

ZONE = "Zone"
GROUP = "Group"
ACCOUNT = "Account"
#: Zone to the Database, Schema or Table it grants.
ZONE_OF = "ZONE_OF"
#: Group to an Account, a Hopsworks username, that belongs to it.
HAS_MEMBER = "HAS_MEMBER"


def _name_key(name: str) -> str:
    """MySQL's ``lower(trim(name))``: ``TRIM`` strips spaces only."""
    return name.strip(" ").lower()


_ACCESS_MODELS = (
    NodeModel(
        ZONE,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("color"),
            Property("enabled", encode=_boolean, default=True),
        ),
        # Names repeat across databases: the rule is the DAL's, not a key.
        key=("id",),
        derived={"name_key": ("name", _name_key)},
    ),
    NodeModel(
        GROUP,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("color"),
            Property("role"),
            Property("created", default=utcnow),
        ),
        key=("name_key",),
        derived={"name_key": ("name", _name_key)},
    ),
    # No row of its own in RonDB: the user id of a membership. It exists while
    # some group has it as a member.
    NodeModel(ACCOUNT, (Property("id"),), key=("id",)),
)


def _exists(name: str, label: str, prop: str) -> str:
    return (
        f"CREATE CONSTRAINT {name} IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.{prop} IS NOT NULL"
    )


_ACCESS_STEPS = (
    Step(
        "access-1",
        (
            _unique("zone_id", ZONE, "id"),
            _index("zone_name_key", ZONE, "name_key"),
            # The NOT NULL columns of ``zone`` and ``user_group``.
            _exists("zone_name", ZONE, "name"),
            _exists("zone_enabled", ZONE, "enabled"),
            _unique("user_group_id", GROUP, "id"),
            _node_key("user_group_key", GROUP, "name_key"),
            _exists("user_group_name", GROUP, "name"),
            _exists("user_group_color", GROUP, "color"),
            _exists("user_group_role", GROUP, "role"),
            _exists("user_group_created", GROUP, "created"),
            _node_key("account_key", ACCOUNT, "id"),
        ),
    ),
)
# endregion

# region governance
# ---------------------------------------------------------------------------
# Governance group: Tag and Rule
#
#   (Term|Table|Column|ColumnAttribute|SqlAttribute)-[:TAGGED]->(Tag)
#       a label: ``tagged``, ``tagged_by``, and ``rule_id`` when a rule
#       applied it
#   (Rule)-[:APPLIES {position}]->(Tag)
#       the tags a rule applies, in the order they were picked
#
# A rule's labels are found through the tags it applies: its id is a property
# of the ``TAGGED`` relationship, which relate 1.4.0 finds only by walking
# every one of the type, while the tags lead to theirs.
# ---------------------------------------------------------------------------

TAG = "Tag"
RULE = "Rule"
TAGGED = "TAGGED"
APPLIES = "APPLIES"


def name_key(name: str) -> str:
    """``lower(trim(name))`` as MySQL computed the unique key of a tag or a
    rule: ``TRIM`` strips spaces only."""
    return name.strip(" ").lower()


_GOVERNANCE_MODELS = (
    NodeModel(
        TAG,
        (
            _ID,
            Property("name"),
            Property("created", default=utcnow),
            Property("modified"),
            Property("created_by"),
            Property("modified_by"),
        ),
        key=("name_key",),
        derived={"name_key": ("name", name_key)},
    ),
    NodeModel(
        RULE,
        (
            _ID,
            Property("name"),
            Property("search_term"),
            Property("text_match_option", default="contains"),
            Property("filters", encode=_json(), decode=_from_json, default="{}"),
            Property("created", default=utcnow),
            Property("modified"),
            Property("created_by"),
            Property("modified_by"),
        ),
        key=("name_key",),
        derived={"name_key": ("name", name_key)},
    ),
)

#: A tag and a rule own nothing: their relationships go with them.
_GOVERNANCE_OWNED: dict[str, tuple[tuple[str, str], ...]] = {}

_GOVERNANCE_STEPS = (
    Step(
        "governance-1",
        (
            _unique("tag_id", TAG, "id"),
            # Unique rather than a node key: ``name_key`` is derived on every
            # write, and the catalog tests declare the same uniqueness for
            # their stand-in tags, which relate refuses beside a node key.
            _unique("tag_name_key", TAG, "name_key"),
            _unique("rule_id", RULE, "id"),
            _unique("rule_name_key", RULE, "name_key"),
        ),
    ),
)
# endregion

# region terms
# ---------------------------------------------------------------------------
# Terms group: Term, ColumnAttribute, TermFamily
#
#   (:Table)-[:REPRESENTS]->(:Term)
#   (:ColumnAttribute)-[:PROPERTY_OF]->(:Term)       at most one per attribute
#   (:Column)-[:HAS_ATTRIBUTE]->(:ColumnAttribute)
#   (:Column)-[:SEMANTIC_FK {use_in_join_paths}]->(:ColumnAttribute)
#   (:Term)-[:MEMBER_OF {base_name}]->(:TermFamily)   at most one per term
#   (:Schema)-[:CONTAINS]->(:TermFamily)
#
# A Term and a ColumnAttribute have no owner: deleting a table or a column
# takes only the relationships. A TermFamily goes with its Schema.
# ---------------------------------------------------------------------------

TERM = "Term"
COLUMN_ATTRIBUTE = "ColumnAttribute"
TERM_FAMILY = "TermFamily"

REPRESENTS = "REPRESENTS"
PROPERTY_OF = "PROPERTY_OF"
HAS_ATTRIBUTE = "HAS_ATTRIBUTE"
SEMANTIC_FK = "SEMANTIC_FK"
MEMBER_OF = "MEMBER_OF"

#: ``source`` of what compilation writes, the SQL columns' default.
SEMANTIC_SOURCE = "semantic"


def _flag(value: Any) -> Any:
    """A NOT NULL boolean column read back: absent is its default, false."""
    return bool(value)


def _flag_property(name: str) -> Property:
    return Property(name, encode=_boolean, decode=_flag, default=False)


#: ``created`` is set on create; ``modified`` and ``modified_by`` only by a
#: person's edit in the app (``touch``), never by compilation.
_EDITED = (
    Property("created", default=utcnow),
    Property("modified"),
    Property("created_by"),
    Property("modified_by"),
)

_TERMS_MODELS = (
    NodeModel(
        TERM,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("source", default=SEMANTIC_SOURCE),
            Property("synonyms", encode=_string_list(None)),
            _flag_property("name_certified"),
            _flag_property("description_certified"),
            # ``generated`` or ``fallback``: whether compilation's model wrote
            # the Term or a placeholder stood in for it.
            Property("generation_status", default="generated"),
            Property("generation_note"),
            Property("owner_id"),
            *_EDITED,
            Property("imported_id"),
        ),
        key=("name", "source"),
    ),
    NodeModel(
        COLUMN_ATTRIBUTE,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("datatype"),
            Property("source", default=SEMANTIC_SOURCE),
            Property("source_column"),
            # A copy of the Term's name, kept in step by a rename: reads match
            # an attribute to its Term through it.
            Property("term_name"),
            # The table's id as a plain string, '' when unknown: no relationship.
            Property("table_id"),
            _flag_property("certified"),
            Property("description_suggestion"),
            _flag_property("pii_processed"),
            *_EDITED,
            Property("imported_id"),
        ),
        key=("name", "source_column", "term_name", "table_id", "source"),
    ),
    NodeModel(
        TERM_FAMILY,
        (_ID, Property("schema_id"), Property("prefix")),
        key=("schema_id", "prefix"),
        parent=(SCHEMA, "schema_id"),
    ),
)

_TERMS_OWNED: dict[str, tuple[tuple[str, str], ...]] = {
    SCHEMA: ((CONTAINS, TERM_FAMILY),),
}

_TERMS_STEPS = (
    Step(
        "terms-1",
        (
            _unique("term_id", TERM, "id"),
            _node_key("term_key", TERM, "name", "source"),
            _unique("column_attribute_id", COLUMN_ATTRIBUTE, "id"),
            _node_key(
                "column_attribute_key",
                COLUMN_ATTRIBUTE,
                "name",
                "source_column",
                "term_name",
                "table_id",
                "source",
            ),
            # The glossary and the bulk re-embed read the semantic ones.
            _index("term_source", TERM, "source"),
            _index("column_attribute_source", COLUMN_ATTRIBUTE, "source"),
            # An attribute is matched to its Term by name.
            _index("column_attribute_term_name", COLUMN_ATTRIBUTE, "term_name"),
            _unique("term_family_id", TERM_FAMILY, "id"),
            _node_key("term_family_key", TERM_FAMILY, "schema_id", "prefix"),
        ),
    ),
)
# endregion

# region analyses
# ---------------------------------------------------------------------------
# Analyses group: SqlAttribute, CustomAnalysis, PqlAnalysis, Acronym
#
#   (:SqlAttribute)-[:PROPERTY_OF]->(:Term)     at most one per attribute
#   (:SqlAttribute)-[:HAS_SQL]->(:Sql)
#   (:CustomAnalysis)-[:HAS_SQL]->(:Sql)
#
# None of the four owns a node. A Sql is shared with the query history and
# survives a SqlAttribute, a reset and an import; only the delete route of a
# CustomAnalysis takes its Sql with it, by name
# (``dal.custom_analyses.delete_custom_analysis_node``).
# ---------------------------------------------------------------------------

SQL_ATTRIBUTE = "SqlAttribute"
CUSTOM_ANALYSIS = "CustomAnalysis"
PQL_ANALYSIS = "PqlAnalysis"
ACRONYM = "Acronym"

HAS_SQL = "HAS_SQL"

#: The CHECK constraints' vocabularies.
SQL_ATTRIBUTE_SOURCES = ("manual", "sql", "table", "bridgeTable")
#: A person's analysis, or the suggestion step's question.
ANALYSIS_ORIGINS = ("person", "suggested")
ANALYSIS_STATES = ("suggested", "certified", "rejected")


def _one_of(allowed: tuple[str, ...]) -> Callable[[Any], Any]:
    def check(value: Any) -> Any:
        if value is not None and value not in allowed:
            raise ValueError(f"{value!r} is not one of {', '.join(allowed)}")
        return value

    return check


_ANALYSES_MODELS = (
    NodeModel(
        SQL_ATTRIBUTE,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("expression"),
            Property("source", encode=_one_of(SQL_ATTRIBUTE_SOURCES)),
            _flag_property("certified"),
            Property("owner_id"),
            Property("description_suggestion"),
            _flag_property("pii_processed"),
            *_EDITED,
            Property("imported_id"),
        ),
        key=("name",),
    ),
    NodeModel(
        CUSTOM_ANALYSIS,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("imported_id"),
            Property("origin", encode=_one_of(ANALYSIS_ORIGINS), default="person"),
            Property("state", encode=_one_of(ANALYSIS_STATES), default="certified"),
            # The semantic layer's query of a suggestion, as JSON text.
            Property("structured_query", encode=_json(), decode=_from_json),
        ),
        key=("name",),
    ),
    # Upserted by id: two may share a name.
    NodeModel(
        PQL_ANALYSIS,
        (
            _ID,
            Property("name"),
            Property("description"),
            Property("pql"),
            Property("imported_id"),
        ),
        key=("id",),
    ),
    NodeModel(
        ACRONYM,
        (
            _ID,
            Property("name"),
            Property("description", default=""),
            Property("created_at", default=utcnow),
            Property("updated_at", default=utcnow),
        ),
        key=("name",),
    ),
)

_ANALYSES_OWNED: dict[str, tuple[tuple[str, str], ...]] = {}

_ANALYSES_STEPS = (
    Step(
        "analyses-1",
        (
            _unique("sql_attribute_id", SQL_ATTRIBUTE, "id"),
            _node_key("sql_attribute_key", SQL_ATTRIBUTE, "name"),
            _unique("custom_analysis_id", CUSTOM_ANALYSIS, "id"),
            _node_key("custom_analysis_key", CUSTOM_ANALYSIS, "name"),
            # The suggestions are read by origin.
            _index("custom_analysis_origin", CUSTOM_ANALYSIS, "origin"),
            _node_key("pql_analysis_key", PQL_ANALYSIS, "id"),
            # The conflict checks look a name or a PQL text up.
            _index("pql_analysis_name", PQL_ANALYSIS, "name"),
            _index("pql_analysis_pql", PQL_ANALYSIS, "pql"),
            _unique("acronym_id", ACRONYM, "id"),
            _node_key("acronym_key", ACRONYM, "name"),
            # A model import matches its YAML ids against these, as RonDB's
            # ix_sql_attribute_imported_id and ix_custom_analysis_imported_id.
            _index("sql_attribute_imported_id", SQL_ATTRIBUTE, "imported_id"),
            _index("custom_analysis_imported_id", CUSTOM_ANALYSIS, "imported_id"),
            # The NOT NULL columns.
            _exists("sql_attribute_certified", SQL_ATTRIBUTE, "certified"),
            _exists("sql_attribute_pii_processed", SQL_ATTRIBUTE, "pii_processed"),
            _exists("custom_analysis_origin_set", CUSTOM_ANALYSIS, "origin"),
            _exists("custom_analysis_state_set", CUSTOM_ANALYSIS, "state"),
            _exists("pql_analysis_name_set", PQL_ANALYSIS, "name"),
            _exists("acronym_description", ACRONYM, "description"),
            _exists("acronym_created_at", ACRONYM, "created_at"),
            _exists("acronym_updated_at", ACRONYM, "updated_at"),
        ),
    ),
)
# endregion

# region reset and interchange
# ---------------------------------------------------------------------------
# Reset and model interchange group: no label of its own. A reset deletes
# other groups' nodes through their OWNED entries; an import writes them.
#
# The lookups below are this group's, on other groups' labels: an import
# matches its YAML ids against ``imported_id`` as well as ``id`` (two indexed
# lookups, since an OR across them is planned as a scan), as RonDB's
# ix_<table>_imported_id did; the analyses group indexes its two. A reset and
# a replacing import find a database's ColumnAttributes by ``table_id``, a
# plain property and not a relationship.
# ---------------------------------------------------------------------------

_INTERCHANGE_STEPS = (
    Step(
        "interchange-1",
        (
            *(
                _index(f"{name}_imported_id", label, "imported_id")
                for name, label in (
                    ("database", DATABASE),
                    ("schema", SCHEMA),
                    ("table", TABLE),
                    ("column", COLUMN),
                    ("term", TERM),
                    ("column_attribute", COLUMN_ATTRIBUTE),
                )
            ),
            _index("column_attribute_table_id", COLUMN_ATTRIBUTE, "table_id"),
        ),
    ),
)
# endregion

# region entities
# ---------------------------------------------------------------------------
# Entity columns (plan D28): which columns name entities of which Term
#
#   (:Column)-[:NAMES {state, proposed_by, proposer, reason, proposed_at,
#                      decided_by, decided_at}]->(:Term)
#       at most one per column and Term. A rejected one is kept, so the model
#       never proposes it again.
#
# No label and no step: a link is found from its Column or its Term, both
# indexed by id already, and an index on a relationship property is never
# used. It goes with either end (DETACH DELETE), so OWNED has no entry.
# ---------------------------------------------------------------------------

NAMES = "NAMES"

#: The CHECK constraints' vocabularies of ``column__names``.
NAMES_STATES = ("proposed", "certified", "rejected")
NAMES_PROPOSERS = ("model", "person")
check_names_state = _one_of(NAMES_STATES)
check_names_proposer = _one_of(NAMES_PROPOSERS)
#: ``proposer`` and ``reason``, cut to what their SQL columns held.
encode_names_proposer = _text(255)
encode_names_reason = _text(500)
# endregion

# region sources
# ---------------------------------------------------------------------------
# Whether the store ever had a source, on the Ontology node: every write that
# stores a source sets it (``connectors.sources.store_source``), so the
# sources of ``ontology.yaml`` seed only a store that never had one. The step
# records it for a store that has a source already.
# ---------------------------------------------------------------------------

SOURCES_SEEDED = "sources_seeded"

_SOURCES_STEPS = (
    Step(
        "sources-1",
        (
            "MATCH (d:Database) WHERE d.connection IS NOT NULL\n"
            "WITH count(d) AS sources WHERE sources > 0\n"
            f"MATCH (o:Ontology {{id: '{ONTOLOGY_ID}'}})\n"
            f"SET o.{SOURCES_SEEDED} = true",
        ),
    ),
)
# endregion

# ---------------------------------------------------------------------------
# All groups
# ---------------------------------------------------------------------------


def _owned(
    *sections: dict[str, tuple[tuple[str, str], ...]],
) -> dict[str, tuple[tuple[str, str], ...]]:
    """The groups' ownership entries, a label's from every group together."""
    merged: dict[str, tuple[tuple[str, str], ...]] = {}
    for section in sections:
        for label, entries in section.items():
            merged[label] = (*merged.get(label, ()), *entries)
    return merged


MODELS: dict[str, NodeModel] = {
    model.label: model
    for model in (
        *_CATALOG_MODELS,
        *_ACCESS_MODELS,
        *_GOVERNANCE_MODELS,
        *_TERMS_MODELS,
        *_ANALYSES_MODELS,
    )
}

#: Deleting a node of the key label deletes the nodes it owns: for each
#: ``(relationship type, label)``, the nodes of that label at the end of its
#: outgoing relationships of that type. Every relationship of a deleted node
#: goes with it. Nothing else does: a node reached by a relationship that is
#: not listed survives. A group whose nodes hang off another group's adds to
#: that label's entry.
OWNED: dict[str, tuple[tuple[str, str], ...]] = _owned(
    _CATALOG_OWNED, _GOVERNANCE_OWNED, _TERMS_OWNED, _ANALYSES_OWNED
)

STEPS: tuple[Step, ...] = (
    *_CATALOG_STEPS,
    *_ACCESS_STEPS,
    *_GOVERNANCE_STEPS,
    *_TERMS_STEPS,
    *_ANALYSES_STEPS,
    *_INTERCHANGE_STEPS,
    *_SOURCES_STEPS,
)


def node(label: str) -> NodeModel:
    """The model of *label*. Raises ``KeyError`` for a label no group declared."""
    return MODELS[label]


def _apply(execute: Execute) -> list[str]:
    found = list(
        execute(
            "MATCH (o:Ontology {id: $id}) "
            "RETURN o.graph_model AS graph_model, o.schema_steps AS steps",
            {"id": ONTOLOGY_ID},
        )
    )
    stored = dict(found[0]) if found else {"graph_model": None, "steps": None}
    if stored["graph_model"] is not None and stored["graph_model"] > GRAPH_MODEL:
        raise UnknownCheckpointError(
            f"the store is at graph model {stored['graph_model']} and this "
            f"code writes {GRAPH_MODEL}"
        )
    done = list(stored["steps"] or [])
    applied: list[str] = []
    for step in STEPS:
        if step.id in done:
            continue
        for statement in step.statements:
            execute(statement, None)
        applied.append(step.id)
        # Recorded step by step, so a run that dies resumes after the last
        # whole one.
        execute(
            "MERGE (o:Ontology {id: $id}) SET o.schema_steps = $steps",
            {"id": ONTOLOGY_ID, "steps": [*done, *applied]},
        )
    if applied or stored["graph_model"] != GRAPH_MODEL:
        execute(
            "MERGE (o:Ontology {id: $id}) SET o.graph_model = $model",
            {"id": ONTOLOGY_ID, "model": GRAPH_MODEL},
        )
    return applied


def initialise(db: relate.Connection) -> None:
    """Apply every step to a new store: the ``schema`` argument of
    :func:`auto_ontology.store.writer.first_start`."""
    _apply(db.execute)


def migrate() -> list[str]:
    """Apply the steps the bound graph lacks, in order, and return their ids.

    For a job: each statement commits by itself, so call it outside any
    transaction block. Raises
    :class:`~auto_ontology.store.errors.UnknownCheckpointError` when the store
    was written for a newer graph model than :data:`GRAPH_MODEL`.
    """
    return _apply(graph().write)

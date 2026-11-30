# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The relational schema of the operational tables: SQLAlchemy Core table
metadata, no ORM.

The ontology itself is in the relate store (:mod:`auto_ontology.store`, its
labels and steps in :mod:`auto_ontology.store.graph_schema`). RonDB keeps what
any member or job writes at any moment, outside the ontology's generations:
configurations, prompts, chats and their analytics, the job lease, the graph's
accepted history (``ontology_checkpoint``), the description-suggestion cache,
the compile history, the vector bookkeeping, the schema steps, and the
conversation transcript tables, which the fork does not offer (plan D30) and
keeps as they were.

The store is RonDB through the MySQL protocol. On Hopsworks the tables belong
to the ontology app and are created through the platform's app-tables API by
:mod:`auto_ontology.dal.migrations`, which reads :data:`METADATA`; this file is
the single source of truth for the schema.

**Table names carry the app's prefix.** Hopsworks requires every app table to
start with the app's table prefix (``app_<app>__``), so :func:`_name` prepends
``ONTOLOGY_TABLE_PREFIX``, read once at import. The Python names stay the
upstream ones: ``s.prompts`` is the table, ``s.prompts.name`` its prefixed
name, and raw SQL must use the latter.

**NDB shapes the column types.** A table that is the child of an ``ON DELETE
CASCADE`` foreign key cannot hold TEXT or BLOB columns (NDB error 21034), so on
those tables free text is a bounded ``VARCHAR`` that :class:`Bounded` truncates
on write. Rows stay under about 14,000 bytes counted from declared sizes, and
names are ``VARCHAR(191)`` so composite unique keys fit NDB's key length.
Tables use ``utf8mb4_bin``, so equality and ``LIKE`` are case-sensitive.

**Ids are string uuids**, generated in Python by :func:`new_id` because MySQL
has no ``RETURNING`` to hand a server-generated id back.
"""

from __future__ import annotations

import json
import os
from enum import StrEnum

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Computed,
    Date,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.mysql import MEDIUMTEXT

from auto_ontology.dal.types import (
    Bounded,
    JSONList,
    JSONValue,
    UTCDateTime,
    new_id,
    utcnow,
)


#: The two terminal outcomes of a semantic compilation pass, for the check
#: constraint on :data:`semantic_compilation_history` below.
#:
#: Defined here rather than in ``auto_ontology.ingestion_service.history``, which writes
#: them: they are part of the column's definition, and the module that writes
#: the values importing them from the constraint that permits them is the only
#: arrangement in which the two cannot disagree.
RUN_SUCCEEDED = "succeeded"
RUN_FAILED = "failed"

#: Naming convention so constraints get stable, readable names that the
#: migration runner can find again. SQLAlchemy shortens a name past MySQL's 64
#: characters with a hash, which the table prefix makes common.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

METADATA = MetaData(naming_convention=NAMING_CONVENTION)

#: Hopsworks' table prefix for the ontology app, e.g. ``app_sales_ontology__``.
#: Empty in tests and local runs.
TABLE_PREFIX = os.environ.get("ONTOLOGY_TABLE_PREFIX", "")

#: String uuids, and the ids other tables store without a foreign key.
ID = String(64)
#: Names that sit in unique keys: 191 utf8mb4 characters keeps a three-name
#: composite key within NDB's key length.
NAME = String(191)
#: Short enumerations and type names.
SHORT = String(128)
#: Server-side default for creation timestamps.
_NOW = text("CURRENT_TIMESTAMP(6)")
#: ``info`` key naming the alteration step that adds a column or a constraint.
#: Such an item is declared here like any other, and left out of its table's
#: create step, whose text was recorded before it existed.
ADDED_BY = "added_by"


def _name(table: str) -> str:
    return TABLE_PREFIX + table


def _table(name: str, *items: object) -> Table:
    return Table(
        _name(name),
        METADATA,
        *items,
        mysql_engine="ndbcluster",
        mysql_charset="utf8mb4",
        mysql_collate="utf8mb4_bin",
    )


def _id() -> Column:
    return Column("id", ID, primary_key=True, default=new_id)


def _edited() -> tuple[Column, Column, Column, Column]:
    """When the row was inserted and when someone last edited it in the app.

    ``created`` is the database clock on insert. The migration adds the column
    without backfilling, so a row that already existed stays null rather than
    claiming it was created the day the column appeared.

    ``modified`` and ``modified_by`` stay null until a person saves an edit.
    Compilation rewrites descriptions on its own and does not count: the panel's
    Last Modified is that save. ``modified_by`` is a Hopsworks username, null
    when the request carried no identity, which the page reads as Auto Generated.
    """
    return (
        Column("created", UTCDateTime, nullable=True, server_default=_NOW),
        Column("modified", UTCDateTime, nullable=True),
        Column("created_by", ID, nullable=True),
        Column("modified_by", ID, nullable=True),
    )


# ---------------------------------------------------------------------------
# Conversation tier — Database -> Conversation turn
# ---------------------------------------------------------------------------

#: One question/answer exchange from a chat transcript.
#:
#: The grain is the *pair*, not the message, because the pair is the unit that
#: answers a question on its own: an assistant turn read without its prompt is
#: a paragraph with no subject, and retrieving one without the other puts the
#: model in exactly that position.
#:
#: Scoped by the id of the catalog database the transcript was ingested as,
#: which named a ``catalog_database`` row while the catalog was in RonDB. The
#: catalog moved to the relate store and this tier did not (plan D30): the fork
#: refuses it (:mod:`auto_ontology.conversations`), and the tables stay as
#: they were, empty on a new system.
#:
#: Two levels of ordering are kept rather than one. ``turn_index`` is unique
#: within the conversation and is what "the next thing said" means; a BEAM
#: transcript is split into sessions held days apart, and the gap between
#: ``session_index`` 1 and 2 is the difference between a correction and a
#: change of mind.
conversation = _table(
    "conversation",
    _id(),
    # The catalog database's id, with no foreign key: the turns hold long
    # text, which NDB refuses on the child of a cascading foreign key, and the
    # catalog is a graph now.
    Column("database_id", ID, nullable=False),
    # The transcript this pair came from. Not a foreign key: a conversation has
    # no attributes of its own that a row here does not already carry, and a
    # parent table holding only a name would be a join for nothing.
    Column("conversation_id", NAME, nullable=False),
    Column("turn_index", Integer, nullable=False),
    Column("session_index", Integer, nullable=True),
    Column("question", MEDIUMTEXT, nullable=False),
    Column("answer", MEDIUMTEXT, nullable=False),
    # What the speaker treated as "now". BEAM states it per turn, and without
    # it "next Tuesday" cannot be resolved to a date -- the transcript's own
    # ordering gives the sequence but never the calendar.
    Column("time_anchor", Bounded(255), nullable=True),
    # Also the index for reading a conversation back in order, the common
    # query: the semantic pass walks a transcript start to finish, and
    # retrieval widens a hit to its neighbours. The constraint is backed by a
    # unique index on these columns, so a second index would only double the
    # cost of every write.
    UniqueConstraint(
        "database_id",
        "conversation_id",
        "turn_index",
        name="uq_conversation_database_conversation_turn",
    ),
)

# ---------------------------------------------------------------------------
# Conversation semantic tier — one transcript's graph
# ---------------------------------------------------------------------------

#: What a node *is*, on the axis the benchmark's abilities run along.
#:
#: Multi-valued on the row, because a node is honestly more than one of these at
#: once: a deadline is an ``event`` (it has a date) and a ``state`` (it moved),
#: and forcing a single label means picking which question it is allowed to
#: answer. The ``type`` column carries the other axis -- ``Person``,
#: ``Technology``, ``Timestamp`` -- which is open vocabulary and names the
#: domain rather than the use.
#:
#: ``object`` is the kind of a thing that asserts nothing. ``Redis`` is not a
#: fact; "the project is built with Redis" is the fact, and that is an edge.
#: Having an explicit kind for things rather than an empty list keeps the column
#: non-empty, which makes "every node of this sort" a containment test instead
#: of a null check.
#:
#: The rest are reverse-engineered from what a transcript gets asked:
#:
#: ``fact``
#:     Asserted once and stable. The endpoint a project targets.
#: ``preference``
#:     A standing constraint on how the speaker wants things done, which should
#:     still apply to a question asked later.
#: ``event``
#:     Something that happened, with a date. Ordering and interval questions are
#:     answered from these and they are useless undated.
#: ``state``
#:     The current value of something that moves, with the previous value still
#:     in the transcript. That is the difference between retrieving a quota and
#:     retrieving the wrong quota.
#: ``request``
#:     Something the speaker asked for help with, as against something the
#:     project has. Without it the only box "I want to display friendly
#:     messages for 404 and 400" fits is ``fact``, which stores it as a
#:     description of the app and drops the wanting; a question counting what
#:     the speaker raised then has every feature to choose from and no set to
#:     count. Distinct from ``preference``, which is standing and applies to a
#:     later answer, and from ``target``, which wants a value rather than work.
CONVERSATION_NODE_KINDS = (
    "object",
    "fact",
    "preference",
    "event",
    "state",
    "target",
    "proposed",
    "request",
)

#: The node type of a bare date. A leaf by construction: a date is something
#: other nodes point at and never something that points. Keeping dates as nodes
#: rather than as strings inside a sentence is what turns "how many days between
#: X and Y" from reading comprehension into subtraction.
CONVERSATION_NODE_TIMESTAMP = "Timestamp"

#: The node type of the transcript's own root subject, one per conversation.
CONVERSATION_NODE_SUBJECT = "Subject"

#: The two layers of the graph, carried on every edge.
#:
#: ``knowledge`` is the domain relation an entity-relationship extraction
#: produces: ``builds``, ``built_with``, ``has_component``, ``ends_at``. Its
#: ``role`` is open vocabulary, and has to be -- the relation name *is* the
#: content of the edge, and collapsing ``built_with`` and ``deployed_to`` into
#: ``related_to`` throws away exactly what made it worth extracting.
#:
#: ``semantic`` is the layer above it: not how two things stand in the world,
#: but how two *statements* stand to each other. Its ``role`` is closed, because
#: that is a question with four answers rather than as many as the domain has
#: verbs.
CONVERSATION_EDGE_TYPES = ("knowledge", "semantic")

#: The closed half of ``role``: how two statements of one transcript relate.
#:
#: Chosen against what the questions need rather than what a transcript
#: contains. A plain "related" edge is cheap to extract and answers nothing: the
#: costly failures are reading a superseded value as current and reading two
#: statements of one thing as a contradiction, and those need the direction.
#:
#: ``supersedes`` and ``contradicts`` both join two statements that disagree and
#: are kept apart because the right answer differs. A superseded value has one
#: answer, the later one. A contradiction has no later one -- the speaker said
#: both and never resolved it -- and the answer is to say so.
#:
#: ``unrelated`` is a verdict, not a relation. Candidates come from vector
#: proximity, which cannot tell a superseded value from an unrelated one --
#: "the cap is 3,000" and "the cap is 4,800" embed about as close as "coverage
#: is 71%" and "coverage is 84%" -- so it is reached often, and storing it is what
#: stops the next pass paying to reach it again.
CONVERSATION_SEMANTIC_ROLES = (
    "supersedes",
    "contradicts",
    "precedes",
    "refines",
    "unrelated",
)

#: Nodes of one transcript's graph: things, and the statements made about them.
#:
#: One table rather than an entity table and a statement table, because the
#: edges have to join across the two and SQL cannot point one foreign key at
#: two tables. That constraint turned out to be a feature: a ``semantic`` edge
#: between a thing and a statement about a different thing is expressible here
#: and is not in the split schema.
#:
#: Identity is the normalised name, not the id the extractor made up. A model
#: reading window 3 and window 40 writes "Shipping Rates API" both times when asked
#: to, and ``uq_conversation_node_name`` is what makes the second one land on
#: the first one's row instead of beside it.
#:
#: ``turn_indexes`` holds the provenance: the chunks a model read and cited for
#: this node. An array on the row rather than a link table, which is what makes
#: retrieval one indexed lookup -- node vectors come back from pgvector and the
#: turns they point at are already on the row. Turn *indexes*, not row ids,
#: because the index is what the extractor cites, what the time anchors are
#: expressed in, and what ``conversation.store.fetch_turns`` takes as a span.
conversation_node = _table(
    "conversation_node",
    _id(),
    # Not a foreign key, for the reason `conversation.database_id` is not.
    Column("database_id", ID, nullable=False),
    # Which transcript. Matches `conversation.conversation_id` and is not a
    # foreign key for the same reason that column is not: there is no
    # conversation entity table, only turns carrying the id.
    Column("conversation_id", NAME, nullable=False),
    Column("name", Text, nullable=False),
    # Lowercased, punctuation-stripped `name`. Stored rather than computed in
    # the unique index because the normalisation is Python's, not the
    # database's, and the two must not be allowed to disagree.
    Column("normalized_name", Text, nullable=False),
    # A name has no length limit and a key does, so uniqueness is enforced on
    # a stored md5 of the normalised name, as `sql_query` does for its text.
    Column(
        "name_hash",
        String(32),
        Computed("md5(normalized_name)", persisted=True),
        nullable=False,
    ),
    # Open vocabulary, the extractor's own word: Person, Project, Technology,
    # Metric, Timestamp, Platform.
    Column("type", Bounded(191), nullable=False),
    Column("kinds", JSONList(255), nullable=False),
    Column("description", Text, nullable=True),
    # The property this node states, normalised, and the value it states.
    #
    # These are what make `supersedes` and `contradicts` derivable instead of
    # adjudicated. Two nodes attached to one subject with one `attribute_key`
    # and different `value`s are, by construction, two readings of one quantity
    # -- no model has to be asked whether "the cap is 3,000" and "the cap is
    # 4,800" are about the same thing. Which is current is then a question about
    # their turn numbers, which is also not a judgement call.
    #
    # Separate from `name` because `name` is what a reader sees and drifts
    # between windows ("Daily cap" / "API daily label cap"); the key is
    # machine-facing and normalised so the two collapse.
    Column("attribute_key", Text, nullable=True),
    Column("value", Text, nullable=True),
    Column("turn_indexes", JSONList(), nullable=True),
    # A quote the extractor copied from one of those turns, kept because it is
    # the one piece of attribution that cannot be wrong -- a cited turn index
    # can be a hallucination, a verbatim string that appears in the turn cannot.
    Column("evidence", Text, nullable=True),
    # What the speaker treated as "now" when this was said, copied from the
    # earliest turn cited.
    Column("time_anchor", Bounded(255), nullable=True),
    # When the event this node describes actually *happened*.
    #
    # Distinct from `time_anchor`, and the distinction cost a wrong answer
    # before it existed: the anchor is when the speaker was talking, so an April
    # turn recalling a March event anchors to April. Ordering by the anchor
    # orders the telling, not the events. This column is parsed out of what the
    # extractor read in the sentence itself, and ordering by it is a sort rather
    # than a model call.
    Column("occurred_on", Date, nullable=True),
    *_edited(),
    CheckConstraint(
        "JSON_LENGTH(kinds) >= 1 AND JSON_CONTAINS('{}', kinds)".format(
            json.dumps(list(CONVERSATION_NODE_KINDS))
        ),
        name="kinds_value",
    ),
    # Its leading columns are also the index for "the nodes of one transcript".
    # Reaching every node of one kind is a scan of those: NDB has no index
    # over the members of a JSON list.
    UniqueConstraint(
        "database_id",
        "conversation_id",
        "name_hash",
        name="uq_conversation_node_name",
    ),
)

#: Every edge of the graph, both layers, in one table.
#:
#: ``type`` says which layer and ``role`` says which relation within it. One
#: table because the layers share endpoints and a reader wants them together:
#: the knowledge edges say what the things are to each other, the semantic edges
#: say which of the statements about them still holds, and answering a question
#: usually needs both.
#:
#: Directed, and the direction is load-bearing: ``supersedes`` means source
#: replaces target, ``precedes`` means source happened first, ``builds`` means
#: source is the builder. A reader that ignores it inverts the answer.
conversation_edge = _table(
    "conversation_edge",
    # Neither end is a foreign key: the edge holds long text, which NDB refuses
    # on the child of a cascading foreign key. Whatever deletes a node deletes
    # its edges first (`auto_ontology.conversations.semantic.store`).
    Column("source_id", ID, primary_key=True),
    Column("target_id", ID, primary_key=True),
    Column("type", String(32), nullable=False, primary_key=True),
    Column("role", Bounded(191), nullable=False, primary_key=True),
    # The edge as a sentence. Rendered once, at write time, so that every
    # reader of this row gets the same wording -- the document pipeline learned
    # this the expensive way, by having three callers render relations
    # separately until one of them printed the role raw and told the model
    # nothing.
    Column("statement", Text, nullable=True),
    # Which turns asserted the edge, and a quote from one of them. An
    # entity-relationship extraction normally keeps neither, and then a reader
    # that doubts an edge has nothing to check it against.
    Column("turn_indexes", JSONList(), nullable=True),
    Column("evidence", Text, nullable=True),
    Column("reason", Text, nullable=True),
    # Whether this came from comparing fields or from a model call. Kept
    # because the two have different failure modes and a reader auditing a
    # surprising edge needs to know which one to doubt.
    Column("derived", Boolean, nullable=False, server_default=text("false")),
    # What proposed the pair, not what decided it. Kept so the candidate
    # threshold can be re-tuned against its own recall.
    Column("distance", SHORT, nullable=True),
    CheckConstraint(
        f"type IN ({', '.join(repr(t) for t in CONVERSATION_EDGE_TYPES)})",
        name="type_value",
    ),
    # Only the semantic half is closed. A knowledge role is whatever verb the
    # transcript used, and constraining it would mean rejecting a correct edge
    # for using a word this file had not thought of.
    CheckConstraint(
        "type <> 'semantic' OR `role` IN "
        f"({', '.join(repr(r) for r in CONVERSATION_SEMANTIC_ROLES)})",
        name="semantic_role_value",
    ),
    # Reading every edge of the nodes a search matched is the query-time
    # question, and it asks from both sides. The primary key leads with
    # `source_id`.
    Index("ix_conversation_edge_target", "target_id"),
    Index("ix_conversation_edge_type", "type"),
)


# ---------------------------------------------------------------------------
# Values of the ontology's properties
# ---------------------------------------------------------------------------
#
# The ontology is in the relate store (auto_ontology.store.graph_schema); these
# are the values some of its properties take, kept here where the RonDB tables
# that held them declared them, for the modules that write and read them.

#: Where a NAMES link stands. Compilation's model proposes one; only a person
#: certifies or rejects it, and entity resolution reads certified links only.
NAMES_PROPOSED = "proposed"
NAMES_CERTIFIED = "certified"
NAMES_REJECTED = "rejected"
NAMES_STATES = (NAMES_PROPOSED, NAMES_CERTIFIED, NAMES_REJECTED)
#: Who proposed a NAMES link.
NAMES_BY_MODEL = "model"
NAMES_BY_PERSON = "person"


#: Who wrote a custom analysis: a person, or the ontology's suggestion step,
#: which writes the question as a semantic-layer query (``structured_query``)
#: and no SQL.
ANALYSIS_BY_PERSON = "person"
ANALYSIS_SUGGESTED = "suggested"
#: Where a custom analysis stands. A person's analysis is ``certified``; a
#: suggested one starts ``suggested`` and a member certifies or rejects it.
ANALYSIS_STATE_SUGGESTED = "suggested"
ANALYSIS_STATE_CERTIFIED = "certified"
ANALYSIS_STATE_REJECTED = "rejected"


class GroupRole(StrEnum):
    """The two roles an account and a group share. A group does not invent a third."""

    ADMIN = "admin"
    VIEWER = "viewer"


#: The only roles a group can carry.
GROUP_ROLE_ADMIN = GroupRole.ADMIN
GROUP_ROLE_VIEWER = GroupRole.VIEWER


# ---------------------------------------------------------------------------
# Service bookkeeping
# ---------------------------------------------------------------------------

# One row per semantic compilation pass, written by the ingestion service (see
# `auto_ontology.ingestion_service.history`) and read back by the settings page.

semantic_compilation_history = _table(
    "semantic_compilation_history",
    # An auto-increment integer, unlike the string uuids everywhere else here: rows are appended
    # in time order by one writer and read back "most recent first", which an
    # ascending integer answers directly.
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("started_at", UTCDateTime, nullable=False),
    # NULL until the pass reaches a terminal outcome -- which it never does if
    # it was stopped, disabled mid-run, or killed. See `history.py` on why an
    # unfinished pass is left this way rather than given an "aborted" status.
    Column("finished_at", UTCDateTime, nullable=True),
    Column("status", SHORT, nullable=True),
    # Where a running pass is, for the settings page: Hopsworks reports a job's
    # progress from its pod state only, so the job writes its own here.
    Column("stage", SHORT, nullable=True),
    Column("tables_done", Integer, nullable=True),
    Column("tables_total", Integer, nullable=True),
    CheckConstraint(
        f"status IS NULL OR status IN ('{RUN_SUCCEEDED}', '{RUN_FAILED}')",
        name="status_value",
    ),
)


# ---------------------------------------------------------------------------
# Vector bookkeeping
# ---------------------------------------------------------------------------

# What each embedding feature group holds. The vector index can only be searched
# by similarity, so this is how a reset finds a database's vectors to delete,
# and how reconciliation finds outstanding work: an ontology row with no entry
# here, or whose current text hashes differently, has not been embedded.
vector_row = _table(
    "vector_row",
    Column("collection", SHORT, primary_key=True),
    Column("id", ID, primary_key=True),
    Column("database_name", NAME, nullable=True),
    Column("label", SHORT, nullable=True),
    Column("text_hash", String(64), nullable=False),
    Column("written_at", UTCDateTime, nullable=False, server_default=_NOW),
    # The transcript a conversation-tier vector belongs to, so one transcript's
    # vectors can be removed without the others that share its database.
    Column(
        "conversation_id",
        NAME,
        nullable=True,
        info={ADDED_BY: "alter:vector_row:conversation_content"},
    ),
    # The text the vector was embedded from, for "which of these vectors still
    # say X" (PII withholding asks it of sample values): the feature group
    # answers only similarity. Null on a row written before the column existed.
    Column(
        "content",
        MEDIUMTEXT,
        nullable=True,
        info={ADDED_BY: "alter:vector_row:conversation_content"},
    ),
)

# ---------------------------------------------------------------------------
# Chat and settings (owned by Prisma upstream)
# ---------------------------------------------------------------------------

conversations = _table(
    "conversations",
    _id(),
    # A Hopsworks username: a conversation belongs to the member who started it.
    Column("user_id", ID, nullable=False),
    Column("title", String(255), nullable=False, server_default=""),
    Column("created_at", UTCDateTime, nullable=False, server_default=_NOW),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
)

# No foreign key to `conversations`: the turns hold long text, and NDB refuses
# TEXT on the child of a cascading foreign key, so the DAL deletes a
# conversation's messages itself.
messages = _table(
    "messages",
    _id(),
    Column("conversation_id", ID, nullable=False),
    Column("role", SHORT, nullable=False),
    Column("content", MEDIUMTEXT, nullable=False, default=""),
    Column("sql_code", Text, nullable=True),
    Column("sql_response", MEDIUMTEXT, nullable=True),
    Column("created_at", UTCDateTime, nullable=False, server_default=_NOW),
    # Where an assistant answer came from and when, an
    # `auto_ontology.server.models.AnswerSources` as JSON. Null on every other
    # message and on an answer stored before the column existed.
    Column(
        "sources",
        JSONValue(medium=True),
        nullable=True,
        info={ADDED_BY: "alter:messages:sources"},
    ),
)

prompts = _table(
    "prompts",
    _id(),
    Column("content", Text, nullable=False, default=""),
)

configurations = _table(
    "configurations",
    Column("key", NAME, primary_key=True),
    Column("value", Text, nullable=False),
    Column(
        "updated_at", UTCDateTime, nullable=False, server_default=_NOW, onupdate=utcnow
    ),
)

conversation_analytics = _table(
    "conversation_analytics",
    _id(),
    Column("user_id", ID, nullable=False),
    Column("source", SHORT, nullable=False, server_default=text("'app'")),
    Column("question", Text, nullable=False, default=""),
    Column("question_timestamp", UTCDateTime, nullable=False, server_default=_NOW),
    Column("response", MEDIUMTEXT, nullable=True),
    Column("response_timestamp", UTCDateTime, nullable=True),
    Column("sql", Text, nullable=True),
)

# Pipeline jobs take a lease before they touch the catalog, so a scheduled run
# and one started from the app never overlap. A lease nobody renews expires.
# `expires_at` is written and compared with the database's UTC clock only
# (auto_ontology.store.lease), never a pod's.
job_lease = _table(
    "job_lease",
    Column("name", SHORT, primary_key=True),
    Column("holder", String(255), nullable=False),
    Column("expires_at", UTCDateTime, nullable=False),
    # New on every acquisition, so two acquisitions under one holder
    # description are still two leases. Null on a row an older build wrote.
    Column("token", ID, nullable=True, info={ADDED_BY: "alter:job_lease:token"}),
)

# The accepted history of the relate stores (auto_ontology.store.history): one
# row per checkpoint id, which outlives the checkpoint's directory. The head of
# a store is its accepted row with the highest (epoch, generation). The unique
# key is the last line of defence behind the lease: two writers can never both
# hold the same generation.
CHECKPOINT_STATES = ("uploading", "accepted", "abandoned", "retired", "lost")

ontology_checkpoint = _table(
    "ontology_checkpoint",
    Column("id", ID, primary_key=True),
    Column("store", SHORT, nullable=False),
    Column("state", SHORT, nullable=False),
    # Raised by a restore, so a reader can tell a restored generation from a
    # later one of the lineage it replaced.
    Column("epoch", Integer, nullable=False),
    # Null until accepted. Generation 0 is the "not initialised" row.
    Column("generation", BigInteger, nullable=True),
    Column("parent_id", ID, nullable=True),
    Column("operation_id", Bounded(255), nullable=True),
    Column("publisher", Bounded(255), nullable=True),
    Column("lease_token", ID, nullable=True),
    Column("registered_at", UTCDateTime, nullable=False),
    Column("accepted_at", UTCDateTime, nullable=True),
    Column("node_count", BigInteger, nullable=True),
    Column("relationship_count", BigInteger, nullable=True),
    Column("counts", JSONValue(), nullable=True),
    # sha256 of the checkpoint's publication manifest, in hex.
    Column("manifest_digest", String(64), nullable=True),
    # Where a restored generation came from.
    Column("origin", Bounded(1024), nullable=True),
    CheckConstraint(
        "state IN ({})".format(", ".join(f"'{state}'" for state in CHECKPOINT_STATES)),
        name="state_value",
    ),
    UniqueConstraint("store", "generation", name="uq_ontology_checkpoint_generation"),
)

# The description a model suggested for a SQL attribute, cached for the
# attribute's input fingerprint (plan D14): reading a suggestion writes no
# graph, and a suggestion for an input that has changed since is never
# served. One row per attribute; no foreign key, since the attribute is a
# graph node.
sql_attribute_suggestion = _table(
    "sql_attribute_suggestion",
    Column("attribute_id", ID, primary_key=True),
    Column("fingerprint", String(64), nullable=False),
    Column("suggestion", Text, nullable=False),
    Column("created", UTCDateTime, nullable=False, server_default=_NOW),
)

# The source of truth for which migration steps have landed; see
# auto_ontology.dal.migrations.
schema_version = _table(
    "schema_version",
    Column("step", NAME, primary_key=True),
    Column("applied_at", UTCDateTime, nullable=False, server_default=_NOW),
)

# ---------------------------------------------------------------------------
# Indexes for the read paths
# ---------------------------------------------------------------------------

Index(
    "ix_vector_row_collection_database",
    vector_row.c.collection,
    vector_row.c.database_name,
)
Index("ix_conversations_user_id", conversations.c.user_id)
Index(
    "ix_messages_conversation_id_created_at",
    messages.c.conversation_id,
    messages.c.created_at,
)
Index("ix_conversation_analytics_user_id", conversation_analytics.c.user_id)
Index(
    "ix_ontology_checkpoint_store_state",
    ontology_checkpoint.c.store,
    ontology_checkpoint.c.state,
)

__all__ = [
    "ADDED_BY",
    "ANALYSIS_BY_PERSON",
    "ANALYSIS_STATE_CERTIFIED",
    "ANALYSIS_STATE_REJECTED",
    "ANALYSIS_STATE_SUGGESTED",
    "ANALYSIS_SUGGESTED",
    "CHECKPOINT_STATES",
    "CONVERSATION_EDGE_TYPES",
    "CONVERSATION_NODE_KINDS",
    "CONVERSATION_NODE_SUBJECT",
    "CONVERSATION_NODE_TIMESTAMP",
    "CONVERSATION_SEMANTIC_ROLES",
    "GROUP_ROLE_ADMIN",
    "GROUP_ROLE_VIEWER",
    "GroupRole",
    "METADATA",
    "NAMES_BY_MODEL",
    "NAMES_BY_PERSON",
    "NAMES_CERTIFIED",
    "NAMES_PROPOSED",
    "NAMES_REJECTED",
    "NAMES_STATES",
    "RUN_FAILED",
    "RUN_SUCCEEDED",
    "TABLE_PREFIX",
    "configurations",
    "conversation",
    "conversation_analytics",
    "conversation_edge",
    "conversation_node",
    "conversations",
    "job_lease",
    "messages",
    "ontology_checkpoint",
    "prompts",
    "schema_version",
    "semantic_compilation_history",
    "sql_attribute_suggestion",
    "vector_row",
]

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The chat's first phase: the entities a question names, as value anchors.

Runs in the chat worker (:mod:`auto_ontology.server.chat.worker`) on the
standalone question, before the agent. That process already embeds with the
configured embedder for its retrievers, keeps its Hopsworks login and the
alias feature groups' handles from one question to the next, and is killed
on a cancel, so a slow lookup holds no thread of the app.

The entity types are the Terms with certified entity columns; each question
reads them from the store. Rows of personal data are not looked at unless the
asking member may read them, which the app decides
(:func:`~auto_ontology.server.authz.may_read_values`) and passes in. A row is
personal data when its column is tagged ``PII`` now, read from the store with
the types (:mod:`auto_ontology.entities.personal`), when the row says so, and
when the generation the worker reads links its column to no Term of the
types, as for a row resolved from a column linked after that generation.

Each entity found (:func:`~auto_ontology.entities.mentions.find_mentions`)
gives the agent one value anchor per spelling, of the database the question
is asked of when that is known, at most :data:`MAX_SPELLINGS` of them, and
the answer's sources one
:class:`~auto_ontology.server.models.SourceEntityResolution`. A failure leaves
the question without anchors, or without those found by embedding, and says
why in ``entity_resolution_skipped``; it never fails the question, save when
no graph is bound, which is a programming error.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from auto_ontology.entities.aliases import AliasLookup, EntityType, readable
from auto_ontology.entities.lookup import EntityAlias
from auto_ontology.entities.mentions import EmbedMany, find_mentions
from auto_ontology.entities.personal import (
    CurrentPersonalData,
    PersonalColumns,
    personal_columns,
)
from auto_ontology.server.models import SourceEntityResolution, SourceEntitySpelling
from auto_ontology.store.context import GraphContextError

logger = logging.getLogger(__name__)

#: Spellings of one entity given to the agent, at most.
MAX_SPELLINGS = 20
#: Seconds the embedder may take for a question's names.
EMBED_TIMEOUT_S = 10.0


@dataclass
class Outcome:
    #: In the text-to-SQL agent's ``value_anchors`` form.
    anchors: list[dict[str, str]] = field(default_factory=list)
    #: :class:`SourceEntityResolution` records, as JSON.
    resolutions: list[dict[str, Any]] = field(default_factory=list)
    skipped: str | None = None

    def record(self) -> dict[str, Any]:
        """The answer sources' fields this phase fills."""
        return {
            "entity_resolutions": self.resolutions,
            "entity_resolution_skipped": self.skipped,
        }


def _reason(what: str, error: Exception) -> str:
    return f"{what}: {type(error).__name__}: {error}"[:300]


def _table(alias: EntityAlias) -> str:
    return (
        f"{alias.schema_name}.{alias.table_name}"
        if alias.schema_name
        else alias.table_name
    )


@dataclass
class EntityPhase:
    """``open_store`` opens the alias feature groups on the first question
    that needs them, and is asked again after it failed. ``certified`` lists
    the certified entity columns as
    :func:`~auto_ontology.dal.entity_columns.list_certified` does, and
    ``personal`` reads which columns of some Terms are tagged ``PII`` now."""

    open_store: Callable[[], AliasLookup]
    certified: Callable[[], Sequence[dict[str, Any]]]
    embed: EmbedMany | None = None
    personal: Callable[[Sequence[str]], PersonalColumns] = personal_columns
    _store: AliasLookup | None = field(default=None, init=False, repr=False)

    def run(
        self, question: str, *, read_personal: bool, database: str | None
    ) -> Outcome:
        """Resolve the entities ``question`` names. ``database`` is the one it
        is asked of, ``None`` when that is not known. Raises only
        :class:`~auto_ontology.store.context.GraphContextError`, when no graph
        is bound to the caller: a programming error, never a skipped phase."""
        try:
            links = self.certified()
            types = sorted(
                {EntityType(link["term_id"], link["term_name"]) for link in links},
                key=lambda kind: (kind.name, kind.term_id),
            )
            personal = self.personal([kind.term_id for kind in types])
        except GraphContextError:
            raise
        except Exception as error:
            logger.warning("Could not read the certified entity columns", exc_info=True)
            return Outcome(
                skipped=_reason("the certified entity columns could not be read", error)
            )
        if not types:
            return Outcome()
        try:
            if self._store is None:
                self._store = self.open_store()
            found = find_mentions(
                question,
                types,
                readable(
                    CurrentPersonalData(self._store, personal),
                    personal=read_personal,
                ),
                embed=self.embed,
            )
        except Exception as error:
            logger.warning("Could not look the question's names up", exc_info=True)
            return Outcome(
                skipped=_reason("the entity aliases could not be read", error)
            )

        outcome = Outcome(
            skipped=(
                f"names were not looked up by embedding: {found.embedding_skipped}"
                if found.embedding_skipped
                else None
            )
        )
        wanted = database.casefold() if database else None
        for mention in found.mentions:
            for entity in mention.entities:
                aliases = [
                    alias
                    for alias in entity.aliases
                    if wanted is None or alias.database_name.casefold() == wanted
                ]
                used = aliases[:MAX_SPELLINGS]
                label = (
                    f'{entity.entity_type} "{entity.canonical_name}"'
                    if entity.canonical_name
                    else f"{entity.entity_type} entity"
                )
                columns: dict[tuple[str, str | None, str, str], list[str]] = {}
                for alias in used:
                    outcome.anchors.append(
                        {
                            "phrase": mention.text,
                            "kind": "entity",
                            "tbl": _table(alias),
                            "col": alias.column_name,
                            "stored_value": alias.raw_value,
                            "entity": label,
                        }
                    )
                    columns.setdefault(
                        (
                            alias.database_name,
                            alias.schema_name,
                            alias.table_name,
                            alias.column_name,
                        ),
                        [],
                    ).append(alias.raw_value)
                outcome.resolutions.append(
                    SourceEntityResolution(
                        mention=mention.text,
                        term_id=mention.entity_type.term_id,
                        term=mention.entity_type.name,
                        entity_id=entity.canonical_id,
                        canonical_name=entity.canonical_name or None,
                        method=entity.matched_by,
                        score=round(entity.score, 4),
                        spellings=[
                            SourceEntitySpelling(
                                database=database_name,
                                schema_name=schema_name,
                                table=table_name,
                                column=column_name,
                                values=values,
                            )
                            for (
                                database_name,
                                schema_name,
                                table_name,
                                column_name,
                            ), values in columns.items()
                        ],
                        omitted=len(aliases) - len(used),
                    ).model_dump(mode="json")
                )
        return outcome


def configured() -> EntityPhase:
    """The phase on the system's alias feature groups, embedder and store,
    as the process's Hopsworks login; nothing is opened until a question
    needs it."""
    from auto_ontology.dal.entity_columns import list_certified

    def open_store() -> AliasLookup:
        from auto_ontology.hopsworks.client import feature_store
        from auto_ontology.hopsworks.config import load
        from auto_ontology.hopsworks.entity_aliases import HopsworksAliasStore

        config = load()
        return HopsworksAliasStore(
            feature_store(config.feature_store),
            system=config.name,
            prefix=config.feature_group_stem,
            dimension=config.embedding.dimension,
        )

    def embed(texts: Sequence[str]) -> list[list[float] | None]:
        from auto_ontology.jobs.resolve import embed_names

        return embed_names(texts, timeout=EMBED_TIMEOUT_S, retries=1)

    return EntityPhase(open_store=open_store, certified=list_certified, embed=embed)

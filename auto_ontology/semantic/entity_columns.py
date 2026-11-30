# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compilation's proposal of the columns that name entities.

After compilation, the model is asked once per table that represents a Term
which of its text columns name real-world things of that Term: a name or a
code that identifies an organisation, a person, a product or a place, not a
description, a status or a category. It sees the table's profile: the Term,
the descriptions, and a few sample values of each column. Each column it
picks is proposed as a NAMES link (:mod:`auto_ontology.dal.entity_columns`),
for a person to certify or reject; links it proposed earlier and no longer
picks are withdrawn.

A column tagged ``PII`` is a candidate only while the ``entity_resolution_pii``
switch is on, and its values are never in the prompt. A table is asked again
only when its Terms, its candidate columns or that switch changed since it was
last answered: the answer's fingerprint is kept in the ``configurations``
table once the job's publication of the proposals is accepted
(:func:`remember_answered`).
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from auto_ontology.utils.column_types import is_text_type
from auto_ontology.utils.llm_invoke import StrictLLMOutputModel

logger = logging.getLogger(__name__)

#: Candidate columns of one table shown to the model, at most.
MAX_CANDIDATES = 60
_SAMPLES = 5
_SAMPLE_CHARS = 40
_DESCRIPTION_CHARS = 200
_REASON_CHARS = 500
_ASKED_KEY = "entity_columns_asked"

_SYSTEM = """\
You find the columns of a database table whose values name real-world things \
of an entity type: a name or a code that identifies one organisation, person, \
product or place, such as a company name, a customer's name, a supplier code \
or a product name.

Not such a column: a description or other free text, a status, a category, a \
type or a flag, an address, an e-mail address or a phone number, a date, an \
amount, or a key that is only a generated number.

Answer only with columns listed as candidates, each with the entity type it \
names (one of the entity types listed) and a short reason. Answer an empty \
list when no column qualifies."""


class EntityColumnChoice(StrictLLMOutputModel):
    column: str
    entity_type: str
    reason: str


class EntityColumnChoices(StrictLLMOutputModel):
    columns: list[EntityColumnChoice]


#: ``(messages, schema) -> reply or None``, as
#: :func:`~auto_ontology.utils.llm_invoke.safe_invoke_structured_nr`.
Ask = Callable[
    [list[BaseMessage], type[EntityColumnChoices]], EntityColumnChoices | None
]


@dataclass
class ProposalReport:
    tables_asked: int = 0
    tables_unchanged: int = 0
    tables_failed: int = 0
    proposed: int = 0
    withdrawn: int = 0
    lines: list[str] = field(default_factory=list)
    #: The fingerprint of each table answered, by its configuration key, for
    #: :func:`remember_answered`.
    answered: dict[str, str] = field(default_factory=dict)


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else f"{text[: limit - 1]}…"


def candidates(
    columns: Sequence[Mapping[str, Any]], personal: set[str], allow_pii: bool
) -> list[Mapping[str, Any]]:
    """The text columns of a table that may name entities: those tagged
    ``PII`` only with ``allow_pii``."""
    return [
        column
        for column in columns
        if is_text_type(column.get("data_type"))
        and (allow_pii or column["id"] not in personal)
    ][:MAX_CANDIDATES]


def fingerprint(
    terms: Sequence[Mapping[str, Any]],
    columns: Sequence[Mapping[str, Any]],
    allow_pii: bool,
) -> str:
    """What a table's answer depends on, hashed."""
    document = [
        sorted(str(term["id"]) for term in terms),
        sorted([str(c["column_name"]), str(c.get("data_type"))] for c in columns),
        allow_pii,
    ]
    return hashlib.sha256(json.dumps(document).encode()).hexdigest()


def prompt(
    table: Mapping[str, Any],
    columns: Sequence[Mapping[str, Any]],
    personal: set[str],
) -> list[BaseMessage]:
    """The messages asking which of ``columns`` name entities of the
    table's Terms. A column in ``personal`` is shown without its values."""
    qualified = ".".join(
        part
        for part in (table["database_name"], table["schema_name"], table["table_name"])
        if part
    )
    lines = [f"Table: {qualified}"]
    if table.get("description"):
        lines.append(f"Description: {_clip(table['description'], _DESCRIPTION_CHARS)}")
    lines.append("Entity types:")
    for term in table["terms"]:
        line = f"- {term['name']}"
        if term.get("description"):
            line += f": {_clip(term['description'], _DESCRIPTION_CHARS)}"
        lines.append(line)
    lines.append("Candidate columns:")
    for column in columns:
        line = f"- {column['column_name']} ({column.get('data_type') or '?'})"
        if column.get("description"):
            line += f": {_clip(column['description'], _DESCRIPTION_CHARS)}"
        if column["id"] in personal:
            line += " [personal data; values withheld]"
        elif column.get("sample_values"):
            shown = ", ".join(
                repr(_clip(value, _SAMPLE_CHARS))
                for value in column["sample_values"][:_SAMPLES]
            )
            line += f" e.g. {shown}"
        lines.append(line)
    return [
        SystemMessage(content=_SYSTEM),
        HumanMessage(content="\n".join(lines)),
    ]


def choices(
    reply: EntityColumnChoices,
    table: Mapping[str, Any],
    columns: Sequence[Mapping[str, Any]],
) -> list[tuple[str, str, str]]:
    """``(column id, term id, reason)`` for each pick of ``reply`` that names
    a candidate column; the Term is the one named, or the table's only one."""
    by_column = {str(column["column_name"]).casefold(): column for column in columns}
    terms = {str(term["name"]).casefold(): term for term in table["terms"]}
    only = table["terms"][0] if len(table["terms"]) == 1 else None
    picked: dict[tuple[str, str], str] = {}
    for choice in reply.columns:
        column = by_column.get(choice.column.strip().casefold())
        term = terms.get(choice.entity_type.strip().casefold()) or only
        if column is None or term is None:
            continue
        picked.setdefault(
            (str(column["id"]), str(term["id"])), _clip(choice.reason, _REASON_CHARS)
        )
    return [(column, term, reason) for (column, term), reason in picked.items()]


def _default_ask(
    messages: list[BaseMessage], schema: type[EntityColumnChoices]
) -> EntityColumnChoices | None:
    from auto_ontology.utils.llm_invoke import safe_invoke_structured_nr

    return safe_invoke_structured_nr(messages, schema)


def _default_model() -> str:
    from auto_ontology.utils.model_config import resolve

    return resolve("NON_REASONING", "MODEL") or resolve("REASONING", "MODEL")


@dataclass
class Proposer:
    """Proposes NAMES links for the tables of compiled databases.

    ``ask`` and ``model`` default to the non-reasoning model the ontology is
    configured with; ``allow_pii`` to the ``entity_resolution_pii`` switch.
    """

    ask: Ask = _default_ask
    model: Callable[[], str] = _default_model
    allow_pii: Callable[[], bool] | None = None

    def run(self, database_names: Iterable[str]) -> ProposalReport:
        """Ask about every changed table of ``database_names``. Never raises:
        a table that fails is a report line and is asked again next time."""
        from auto_ontology.dal.entity_columns import tables_with_terms

        allow_pii = self._allow_pii()
        report = ProposalReport()
        for database_name in database_names:
            try:
                tables = tables_with_terms(database_name)
            except Exception as error:
                report.lines.append(
                    f"cannot read the tables of {database_name}: {error}"
                )
                continue
            for table in tables:
                try:
                    self._table(table, allow_pii, report)
                except Exception as error:
                    report.tables_failed += 1
                    report.lines.append(
                        f"{table['table_name']}: entity columns not proposed: {error}"
                    )
                    logger.warning(
                        "Could not propose the entity columns of %s",
                        table["table_name"],
                        exc_info=True,
                    )
        return report

    def _allow_pii(self) -> bool:
        if self.allow_pii is not None:
            return self.allow_pii()
        from auto_ontology.infra.feature_flags import is_entity_resolution_pii_enabled

        return is_entity_resolution_pii_enabled()

    def _table(
        self, table: Mapping[str, Any], allow_pii: bool, report: ProposalReport
    ) -> None:
        from auto_ontology.dal import entity_columns
        from auto_ontology.dal.datasources import fetch_columns_for_table
        from auto_ontology.dal.pii import pii_tagged_column_ids
        from auto_ontology.dal.settings import get_configuration

        found = fetch_columns_for_table(table["table_id"]) or {}
        columns = found.get("columns") or []
        personal = pii_tagged_column_ids([column["id"] for column in columns])
        shown = candidates(columns, personal, allow_pii)
        key = f"{_ASKED_KEY}:{table['table_id']}"
        answered = fingerprint(table["terms"], shown, allow_pii)
        if get_configuration(key) == answered:
            report.tables_unchanged += 1
            return
        picked: list[tuple[str, str, str]] = []
        if shown:
            reply = self.ask(prompt(table, shown, personal), EntityColumnChoices)
            if reply is None:
                report.tables_failed += 1
                report.lines.append(
                    f"{table['table_name']}: the model call failed; asked again next time"
                )
                return
            picked = choices(reply, table, shown)
            report.tables_asked += 1
        model = self.model()
        for column_id, term_id, reason in picked:
            if entity_columns.propose(
                column_id, term_id, proposer=model, reason=reason
            ):
                report.proposed += 1
        report.withdrawn += entity_columns.withdraw_proposals(
            table["table_id"], [(column, term) for column, term, _ in picked]
        )
        report.answered[key] = answered


def remember_answered(report: ProposalReport) -> None:
    """Keep the fingerprints of the tables ``report`` answered, so they are
    not asked again until what they showed changes. Call it once the
    publication holding the report's proposals is accepted: a publication
    discarded after would leave the tables answered with no proposals.
    Never raises; a table whose fingerprint is not kept is asked again."""
    from auto_ontology.dal.settings import set_configuration

    try:
        for key, answered in report.answered.items():
            set_configuration(key, answered)
    except Exception:
        logger.exception("Could not keep the entity column answers")


def propose_entity_columns(
    database_names: Iterable[str], proposer: Proposer | None = None
) -> ProposalReport:
    """Run ``proposer`` (by default the configured model's) over
    ``database_names`` and log what it did. Never raises."""
    try:
        report = (proposer or Proposer()).run(list(database_names))
    except Exception:
        logger.exception("Could not propose the columns that name entities")
        return ProposalReport()
    logger.info(
        "Entity columns: %d table(s) asked, %d unchanged, %d failed; %d link(s) "
        "proposed, %d withdrawn",
        report.tables_asked,
        report.tables_unchanged,
        report.tables_failed,
        report.proposed,
        report.withdrawn,
    )
    for line in report.lines:
        logger.info("Entity columns: %s", line)
    return report

# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What SQL gave the analyses group without being asked, held on relate.

Each test names one guarantee: a column default, a NOT NULL column, a CHECK
vocabulary, a unique key and its collation, a one-to-one link, a cascade, a
transaction, a provenance stamp, an index. They run in a job's binding on a
new store of their own; the one about the collation also runs on RonDB.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import relate

from auto_ontology.catalog.model import CatalogNode
from auto_ontology.dal import (
    candidates,
    custom_analyses,
    pql_analyses,
    sql_attributes,
)
from auto_ontology.dal import settings as acronyms
from auto_ontology.catalog.store import queries
from auto_ontology.dal_graph.tests import support
from auto_ontology.store import cypher, graph_schema, provenance
from auto_ontology.store.context import graph, graph_transaction
from auto_ontology.store.provenance import Source
from auto_ontology.store.writer import Writer

MISSING = "00000000-0000-4000-8000-00000000dead"


@pytest.fixture
def job(tmp_path: Path) -> Iterator[Writer]:
    from auto_ontology.infra.mysql import store_configured

    if not store_configured():
        pytest.skip("MYSQL_* not set: the history and the lease are in RonDB")
    with support.graph_job(tmp_path) as writer:
        yield writer


def _node(label: str, **values: object) -> str:
    return cypher.merge_node(graph_schema.node(label), values)


def _props(label: str, node_id: str) -> dict[str, Any]:
    return graph().read(
        f"MATCH (n:{label} {{id: $id}}) RETURN properties(n) AS p", {"id": node_id}
    )[0]["p"]


def _count(statement: str, **parameters: object) -> int:
    return graph().read(statement, parameters)[0]["n"]


def _shop() -> dict[str, str]:
    """``shop.public`` with tables ``orders(id, amount)`` and
    ``secrets(id)``, ``crm.public.people(id)``, and Terms ``Revenue`` and
    ``Customer``."""
    ids = {"shop": _node("Database", name="shop"), "crm": _node("Database", name="crm")}
    ids["public"] = _node("Schema", database_id=ids["shop"], name="public")
    ids["crm.public"] = _node("Schema", database_id=ids["crm"], name="public")
    for schema, table, columns in (
        ("public", "orders", ("id", "amount")),
        ("public", "secrets", ("id",)),
        ("crm.public", "people", ("id",)),
    ):
        ids[table] = _node("Table", schema_id=ids[schema], name=table, pk=["id"])
        for position, column in enumerate(columns, start=1):
            ids[f"{table}.{column}"] = _node(
                "Column", table_id=ids[table], name=column, ordinal_position=position
            )
    for term in ("Revenue", "Customer"):
        ids[term] = _node("Term", name=term, source="semantic")
    return ids


def _edges(owner: CatalogNode, text: str, tables: list[str]) -> list[tuple]:
    """The edges ``validate_sql`` and the service hand ``add_query``: the
    statement to each table it reads, and the owner to the statement."""
    sql = CatalogNode(
        name="sql",
        label="Sql",
        props={"sql_full_query": text},
        match_props={"sql_full_query": text},
    )
    edges: list[tuple] = [
        (
            sql,
            CatalogNode(name="t", label="Table", props={}, existing_id=table),
            {"sql_id": sql.get_id()},
        )
        for table in tables
    ]
    edges.append((owner, sql, {"analysis_id": owner.get_id()}))
    return edges


def _attribute(
    ids: dict[str, str],
    name: str,
    text: str,
    tables: list[str],
    term: str | None = "Revenue",
) -> str:
    """A SqlAttribute as ``create_sql_attribute`` makes one."""
    node = CatalogNode(
        name=name,
        label="SqlAttribute",
        props={"name": name, "expression": text, "source": "manual"},
        match_props={"name": name},
    )
    queries.add_query(_edges(node, text, [ids[t] for t in tables]))
    if term is not None:
        sql_attributes.link_to_term(node.get_id(), ids[term])
    ids[name] = node.get_id()
    return node.get_id()


def _analysis(ids: dict[str, str], name: str, text: str, tables: list[str]) -> str:
    """A CustomAnalysis as ``create_custom_analysis`` makes one."""
    node = CatalogNode(
        name=name,
        label="CustomAnalysis",
        props={"name": name, "description": f"The {name}."},
        match_props={"name": name},
    )
    queries.add_query(_edges(node, text, [ids[t] for t in tables]))
    ids[name] = node.get_id()
    return node.get_id()


def _sql_id(text: str) -> str | None:
    return queries.get_sql_by_full_query(text)


# ---------------------------------------------------------------------------
# Defaults, NOT NULL columns and CHECK vocabularies
# ---------------------------------------------------------------------------


def test_new_nodes_get_the_defaults_their_columns_had(job: Writer) -> None:
    ids = _shop()
    attribute = _props("SqlAttribute", _attribute(ids, "rev", "SELECT 1", ["orders"]))
    assert attribute["certified"] is False and attribute["pii_processed"] is False
    assert isinstance(attribute["created"], datetime)
    assert "modified" not in attribute and "description_suggestion" not in attribute
    analysis = _props("CustomAnalysis", _analysis(ids, "a", "SELECT 2", ["orders"]))
    assert (analysis["origin"], analysis["state"]) == ("person", "certified")
    assert "structured_query" not in analysis
    acronym = acronyms.create_acronym("ARR")
    assert acronym["description"] == ""
    assert acronym["created_at"] == acronym["updated_at"]


def test_a_not_null_column_is_required_of_every_writer(job: Writer) -> None:
    for statement in (
        "CREATE (n:SqlAttribute {id: 'a', name: 'a', pii_processed: false})",
        "CREATE (n:SqlAttribute {id: 'b', name: 'b', certified: false})",
        "CREATE (n:CustomAnalysis {id: 'c', name: 'c', origin: 'person'})",
        "CREATE (n:PqlAnalysis {id: 'd'})",
        "CREATE (n:Acronym {id: 'e', name: 'e', created_at: 1, updated_at: 1})",
    ):
        with pytest.raises(relate.IntegrityError):
            cypher.write(f"{statement} SET n += $prov")


def test_a_value_outside_a_check_vocabulary_is_refused_before_the_write(
    job: Writer,
) -> None:
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    with pytest.raises(ValueError, match="bridgeTable"):
        sql_attributes.update_sql_attribute(attr_id, source="robot", certified=True)
    assert _props("SqlAttribute", attr_id)["certified"] is False
    model = graph_schema.node(graph_schema.CUSTOM_ANALYSIS)
    for values in ({"origin": "robot"}, {"state": "maybe"}):
        with pytest.raises(ValueError):
            model.created({"name": "x", **values})
    with pytest.raises(ValueError, match="no analysis state"):
        custom_analyses.set_suggestion_state(ids["rev"], "maybe")


# ---------------------------------------------------------------------------
# Keys and one-to-one links
# ---------------------------------------------------------------------------


def test_names_are_exact_and_case_sensitive_as_utf8mb4_bin_made_them(
    job: Writer,
) -> None:
    ids = _shop()
    _attribute(ids, "Gross", "SELECT 1", ["orders"])
    _attribute(ids, "gross", "SELECT 2", ["orders"])
    assert sql_attributes.find_attr_by_name("GROSS", None) is None
    with pytest.raises(relate.IntegrityError), graph_transaction():
        sql_attributes.update_sql_attribute(ids["gross"], name="Gross")
    _analysis(ids, "Q", "SELECT 3", ["orders"])
    assert custom_analyses.find_analysis_by_name("q", None) is None
    acronyms.create_acronym("ARR")
    acronyms.create_acronym("arr")
    with pytest.raises(relate.IntegrityError), graph_transaction():
        acronyms.create_acronym("ARR")
    # A PQL analysis is upserted by id, and two may share a name.
    pql_analyses.upsert_pql_analysis_node("p1", "churn", None, "PREDICT x")
    pql_analyses.upsert_pql_analysis_node("p2", "churn", None, "PREDICT y")
    assert pql_analyses.count_pql_analyses() == 2
    assert pql_analyses.find_pql_analysis_by_name("churn", None)["id"] == "p1"


def test_trailing_spaces_matched_on_rondb_and_do_not_on_relate(job: Writer) -> None:
    """utf8mb4_bin is a PAD SPACE collation: RonDB's comparisons and unique
    keys ignored trailing spaces. The port compares exactly. Both pinned."""
    from sqlalchemy import delete

    from auto_ontology.dal import custom_analyses as sql_analyses
    from auto_ontology.dal import schema as s
    from auto_ontology.dal import settings
    from auto_ontology.dal.ops import insert_returning
    from auto_ontology.dal.session import store

    marker = uuid.uuid4().hex[:8]
    text = f"SELECT 1 AS pad_{marker}"
    name = f"PAD{marker}"
    [analysis] = insert_returning(
        s.custom_analysis, {"name": f"pad {marker}"}, [s.custom_analysis.c.id]
    )
    [statement] = insert_returning(
        s.sql_query, {"sql_full_query": text}, [s.sql_query.c.id]
    )
    store().query_write(
        s.custom_analysis__sql.insert().values(
            analysis_id=analysis["id"], sql_query_id=statement["id"]
        )
    )
    settings.create_acronym(name)
    try:
        assert sql_analyses.find_analysis_by_sql(f"{text}  ", None) is not None
        assert settings.find_acronym(f"{name} ") is not None
        with pytest.raises(Exception, match="Duplicate"):
            settings.create_acronym(f"{name} ")
    finally:
        store().query_write(
            delete(s.custom_analysis).where(s.custom_analysis.c.id == analysis["id"])
        )
        store().query_write(
            delete(s.sql_query).where(s.sql_query.c.id == statement["id"])
        )
        store().query_write(delete(s.acronyms).where(s.acronyms.c.name == name))

    ids = _shop()
    _analysis(ids, "pad", text, ["orders"])
    assert custom_analyses.find_analysis_by_sql(text, None) is not None
    assert custom_analyses.find_analysis_by_sql(f"{text}  ", None) is None
    acronyms.create_acronym(name)
    assert acronyms.find_acronym(f"{name} ") is None
    assert acronyms.create_acronym(f"{name} ")["name"] == f"{name} "


def test_an_attribute_is_a_property_of_one_term(job: Writer) -> None:
    """``UNIQUE(attribute_id)`` on the link: ``link_to_term`` replaces."""
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    sql_attributes.link_to_term(attr_id, ids["Customer"])
    sql_attributes.link_to_term(attr_id, ids["Customer"])
    linked = graph().read(
        "MATCH (:SqlAttribute {id: $a})-[:PROPERTY_OF]->(t:Term) RETURN t.id AS id",
        {"a": attr_id},
    )
    assert linked == [{"id": ids["Customer"]}]


def test_a_link_to_a_missing_end_raises_and_writes_nothing(job: Writer) -> None:
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    for attribute, term in ((attr_id, MISSING), (MISSING, ids["Customer"])):
        with pytest.raises(relate.IntegrityError):
            sql_attributes.link_to_term(attribute, term)
    assert _count("MATCH (:SqlAttribute)-[r:PROPERTY_OF]->() RETURN count(r) AS n") == 1


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------


def test_an_attribute_needs_a_statement_and_a_term_to_be_seen(job: Writer) -> None:
    ids = _shop()
    _attribute(ids, "seen", "SELECT 1", ["orders"])
    _attribute(ids, "no term", "SELECT 2", ["orders"], term=None)
    _attribute(ids, "no statement", "SELECT 3", ["orders"])
    sql_attributes.detach_existing_sql_edges(ids["no statement"])
    assert [r["name"] for r in sql_attributes.list_sql_attributes()] == ["seen"]
    assert sql_attributes.count_sql_attributes_by_term_id(ids["Revenue"]) == 1
    assert sql_attributes.find_attr_by_name("no term", None) is not None
    assert sql_attributes.fetch_sql_attribute_docs(ids["no statement"]) == []
    # The statement outlives the detach: the query history shares it.
    assert _sql_id("SELECT 3") is not None


def test_one_table_outside_the_zones_hides_the_attribute_and_none_shows_it(
    job: Writer,
) -> None:
    """All-or-nothing, and vacuous: a statement that reads no catalogued
    table passes every zone check, an empty list of zones too, as on RonDB."""
    ids = _shop()
    _attribute(ids, "inside", "SELECT 1", ["orders"])
    _attribute(ids, "both", "SELECT 2", ["orders", "secrets"])
    _attribute(ids, "nowhere", "SELECT 3", [])
    zone = _node("Zone", name="orders")
    cypher.write(
        "MATCH (z:Zone {id: $z}) MATCH (t:Table {id: $t})\n"
        "CREATE (z)-[r:ZONE_OF]->(t) SET r += $prov",
        z=zone,
        t=ids["orders"],
    )
    term = ids["Revenue"]
    seen = sql_attributes.fetch_sql_attributes_by_term_id(term, [zone])
    assert [r["name"] for r in seen] == ["inside", "nowhere"]
    assert [
        r["name"] for r in sql_attributes.fetch_sql_attributes_by_term_id(term, [])
    ] == ["nowhere"]
    assert sql_attributes.get_full_sql_attribute_by_id(ids["both"], [zone]) is None


def test_a_suggestion_has_no_statement_and_shows_until_rejected(job: Writer) -> None:
    query = {"database": "shop", "metrics": ["revenue"], "limit": None}
    found = custom_analyses.insert_suggestion("Q", None, query)
    assert found["structured_query"] == query and found["origin"] == "suggested"
    assert [r["sql"] for r in custom_analyses.list_custom_analyses([])] == [None]
    custom_analyses.set_suggestion_state(found["id"], "rejected")
    assert custom_analyses.list_custom_analyses() == []
    assert custom_analyses.list_suggestions("shop")[0]["state"] == "rejected"
    with pytest.raises(custom_analyses.CustomAnalysisNameConflict):
        custom_analyses.insert_suggestion("Q", None, query)


# ---------------------------------------------------------------------------
# Deletes
# ---------------------------------------------------------------------------


def test_deleting_an_attribute_keeps_its_statement_and_term(job: Writer) -> None:
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    tag = _node("Tag", name="finance")
    cypher.write(
        "MATCH (a:SqlAttribute {id: $a}) MATCH (g:Tag {id: $g})\n"
        "CREATE (a)-[r:TAGGED]->(g) SET r += $prov",
        a=attr_id,
        g=tag,
    )
    sql_attributes.delete_sql_attribute_node(attr_id)
    assert sql_attributes.get_sql_attribute_by_id(attr_id) is None
    assert _sql_id("SELECT 1") is not None
    assert _count("MATCH (t:Term {name: 'Revenue'}) RETURN count(t) AS n") == 1
    assert _count("MATCH (g:Tag) RETURN count(g) AS n") == 1


def test_deleting_an_analysis_takes_its_statement_whoever_shares_it(
    job: Writer,
) -> None:
    """``DETACH DELETE ca, sql``: the history's ``SQL`` relationships and
    another owner's ``HAS_SQL`` go with the statement, as the cascade took
    them; the tables and the other owner stay."""
    ids = _shop()
    analysis = _analysis(ids, "a", "SELECT 1", ["orders"])
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    custom_analyses.delete_custom_analysis_node(analysis)
    assert _sql_id("SELECT 1") is None
    assert sql_attributes.get_sql_attribute_by_id(attr_id) == attr_id
    assert _count("MATCH (:SqlAttribute)-[r:HAS_SQL]->() RETURN count(r) AS n") == 0
    assert _count("MATCH (t:Table) RETURN count(t) AS n") == 3


def test_a_failed_analysis_delete_keeps_the_analysis_and_its_statement(
    job: Writer,
) -> None:
    ids = _shop()
    analysis = _analysis(ids, "a", "SELECT 1", ["orders"])
    real = cypher.delete_nodes

    def failing(label: str, node_ids: Any) -> int:
        if label == graph_schema.SQL:
            raise RuntimeError("the store went away")
        return real(label, node_ids)

    with (
        mock.patch.object(cypher, "delete_nodes", failing),
        pytest.raises(RuntimeError),
    ):
        custom_analyses.delete_custom_analysis_node(analysis)
    assert custom_analyses.get_custom_analysis_by_id(analysis) == analysis
    assert _sql_id("SELECT 1") is not None


def test_a_pql_analysis_and_an_acronym_own_nothing(job: Writer) -> None:
    pql_analyses.upsert_pql_analysis_node("p", "churn", "Who?", "PREDICT x")
    pql_analyses.delete_pql_analysis_node("p")
    created = acronyms.create_acronym("ARR")
    assert acronyms.delete_acronym(created["id"]) is True
    assert acronyms.delete_acronym(created["id"]) is False
    assert support.graph_counts() == (0, 0)


# ---------------------------------------------------------------------------
# Writes
# ---------------------------------------------------------------------------


def test_an_upsert_by_id_overwrites_every_field_and_clears_a_none(job: Writer) -> None:
    pql_analyses.upsert_pql_analysis_node("p", "churn", "Who?", "PREDICT x")
    pql_analyses.upsert_pql_analysis_node("p", "churn", None, "PREDICT y")
    assert pql_analyses.list_pql_analyses() == [
        {"id": "p", "name": "churn", "description": None, "pql": "PREDICT y"}
    ]


def test_an_acronym_update_names_only_name_and_description(job: Writer) -> None:
    created = acronyms.create_acronym("ARR", "Annual")
    assert acronyms.update_acronym(MISSING, colour="red") is None
    with pytest.raises(ValueError, match="colour"):
        acronyms.update_acronym(created["id"], colour="red")
    updated = acronyms.update_acronym(created["id"], description="Annual recurring")
    assert updated is not None and updated["updated_at"] > created["updated_at"]
    assert updated["created_at"] == created["created_at"]


def test_acronyms_made_at_one_instant_list_by_id(job: Writer) -> None:
    from auto_ontology.dal import types as dal_types

    instant = datetime(2100, 1, 1, tzinfo=UTC)
    with mock.patch.object(dal_types, "datetime", mock.Mock(now=lambda tz: instant)):
        made = [acronyms.create_acronym(name)["id"] for name in ("A", "B", "C")]
    assert [r["id"] for r in acronyms.list_acronyms()] == sorted(made)
    assert [r["id"] for r in acronyms.list_acronyms(newest_first=True)] == sorted(
        made, reverse=True
    )


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _stamps(statement: str, **parameters: object) -> list[tuple[Any, ...]]:
    return [tuple(row.values()) for row in graph().read(statement, parameters)]


def test_a_statement_created_with_its_owner_is_stamped_as_the_caller(
    job: Writer,
) -> None:
    """``add_query`` stamps the query history's statements as the history's;
    one with a ``HAS_SQL`` edge is an owner's, stamped as the caller's block
    says: a person's, a model's with its name, the history's."""
    ids = _shop()
    for source, ref, name in (
        (Source.PERSON, None, "by hand"),
        (Source.MODEL, "m-1", "by the model"),
        (Source.QUERY_HISTORY, None, "from the history"),
    ):
        with provenance.source(source, ref):
            _attribute(ids, name, f"SELECT '{name}'", ["orders"])
        assert _stamps(
            "MATCH (a:SqlAttribute {name: $name})-[h:HAS_SQL]->(q:Sql)\n"
            "MATCH (a)-[p:PROPERTY_OF]->(:Term)\n"
            "MATCH (q)-[s:SQL]->(:Table)\n"
            "RETURN a.src, a.src_ref, h.src, q.src, s.src, p.src",
            name=name,
        ) == [(str(source), ref, *[str(source)] * 4)]
    with provenance.source(Source.PERSON):
        history = CatalogNode(
            name="sql",
            label="Sql",
            props={"sql_full_query": "SELECT 9"},
            match_props={"sql_full_query": "SELECT 9"},
        )
        table = CatalogNode(
            name="t", label="Table", props={}, existing_id=ids["orders"]
        )
        queries.add_query([(history, table, {"sql_id": history.get_id()})])
    assert _props("Sql", _sql_id("SELECT 9"))["src"] == "query_history"


def test_a_certify_restamps_a_suggestion_and_keeps_its_gen(job: Writer) -> None:
    with provenance.source(Source.MODEL, "m-1"):
        found = custom_analyses.insert_suggestion("Q", None, {"database": "d"})
    before = _props("CustomAnalysis", found["id"])
    job.operation_id = "certify"
    with provenance.source(Source.PERSON):
        custom_analyses.set_suggestion_state(found["id"], "certified")
        custom_analyses.set_suggestion_state(found["id"], "certified")
    after = _props("CustomAnalysis", found["id"])
    assert (before["src"], before["src_ref"]) == ("model", "m-1")
    assert after["src"] == "person" and "src_ref" not in after
    assert after["gen"] == before["gen"] and after["at"] > before["at"]


def test_a_write_that_changes_nothing_keeps_the_stamp(job: Writer) -> None:
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    pql_analyses.upsert_pql_analysis_node("p", "churn", None, "PREDICT x")
    before = (_props("SqlAttribute", attr_id), _props("PqlAnalysis", "p"))
    job.operation_id = "again"
    sql_attributes.update_sql_attribute(attr_id, name="rev", certified=False)
    sql_attributes.clear_sql_attribute_description_suggestion(attr_id)
    sql_attributes.link_to_term(attr_id, ids["Revenue"])
    pql_analyses.upsert_pql_analysis_node("p", "churn", None, "PREDICT x")
    assert (_props("SqlAttribute", attr_id), _props("PqlAnalysis", "p")) == before


# ---------------------------------------------------------------------------
# A read that names what it wants seeks an index
# ---------------------------------------------------------------------------


def test_a_read_or_write_by_id_name_or_key_scans_no_label(job: Writer) -> None:
    ids = _shop()
    attr_id = _attribute(ids, "rev", "SELECT 1", ["orders"])
    analysis = _analysis(ids, "a", "SELECT 2", ["orders", "people"])
    suggestion = custom_analyses.insert_suggestion("Q", None, {"database": "shop"})
    pql_analyses.upsert_pql_analysis_node("p", "churn", None, "PREDICT x")
    acronym = acronyms.create_acronym("ARR")
    zone = _node("Zone", name="z")
    term = ids["Revenue"]
    point: dict[str, Any] = {
        "fetch_sql_attribute_counts(terms)": lambda: (
            sql_attributes.fetch_sql_attribute_counts(None, term_ids=[term])
        ),
        "get_full_sql_attribute_by_id": lambda: (
            sql_attributes.get_full_sql_attribute_by_id(attr_id, [zone])
        ),
        "fetch_sql_attributes_by_term_id": lambda: (
            sql_attributes.fetch_sql_attributes_by_term_id(term, [zone], limit=5)
        ),
        "count_sql_attributes_by_term_id": lambda: (
            sql_attributes.count_sql_attributes_by_term_id(term, [zone])
        ),
        "find_attr_by_name": lambda: sql_attributes.find_attr_by_name("rev", attr_id),
        "find_attr_by_expression": lambda: sql_attributes.find_attr_by_expression(
            term_id=term, expression="SELECT 1", exclude_id=None
        ),
        "get_sql_attribute_by_id": lambda: sql_attributes.get_sql_attribute_by_id(
            attr_id
        ),
        "fetch_sql_attributes_with_sql": lambda: (
            sql_attributes.fetch_sql_attributes_with_sql([attr_id])
        ),
        "fetch_tables_from_sql_attributes": lambda: (
            sql_attributes.fetch_tables_from_sql_attributes([attr_id])
        ),
        "fetch_sql_attribute_docs": lambda: sql_attributes.fetch_sql_attribute_docs(
            attr_id
        ),
        "update_sql_attribute": lambda: sql_attributes.update_sql_attribute(
            attr_id, certified=True
        ),
        "set_sql_attribute_description_suggestion": lambda: (
            sql_attributes.set_sql_attribute_description_suggestion(attr_id, "x")
        ),
        "clear_sql_attribute_description_suggestions_for_term": lambda: (
            sql_attributes.clear_sql_attribute_description_suggestions_for_term(term)
        ),
        "link_to_term": lambda: sql_attributes.link_to_term(attr_id, ids["Customer"]),
        "find_analysis_by_name": lambda: custom_analyses.find_analysis_by_name(
            "a", None
        ),
        "find_analysis_by_sql": lambda: custom_analyses.find_analysis_by_sql(
            "SELECT 2", None
        ),
        "get_custom_analysis_by_id": lambda: custom_analyses.get_custom_analysis_by_id(
            analysis
        ),
        "fetch_custom_analyses_with_sql": lambda: (
            custom_analyses.fetch_custom_analyses_with_sql([analysis])
        ),
        "fetch_tables_from_custom_analyses": lambda: (
            custom_analyses.fetch_tables_from_custom_analyses([analysis])
        ),
        "fetch_database_name_for_analysis": lambda: (
            custom_analyses.fetch_database_name_for_analysis(analysis)
        ),
        "_custom_analysis_docs": lambda: custom_analyses._custom_analysis_docs(
            analysis
        ),
        "list_suggestions": lambda: custom_analyses.list_suggestions("shop"),
        "get_suggestion": lambda: custom_analyses.get_suggestion(suggestion["id"]),
        "set_suggestion_state": lambda: custom_analyses.set_suggestion_state(
            suggestion["id"], "certified"
        ),
        "find_pql_analysis_by_name": lambda: pql_analyses.find_pql_analysis_by_name(
            "churn", None
        ),
        "find_pql_analysis_by_pql": lambda: pql_analyses.find_pql_analysis_by_pql(
            "PREDICT x", "p"
        ),
        "get_pql_analysis_by_id": lambda: pql_analyses.get_pql_analysis_by_id("p"),
        "fetch_pql_analyses_by_ids": lambda: pql_analyses.fetch_pql_analyses_by_ids(
            ["p"]
        ),
        "_pql_analysis_docs": lambda: pql_analyses._pql_analysis_docs("p"),
        "upsert_pql_analysis_node": lambda: pql_analyses.upsert_pql_analysis_node(
            "p", "churn", "x", "PREDICT x"
        ),
        "find_acronym": lambda: acronyms.find_acronym("ARR"),
        "update_acronym": lambda: acronyms.update_acronym(acronym["id"], name="ARR"),
        "expand_info": lambda: candidates.expand_info(
            [
                {"id": attr_id, "label": "SqlAttribute"},
                {"id": analysis, "label": "CustomAnalysis"},
            ]
        ),
        "detach_existing_sql_edges": lambda: sql_attributes.detach_existing_sql_edges(
            attr_id
        ),
        "delete_sql_attribute_node": lambda: sql_attributes.delete_sql_attribute_node(
            attr_id
        ),
        "delete_custom_analysis_node": lambda: (
            custom_analyses.delete_custom_analysis_node(analysis)
        ),
        "delete_pql_analysis_node": lambda: pql_analyses.delete_pql_analysis_node("p"),
        "delete_acronym": lambda: acronyms.delete_acronym(acronym["id"]),
    }
    found = {name: support.scans(job, read) for name, read in point.items()}
    assert {name: scans for name, scans in found.items() if scans} == {}


# ---------------------------------------------------------------------------
# Failing open
# ---------------------------------------------------------------------------


def test_a_read_that_fails_open_still_raises_without_a_graph() -> None:
    """A store failure degrades retrieval, as on RonDB; a thread started
    without ``carry()`` is a programming error and must not look like an
    empty ontology."""
    from auto_ontology.store.context import GraphNotBoundError

    for read in (
        lambda: sql_attributes.fetch_sql_attributes_with_sql(["a"]),
        lambda: sql_attributes.fetch_tables_from_sql_attributes(["a"]),
        custom_analyses.fetch_custom_analyses,
        lambda: custom_analyses.fetch_custom_analyses_with_sql(["a"]),
        lambda: custom_analyses.fetch_tables_from_custom_analyses(["a"]),
        lambda: custom_analyses.custom_analysis_exists("shop"),
        lambda: pql_analyses.fetch_pql_analyses_by_ids(["a"]),
    ):
        with pytest.raises(GraphNotBoundError):
            read()


def test_a_store_failure_degrades_a_retrieval_read(job: Writer) -> None:
    failing = mock.Mock(side_effect=relate.Error("the store went away"))
    with (
        mock.patch.object(cypher, "read", failing),
        mock.patch.object(cypher, "read_rows", failing),
    ):
        assert sql_attributes.fetch_sql_attributes_with_sql(["a"]) == []
        assert custom_analyses.fetch_custom_analyses() == []
        assert custom_analyses.custom_analysis_exists("shop") is True
        assert pql_analyses.fetch_pql_analyses_by_ids(["a"]) == {}

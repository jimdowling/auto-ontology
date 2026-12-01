# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vector collections: the data layer, the semantic layer and the conversation tiers.

The data and semantic layers are two collections of the ontology's vectors
store (:mod:`auto_ontology.vectors`), searched through
:class:`~auto_ontology.vdb.relate.RelateVDB` over the vectors bound with the
calling context's graph. The conversation tiers are not offered by this fork
(plan D30): asking for one of their collections raises ``ValueError``.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from auto_ontology.vdb.relate import BoundRelateVDB

DATA_VDB_COLLECTION: str = "data_objects_layer"
SEMANTIC_VDB_COLLECTION: str = "semantic_layer"

#: Chat transcripts, one vector per question/answer pair.
#:
#: Its own collection rather than a ``label`` inside the data layer. The two
#: hold different kinds of thing and are searched for different reasons --
#: "which table holds invoices" against a catalog, "what did I say about the
#: deadline" against a transcript -- and sharing an index means every tabular
#: query competes with however many turns a conversation happens to have. A
#: hundred-turn chat would outnumber a small catalog's nodes on its own, and
#: the losing side would be the catalog.
CONVERSATION_VDB_COLLECTION: str = "conversation"

#: What a transcript is about, one vector per graph node.
#:
#: Separate from the turn collection because the two are searched against
#: different things. A turn vector carries a transcript's wording, so it matches
#: a question that reuses it; a node vector carries a *concept*, so it matches a
#: question that asks for the thing by another name. Pooling them would also let
#: a hundred turns outvote the dozen nodes that summarise them, which is the
#: retrieval the node route exists to avoid.
CONVERSATION_SEMANTIC_VDB_COLLECTION: str = "conversation_semantic"

#: One vector per edge, embedded as the whole path it spells out:
#: ``source (type) [info] --role--> target (type) [info]``.
#:
#: A third collection rather than more rows in the node one, because a path is
#: not a node and matching it answers a different question. "What is the project
#: built with" names neither endpoint's description and no statement at all --
#: it names the *relation*, and only a vector carrying both ends and the verb
#: between them can match it. Searching nodes for that question returns the
#: project, the framework, or both, and the reader still has to guess what joins
#: them.
#:
#: One hop, hence the name. Two-hop paths are the obvious extension and are
#: quadratic in the node count, so the collection is named for its depth rather
#: than for the idea, leaving room for a sibling rather than a silent change of
#: meaning.
ONE_HOP_PATH_VDB_COLLECTION: str = "1hop_pathes"


def get_vdb(
    *,
    database_name: str | None = None,
    collection_name: str = DATA_VDB_COLLECTION,
    reset: bool = False,
) -> BoundRelateVDB:
    """The collection ``collection_name`` of the vectors bound with the
    calling context's graph (:meth:`RelateVDB.bound
    <auto_ontology.vdb.relate.RelateVDB.bound>`), resolved at each call.

    ``reset`` is refused: a writer refreshes its objects' vectors
    (:func:`auto_ontology.vectors.bound.refresh`) and deletes none by hand.
    Raises ``ValueError`` for a collection the vectors store does not hold.
    """
    if reset:
        raise ValueError(
            "the vectors are derived from the graph: refresh them, never reset them"
        )
    from auto_ontology.vdb.relate import RelateVDB

    return RelateVDB.bound(collection_name, database_name=database_name)


@functools.cache
def shared_vdb(collection_name: str) -> BoundRelateVDB:
    """One adapter per collection for searching, shared by the whole
    process; each search reads the vectors bound with its caller's graph."""
    return get_vdb(collection_name=collection_name)


def get_data_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> BoundRelateVDB:
    """The data-layer collection (tables and columns)."""
    return get_vdb(database_name=database_name, reset=reset)


def get_semantic_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> BoundRelateVDB:
    """The semantic-layer collection (terms, attributes, analyses)."""
    return get_vdb(
        database_name=database_name,
        collection_name=SEMANTIC_VDB_COLLECTION,
        reset=reset,
    )


def get_conversation_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> BoundRelateVDB:
    """The collection of chat transcripts: refused, ``ValueError``."""
    return get_vdb(
        database_name=database_name,
        collection_name=CONVERSATION_VDB_COLLECTION,
        reset=reset,
    )


def get_conversation_semantic_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> BoundRelateVDB:
    """The collection of a transcript's graph nodes: refused, ``ValueError``."""
    return get_vdb(
        database_name=database_name,
        collection_name=CONVERSATION_SEMANTIC_VDB_COLLECTION,
        reset=reset,
    )


def get_one_hop_path_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> BoundRelateVDB:
    """The collection of a transcript's edges: refused, ``ValueError``."""
    return get_vdb(
        database_name=database_name,
        collection_name=ONE_HOP_PATH_VDB_COLLECTION,
        reset=reset,
    )

# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vector collections: the data layer, the semantic layer and the conversation tiers.

On Hopsworks each collection is an embedding feature group named in
``ontology.yaml``. Setting ``AUTO_ONTOLOGY_VDB=memory`` swaps in an in-process
store, for tests and local runs without a cluster.
"""

from __future__ import annotations

import functools
import os
from typing import Any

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
) -> Any:
    """The vector store for ``collection_name``.

    With ``database_name`` and ``reset``, that database's vectors are deleted
    first, before an ingest rewrites them.
    """
    if os.environ.get("AUTO_ONTOLOGY_VDB") == "memory":
        from auto_ontology.vdb.memory import MemoryVDB

        return MemoryVDB.collection(
            collection_name, database_name=database_name, reset=reset
        )

    from auto_ontology.hopsworks.config import load
    from auto_ontology.vdb.feature_group import FeatureGroupVDB

    config = load()
    feature_group = {
        DATA_VDB_COLLECTION: config.data_objects_fg,
        CONVERSATION_VDB_COLLECTION: config.conversation_fg,
        CONVERSATION_SEMANTIC_VDB_COLLECTION: config.conversation_semantic_fg,
        ONE_HOP_PATH_VDB_COLLECTION: config.one_hop_paths_fg,
    }.get(collection_name, config.semantic_fg)
    return FeatureGroupVDB(
        collection_name=collection_name,
        feature_group=feature_group,
        version=config.fg_version,
        dimension=config.embedding.dimension,
        feature_store=config.feature_store,
        database_name=database_name,
        reset=reset,
    )


@functools.cache
def shared_vdb(collection_name: str) -> Any:
    """One store per collection for searching, shared by the whole process.

    A search scopes itself with a ``where`` filter, so the store needs no
    database of its own; writes still build theirs, because ``reset`` is what
    binds one to a database.
    """
    return get_vdb(collection_name=collection_name)


def get_data_vdb(*, database_name: str | None = None, reset: bool = False) -> Any:
    """The data-layer collection (tables and columns)."""
    return get_vdb(database_name=database_name, reset=reset)


def get_semantic_vdb(*, database_name: str | None = None, reset: bool = False) -> Any:
    """The semantic-layer collection (terms, attributes, analyses)."""
    return get_vdb(
        database_name=database_name,
        collection_name=SEMANTIC_VDB_COLLECTION,
        reset=reset,
    )


def get_conversation_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> Any:
    """The collection of chat transcripts, one vector per turn."""
    return get_vdb(
        database_name=database_name,
        collection_name=CONVERSATION_VDB_COLLECTION,
        reset=reset,
    )


def get_conversation_semantic_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> Any:
    """The collection of a transcript's graph nodes."""
    return get_vdb(
        database_name=database_name,
        collection_name=CONVERSATION_SEMANTIC_VDB_COLLECTION,
        reset=reset,
    )


def get_one_hop_path_vdb(
    *, database_name: str | None = None, reset: bool = False
) -> Any:
    """The collection of a transcript's edges, embedded as paths."""
    return get_vdb(
        database_name=database_name,
        collection_name=ONE_HOP_PATH_VDB_COLLECTION,
        reset=reset,
    )

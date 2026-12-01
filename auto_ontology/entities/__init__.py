# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Entity resolution: one canonical entity for every name the data spells
several ways ("IBM", "I.B.M." and "International Business Machines").

* :mod:`~auto_ontology.entities.normalize`: the normalised form of a name and
  its blocking keys;
* :mod:`~auto_ontology.entities.pairs`: the verdict on two names;
* :mod:`~auto_ontology.entities.adjudicate`: the model's verdict on the
  pairs the rules leave uncertain;
* :mod:`~auto_ontology.entities.engine`: the entities of one type;
* :mod:`~auto_ontology.entities.aliases`: the alias rows and their store;
* :mod:`~auto_ontology.entities.decisions`: a person's merge and split;
* :mod:`~auto_ontology.entities.lookup`: the entities a mention names;
* :mod:`~auto_ontology.entities.mentions`: the mentions in a question;
* :mod:`~auto_ontology.entities.personal`: which spellings are personal data
  now.

Nothing here reads a store or calls a model or an embedder on its own, save
:func:`~auto_ontology.entities.personal.personal_columns`, which reads the
columns' tags from the graph bound to its caller: the job
(:mod:`auto_ontology.jobs.resolve`) and the chat
(:mod:`auto_ontology.server.chat.entity_phase`) hand the rest in.
"""

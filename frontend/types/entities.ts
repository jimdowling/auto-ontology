// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { EntityColumnState } from '@/enums/entities';

/** Mirrors `EntityColumn` in `auto_ontology/server/models.py`: a column whose values name entities of a Term. */
export type EntityColumn = {
	column_id: string;
	column_name: string;
	data_type: string | null;
	table_id: string;
	table_name: string;
	schema_name: string | null;
	database_name: string;
	term_id: string;
	term_name: string;
	state: EntityColumnState;
	proposed_by: 'model' | 'person';
	/** The model's name or the member's username. */
	proposer: string | null;
	reason: string | null;
	proposed_at: string | null;
	decided_by: string | null;
	decided_at: string | null;
	/** Tagged PII: resolved only while entity resolution of personal data is on. */
	pii: boolean;
};

/** One spelling of an entity in one column; the first four fields are its key. */
export type EntitySpelling = {
	source: string;
	source_version: number;
	column_name: string;
	raw_value: string;
	database_name: string;
	schema_name: string | null;
	table_name: string;
	/** `normalised`, `rule`, `embedding`, `model` or `person`. */
	method: string;
	score: number;
	pii: boolean;
	/** A member's username, or the resolve job's run. */
	decided_by: string;
	decided_at: string;
};

/** An entity with the spellings the caller may read. */
export type ResolvedEntity = {
	id: string;
	/** Null unless the caller may read every spelling. */
	name: string | null;
	spellings: EntitySpelling[];
	spelling_count: number;
	/** Spellings the caller may not read, left out of `spellings`. */
	withheld: number;
};

export type SpellingKey = Pick<
	EntitySpelling,
	'source' | 'source_version' | 'column_name' | 'raw_value'
>;

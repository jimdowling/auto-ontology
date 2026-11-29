// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Mirrors `AnswerSources` in `auto_ontology/server/models.py`. Times are ISO 8601 UTC. */

export type SourceFeatureGroup = {
	name: string;
	version: number;
};

/** A table a statement read. */
export type SourceTable = {
	database: string | null;
	schema_name: string | null;
	name: string;
	/** Read from the source as it was at `read_at`, which no commit names. */
	read: 'live';
	read_at: string;
	/** `unknown` when it could not be looked up. */
	mount: 'mounted' | 'not_mounted' | 'unknown';
	feature_group: SourceFeatureGroup | null;
};

/** One SQL statement the answer sent to a database. */
export type SourceStatement = {
	sql: string;
	/** `answer` for the query whose rows are the answer. */
	role: 'answer' | 'exploration';
	database: string | null;
	/** The Hopsworks data source the database is read through. */
	connection: string | null;
	engine: string | null;
	started_at: string;
	finished_at: string | null;
	rows: number | null;
	error: string | null;
	tables: SourceTable[];
};

export type SourceSemanticQuery = {
	project: string;
	saved_query: string;
	build: number | null;
};

export type SourceAnalysis = {
	id: string;
	name: string;
	fingerprint: string;
	/** `retrieved`, `reference` or `executed`. */
	stage: string;
};

export type SourceModels = {
	reasoning_llm: string | null;
	non_reasoning_llm: string | null;
	embedding: string | null;
};

/** The spellings of a resolved entity one column stores, as the agent was given them. */
export type SourceEntitySpelling = {
	database: string;
	schema_name: string | null;
	table: string;
	column: string;
	values: string[];
};

/** A name in the question resolved to an entity before the agent ran. */
export type SourceEntityResolution = {
	mention: string;
	term_id: string;
	term: string;
	entity_id: string;
	/** Null for an entity with a spelling of personal data. */
	canonical_name: string | null;
	/** `normalised` or `embedding`. */
	method: string;
	score: number;
	spellings: SourceEntitySpelling[];
	/** Spellings left out over the limit. */
	omitted: number;
};

/** Where one answer came from and when. */
export type AnswerSources = {
	question: string;
	/** The published ontology checkpoint; null when none was published. */
	ontology_generation: string | null;
	statements: SourceStatement[];
	semantic_query: SourceSemanticQuery | null;
	analyses_used: SourceAnalysis[];
	models: SourceModels;
	/** The names in the question resolved to entities before the agent ran. */
	entity_resolutions: SourceEntityResolution[];
	/** Why that lookup, or its part by embedding, did not run; absent from older answers. */
	entity_resolution_skipped?: string | null;
	started_at: string;
	finished_at: string;
};

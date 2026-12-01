// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AnalysisOrigin, AnalysisState, SuggestionPublication } from '@/enums/analysis';
import type { AnswerSources } from '@/types/answerSources';

/** The semantic-layer query a suggested analysis holds instead of SQL. */
export type StructuredQuery = {
	/** The catalog database it was asked of. */
	database: string;
	/** Its saved query in that database's semantic project. */
	name: string;
	question: string;
	metrics: string[];
	group_by: string[];
	where: string[];
	/** A leading `-` sorts descending. */
	order_by: string[];
	limit: number | null;
	why: string | null;
	/** `model` or `query_history`. */
	source: string;
	model: string | null;
};

export type CustomAnalysis = {
	id: string;
	name: string;
	description: string | null;
	/** Null for a suggestion, which has a `structured_query` instead. */
	sql: string | null;
	origin: AnalysisOrigin;
	state: AnalysisState;
	structured_query: StructuredQuery | null;
};

export type SuggestionDecision = {
	analysis: CustomAnalysis;
	publication: SuggestionPublication;
};

export type SavedQueryRows = {
	semantic_project: string;
	saved_query: string;
	columns: string[];
	rows: Record<string, unknown>[];
	/** More rows came back than the response carries. */
	truncated: boolean;
	sources?: AnswerSources;
};

export type PqlAnalysis = {
	id: string;
	name: string;
	description: string;
	pql: string;
};

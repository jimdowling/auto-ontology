// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Who wrote a custom analysis. */
export enum AnalysisOrigin {
	Person = 'person',
	/** The ontology suggested it as a question of a database's semantic layer. */
	Suggested = 'suggested',
}

/** Where a custom analysis stands; a person's is always certified. */
export enum AnalysisState {
	Suggested = 'suggested',
	Certified = 'certified',
	Rejected = 'rejected',
}

/** Whether the compile job that publishes a certify or a reject started. */
export enum SuggestionPublication {
	Started = 'started',
	/** A run already queued or running publishes it if it has not passed its database. */
	JobActive = 'job_active',
	NotStarted = 'not_started',
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** A compilation pass as the compile job records it. */
export type SemanticCompilationRun = {
	started_at: string;
	stage: string | null;
	/** The tables of the database compiling; null in the stages that are not per table. */
	tables_done: number | null;
	tables_total: number | null;
	/** Null until the pass ends, and for good when it was stopped or killed. */
	outcome: 'succeeded' | 'failed' | null;
	finished_at: string | null;
};

export type SemanticCompilationStatus = {
	calculated: boolean;
	/** Whether the compile or the reset job has an execution queued or running. */
	running: boolean;
	last_success_at: string | null;
	/** Only set when more recent than the last success. */
	last_failure_at: string | null;
	/**
	 * The most recently started pass. While `running` it can still be a
	 * finished one: the previous pass, until a starting job records its own.
	 */
	run: SemanticCompilationRun | null;
};

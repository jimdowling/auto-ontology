// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { distinctValueProbingApi, semanticCompilationApi } from '@/api/settings';
import { ConfirmModal } from '@/common/modal';
import { Toast } from '@/common/Toast';
import { Toggle } from '@/common/Toggle';
import { ToastVariant } from '@/enums/toast';
import type { SemanticCompilationStatus } from '@/types/semanticCompilation';
import { SemanticCompilationStatusCard } from './SemanticCompilationStatusCard';

const STATUS_KEY = ['semantic-compilation', 'status'] as const;
/** While a run is going: the compile job writes its table counts at most every 5s. */
export const RUNNING_POLL_MS = 3_000;
/** While idle: often enough to notice a scheduled run start without a reload. */
export const IDLE_POLL_MS = 30_000;

const hasHistory = (status: SemanticCompilationStatus): boolean =>
	status.running || status.last_success_at !== null || status.last_failure_at !== null;

export const SemanticCompilationForm = ({
	initialEnabled,
	initialProbingEnabled,
	hasDatabases,
}: {
	initialEnabled: boolean;
	initialProbingEnabled: boolean;
	hasDatabases: boolean;
}) => {
	// Updated optimistically and rolled back if the save fails.
	const [enabled, setEnabled] = useState(initialEnabled);
	const [probingEnabled, setProbingEnabled] = useState(initialProbingEnabled);
	const [savingProbing, setSavingProbing] = useState(false);
	const [saving, setSaving] = useState(false);
	const [confirmModalOpen, setConfirmModalOpen] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const [message, setMessage] = useState<string | null>(null);
	const queryClient = useQueryClient();
	const { data: status } = useQuery({
		queryKey: STATUS_KEY,
		queryFn: () => semanticCompilationApi.getStatus(),
		enabled: hasDatabases && enabled,
		staleTime: 0,
		refetchInterval: (query) => (query.state.data?.running ? RUNNING_POLL_MS : IDLE_POLL_MS),
	});

	const handleToggle = async () => {
		if (saving) return;
		const next = !enabled;
		setSaving(true);
		setError(null);
		setMessage(null);
		setEnabled(next);

		try {
			const result = await semanticCompilationApi.setEnabled(next);
			setEnabled(result.enabled);
			setMessage(
				result.enabled
					? 'Semantic compilation enabled — a compilation run has been triggered.'
					: 'Semantic compilation disabled.',
			);
			if (result.enabled) {
				// Enabling triggers a run immediately (see the PUT route), so by the
				// time this resolves the compile job is very likely already running:
				// refresh now rather than on the idle poll.
				void queryClient.invalidateQueries({ queryKey: STATUS_KEY });
			}
		} catch {
			setEnabled(!next); // roll back the optimistic update
			setError('Failed to update semantic compilation. Please try again.');
		} finally {
			setSaving(false);
		}
	};

	const handleProbingToggle = async () => {
		if (savingProbing) return;
		const next = !probingEnabled;
		setSavingProbing(true);
		setError(null);
		setMessage(null);
		setProbingEnabled(next);

		try {
			const result = await distinctValueProbingApi.setEnabled(next);
			setProbingEnabled(result.enabled);
			// No run is triggered: the flag is read at the start of each run, so
			// say when it takes effect rather than implying something happened now.
			setMessage(
				result.enabled
					? 'Distinct value scanning enabled — applies from the next compilation run.'
					: 'Distinct value scanning disabled — applies from the next compilation run.',
			);
		} catch {
			setProbingEnabled(!next); // roll back the optimistic update
			setError('Failed to update distinct value scanning. Please try again.');
		} finally {
			setSavingProbing(false);
		}
	};

	const handleReset = () => {
		setError(null);
		setConfirmModalOpen(false);
		// The ingestion service deletes in the background and answers 202, so the
		// request only starts the reset. Nothing here depends on the response, so
		// it is left unawaited and only a failure to reach the API is surfaced.
		setMessage('Semantic layer reset started — it runs in the background.');
		semanticCompilationApi.reset().catch(() => {
			setMessage(null);
			setError('Failed to reset the semantic layer. Please try again.');
		});
	};

	return (
		<div className="h-full overflow-auto p-6">
			<div className="mx-auto max-w-xl">
				<h1 className="mb-1 text-lg font-semibold text-heading dark:text-zinc-100">
					Semantic Compilation
				</h1>
				<p className="mb-4 text-xs text-secondary">
					When enabled, the ingestion service compiles the semantic layer for every
					connected database on startup and once every 24 hours. Enabling it also triggers
					a compilation run immediately.
				</p>

				{!hasDatabases && (
					<div className="mb-3 flex items-center rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
						<span className="text-sm font-medium text-heading dark:text-zinc-100">
							Add a data source on the Sources page first
						</span>
					</div>
				)}

				{hasDatabases && (
					<>
						{/* Nothing until semantic_compilation_history has something to
						    report: a newly enabled instance that hasn't finished its
						    first pass would otherwise read "ready" with a "—" date. */}
						{enabled && status && hasHistory(status) && (
							<SemanticCompilationStatusCard status={status} />
						)}

						{!enabled && (
							<div className="mb-3 flex items-center rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									You can enable the semantic compilation
								</span>
							</div>
						)}

						{/* Above the compilation toggle on purpose: this is a property of
						    how compilation runs, so it can be set before turning
						    compilation on, and stays editable afterwards. */}
						<div className="mb-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
							<div className="flex flex-col pr-4">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									Distinct Value Scanning
								</span>
								<span className="text-xs text-secondary">
									{probingEnabled
										? 'Scans low-cardinality text columns for their full value set, so rare categories are captured too.'
										: 'Off — columns keep only the values seen in each table’s row sample.'}
								</span>
							</div>
							<Toggle
								checked={probingEnabled}
								aria-label="Distinct Value Scanning"
								disabled={savingProbing}
								onChange={handleProbingToggle}
							/>
						</div>

						<div className="flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
							<div className="flex flex-col">
								<span className="text-sm font-medium text-heading dark:text-zinc-100">
									Enable Semantic Compilation
								</span>
								<span className="text-xs text-secondary">
									{enabled
										? "Runs on the compile job's schedule."
										: 'Currently off.'}
								</span>
							</div>
							<Toggle
								checked={enabled}
								aria-label="Enable Semantic Compilation"
								disabled={saving}
								onChange={handleToggle}
							/>
						</div>

						{enabled && (
							<div className="mt-3 flex items-center justify-between rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
								<div className="flex flex-col">
									<span className="text-sm font-medium text-heading dark:text-zinc-100">
										Reset Semantic Layer
									</span>
									<span className="text-xs text-secondary">
										Deletes the semantic layer for every database, and rebuild
										it from scratch.
									</span>
								</div>
								<button
									type="button"
									disabled={saving}
									onClick={() => setConfirmModalOpen(true)}
									className="cursor-pointer rounded-lg border border-red-300 px-3 py-1.5 text-sm font-medium text-red-700 transition-colors hover:bg-red-50 disabled:cursor-not-allowed disabled:opacity-50 dark:border-red-900/60 dark:text-red-300 dark:hover:bg-red-950/40"
								>
									Reset
								</button>
							</div>
						)}
					</>
				)}
			</div>

			<ConfirmModal
				open={confirmModalOpen}
				title="Reset Semantic Layer"
				message="This deletes the semantic layer and a rebuild will be triggered."
				confirmLabel="Reset"
				onConfirm={handleReset}
				onCancel={() => setConfirmModalOpen(false)}
			/>

			<Toast
				open={error !== null}
				message={error ?? ''}
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
			<Toast
				open={message !== null}
				message={message ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setMessage(null)}
			/>
		</div>
	);
};

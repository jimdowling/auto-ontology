// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatDate, formatElapsed } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { ProgressBar } from '@/common/ProgressBar';
import { Spinner } from '@/common/Spinner';
import { Size } from '@/enums/button';
import { useNow } from '@/hooks/useNow';
import type { SemanticCompilationStatus } from '@/types/semanticCompilation';

const DATE_FORMAT = 'MMM DD YYYY, HH:mm Z';

const lastCompilation = (lastSuccessAt: string | null) =>
	`Last semantic compilation: ${lastSuccessAt ? formatDate(lastSuccessAt, DATE_FORMAT) : '—'}`;

export const SemanticCompilationStatusCard = ({
	status,
}: {
	status: SemanticCompilationStatus;
}) => {
	const { running, last_success_at: lastSuccessAt, last_failure_at: lastFailureAt } = status;
	// Only set when it's more recent than the last success (see history.py),
	// so a stale failure never outlives the run that fixed it.
	const failed = !running && lastFailureAt !== null;
	// A finished run while the job is running is the previous pass, or this
	// one resolving entities after its outcome: neither has progress to show.
	const run = running && status.run?.finished_at === null ? status.run : null;
	const now = useNow(run !== null);
	const tablesTotal = run?.tables_total ?? 0;
	const tablesDone = run?.tables_done ?? 0;

	return (
		<div className="mb-3 rounded-lg border border-zinc-200 px-4 py-3 dark:border-zinc-700">
			<div className="flex items-center justify-between">
				<div className="flex flex-col">
					<span className="text-sm font-medium text-heading dark:text-zinc-100">
						{running && 'Semantic compilation is running'}
						{!running && failed && 'Semantic compilation failed'}
						{!running && !failed && 'Semantic compilation is ready'}
					</span>
					{run ? (
						<>
							<span className="text-xs text-secondary first-letter:uppercase">
								{run.stage ?? 'starting'}
							</span>
							<span className="text-xs text-secondary">
								{`Running for ${formatElapsed(now - Date.parse(run.started_at))}`}
							</span>
						</>
					) : (
						<span className="text-xs text-secondary">
							{failed
								? `Last attempt: ${formatDate(lastFailureAt as string, DATE_FORMAT)}`
								: lastCompilation(lastSuccessAt)}
						</span>
					)}
				</div>
				{running ? (
					<span title="Semantic Compilation Is Running">
						<Spinner className="h-4 w-4 shrink-0 text-accent" />
					</span>
				) : failed ? (
					<span
						className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-red-500/15 text-red-600 dark:text-red-400"
						title="Semantic Compilation Failed"
					>
						<Icon name={IconName.Close} className="h-3 w-3" />
					</span>
				) : (
					<span
						className="flex h-4 w-4 shrink-0 items-center justify-center rounded-full bg-accent/15 text-accent"
						title="Semantic Compilation Is Ready"
					>
						<Icon name={IconName.Check} className="h-3 w-3" />
					</span>
				)}
			</div>
			{tablesTotal > 0 && (
				<ProgressBar
					value={(tablesDone / tablesTotal) * 100}
					label={`${tablesDone} of ${tablesTotal} tables`}
					showValue
					size={Size.SMALL}
					className="mt-3"
					aria-label="Tables compiled"
				/>
			)}
		</div>
	);
};

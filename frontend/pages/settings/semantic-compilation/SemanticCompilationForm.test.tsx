// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { notifyManager } from '@tanstack/react-query';
import { act, cleanup, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { semanticCompilationApi } from '@/api/settings';
import { formatDate } from '@/common/date';
import { ADMIN, renderWithMe } from '@/test/renderWithMe';
import type {
	SemanticCompilationRun,
	SemanticCompilationStatus,
} from '@/types/semanticCompilation';
import { IDLE_POLL_MS, RUNNING_POLL_MS, SemanticCompilationForm } from './SemanticCompilationForm';

const NOW = new Date('2026-11-30T10:05:00Z');
const LAST_SUCCESS = '2026-11-29T08:00:00+00:00';
const FINISHED = '2026-11-30T10:20:00+00:00';

const run = (overrides: Partial<SemanticCompilationRun> = {}): SemanticCompilationRun => ({
	started_at: '2026-11-30T10:02:00+00:00',
	stage: 'compiling sales (database 1 of 2)',
	tables_done: 12,
	tables_total: 40,
	outcome: null,
	finished_at: null,
	...overrides,
});

const status = (overrides: Partial<SemanticCompilationStatus> = {}): SemanticCompilationStatus => ({
	calculated: true,
	running: true,
	last_success_at: LAST_SUCCESS,
	last_failure_at: null,
	run: run(),
	...overrides,
});

const flush = () => act(() => vi.advanceTimersByTimeAsync(0));
const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));

const renderForm = async () => {
	renderWithMe(
		<SemanticCompilationForm initialEnabled initialProbingEnabled={false} hasDatabases />,
		ADMIN,
	);
	await flush();
};

const progressBar = () => screen.queryByRole('progressbar', { name: 'Tables compiled' });

beforeEach(() => {
	vi.useFakeTimers();
	vi.setSystemTime(NOW);
	// React Query tells the component about a fetch on a zero-delay timeout,
	// which fake timers postpone by a millisecond when it is set while they
	// advance, past the time a test advanced to.
	notifyManager.setScheduler(queueMicrotask);
});

afterEach(() => {
	cleanup();
	notifyManager.setScheduler((callback) => setTimeout(callback, 0));
	vi.useRealTimers();
	vi.restoreAllMocks();
});

describe('SemanticCompilationForm status', () => {
	it('shows the stage, the tables done and the time since a running pass started', async () => {
		vi.spyOn(semanticCompilationApi, 'getStatus').mockResolvedValue(status());
		await renderForm();

		expect(screen.getByText('Semantic compilation is running')).toBeTruthy();
		expect(screen.getByText('compiling sales (database 1 of 2)')).toBeTruthy();
		expect(screen.getByText('Running for 3m 0s')).toBeTruthy();
		expect(screen.getByText('12 of 40 tables')).toBeTruthy();
		expect(progressBar()?.getAttribute('aria-valuenow')).toBe('30');

		await wait(5_000);
		expect(screen.getByText('Running for 3m 5s')).toBeTruthy();
	});

	it('shows a stage that is not per table without a progress bar', async () => {
		vi.spyOn(semanticCompilationApi, 'getStatus').mockResolvedValue(
			status({
				run: run({ stage: 'reconciling vectors', tables_done: null, tables_total: null }),
			}),
		);
		await renderForm();

		expect(screen.getByText('reconciling vectors')).toBeTruthy();
		expect(progressBar()).toBeNull();
	});

	it('shows no progress for a finished run while the job is still starting', async () => {
		vi.spyOn(semanticCompilationApi, 'getStatus').mockResolvedValue(
			status({ run: run({ outcome: 'succeeded', finished_at: LAST_SUCCESS }) }),
		);
		await renderForm();

		expect(screen.getByText('Semantic compilation is running')).toBeTruthy();
		expect(
			screen.getByText(
				`Last semantic compilation: ${formatDate(LAST_SUCCESS, 'MMM DD YYYY, HH:mm Z')}`,
			),
		).toBeTruthy();
		expect(screen.queryByText(/Running for/)).toBeNull();
		expect(progressBar()).toBeNull();
	});

	it('shows when the last attempt failed', async () => {
		vi.spyOn(semanticCompilationApi, 'getStatus').mockResolvedValue(
			status({
				running: false,
				last_failure_at: FINISHED,
				run: run({ outcome: 'failed', finished_at: FINISHED }),
			}),
		);
		await renderForm();

		expect(screen.getByText('Semantic compilation failed')).toBeTruthy();
		expect(
			screen.getByText(`Last attempt: ${formatDate(FINISHED, 'MMM DD YYYY, HH:mm Z')}`),
		).toBeTruthy();
		expect(progressBar()).toBeNull();
	});

	it('polls while a pass runs, shows its outcome when it ends, then polls less often', async () => {
		const getStatus = vi
			.spyOn(semanticCompilationApi, 'getStatus')
			.mockResolvedValueOnce(status())
			.mockResolvedValueOnce(status({ run: run({ tables_done: 30 }) }))
			.mockResolvedValue(
				status({
					running: false,
					last_success_at: FINISHED,
					run: run({
						stage: 'published as generation 7',
						tables_done: null,
						tables_total: null,
						outcome: 'succeeded',
						finished_at: FINISHED,
					}),
				}),
			);
		await renderForm();
		expect(getStatus).toHaveBeenCalledTimes(1);
		expect(screen.getByText('12 of 40 tables')).toBeTruthy();

		await wait(RUNNING_POLL_MS);
		expect(getStatus).toHaveBeenCalledTimes(2);
		expect(screen.getByText('30 of 40 tables')).toBeTruthy();

		await wait(RUNNING_POLL_MS);
		expect(getStatus).toHaveBeenCalledTimes(3);
		expect(screen.getByText('Semantic compilation is ready')).toBeTruthy();
		expect(
			screen.getByText(
				`Last semantic compilation: ${formatDate(FINISHED, 'MMM DD YYYY, HH:mm Z')}`,
			),
		).toBeTruthy();
		expect(progressBar()).toBeNull();

		await wait(IDLE_POLL_MS - 1);
		expect(getStatus).toHaveBeenCalledTimes(3);
		await wait(1);
		expect(getStatus).toHaveBeenCalledTimes(4);
	});

	it('notices a run that starts while the page is idle', async () => {
		const getStatus = vi
			.spyOn(semanticCompilationApi, 'getStatus')
			.mockResolvedValueOnce(
				status({
					running: false,
					run: run({ outcome: 'succeeded', finished_at: LAST_SUCCESS }),
				}),
			)
			.mockResolvedValue(status());
		await renderForm();
		expect(screen.getByText('Semantic compilation is ready')).toBeTruthy();

		await wait(IDLE_POLL_MS);
		expect(getStatus).toHaveBeenCalledTimes(2);
		expect(screen.getByText('Semantic compilation is running')).toBeTruthy();
		expect(screen.getByText('12 of 40 tables')).toBeTruthy();

		await wait(RUNNING_POLL_MS);
		expect(getStatus).toHaveBeenCalledTimes(3);
	});
});

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { analyses } from '@/api/analyses';
import { AnalysisOrigin, AnalysisState } from '@/enums/analysis';
import type { CustomAnalysis } from '@/types/analysis';
import { StartingQuestions } from './StartingQuestions';

const question = (id: string, text: string, state: AnalysisState): CustomAnalysis => ({
	id,
	name: text,
	description: null,
	sql: null,
	origin: AnalysisOrigin.Suggested,
	state,
	structured_query: {
		database: 'retail',
		name: id,
		question: text,
		metrics: ['total_revenue'],
		group_by: [],
		where: [],
		order_by: [],
		limit: null,
		why: null,
		source: 'model',
		model: 'm',
	},
});

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('StartingQuestions', () => {
	it('asks for the database certified and suggested ones, certified first', async () => {
		const suggestions = vi.spyOn(analyses, 'suggestions').mockResolvedValue({
			data: [
				question('a', 'Revenue by month', AnalysisState.Suggested),
				question('b', 'Revenue by country', AnalysisState.Certified),
			],
			count: 2,
		});
		const onPick = vi.fn();
		render(<StartingQuestions database="retail" disabled={false} onPick={onPick} />);

		const buttons = await screen.findAllByRole('button');
		expect(buttons.map((button) => button.textContent)).toEqual([
			'Revenue by country',
			'Revenue by month',
		]);
		expect(suggestions).toHaveBeenCalledWith('retail', [
			AnalysisState.Certified,
			AnalysisState.Suggested,
		]);

		fireEvent.click(buttons[1]);
		expect(onPick).toHaveBeenCalledWith(expect.objectContaining({ id: 'a' }));
	});

	it('shows nothing when the database has none or they cannot be read', async () => {
		const suggestions = vi
			.spyOn(analyses, 'suggestions')
			.mockResolvedValue({ data: [], count: 0, error: true, message: 'nope' });
		const { container } = render(
			<StartingQuestions database="retail" disabled={false} onPick={vi.fn()} />,
		);

		await vi.waitFor(() => expect(suggestions).toHaveBeenCalled());
		expect(container.textContent).toBe('');
	});
});

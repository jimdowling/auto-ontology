// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';

import { toMessage } from '@/api/conversations';
import type { AnswerSources } from '@/types/answerSources';
import { AnswerSourcesSection } from './AnswerSourcesSection';
import { MessageBubble } from './MessageBubble';

const ANSWER_SQL =
	'WITH recent AS (SELECT * FROM public.rental) SELECT c.first_name, count(*) ' +
	'FROM recent JOIN customer c ON c.customer_id = recent.customer_id GROUP BY 1';

const answered: AnswerSources = {
	question: 'Who rented most?',
	ontology_generation: 'checkpoint-20261129T094500Z-ab12',
	statements: [
		{
			sql: 'SELECT DISTINCT rating FROM film',
			role: 'exploration',
			database: 'pagila',
			connection: 'pagila_pg',
			engine: 'postgres',
			started_at: '2026-11-29T10:00:03Z',
			finished_at: '2026-11-29T10:00:04Z',
			rows: 5,
			error: null,
			tables: [],
		},
		{
			sql: ANSWER_SQL,
			role: 'answer',
			database: 'pagila',
			connection: 'pagila_pg',
			engine: 'postgres',
			started_at: '2026-11-29T10:00:05Z',
			finished_at: '2026-11-29T10:00:06Z',
			rows: 1,
			error: null,
			tables: [
				{
					database: 'pagila',
					schema_name: 'public',
					name: 'rental',
					read: 'live',
					read_at: '2026-11-29T10:00:05Z',
					mount: 'mounted',
					feature_group: { name: 'rental', version: 2 },
				},
				{
					database: 'pagila',
					schema_name: null,
					name: 'customer',
					read: 'live',
					read_at: '2026-11-29T10:00:05Z',
					mount: 'not_mounted',
					feature_group: null,
				},
			],
		},
	],
	semantic_query: null,
	analyses_used: [
		{ id: 'a-1', name: 'Rentals per customer', fingerprint: 'f', stage: 'reference' },
	],
	models: { reasoning_llm: 'r-model', non_reasoning_llm: 'n-model', embedding: 'e-model' },
	entity_resolutions: [],
	started_at: '2026-11-29T10:00:00Z',
	finished_at: '2026-11-29T10:00:14Z',
};

afterEach(() => {
	cleanup();
});

describe('AnswerSourcesSection', () => {
	it('is collapsed until opened', () => {
		render(<AnswerSourcesSection sources={answered} />);

		const toggle = screen.getByRole('button', { name: 'Sources' });
		expect(toggle.getAttribute('aria-expanded')).toBe('false');
		expect(screen.queryByText(/Who rented most/)).toBeNull();

		fireEvent.click(toggle);
		expect(toggle.getAttribute('aria-expanded')).toBe('true');
		fireEvent.click(toggle);
		expect(screen.queryByText(/Who rented most/)).toBeNull();
	});

	it('says in plain words what the answer read, where and when', () => {
		const { container } = render(<AnswerSourcesSection sources={answered} />);
		fireEvent.click(screen.getByRole('button', { name: 'Sources' }));
		const text = container.textContent ?? '';

		expect(text).toContain('Question: Who rented most?');
		expect(text).toContain('answered in 14.0 s');
		expect(text).toContain('Ontology generation: checkpoint-20261129T094500Z-ab12');
		expect(text).toContain('Rentals per customer (followed as a reference)');
		expect(text).toContain(
			'r-model (reasoning), n-model (non-reasoning), e-model (embeddings)',
		);
		expect(text).toContain('Entity resolutions: none');
		expect(text).toContain('through data source pagila_pg (postgres)');
		expect(text).toContain('1 row.');
		expect(text).toContain('mounted as feature group rental, version 2');
		expect(text).toContain('customer: read live from the source');
		expect(text).toContain('not mounted as a feature group');

		// The query that answered comes first, with its SQL copyable.
		const statements = container.querySelectorAll('ul.space-y-3 > li');
		expect(statements[0].textContent).toContain('Query that answered');
		expect(statements[1].textContent).toContain('Query run along the way');
		expect(within(statements[0] as HTMLElement).getByText(ANSWER_SQL)).toBeTruthy();
		expect(screen.getAllByRole('button', { name: 'Copy to clipboard' })).toHaveLength(2);
	});

	it('says when no SQL ran, and names a saved query run by the semantic layer', () => {
		const { container, rerender } = render(
			<AnswerSourcesSection
				sources={{
					...answered,
					statements: [],
					analyses_used: [],
					ontology_generation: null,
				}}
			/>,
		);
		fireEvent.click(screen.getByRole('button', { name: 'Sources' }));
		expect(container.textContent).toContain('No SQL ran for this answer.');
		expect(container.textContent).toContain('Ontology generation: none published');
		expect(container.textContent).toContain('Saved analyses: none');

		rerender(
			<AnswerSourcesSection
				sources={{
					...answered,
					statements: [],
					semantic_query: {
						project: 'sales_retail',
						saved_query: 'by_country',
						build: 7,
					},
					models: { reasoning_llm: null, non_reasoning_llm: null, embedding: null },
				}}
			/>,
		);
		expect(container.textContent).toContain(
			'saved query by_country of project sales_retail, build 7',
		);
		expect(container.textContent).toContain('Models: none');
		expect(container.textContent).not.toContain('No SQL ran');
	});

	it('names each entity a name in the question was resolved to, with its spellings', () => {
		const { container } = render(
			<AnswerSourcesSection
				sources={{
					...answered,
					entity_resolutions: [
						{
							mention: 'I.B.M.',
							term_id: 't-1',
							term: 'Customer',
							entity_id: 'e-1',
							canonical_name: 'IBM',
							method: 'normalised',
							score: 1,
							spellings: [
								{
									database: 'crm',
									schema_name: 'public',
									table: 'accounts',
									column: 'name',
									values: ['IBM', 'I.B.M.'],
								},
							],
							omitted: 0,
						},
						{
							mention: 'Jo Smyth',
							term_id: 't-2',
							term: 'Contact',
							entity_id: 'e-2',
							canonical_name: null,
							method: 'embedding',
							score: 0.91,
							spellings: [],
							omitted: 3,
						},
					],
					entity_resolution_skipped: 'names were not looked up by embedding: timeout',
				}}
			/>,
		);
		fireEvent.click(screen.getByRole('button', { name: 'Sources' }));
		const text = container.textContent ?? '';

		expect(text).toContain(
			'Entity resolutions: 2 applied; skipped: names were not looked up by embedding: timeout',
		);
		expect(text).toContain('"I.B.M." is Customer "IBM", matched a stored spelling.');
		expect(text).toContain("crm.public.accounts.name: 'IBM', 'I.B.M.'");
		expect(text).toContain(
			'"Jo Smyth" is a Contact (name withheld: personal data), nearest stored name, similarity 0.91.',
		);
		expect(screen.getByRole('list', { name: 'Entity resolutions' }).children).toHaveLength(2);
	});

	it('shows a statement that failed with its error', () => {
		const [, answer] = answered.statements;
		const { container } = render(
			<AnswerSourcesSection
				sources={{
					...answered,
					statements: [{ ...answer, rows: null, error: 'statement timeout' }],
				}}
			/>,
		);
		fireEvent.click(screen.getByRole('button', { name: 'Sources' }));

		expect(container.textContent).toContain('failed: statement timeout.');
	});
});

describe('an answer bubble', () => {
	it('carries the sources of an answer reloaded from history, and a question none', () => {
		const stored = {
			id: 'm-2',
			conversation_id: 'c-1',
			role: 'assistant' as const,
			content: 'Mary rented most.',
			sql_code: ANSWER_SQL,
			sql_response: null,
			created_at: '2026-11-29T10:00:14Z',
			sources: answered,
		};
		expect(toMessage(stored).sources).toEqual(answered);
		expect(toMessage({ ...stored, sources: null }).sources).toBeUndefined();

		render(<MessageBubble message={toMessage(stored)} />);
		expect(screen.getByRole('button', { name: 'Sources' })).toBeTruthy();

		cleanup();
		render(
			<MessageBubble
				message={{ ...toMessage(stored), role: 'user', content: 'Who rented most?' }}
			/>,
		);
		expect(screen.queryByRole('button', { name: 'Sources' })).toBeNull();
	});
});

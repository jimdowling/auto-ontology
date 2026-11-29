// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { entitiesApi } from '@/api/entities';
import { EntityColumnState } from '@/enums/entities';
import type { EntityColumn, EntitySpelling, ResolvedEntity } from '@/types/entities';
import { TermEntitiesSection } from './TermEntitiesSection';

const column = (id: string, name: string, state: EntityColumnState, pii = false): EntityColumn => ({
	column_id: id,
	column_name: name,
	data_type: 'varchar',
	table_id: 't-1',
	table_name: 'accounts',
	schema_name: 'public',
	database_name: 'crm',
	term_id: 'term-1',
	term_name: 'Customer',
	state,
	proposed_by: 'model',
	proposer: 'llm-x',
	reason: 'company names',
	proposed_at: '2026-11-30T10:00:00Z',
	decided_by: state === EntityColumnState.Certified ? 'ada' : null,
	decided_at: state === EntityColumnState.Certified ? '2026-11-30T11:00:00Z' : null,
	pii,
});

const spelling = (raw: string, method = 'normalised'): EntitySpelling => ({
	source: 'accounts',
	source_version: 1,
	column_name: 'name',
	raw_value: raw,
	database_name: 'crm',
	schema_name: 'public',
	table_name: 'accounts',
	method,
	score: 1,
	pii: false,
	decided_by: 'resolve#1',
	decided_at: '2026-11-30T10:00:00Z',
});

const IBM: ResolvedEntity = {
	id: 'e-ibm',
	name: 'IBM',
	spellings: [spelling('IBM'), spelling('I.B.M.')],
	spelling_count: 2,
	withheld: 0,
};
const APPLE: ResolvedEntity = {
	id: 'e-apple',
	name: 'Apple Inc',
	spellings: [spelling('Apple Inc')],
	spelling_count: 1,
	withheld: 0,
};
const PERSON: ResolvedEntity = {
	id: 'e-jo',
	name: null,
	spellings: [spelling('J. Smith')],
	spelling_count: 2,
	withheld: 1,
};

const stub = () => {
	const columns = vi.spyOn(entitiesApi, 'columns').mockResolvedValue({
		data: [
			column('c-1', 'name', EntityColumnState.Proposed),
			column('c-2', 'contact', EntityColumnState.Certified, true),
		],
		count: 2,
	});
	const list = vi.spyOn(entitiesApi, 'list').mockResolvedValue({
		data: [APPLE, IBM, PERSON],
		count: 3,
		total: 3,
	});
	return { columns, list };
};

afterEach(() => {
	cleanup();
	vi.restoreAllMocks();
});

describe('TermEntitiesSection', () => {
	it('lists the proposed and certified columns and the entities with their spellings', async () => {
		const { columns, list } = stub();
		render(<TermEntitiesSection termId="term-1" canEdit={false} />);

		const proposed = await screen.findByRole('list', { name: 'Proposed columns' });
		expect(proposed.textContent).toContain('crm.public.accounts.name');
		expect(proposed.textContent).toContain('Proposed by llm-x: company names');
		const certified = screen.getByRole('list', { name: 'Certified columns' });
		expect(certified.textContent).toContain('personal data');
		expect(certified.textContent).toContain('Certified by ada');
		expect(columns).toHaveBeenCalledWith('term-1', [
			EntityColumnState.Proposed,
			EntityColumnState.Certified,
		]);
		expect(list).toHaveBeenCalledWith('term-1', { skip: 0, limit: 25 });

		const entities = screen.getByRole('list', { name: 'Resolved entities' });
		expect(entities.textContent).toContain('I.B.M. in crm.public.accounts.name');
		// A member who may not edit gets no controls.
		expect(screen.queryByRole('button')).toBeNull();
		expect(screen.queryByRole('checkbox')).toBeNull();
	});

	it('shows what the caller may not read as a count, never a value', async () => {
		stub();
		render(<TermEntitiesSection termId="term-1" canEdit />);

		const entities = await screen.findByRole('list', { name: 'Resolved entities' });
		const person = within(entities).getByText('Name withheld').closest('li');
		expect(person?.textContent).toContain('2 spellings, 1 withheld');
		expect(person?.textContent).toContain('J. Smith');
	});

	it('certifies and rejects a proposed column, then reloads', async () => {
		const { columns } = stub();
		const certify = vi
			.spyOn(entitiesApi, 'certifyColumn')
			.mockResolvedValue({ data: column('c-1', 'name', EntityColumnState.Certified) });
		const reject = vi
			.spyOn(entitiesApi, 'rejectColumn')
			.mockResolvedValue({ data: column('c-1', 'name', EntityColumnState.Rejected) });
		render(<TermEntitiesSection termId="term-1" canEdit />);

		fireEvent.click(
			await screen.findByRole('button', { name: 'Certify crm.public.accounts.name' }),
		);
		await vi.waitFor(() => expect(certify).toHaveBeenCalledWith('term-1', 'c-1'));
		await vi.waitFor(() => expect(columns).toHaveBeenCalledTimes(2));

		fireEvent.click(
			await screen.findByRole('button', { name: 'Reject crm.public.accounts.name' }),
		);
		await vi.waitFor(() => expect(reject).toHaveBeenCalledWith('term-1', 'c-1'));
	});

	it('merges the selected entities into the one chosen', async () => {
		stub();
		const merge = vi.spyOn(entitiesApi, 'merge').mockResolvedValue({ data: IBM });
		render(<TermEntitiesSection termId="term-1" canEdit />);

		fireEvent.click(await screen.findByRole('checkbox', { name: 'Select Apple Inc' }));
		expect(screen.queryByRole('button', { name: 'Merge' })).toBeNull();
		fireEvent.click(screen.getByRole('checkbox', { name: 'Select IBM' }));
		fireEvent.change(screen.getByLabelText('Merge 2 entities into'), {
			target: { value: 'e-ibm' },
		});
		fireEvent.click(screen.getByRole('button', { name: 'Merge' }));

		await vi.waitFor(() => expect(merge).toHaveBeenCalledWith('term-1', 'e-ibm', ['e-apple']));
	});

	it('splits a spelling off into an entity of its own, and shows a refusal', async () => {
		stub();
		const split = vi
			.spyOn(entitiesApi, 'split')
			.mockResolvedValue({ error: true, message: 'Entity or spelling not found' } as Awaited<
				ReturnType<typeof entitiesApi.split>
			>);
		render(<TermEntitiesSection termId="term-1" canEdit />);

		fireEvent.click(await screen.findByRole('button', { name: 'Split I.B.M. off' }));

		await vi.waitFor(() =>
			expect(split).toHaveBeenCalledWith('term-1', 'e-ibm', {
				source: 'accounts',
				source_version: 1,
				column_name: 'name',
				raw_value: 'I.B.M.',
			}),
		);
		expect((await screen.findByRole('alert')).textContent).toBe('Entity or spelling not found');
		// An entity of one spelling has nothing to split off.
		expect(screen.queryByRole('button', { name: 'Split Apple Inc off' })).toBeNull();
	});
});

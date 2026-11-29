// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState, type ReactNode } from 'react';

import { entitiesApi } from '@/api/entities';
import { Button } from '@/common/Button';
import { ButtonTheme, Size } from '@/enums/button';
import { EntityColumnState } from '@/enums/entities';
import type { EntityColumn, EntitySpelling, ResolvedEntity } from '@/types/entities';

/** Entities per page. */
export const ENTITY_PAGE_SIZE = 25;

const METHODS: Record<string, string> = {
	normalised: 'same normalised form',
	rule: 'rule',
	embedding: 'embedding',
	model: 'model',
	person: 'a person',
};

const columnPath = (column: EntityColumn): string =>
	[column.database_name, column.schema_name, column.table_name, column.column_name]
		.filter(Boolean)
		.join('.');

const spellingPath = (spelling: EntitySpelling): string =>
	[spelling.database_name, spelling.schema_name, spelling.table_name, spelling.column_name]
		.filter(Boolean)
		.join('.');

const entityLabel = (entity: ResolvedEntity): string => entity.name ?? 'Name withheld';

const Heading = ({ children }: { children: ReactNode }) => (
	<h3 className="mb-2 text-sm font-semibold text-heading dark:text-zinc-100">{children}</h3>
);

const Empty = ({ children }: { children: ReactNode }) => (
	<p className="text-sm text-secondary dark:text-zinc-400">{children}</p>
);

type ColumnListProps = {
	label: string;
	columns: EntityColumn[];
	empty: string;
	actions?: (column: EntityColumn) => ReactNode;
};

const ColumnList = ({ label, columns, empty, actions }: ColumnListProps) =>
	columns.length === 0 ? (
		<Empty>{empty}</Empty>
	) : (
		<ul aria-label={label} className="divide-y divide-zinc-100 dark:divide-zinc-800">
			{columns.map((column) => (
				<li key={column.column_id} className="flex items-start justify-between gap-4 py-2">
					<div className="min-w-0 text-sm">
						<p className="font-mono text-heading dark:text-zinc-100">
							{columnPath(column)}
							{column.pii && (
								<span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 font-sans text-xs text-amber-800 dark:bg-amber-900/40 dark:text-amber-300">
									personal data
								</span>
							)}
						</p>
						<p className="text-xs text-secondary dark:text-zinc-400">
							{column.state === EntityColumnState.Proposed
								? `Proposed by ${column.proposer ?? column.proposed_by}`
								: `Certified by ${column.decided_by ?? 'unknown'}`}
							{column.reason ? `: ${column.reason}` : ''}
						</p>
					</div>
					{actions && <div className="flex shrink-0 gap-2">{actions(column)}</div>}
				</li>
			))}
		</ul>
	);

type EntityRowProps = {
	entity: ResolvedEntity;
	canEdit: boolean;
	selected: boolean;
	busy: boolean;
	onSelect: (id: string, selected: boolean) => void;
	onSplit: (entity: ResolvedEntity, spelling: EntitySpelling) => void;
};

const EntityRow = ({ entity, canEdit, selected, busy, onSelect, onSplit }: EntityRowProps) => (
	<li className="py-3">
		<div className="flex items-center gap-2 text-sm">
			{canEdit && (
				<input
					type="checkbox"
					aria-label={`Select ${entityLabel(entity)}`}
					checked={selected}
					onChange={(event) => onSelect(entity.id, event.target.checked)}
				/>
			)}
			<span
				className={
					entity.name
						? 'font-medium text-heading dark:text-zinc-100'
						: 'italic text-secondary dark:text-zinc-400'
				}
			>
				{entityLabel(entity)}
			</span>
			<span className="text-xs text-secondary dark:text-zinc-400">
				{entity.spelling_count} {entity.spelling_count === 1 ? 'spelling' : 'spellings'}
				{entity.withheld > 0 ? `, ${entity.withheld} withheld` : ''}
			</span>
		</div>
		{entity.spellings.length > 0 && (
			<ul className="mt-1 space-y-1 pl-6">
				{entity.spellings.map((spelling) => (
					<li
						key={`${spelling.source}|${spelling.source_version}|${spelling.column_name}|${spelling.raw_value}`}
						className="flex items-center justify-between gap-4 text-xs text-body dark:text-zinc-300"
					>
						<span className="min-w-0">
							<span className="font-medium text-heading dark:text-zinc-100">
								{spelling.raw_value}
							</span>{' '}
							in <span className="font-mono">{spellingPath(spelling)}</span>, by{' '}
							{METHODS[spelling.method] ?? spelling.method}
							{spelling.method === 'person'
								? ` (${spelling.decided_by})`
								: `, score ${spelling.score.toFixed(2)}`}
						</span>
						{canEdit && entity.spelling_count > 1 && (
							<Button
								theme={ButtonTheme.Minimal}
								size={Size.SMALL}
								type="button"
								disabled={busy}
								aria-label={`Split ${spelling.raw_value} off`}
								onClick={() => onSplit(entity, spelling)}
							>
								Split off
							</Button>
						)}
					</li>
				))}
			</ul>
		)}
	</li>
);

type TermEntitiesSectionProps = {
	termId: string;
	/** May certify and reject columns, and merge and split entities. */
	canEdit: boolean;
};

/**
 * A Term's entity columns, proposed and certified, and its entities with
 * their spellings. Values the caller may not read arrive withheld from the
 * backend and are shown as counts.
 */
export const TermEntitiesSection = ({ termId, canEdit }: TermEntitiesSectionProps) => {
	const [columns, setColumns] = useState<EntityColumn[]>([]);
	const [entities, setEntities] = useState<ResolvedEntity[]>([]);
	const [total, setTotal] = useState(0);
	const [skip, setSkip] = useState(0);
	const [reloads, setReloads] = useState(0);
	const [selected, setSelected] = useState<string[]>([]);
	const [into, setInto] = useState<string | null>(null);
	const [busy, setBusy] = useState(false);
	const [error, setError] = useState<string | null>(null);

	useEffect(() => {
		let cancelled = false;
		void Promise.all([
			entitiesApi.columns(termId, [EntityColumnState.Proposed, EntityColumnState.Certified]),
			entitiesApi.list(termId, { skip, limit: ENTITY_PAGE_SIZE }),
		]).then(([columnsRes, entitiesRes]) => {
			if (cancelled) return;
			setColumns(columnsRes.error ? [] : (columnsRes.data ?? []));
			setEntities(entitiesRes.error ? [] : (entitiesRes.data ?? []));
			setTotal(entitiesRes.error ? 0 : (entitiesRes.total ?? 0));
			setError((columnsRes.error ? columnsRes.message : entitiesRes.message) ?? null);
		});
		return () => {
			cancelled = true;
		};
	}, [termId, skip, reloads]);

	const act = async (call: () => Promise<{ error?: boolean; message?: string }>) => {
		setBusy(true);
		const res = await call();
		setBusy(false);
		if (res.error) {
			setError(res.message ?? 'The change was not saved.');
			return;
		}
		setError(null);
		setSelected([]);
		setInto(null);
		setReloads((n) => n + 1);
	};

	const onSelect = (id: string, checked: boolean) =>
		setSelected((current) =>
			checked ? [...current, id] : current.filter((other) => other !== id),
		);

	const proposed = columns.filter((column) => column.state === EntityColumnState.Proposed);
	const certified = columns.filter((column) => column.state === EntityColumnState.Certified);
	const keep = into != null && selected.includes(into) ? into : (selected[0] ?? null);
	const named = new Map(entities.map((entity) => [entity.id, entityLabel(entity)]));

	return (
		<section
			aria-label="Entities"
			className="mx-6 mb-8 space-y-6 rounded-xl border border-zinc-200 p-5 dark:border-zinc-800"
		>
			<header>
				<h2 className="text-base font-semibold text-heading dark:text-zinc-100">
					Entities
				</h2>
				<p className="text-sm text-secondary dark:text-zinc-400">
					The columns whose values name this Term&apos;s entities, and the entities
					resolved from them. Only certified columns are resolved.
				</p>
			</header>

			{error && (
				<p
					role="alert"
					className="rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700 dark:border-red-900/50 dark:bg-red-950/40 dark:text-red-300"
				>
					{error}
				</p>
			)}

			<div>
				<Heading>Proposed columns</Heading>
				<ColumnList
					label="Proposed columns"
					columns={proposed}
					empty="No column is waiting for a decision."
					actions={
						canEdit
							? (column) => (
									<>
										<Button
											theme={ButtonTheme.Soft}
											size={Size.SMALL}
											type="button"
											disabled={busy}
											aria-label={`Certify ${columnPath(column)}`}
											onClick={() =>
												act(() =>
													entitiesApi.certifyColumn(
														termId,
														column.column_id,
													),
												)
											}
										>
											Certify
										</Button>
										<Button
											theme={ButtonTheme.DangerSubtle}
											size={Size.SMALL}
											type="button"
											disabled={busy}
											aria-label={`Reject ${columnPath(column)}`}
											onClick={() =>
												act(() =>
													entitiesApi.rejectColumn(
														termId,
														column.column_id,
													),
												)
											}
										>
											Reject
										</Button>
									</>
								)
							: undefined
					}
				/>
			</div>

			<div>
				<Heading>Certified columns</Heading>
				<ColumnList
					label="Certified columns"
					columns={certified}
					empty="No column is certified, so no entity is resolved."
				/>
			</div>

			<div>
				<Heading>Entities ({total})</Heading>
				{canEdit && selected.length >= 2 && keep != null && (
					<div className="mb-2 flex flex-wrap items-center gap-2 rounded-lg bg-zinc-50 px-3 py-2 text-sm dark:bg-zinc-900">
						<label htmlFor={`merge-into-${termId}`}>
							Merge {selected.length} entities into
						</label>
						<select
							id={`merge-into-${termId}`}
							value={keep}
							onChange={(event) => setInto(event.target.value)}
							className="rounded-md border border-zinc-300 bg-white px-2 py-1 dark:border-zinc-600 dark:bg-zinc-900"
						>
							{selected.map((id) => (
								<option key={id} value={id}>
									{named.get(id) ?? id}
								</option>
							))}
						</select>
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							disabled={busy}
							onClick={() =>
								act(() =>
									entitiesApi.merge(
										termId,
										keep,
										selected.filter((id) => id !== keep),
									),
								)
							}
						>
							Merge
						</Button>
					</div>
				)}
				{entities.length === 0 ? (
					<Empty>No entity has been resolved yet.</Empty>
				) : (
					<ul
						aria-label="Resolved entities"
						className="divide-y divide-zinc-100 dark:divide-zinc-800"
					>
						{entities.map((entity) => (
							<EntityRow
								key={entity.id}
								entity={entity}
								canEdit={canEdit}
								selected={selected.includes(entity.id)}
								busy={busy}
								onSelect={onSelect}
								onSplit={(from, spelling) =>
									act(() =>
										entitiesApi.split(termId, from.id, {
											source: spelling.source,
											source_version: spelling.source_version,
											column_name: spelling.column_name,
											raw_value: spelling.raw_value,
										}),
									)
								}
							/>
						))}
					</ul>
				)}
				{total > ENTITY_PAGE_SIZE && (
					<div className="mt-3 flex items-center gap-3 text-sm text-secondary dark:text-zinc-400">
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							disabled={skip === 0}
							onClick={() => setSkip(Math.max(0, skip - ENTITY_PAGE_SIZE))}
						>
							Previous
						</Button>
						<span>
							{skip + 1}-{Math.min(skip + ENTITY_PAGE_SIZE, total)} of {total}
						</span>
						<Button
							theme={ButtonTheme.Secondary}
							size={Size.SMALL}
							type="button"
							disabled={skip + ENTITY_PAGE_SIZE >= total}
							onClick={() => setSkip(skip + ENTITY_PAGE_SIZE)}
						>
							Next
						</Button>
					</div>
				)}
			</div>
		</section>
	);
};

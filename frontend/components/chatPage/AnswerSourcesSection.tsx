// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useState, type ReactNode } from 'react';
import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { SqlBlock } from '@/common/SqlBlock';
import type {
	AnswerSources,
	SourceEntityResolution,
	SourceEntitySpelling,
	SourceModels,
	SourceStatement,
	SourceTable,
} from '@/types/answerSources';

const TIME = 'MMM DD YYYY HH:mm:ss';

const STAGES: Record<string, string> = {
	executed: 'ran as saved',
	reference: 'followed as a reference',
	retrieved: 'shown, not used',
};

const seconds = (from: string, to: string): string =>
	`${((new Date(to).getTime() - new Date(from).getTime()) / 1000).toFixed(1)} s`;

const tableName = (table: SourceTable): string =>
	table.schema_name ? `${table.schema_name}.${table.name}` : table.name;

const mountText = (table: SourceTable): string => {
	if (table.mount === 'mounted' && table.feature_group) {
		return `mounted as feature group ${table.feature_group.name}, version ${table.feature_group.version}`;
	}
	if (table.mount === 'not_mounted') return 'not mounted as a feature group';
	return 'whether it is mounted as a feature group is not known';
};

const statementText = (statement: SourceStatement): string => {
	const where = [
		statement.database ? `on ${statement.database}` : 'on an unnamed database',
		statement.connection ? `through data source ${statement.connection}` : null,
		statement.engine ? `(${statement.engine})` : null,
	]
		.filter(Boolean)
		.join(' ');
	const outcome = statement.error
		? `failed: ${statement.error}`
		: `${statement.rows ?? 0} ${statement.rows === 1 ? 'row' : 'rows'}`;
	return `Ran ${where} at ${formatDate(statement.started_at, TIME)}, ${outcome}.`;
};

const modelsText = (models: SourceModels): string => {
	const named = [
		models.reasoning_llm ? `${models.reasoning_llm} (reasoning)` : null,
		models.non_reasoning_llm ? `${models.non_reasoning_llm} (non-reasoning)` : null,
		models.embedding ? `${models.embedding} (embeddings)` : null,
	].filter(Boolean);
	return named.length > 0 ? named.join(', ') : 'none';
};

const METHODS: Record<string, string> = {
	normalised: 'matched a stored spelling',
	embedding: 'nearest stored name',
};

const spellingText = (spelling: SourceEntitySpelling): string => {
	const where = [spelling.database, spelling.schema_name, spelling.table, spelling.column]
		.filter(Boolean)
		.join('.');
	return `${where}: ${spelling.values.map((value) => `'${value}'`).join(', ')}`;
};

const resolutionText = (resolution: SourceEntityResolution): string => {
	const entity = resolution.canonical_name
		? `${resolution.term} "${resolution.canonical_name}"`
		: `a ${resolution.term} (name withheld: personal data)`;
	const method = METHODS[resolution.method] ?? resolution.method;
	const score = resolution.method === 'embedding' ? `, similarity ${resolution.score}` : '';
	return `"${resolution.mention}" is ${entity}, ${method}${score}.`;
};

const Resolution = ({ resolution }: { resolution: SourceEntityResolution }) => (
	<li>
		{resolutionText(resolution)}
		{(resolution.spellings.length > 0 || resolution.omitted > 0) && (
			<ul className="list-disc pl-5">
				{resolution.spellings.map((spelling) => (
					<li key={`${spelling.database}.${spelling.table}.${spelling.column}`}>
						<span className="font-mono">{spellingText(spelling)}</span>
					</li>
				))}
				{resolution.omitted > 0 && <li>{resolution.omitted} more spellings not given</li>}
			</ul>
		)}
	</li>
);

const Row = ({ label, children }: { label: string; children: ReactNode }) => (
	<div>
		<dt className="inline font-medium text-heading dark:text-zinc-200">{label}: </dt>
		<dd className="inline">{children}</dd>
	</div>
);

const Statement = ({ statement }: { statement: SourceStatement }) => (
	<li className="space-y-1.5">
		<p>
			<span className="font-medium text-heading dark:text-zinc-200">
				{statement.role === 'answer' ? 'Query that answered' : 'Query run along the way'}
			</span>
			{'. '}
			{statementText(statement)}
		</p>
		<SqlBlock sql={statement.sql} />
		{statement.tables.length > 0 && (
			<ul className="list-disc space-y-0.5 pl-5">
				{statement.tables.map((table) => (
					<li key={tableName(table)}>
						<span className="font-mono">{tableName(table)}</span>: read live from the
						source at {formatDate(table.read_at, TIME)}, {mountText(table)}.
					</li>
				))}
			</ul>
		)}
	</li>
);

type AnswerSourcesSectionProps = {
	sources: AnswerSources;
	className?: string;
};

/** The collapsed "Sources" section under an answer. */
export const AnswerSourcesSection = ({ sources, className }: AnswerSourcesSectionProps) => {
	const [open, setOpen] = useState(false);
	const panelId = useId();
	const statements = [...sources.statements].sort(
		(a, b) => Number(b.role === 'answer') - Number(a.role === 'answer'),
	);
	const semantic = sources.semantic_query;

	return (
		<div className={className}>
			<button
				type="button"
				aria-expanded={open}
				aria-controls={panelId}
				onClick={() => setOpen((value) => !value)}
				className="flex items-center gap-1 text-xs font-medium text-secondary hover:text-heading dark:text-zinc-400 dark:hover:text-zinc-200"
			>
				<Icon
					name={IconName.ChevronRight}
					className={`h-3.5 w-3.5 transition-transform ${open ? 'rotate-90' : ''}`}
				/>
				Sources
			</button>
			{open && (
				<div
					id={panelId}
					className="mt-2 space-y-3 border-l-2 border-zinc-300 pl-3 text-xs leading-relaxed text-body dark:border-zinc-600 dark:text-zinc-300"
				>
					<dl className="space-y-1">
						<Row label="Question">{sources.question}</Row>
						<Row label="Asked">
							{formatDate(sources.started_at, TIME)}, answered in{' '}
							{seconds(sources.started_at, sources.finished_at)}
						</Row>
						<Row label="Ontology generation">
							{sources.ontology_generation ?? 'none published'}
						</Row>
						{semantic && (
							<Row label="Semantic layer">
								saved query{' '}
								<span className="font-mono">{semantic.saved_query}</span> of project{' '}
								<span className="font-mono">{semantic.project}</span>,{' '}
								{semantic.build == null
									? 'build not known'
									: `build ${semantic.build}`}
							</Row>
						)}
						<Row label="Saved analyses">
							{sources.analyses_used.length === 0
								? 'none'
								: sources.analyses_used
										.map(
											(analysis) =>
												`${analysis.name || analysis.id} (${STAGES[analysis.stage] ?? analysis.stage})`,
										)
										.join(', ')}
						</Row>
						<Row label="Models">{modelsText(sources.models)}</Row>
						<Row label="Entity resolutions">
							{sources.entity_resolutions.length === 0
								? 'none'
								: `${sources.entity_resolutions.length} applied`}
							{sources.entity_resolution_skipped
								? `; skipped: ${sources.entity_resolution_skipped}`
								: ''}
						</Row>
					</dl>
					{sources.entity_resolutions.length > 0 && (
						<ul aria-label="Entity resolutions" className="list-disc space-y-1 pl-5">
							{sources.entity_resolutions.map((resolution) => (
								<Resolution
									key={`${resolution.mention}-${resolution.entity_id}`}
									resolution={resolution}
								/>
							))}
						</ul>
					)}
					{statements.length > 0 ? (
						<ul className="space-y-3">
							{statements.map((statement, index) => (
								<Statement
									key={`${statement.started_at}-${index}`}
									statement={statement}
								/>
							))}
						</ul>
					) : (
						!semantic && <p>No SQL ran for this answer.</p>
					)}
				</div>
			)}
		</div>
	);
};

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import { analyses } from '@/api/analyses';
import { CertificationBadge } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { AnalysisState } from '@/enums/analysis';
import { CertificationStatus } from '@/enums/certification';
import type { CustomAnalysis } from '@/types/analysis';

type StartingQuestionsProps = {
	database: string;
	disabled: boolean;
	onPick: (question: CustomAnalysis) => void;
};

/** Certified questions first, each group in the order the backend gave. */
const byCertification = (a: CustomAnalysis, b: CustomAnalysis) =>
	Number(b.state === AnalysisState.Certified) - Number(a.state === AnalysisState.Certified);

/**
 * The certified and suggested questions of `database`, each answered by its
 * saved query in the semantic layer when picked. Renders nothing while they
 * load, when there are none, and when they cannot be read.
 */
export const StartingQuestions = ({ database, disabled, onPick }: StartingQuestionsProps) => {
	const [loaded, setLoaded] = useState<{ database: string; questions: CustomAnalysis[] }>({
		database: '',
		questions: [],
	});

	useEffect(() => {
		let cancelled = false;
		void analyses
			.suggestions(database, [AnalysisState.Certified, AnalysisState.Suggested])
			.then((res) => {
				if (cancelled) return;
				setLoaded({
					database,
					questions: res.error ? [] : [...(res.data ?? [])].sort(byCertification),
				});
			});
		return () => {
			cancelled = true;
		};
	}, [database]);

	const questions = loaded.database === database ? loaded.questions : [];
	if (questions.length === 0) return null;

	return (
		<section aria-label="Starting questions" className="mx-auto w-full max-w-3xl px-4 pb-6">
			<h2 className="mb-2 text-xs font-medium text-secondary dark:text-zinc-400">
				Questions about {database}, answered by the semantic layer
			</h2>
			<ul className="flex flex-wrap gap-2">
				{questions.map((question) => {
					const certified = question.state === AnalysisState.Certified;
					return (
						<li key={question.id}>
							<button
								type="button"
								disabled={disabled}
								onClick={() => onPick(question)}
								title={
									certified
										? 'Certified'
										: 'Suggested by the ontology, not yet certified'
								}
								className="flex max-w-xs items-center gap-1.5 rounded-xl border border-zinc-200 bg-white px-3 py-2 text-left text-sm text-heading transition-colors hover:border-accent hover:bg-accent/5 disabled:cursor-not-allowed disabled:opacity-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
							>
								{certified ? (
									<CertificationBadge
										status={CertificationStatus.Certified}
										iconOnly
										decorative
									/>
								) : (
									<Icon
										name={IconName.Lightning}
										aria-hidden
										className="h-4 w-4 shrink-0 text-amber-500"
									/>
								)}
								<span className="line-clamp-2">
									{question.structured_query?.question ?? question.name}
								</span>
							</button>
						</li>
					);
				})}
			</ul>
		</section>
	);
};

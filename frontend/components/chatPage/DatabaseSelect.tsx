// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import { datasources } from '@/api/datasources';
import { Icon, IconName } from '@/common/icons';

type DatabaseSelectProps = {
	/** A catalog database's name, or null for every database. */
	value: string | null;
	/** Stable across renders, such as a state setter: a new one reloads the list. */
	onChange: (database: string | null) => void;
};

/**
 * Which database the chat asks: its questions are scoped to it, and its
 * starting questions are shown. The only database is chosen on its own.
 */
export const DatabaseSelect = ({ value, onChange }: DatabaseSelectProps) => {
	const [names, setNames] = useState<string[]>([]);

	useEffect(() => {
		let cancelled = false;
		void datasources.getDBs().then((res) => {
			if (cancelled || res.error) return;
			const found = (res.data ?? []).map((database) => database.name).sort();
			setNames(found);
			if (found.length === 1) onChange(found[0]);
		});
		return () => {
			cancelled = true;
		};
	}, [onChange]);

	if (names.length === 0) return null;

	return (
		<label className="flex items-center gap-2 text-xs text-secondary dark:text-zinc-400">
			<Icon name={IconName.Database} className="h-4 w-4 shrink-0" />
			<span className="sr-only">Database</span>
			<select
				value={value ?? ''}
				onChange={(event) => onChange(event.target.value || null)}
				aria-label="Database"
				className="rounded-lg border border-zinc-300 bg-white px-2 py-1 text-sm text-body outline-none transition-colors focus:border-accent focus:ring-2 focus:ring-accent/30 dark:border-zinc-600 dark:bg-zinc-900 dark:text-zinc-300"
			>
				<option value="">All databases</option>
				{names.map((name) => (
					<option key={name} value={name}>
						{name}
					</option>
				))}
			</select>
		</label>
	);
};

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
import type { EntityColumnState } from '@/enums/entities';
import type { EntityColumn, ResolvedEntity, SpellingKey } from '@/types/entities';
import type { ApiPagedResponse, PageParams, ResponseWithCount, ResponseWithError } from './types';

type ColumnsResponse = ResponseWithError<ResponseWithCount<EntityColumn[]>>;
type ColumnResponse = ResponseWithError<{ data: EntityColumn }>;
type EntityResponse = ResponseWithError<{ data: ResolvedEntity }>;

const term = (termId: string) => `terms/${encodeURIComponent(termId)}`;

const column = (termId: string, columnId: string) =>
	`${term(termId)}/entity-columns/${encodeURIComponent(columnId)}`;

export const entitiesApi = {
	columns: (termId: string, states?: EntityColumnState[]): Promise<ColumnsResponse> =>
		requests.get<ResponseWithCount<EntityColumn[]>>(`${term(termId)}/entity-columns`, {
			...(states?.length ? { state: states } : {}),
		}),
	certifyColumn: (termId: string, columnId: string): Promise<ColumnResponse> =>
		requests.post<{ data: EntityColumn }>(`${column(termId, columnId)}/certify`),
	rejectColumn: (termId: string, columnId: string): Promise<ColumnResponse> =>
		requests.post<{ data: EntityColumn }>(`${column(termId, columnId)}/reject`),
	/** One page of the Term's entities, ordered by name. */
	list: (termId: string, page: PageParams): Promise<ApiPagedResponse<ResolvedEntity[]>> =>
		requests.get<ResponseWithCount<ResolvedEntity[]> & { total: number }>(
			`${term(termId)}/entities`,
			pageQuery(page),
		),
	merge: (termId: string, into: string, others: string[]): Promise<EntityResponse> =>
		requests.post<{ data: ResolvedEntity }>(`${term(termId)}/entities/merge`, {
			into,
			others,
		}),
	/** Moves one spelling into a new entity of its own. */
	split: (termId: string, entityId: string, spelling: SpellingKey): Promise<EntityResponse> =>
		requests.post<{ data: ResolvedEntity }>(
			`${term(termId)}/entities/${encodeURIComponent(entityId)}/split`,
			spelling,
		),
};

// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import axios, { AxiosError, AxiosHeaders, AxiosResponse } from 'axios';
import { ApiError, PageParams, ResponseWithError } from './types';

// Query params accepted by `requests.get`. Numbers/booleans are serialised by
// axios at request time, so callers can pass them without stringifying first.
export type QueryParams = Record<string, string | number | boolean | string[] | undefined>;

/**
 * Query params for one page. Both are left out when they say nothing — the
 * backend defaults to the head of the list and, without a `limit`, to all of
 * it — which keeps an unpaged call's URL free of noise.
 */
export const pageQuery = ({ skip, limit }: PageParams = {}): QueryParams => ({
	...(skip ? { skip } : {}),
	...(limit != null ? { limit } : {}),
});

const api = axios.create({
	// Relative, without a leading slash, so it resolves under the app proxy's
	// /hopsworks-api/pythonapp/<project>/<app>/ prefix.
	baseURL: 'api',
	headers: {
		'Content-Type': 'application/json',
	},
});

const responseBody = <DataType>({ data }: AxiosResponse<DataType>): DataType => data;

const extractServerMessage = (data: unknown): string | undefined => {
	if (data == null || typeof data !== 'object') return undefined;
	const { detail } = data as { detail?: unknown };
	return typeof detail === 'string' ? detail : undefined;
};

/** HTTP 423: a job holds the ontology's write lease, and edits wait for it. */
export const LOCKED = 423;

/** Seconds a `Retry-After` value asks for: a number of seconds, or an HTTP date. */
export const retryAfterSeconds = (value: unknown, now: number = Date.now()): number | undefined => {
	if (typeof value !== 'string' || value.trim() === '') return undefined;
	const seconds = Number(value);
	if (Number.isFinite(seconds)) return Math.max(Math.ceil(seconds), 0);
	const at = Date.parse(value);
	return Number.isNaN(at) ? undefined : Math.max(Math.ceil((at - now) / 1000), 0);
};

/** What an edit refused with 423 tells the person. */
export const lockedMessage = (retryAfter?: number): string =>
	retryAfter == null
		? 'The ontology is being updated by a job; try again shortly.'
		: `The ontology is being updated by a job; try again in ${retryAfter} s.`;

const header = (headers: unknown, name: string): unknown =>
	headers instanceof AxiosHeaders
		? headers.get(name)
		: (headers as Record<string, unknown> | undefined)?.[name];

const toApiError = (err: AxiosError, serverMessage: string | undefined): ApiError => {
	const status = err.response?.status;
	const retryAfter = retryAfterSeconds(header(err.response?.headers, 'retry-after'));
	return {
		message: status === LOCKED ? lockedMessage(retryAfter) : serverMessage || err.message,
		error: true,
		status,
		retryAfter,
	};
};

export const errorHandler = (err: AxiosError): ApiError =>
	toApiError(err, err.response != null ? extractServerMessage(err.response.data) : undefined);

const errorHandlerBlob = async (err: AxiosError): Promise<ApiError> => {
	const data = err.response?.data;
	let message: string | undefined;
	if (data instanceof Blob) {
		try {
			message = extractServerMessage(JSON.parse(await data.text()));
		} catch {
			message = undefined;
		}
	} else {
		message = extractServerMessage(data);
	}
	return toApiError(err, message);
};

const normalizeQueryParams = (params: QueryParams): QueryParams => {
	const newParams: QueryParams = {};
	Object.entries(params).forEach(([paramKey, paramValue]) => {
		if (Array.isArray(paramValue)) {
			newParams[paramKey] = paramValue.toString();
		} else {
			newParams[paramKey] = paramValue;
		}
	});
	return newParams;
};

export const requests = {
	get: <OutputType>(url: string, params: QueryParams = {}, abortController?: AbortController) => {
		return api
			.get<OutputType>(url, {
				params: normalizeQueryParams(params),
				signal: abortController?.signal,
			})
			.then(responseBody)
			.catch(errorHandler) as Promise<ResponseWithError<OutputType>>;
	},

	post: <OutputType>(url: string, data: unknown = {}, abortController?: AbortController) => {
		return api
			.post<OutputType>(url, data, {
				signal: abortController?.signal,
			})
			.then(responseBody)
			.catch(errorHandler) as Promise<ResponseWithError<OutputType>>;
	},

	put: <OutputType>(url: string, data: unknown = {}, abortController?: AbortController) => {
		return api
			.put<OutputType>(url, data, {
				signal: abortController?.signal,
			})
			.then(responseBody)
			.catch(errorHandler) as Promise<ResponseWithError<OutputType>>;
	},

	/** Like `post`, but for endpoints that respond with a file (e.g. a YAML export) rather than JSON. */
	postBlob: (url: string, data: unknown = {}, abortController?: AbortController) => {
		return api
			.post<Blob>(url, data, {
				responseType: 'blob',
				signal: abortController?.signal,
			})
			.then((res: AxiosResponse<Blob>): { blob: Blob } => ({ blob: res.data }))
			.catch(errorHandlerBlob) as Promise<ResponseWithError<{ blob: Blob }>>;
	},

	/** Like `post`, but sends `FormData` (multipart) instead of a JSON body. */
	postForm: <OutputType>(
		url: string,
		formData: FormData,
		params: QueryParams = {},
		abortController?: AbortController,
	) => {
		return api
			.post<OutputType>(url, formData, {
				params: normalizeQueryParams(params),
				// Let axios/the browser compute the multipart boundary instead of
				// using the instance's default JSON content type.
				headers: { 'Content-Type': undefined },
				signal: abortController?.signal,
			})
			.then(responseBody)
			.catch(errorHandler) as Promise<ResponseWithError<OutputType>>;
	},

	patch: <OutputType>(url: string, body: Record<string, unknown> = {}) => {
		return api.patch<OutputType>(url, body).then(responseBody).catch(errorHandler) as Promise<
			ResponseWithError<OutputType>
		>;
	},

	delete: <OutputType>(url: string, abortController?: AbortController) => {
		return api
			.delete<OutputType>(url, {
				signal: abortController?.signal,
			})
			.then(responseBody)
			.catch(errorHandler) as Promise<ResponseWithError<OutputType>>;
	},
};

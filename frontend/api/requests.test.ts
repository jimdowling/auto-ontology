// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { AxiosError, AxiosHeaders, type InternalAxiosRequestConfig } from 'axios';
import { describe, expect, it } from 'vitest';

import { errorHandler, LOCKED, lockedMessage, retryAfterSeconds } from './requests';

const refused = (status: number, data: unknown, headers: Record<string, string> = {}) => {
	const config = { headers: new AxiosHeaders() } as InternalAxiosRequestConfig;
	return new AxiosError('Request failed', 'ERR_BAD_REQUEST', config, undefined, {
		status,
		statusText: '',
		data,
		headers: new AxiosHeaders(headers),
		config,
	});
};

describe('errorHandler', () => {
	it('keeps the status and Retry-After of an edit a job locks out', () => {
		const error = errorHandler(
			refused(
				LOCKED,
				{ detail: 'held by compile#7', holder: 'compile#7' },
				{ 'Retry-After': '42' },
			),
		);
		expect(error).toEqual({
			message: 'The ontology is being updated by a job; try again in 42 s.',
			error: true,
			status: LOCKED,
			retryAfter: 42,
		});
	});

	it('shows the server detail of any other refusal, with its status', () => {
		const error = errorHandler(refused(409, { detail: 'Name taken' }));
		expect(error).toEqual({
			message: 'Name taken',
			error: true,
			status: 409,
			retryAfter: undefined,
		});
	});
});

describe('retryAfterSeconds', () => {
	it('reads seconds and HTTP dates, and nothing else', () => {
		const now = Date.parse('2026-11-30T10:00:00Z');
		expect(retryAfterSeconds('5', now)).toBe(5);
		expect(retryAfterSeconds('Mon, 30 Nov 2026 10:00:30 GMT', now)).toBe(30);
		expect(retryAfterSeconds('soon', now)).toBeUndefined();
		expect(retryAfterSeconds(undefined, now)).toBeUndefined();
	});

	it('says only "shortly" without a delay', () => {
		expect(lockedMessage()).toBe('The ontology is being updated by a job; try again shortly.');
	});
});

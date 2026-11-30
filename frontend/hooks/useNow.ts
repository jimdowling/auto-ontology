// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

/**
 * The current time in epoch milliseconds, read again every `intervalMs` while
 * `active`, so a component showing a running duration re-renders as it grows.
 * While inactive it keeps the last reading and runs no timer.
 */
export const useNow = (active: boolean, intervalMs = 1000): number => {
	const [now, setNow] = useState(() => Date.now());
	useEffect(() => {
		if (!active) return;
		const timer = setInterval(() => setNow(Date.now()), intervalMs);
		return () => clearInterval(timer);
	}, [active, intervalMs]);
	return now;
};

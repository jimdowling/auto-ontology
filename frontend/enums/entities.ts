// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Where a column's link to a Term, "its values name entities of it", stands. */
export enum EntityColumnState {
	Proposed = 'proposed',
	Certified = 'certified',
	Rejected = 'rejected',
}

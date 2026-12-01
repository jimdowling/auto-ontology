# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The write golden: a scripted mutation scenario and the oracle it is graded by.

``scenario`` is the script, ``observer`` reads the store after every step,
``normalise`` makes two runs comparable, and ``runner`` ties them together for
the recorder (``dev_tools.fixtures.capture_dal_write_golden``) and the replay
test (``auto_ontology/dal/tests/test_golden_writes.py``).
"""

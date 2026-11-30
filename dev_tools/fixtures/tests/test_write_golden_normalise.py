# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The write golden's normaliser: the rules that make it stricter than the read one.

Needs no store. Each test is one way the read golden's normaliser would have
let a wrong write compare equal.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from dev_tools.fixtures.write_golden.normalise import (
    AmbiguousBindingError,
    Binder,
    Clock,
    MaybeUnstored,
    OrderError,
    TimestampError,
    UnboundIdError,
    describe_error,
    exact,
    make_normaliser,
    ordered,
)

A = "11111111-1111-4111-8111-111111111111"
B = "22222222-2222-4222-8222-222222222222"
C = "33333333-3333-4333-8333-333333333333"
STORE_TIME = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def test_each_id_keeps_its_own_token() -> None:
    binder = Binder()
    assert binder.bind_new([("Term", "Film", A), ("Term", "Customer", B)]) == {
        A: "<Term:Film#1>",
        B: "<Term:Customer#1>",
    }
    assert binder.bind_new([("Term", "Movie", A)]) == {}
    assert binder.text(f"renamed {A}") == "renamed <Term:Film#1>"


def test_a_name_used_again_is_a_different_object() -> None:
    binder = Binder()
    binder.bind_new([("Term", "Film", A)])
    assert binder.bind_new([("Term", "Film", B)]) == {B: "<Term:Film#2>"}


def test_an_unbound_id_is_an_error_not_a_generic_token() -> None:
    binder = Binder()
    binder.bind_new([("Term", "Film", A)])
    with pytest.raises(UnboundIdError):
        binder.text(f"points at {B}")


def test_two_new_objects_of_one_name_cannot_be_told_apart() -> None:
    with pytest.raises(AmbiguousBindingError):
        Binder().bind_new([("Tag", "PII", A), ("Tag", "PII", B)])


def test_an_id_that_may_be_unstored_records_which_it_was() -> None:
    binder = Binder()
    binder.bind_new([("Sql", "select 1", A)])
    normaliser = make_normaliser(binder, Clock())
    assert normaliser.returned(
        {"kept": MaybeUnstored(A), "lost": MaybeUnstored(B)}
    ) == {
        "kept": "<Sql:select 1#1>",
        "lost": "<never stored>",
    }


def test_a_promised_order_is_kept_and_a_list_is_a_multiset() -> None:
    normaliser = make_normaliser(Binder(), Clock())
    rows = [{"name": "b"}, {"name": "a"}]
    assert normaliser.value(exact(rows), "read") == rows
    assert normaliser.value(rows, "read") == [{"name": "a"}, {"name": "b"}]
    assert normaliser.returned((2, 1)) == [2, 1]


def test_rows_out_of_their_promised_order_are_refused() -> None:
    with pytest.raises(OrderError):
        ordered([{"name": "b"}, {"name": "a"}], key=lambda row: row["name"], what="r")


def test_ties_are_checked_on_the_id_and_compared_as_a_group() -> None:
    binder = Binder()
    binder.bind_new([("Term", "x", A), ("Term", "X", B)])
    normaliser = make_normaliser(binder, Clock())

    def listed(first: str, second: str) -> list[dict[str, str]]:
        return [{"id": first, "name": "x"}, {"id": second, "name": "x"}]

    def by_name(rows: list[dict[str, str]]) -> object:
        return ordered(
            rows, key=lambda row: row["name"], tie=lambda row: row["id"], what="r"
        )

    in_order = normaliser.value(by_name(listed(A, B)), "read")
    assert [row["id"] for row in in_order] == ["<Term:X#1>", "<Term:x#1>"]
    with pytest.raises(OrderError):
        by_name(listed(B, A))


def test_a_timestamp_is_the_number_of_values_its_field_has_held() -> None:
    normaliser = make_normaliser(Binder(), Clock())
    assert normaliser.value({"modified": STORE_TIME}, "tag") == {"modified": "<ts:1>"}
    assert normaliser.value({"modified": STORE_TIME}, "tag") == {"modified": "<ts:1>"}
    later = STORE_TIME + timedelta(seconds=1)
    assert normaliser.value({"modified": later}, "tag") == {"modified": "<ts:2>"}


def test_python_time_must_be_the_current_steps() -> None:
    clock = Clock()
    normaliser = make_normaliser(Binder(), clock)
    clock.advance()
    assert normaliser.value(clock.now(), "term.modified") == "<ts:1>"
    stale = clock.now()
    clock.advance()
    with pytest.raises(TimestampError):
        normaliser.value(stale, "other.modified")


def test_store_time_may_not_go_backwards() -> None:
    normaliser = make_normaliser(Binder(), Clock())
    normaliser.value(STORE_TIME, "tag.created")
    with pytest.raises(TimestampError):
        normaliser.value(STORE_TIME - timedelta(seconds=1), "tag.created")


def test_a_timestamp_the_scenario_passed_in_is_kept() -> None:
    normaliser = make_normaliser(Binder(), Clock(), [STORE_TIME])
    assert normaliser.value(STORE_TIME, "sql.last_query_timestamp") == (
        "<at:2026-11-29T12:00:00+00:00>"
    )


def test_a_returned_timestamp_is_read_against_the_stored_one() -> None:
    binder = Binder()
    binder.bind_new([("Tag", "PII", A)])
    normaliser = make_normaliser(binder, Clock())
    normaliser.value({"created": STORE_TIME}, "graph|Tag|<Tag:PII#1>")
    assert normaliser.returned({"id": A, "created": STORE_TIME}) == {
        "id": "<Tag:PII#1>",
        "created": "<ts:1>",
    }
    with pytest.raises(TimestampError):
        normaliser.returned({"id": A, "created": STORE_TIME + timedelta(hours=1)})


def test_a_store_error_keeps_its_kind_and_loses_the_driver_text() -> None:
    from sqlalchemy.exc import IntegrityError

    driver = Exception(1062, f"Duplicate entry '{C}' for key 'tag.uq_tag_name_lower'")
    assert describe_error(IntegrityError("INSERT", {}, driver), Binder()) == {
        "type": "IntegrityError",
        "reason": "duplicate_key",
    }


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        (
            "semantic error: ConstraintValidationFailed: `term_key` uniqueness",
            "duplicate_key",
        ),
        (
            "semantic error: ConstraintValidationFailed: `zone_name` requires properties",
            "missing_value",
        ),
    ],
)
def test_a_constraint_relate_refused_is_the_same_store_error(
    message: str, reason: str
) -> None:
    import relate

    assert describe_error(relate.IntegrityError(message), Binder()) == {
        "type": "IntegrityError",
        "reason": reason,
    }


def test_an_integrity_error_a_port_raised_keeps_its_message() -> None:
    import relate

    binder = Binder()
    binder.bind_new([("Term", "Film", A)])
    assert describe_error(relate.IntegrityError(f"no Term {A!r}"), binder) == {
        "type": "IntegrityError",
        "message": "no Term '<Term:Film#1>'",
    }


def test_a_domain_error_keeps_its_message_with_ids_replaced() -> None:
    binder = Binder()
    binder.bind_new([("Term", "Film", A)])
    assert describe_error(ValueError(f"Term with id '{A}'\n not found"), binder) == {
        "type": "ValueError",
        "message": "Term with id '<Term:Film#1>' not found",
    }

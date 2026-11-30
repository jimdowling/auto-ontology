# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The normalised form of a name, and the blocks names are compared in."""

from __future__ import annotations

import pytest

from auto_ontology.entities.normalize import blocking_keys, normalise, parse


@pytest.mark.parametrize(
    ("raw", "normalised"),
    [
        ("IBM", "ibm"),
        ("I.B.M.", "ibm"),
        ("I. B. M.", "ibm"),
        ("IBM Corporation", "ibm"),
        ("International Business Machines Corp.", "international business machines"),
        ("TAILSPIN TOYS INC", "tailspin toys"),
        ("Tailspin Toys (Head Office)", "tailspin toys head office"),
        ("Tailspin Toys Inc. (Austin 11)", "tailspin toys austin 11"),
        ("Northwind Gifts (Houston 18) Co.", "northwind gifts houston 18"),
        ("Contoso, Ltd.", "contoso"),
        ("Foo Co. Ltd", "foo"),
        ("The Home Depot, Inc.", "home depot"),
        ("McDonald’s", "mcdonalds"),
        ("Widget X-100", "widget x 100"),
        ("Chai Tea 500g", "chai tea 500 g"),
        ("Société Générale S.A.", "société générale"),
        ("ΣΟΦΙΑ", "σοφια"),
        ("  St. Louis   Cardinals ", "st louis cardinals"),
        # One word is kept, legal form or not.
        ("Corp", "corp"),
        ("(none)", "none"),
        ("---", ""),
    ],
)
def test_normalise(raw: str, normalised: str) -> None:
    assert normalise(raw) == normalised


def test_the_spelling_is_kept_beside_its_forms() -> None:
    name = parse("I.B.M. Corp.")
    assert (name.raw, name.normalised, name.full_words) == (
        "I.B.M. Corp.",
        "ibm",
        ("ibm", "corp"),
    )


def test_an_acronym_is_written_in_capitals_or_with_dots() -> None:
    assert parse("IBM").capitals and parse("I.B.M.").capitals
    assert parse("IBM Corporation").capitals
    assert not parse("ibm").capitals
    assert not parse("Gap Inc").capitals


def test_a_qualifier_never_goes_into_an_acronym() -> None:
    name = parse("International Business Machines (Head Office)")
    assert name.qualifier == ("head", "office")
    assert "ibm" in name.acronyms
    assert "initials:ibm" in blocking_keys(name)


def test_an_acronym_and_the_name_it_abbreviates_share_a_block() -> None:
    long = blocking_keys(parse("International Business Machines Corp."))
    assert "initials:ibm" in long
    assert blocking_keys(parse("IBM")) & long
    assert blocking_keys(parse("Intl Business Machines")) & long


def test_a_typo_after_the_prefix_and_an_accent_share_a_block() -> None:
    assert blocking_keys(parse("Fabrikam Inc")) & blocking_keys(parse("Fabricam"))
    assert blocking_keys(parse("Société Générale")) & blocking_keys(
        parse("Societe Generale")
    )


def test_a_name_with_no_word_has_no_block() -> None:
    assert blocking_keys(parse("...")) == set()

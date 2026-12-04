"""Brief titles are published in one style, and actions don't treat other makers' recalls as remedies."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.agents import graph, investigator  # noqa: E402
from vroomcheck.agents.graph import tidy_title  # noqa: E402


@pytest.mark.parametrize("raw, tidy", [
    ("WRANGLER 4XE POWERTRAIN ISSUE", "Wrangler 4xe Powertrain Issue"),
    ("VW ID.4 UNINTENDED ACCELERATION OF THE VEHICLE", "VW ID.4 Unintended Acceleration of the Vehicle"),
    ("FORD F-250 SD ENGINE-COMPARTMENT FIRES.", "Ford F-250 SD Engine-Compartment Fires"),
    ("HONDA CR-V AEB FALSE ACTIVATION", "Honda CR-V AEB False Activation"),
])
def test_all_capital_titles_become_title_case(raw, tidy):
    assert tidy_title(raw) == tidy


@pytest.mark.parametrize("title", ["Unexpected Acceleration in VW ID.4", "Acura MDX Loss of All-Wheel Drive",
                                   "Tacoma Interior Door Handle Failure Can Block Driver Exit"])
def test_normal_titles_are_left_alone(title):
    assert tidy_title(title) == title


def test_spacing_and_full_stop_and_empty():
    assert tidy_title("  Toyota  Tacoma door handle failure. ") == "Toyota Tacoma door handle failure"
    assert tidy_title(None) is None and tidy_title("") == ""


def test_writers_say_other_makers_recalls_are_precedents_not_remedies():
    for prompt in (graph.DRAFT_SYSTEM, investigator.WRITE_SYSTEM):     # quick brief and Investigator writers
        assert "precedent, never a remedy" in prompt
        assert "suspend sales" in prompt
    assert "on this vehicle" in graph.SAFE_ACTION


def test_writers_name_the_failure_not_the_nhtsa_label():
    for prompt in (graph.DRAFT_SYSTEM, investigator.WRITE_SYSTEM):
        assert "filed under" in prompt
        assert "not the NHTSA component label" in prompt

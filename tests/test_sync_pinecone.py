"""Pinecone sync: listing the IDs already in the index, with the old and the new client's page format.
No Pinecone or Snowflake needed."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sync_pinecone import existing_ids  # noqa: E402


class _ListItem:            # what pinecone >= 10 yields: objects with an .id
    def __init__(self, id_):
        self.id = id_


class _Index:
    def __init__(self, pages):
        self.pages = pages

    def list(self, namespace):
        yield from self.pages


def test_lists_ids_from_list_item_pages():
    # the 4 Dec Airflow run failed here with "unhashable type: 'ListItem'"
    index = _Index([[_ListItem("10V001000"), _ListItem("10V002000")], [_ListItem("24V031000")]])
    assert existing_ids(index, "recalls", 0, 3) == {"10V001000", "10V002000", "24V031000"}


def test_lists_ids_from_plain_string_pages():
    index = _Index([["111", "222"], ["333"]])
    assert existing_ids(index, "complaints", 0, 3) == {"111", "222", "333"}


def test_empty_index_lists_nothing():
    assert existing_ids(_Index([["never read"]]), "recalls", 0, 0) == set()

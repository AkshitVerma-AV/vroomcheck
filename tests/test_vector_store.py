"""Vector store: Pinecone filters are translated correctly and a Pinecone failure falls back to
Snowflake. No Pinecone or Snowflake account needed."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck.services import vector_store as vs  # noqa: E402


def test_complaint_filter_uses_exact_make_and_model():
    f = vs.PineconeVectorStore._filter("complaints", {"make": "ford", "model": "Explorer"})
    assert f == {"make": {"$eq": "FORD"}, "model": {"$eq": "EXPLORER"}}


def test_recall_filter_matches_any_listed_make():
    assert vs.PineconeVectorStore._filter("recalls", {"make": "gmc"}) == {"makes": {"$in": ["GMC"]}}


def test_empty_filters_become_none():
    assert vs.PineconeVectorStore._filter("complaints", {"make": None, "model": ""}) is None


def test_pinecone_error_falls_back_to_snowflake(monkeypatch):
    class Broken:
        name = "pinecone"

        def search(self, *a, **k):
            raise ConnectionError("pinecone down")

    class FakeSnowflake:
        name = "snowflake"

        def search(self, namespace, vector, k=10, filter=None):
            return [("11740765", 0.9)]

    monkeypatch.setattr(vs, "get_store", lambda: Broken())
    monkeypatch.setattr(vs, "SnowflakeVectorStore", FakeSnowflake)
    assert vs.search("complaints", np.zeros(384, dtype=np.float32), k=1) == [("11740765", 0.9)]

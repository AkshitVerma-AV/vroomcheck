"""Vector search behind one interface: Pinecone (default when a key is set) or Snowflake.

    search(namespace, vector, k, filter) -> [(id, score), ...]   best match first

Namespaces
    complaints  one vector per complaint (id = ODINO), metadata: make, model, model_year,
                component, received_month, cluster_id
    recalls     one vector per passenger-vehicle recall (id = CAMPNO), metadata: makes (list),
                component, recall_year

Filters use a small common form, {"make": "FORD", "model": "EXPLORER"}, which each backend
translates (Pinecone metadata filter / SQL WHERE). Scores are cosine similarity in both, so results
are comparable; Snowflake is exact, Pinecone is an approximate index that matches it almost always.

Snowflake keeps the vectors as the system of record; scripts/sync_pinecone.py copies them across.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np

from vroomcheck import config

log = logging.getLogger(__name__)
NAMESPACES = ("complaints", "recalls")


class SnowflakeVectorStore:
    name = "snowflake"

    def search(self, namespace: str, vector: np.ndarray, k: int = 10, filter: dict | None = None
               ) -> list[tuple[str, float]]:
        from vroomcheck.db import shared_connection

        f = {k_: v for k_, v in (filter or {}).items() if v}
        lit = "[" + ",".join(f"{x:.6f}" for x in vector) + f"]::vector(float, {config.EMBED_DIM})"
        where, params = ["1=1"], []
        if namespace == "complaints":
            if f.get("make"):
                where.append("c.make = ?"); params.append(f["make"].upper())
            if f.get("model"):
                where.append("c.model = ?"); params.append(f["model"].upper())
            if f.get("model_year"):
                where.append("c.model_year = ?"); params.append(int(f["model_year"]))
            sql = f"""select e.odino, vector_cosine_similarity(e.embedding, {lit}) as s
                      from ml.complaint_embeddings e join marts.fct_complaints c using (odino)
                      where {' and '.join(where)} order by s desc limit {int(k)}"""
        elif namespace == "recalls":
            if f.get("make"):
                where.append("r.makes ilike '%' || ? || '%'"); params.append(f["make"].upper())
            sql = f"""select e.campno, vector_cosine_similarity(e.embedding, {lit}) as s
                      from ml.recall_embeddings e join marts.fct_recalls r using (campno)
                      where r.campno in (select campno from marts.bridge_recall_vehicle)
                        and {' and '.join(where)} order by s desc limit {int(k)}"""
        else:
            raise ValueError(f"unknown namespace {namespace}")
        return [(str(i), float(s)) for i, s in shared_connection().execute(sql, params).fetchall()]


class PineconeVectorStore:
    name = "pinecone"

    def __init__(self):
        from pinecone.grpc import PineconeGRPC

        self.index = PineconeGRPC(api_key=config.PINECONE_API_KEY).Index(config.PINECONE_INDEX)

    @staticmethod
    def _filter(namespace: str, f: dict | None) -> dict | None:
        f = {k: v for k, v in (f or {}).items() if v}
        out = {}
        if namespace == "complaints":
            if f.get("make"):
                out["make"] = {"$eq": f["make"].upper()}
            if f.get("model"):
                out["model"] = {"$eq": f["model"].upper()}
            if f.get("model_year"):
                out["model_year"] = {"$eq": int(f["model_year"])}
        elif namespace == "recalls" and f.get("make"):
            out["makes"] = {"$in": [f["make"].upper()]}
        return out or None

    def search(self, namespace: str, vector: np.ndarray, k: int = 10, filter: dict | None = None
               ) -> list[tuple[str, float]]:
        res = self.index.query(namespace=namespace, vector=[float(x) for x in vector], top_k=int(k),
                               filter=self._filter(namespace, filter),
                               include_values=False, include_metadata=False)
        return [(m.id, float(m.score)) for m in res.matches]


@lru_cache(maxsize=1)
def get_store():
    """The configured store; falls back to Snowflake if Pinecone is selected but unavailable."""
    if config.VECTOR_STORE == "pinecone" and config.PINECONE_API_KEY:
        try:
            return PineconeVectorStore()
        except Exception as e:
            log.warning("Pinecone unavailable (%s); using Snowflake vector search", e)
    return SnowflakeVectorStore()


def search(namespace: str, vector: np.ndarray, k: int = 10, filter: dict | None = None
           ) -> list[tuple[str, float]]:
    """Search the configured store; if Pinecone errors at query time, answer from Snowflake instead."""
    store = get_store()
    try:
        return store.search(namespace, vector, k, filter)
    except Exception as e:
        if store.name == "snowflake":
            raise
        log.warning("Pinecone query failed (%s); falling back to Snowflake", e)
        return SnowflakeVectorStore().search(namespace, vector, k, filter)

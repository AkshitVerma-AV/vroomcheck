"""Copy the embeddings from Snowflake (system of record) into the Pinecone index.

    python scripts/sync_pinecone.py            # create the index if needed, upload what is missing
    python scripts/sync_pinecone.py --check    # only compare counts, upload nothing

Namespaces: `complaints` (every embedded in-scope complaint) and `recalls` (passenger-vehicle
recalls). Uploads are incremental: IDs already in Pinecone are skipped, so re-running is safe and
cheap. Vectors go over gRPC as binary floats, which keeps write units low on the free plan.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vroomcheck import config  # noqa: E402
from vroomcheck.db import connect_snowflake  # noqa: E402

log = logging.getLogger("sync_pinecone")
BATCH = 400          # vectors per upsert request (~0.7 MB over gRPC)

SOURCES = {
    "recalls": """
        select e.campno as id, e.embedding::array as v, r.makes, r.component_tops as component,
               year(r.recall_date) as recall_year
        from ml.recall_embeddings e
        join marts.fct_recalls r using (campno)
        where r.campno in (select campno from marts.bridge_recall_vehicle)""",
    "complaints": """
        select e.odino as id, e.embedding::array as v, c.make, c.model, c.model_year,
               c.primary_component as component, to_char(c.received_month, 'YYYY-MM') as received_month,
               m.cluster_id
        from ml.complaint_embeddings e
        join marts.fct_complaints c using (odino)
        left join ml.cluster_members m using (odino)""",
}


def _metadata(ns: str, row: dict) -> dict:
    if ns == "complaints":
        md = {"make": row["MAKE"], "model": row["MODEL"], "model_year": int(row["MODEL_YEAR"]),
              "component": row["COMPONENT"], "received_month": row["RECEIVED_MONTH"],
              "cluster_id": row["CLUSTER_ID"]}
    else:
        md = {"makes": [m.strip().upper() for m in str(row["MAKES"] or "").split(",") if m.strip()],
              "component": row["COMPONENT"], "recall_year": int(row["RECALL_YEAR"])}
    return {k: v for k, v in md.items() if v not in (None, "", [])}      # Pinecone rejects nulls


def ensure_index(pc) -> None:
    from pinecone import ServerlessSpec

    if config.PINECONE_INDEX in [i.name for i in pc.list_indexes()]:
        return
    log.info("creating index %s (%s dims, cosine, %s/%s)", config.PINECONE_INDEX, config.EMBED_DIM,
             config.PINECONE_CLOUD, config.PINECONE_REGION)
    pc.create_index(name=config.PINECONE_INDEX, dimension=config.EMBED_DIM, metric="cosine",
                    spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION))
    while not pc.describe_index(config.PINECONE_INDEX).status["ready"]:
        time.sleep(2)


def existing_ids(rest_index, ns: str, expected: int, have: int) -> set[str]:
    if have == 0:
        return set()
    log.info("%s: listing %s IDs already in Pinecone", ns, f"{have:,}")
    ids: set[str] = set()
    for page in rest_index.list(namespace=ns):
        # pinecone >= 10 yields pages of ListItem objects (with .id); older clients yielded plain ID strings
        ids.update(str(getattr(item, "id", item)) for item in page)
    return ids


def sync(check_only: bool = False) -> dict:
    from pinecone import Pinecone
    from pinecone.grpc import PineconeGRPC

    if not config.PINECONE_API_KEY:
        raise SystemExit("PINECONE_API_KEY is not set in .env")
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if not check_only:
        ensure_index(pc)
    rest = pc.Index(config.PINECONE_INDEX)
    grpc = PineconeGRPC(api_key=config.PINECONE_API_KEY).Index(config.PINECONE_INDEX)
    stats = rest.describe_index_stats()
    in_pinecone = {ns: (stats.namespaces.get(ns).vector_count if ns in stats.namespaces else 0) for ns in SOURCES}

    sf = connect_snowflake()
    report = {}
    for ns, sql in SOURCES.items():
        total = sf.execute(f"select count(*) from ({sql})").fetchone()[0]
        report[ns] = {"snowflake": total, "pinecone_before": in_pinecone[ns]}
        log.info("%s: %s in Snowflake, %s in Pinecone", ns, f"{total:,}", f"{in_pinecone[ns]:,}")
        if check_only or in_pinecone[ns] >= total:
            continue
        skip = existing_ids(rest, ns, total, in_pinecone[ns])
        cur = sf._raw.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        sent, t0 = 0, time.time()
        while True:
            rows = cur.fetchmany(5000)
            if not rows:
                break
            batch = []
            for r in rows:
                row = dict(zip(cols, r))
                rid = str(row["ID"])
                if rid in skip:
                    continue
                v = row["V"]
                batch.append((rid, json.loads(v) if isinstance(v, str) else list(v), _metadata(ns, row)))
            for i in range(0, len(batch), BATCH):
                grpc.upsert(vectors=batch[i:i + BATCH], namespace=ns)
            sent += len(batch)
            log.info("%s: uploaded %s (%.0f/s)", ns, f"{sent:,}", sent / max(time.time() - t0, 1e-6))
        report[ns]["uploaded"] = sent
    after = rest.describe_index_stats()
    for ns in SOURCES:
        report[ns]["pinecone_after"] = after.namespaces.get(ns).vector_count if ns in after.namespaces else 0
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare counts only, upload nothing")
    print(json.dumps(sync(check_only=ap.parse_args().check), indent=2))

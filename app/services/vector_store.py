import uuid
from datetime import date, datetime, time, timezone

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.schemas import MemoryIn, SearchIn, SearchHit

client = QdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
    timeout=30
)
C = settings.collection_name


def point_id(memory_id: str) -> str:
    # Qdrant needs a UUID or number as id; this turns any memory_id into a fixed UUID
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"memory:{memory_id}"))


def to_ts(d: date) -> int:
    return int(datetime.combine(d, time.min, tzinfo=timezone.utc).timestamp())


def ensure_collection(dim: int) -> None:
    if client.collection_exists(C):
        return
    client.create_collection(
        C, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
    )
    client.create_payload_index(C, "owner_id", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(C, "collection_ids", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(C, "memory_ts", models.PayloadSchemaType.INTEGER)


def upsert(m: MemoryIn, vector: list[float]) -> None:
    client.upsert(C, points=[models.PointStruct(
        id=point_id(m.memory_id),
        vector=vector,
        payload={
            "memory_id": m.memory_id,
            "owner_id": m.owner_id,
            "collection_ids": m.collection_ids,
            "memory_ts": to_ts(m.memory_date),
            "embedding_version": settings.embedding_version,
        },
    )])


def delete(memory_id: str) -> None:
    client.delete(C, points_selector=models.PointIdsList(points=[point_id(memory_id)]))


def search(vector: list[float], req: SearchIn) -> list[SearchHit]:
    # PRIVACY: only memories the user owns OR that are in a collection they can access
    access = [models.FieldCondition(key="owner_id", match=models.MatchValue(value=req.user_id))]
    if req.accessible_collection_ids:
        access.append(models.FieldCondition(
            key="collection_ids", match=models.MatchAny(any=req.accessible_collection_ids)))
    must = [models.Filter(should=access)]

    if req.date_from or req.date_to:
        must.append(models.FieldCondition(key="memory_ts", range=models.Range(
            gte=to_ts(req.date_from) if req.date_from else None,
            lte=to_ts(req.date_to) if req.date_to else None,
        )))

    res = client.query_points(
        C, query=vector, query_filter=models.Filter(must=must),
        limit=req.limit, with_payload=["memory_id"],
    )
    return [SearchHit(memory_id=p.payload["memory_id"], score=p.score) for p in res.points]
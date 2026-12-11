from functools import lru_cache
from sentence_transformers import SentenceTransformer
from app.core.config import settings


@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(settings.embedding_model)


def dim() -> int:
    return get_model().get_embedding_dimension()


def embed_passage(text: str) -> list[float]:
    return get_model().encode(f"passage: {text}", normalize_embeddings=True).tolist()


def embed_query(text: str) -> list[float]:
    return get_model().encode(f"query: {text}", normalize_embeddings=True).tolist()
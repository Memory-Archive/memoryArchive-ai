from datetime import date
from pydantic import BaseModel, Field


class MemoryIn(BaseModel):
    """What Express sends when a memory is created or edited."""
    memory_id: str
    owner_id: str
    collection_ids: list[str] = []
    title: str = Field(max_length=200)
    description: str | None = Field(None, max_length=10000)
    place_name: str | None = None
    memory_date: date
    tags: list[str] = []


class SearchIn(BaseModel):
    """What Express sends when a user searches."""
    user_id: str
    query: str = Field(min_length=1, max_length=500)
    accessible_collection_ids: list[str] = []
    date_from: date | None = None
    date_to: date | None = None
    limit: int = Field(10, ge=1, le=50)


class SearchHit(BaseModel):
    memory_id: str
    score: float


class SearchOut(BaseModel):
    results: list[SearchHit]
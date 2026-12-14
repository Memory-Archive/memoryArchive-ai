from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


# ---------- place recommendations (contract: docs/recommendations/CONTRACT.md) ----------

class SavedPlace(BaseModel):
    """One of the caller's saved places."""
    model_config = ConfigDict(extra="ignore")

    placeId: int = Field(..., ge=1)
    status: Literal["visited", "want_to_visit"] = "visited"
    # Only for places users added themselves (not in the AI places catalog):
    name: str | None = Field(None, max_length=200)
    category: str | None = Field(None, max_length=50)
    city: str | None = Field(None, max_length=100)
    description: str | None = Field(None, max_length=1000)

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v):
        if v is None:
            return "visited"
        s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
        return {"wanttovisit": "want_to_visit"}.get(s, s)


class PlaceRating(BaseModel):
    placeId: int = Field(..., ge=1)
    rating: int = Field(..., ge=1, le=5)


class RecommendIn(BaseModel):
    """What Express sends for GET /ai/places/recommendations."""
    model_config = ConfigDict(extra="forbid")

    savedPlaces: list[SavedPlace] = Field(default_factory=list, max_length=1000)
    ratings: list[PlaceRating] = Field(default_factory=list, max_length=1000)
    limit: int = Field(10, ge=1, le=50)

    @model_validator(mode="after")
    def _no_duplicate_ratings(self):
        ids = [r.placeId for r in self.ratings]
        if len(ids) != len(set(ids)):
            raise ValueError("ratings: each placeId may appear only once")
        return self


class Recommendation(BaseModel):
    placeId: int
    score: float
    reason: str

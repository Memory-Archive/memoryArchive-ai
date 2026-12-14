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

def _id_to_str(v):
    # Place ids are strings: catalog places use their catalog id ("12", stored by the backend in
    # places.provider_place_id); places users added use the backend's UUID. Plain ints still work.
    return str(v) if isinstance(v, int) and not isinstance(v, bool) else v


class SavedPlace(BaseModel):
    """One of the caller's saved places."""
    model_config = ConfigDict(extra="ignore")

    placeId: str = Field(..., min_length=1, max_length=64)
    status: Literal["visited", "want_to_visit"] = "visited"
    # Only for places users added themselves (not in the AI places catalog):
    name: str | None = Field(None, max_length=200)
    category: str | None = Field(None, max_length=50)
    city: str | None = Field(None, max_length=100)
    description: str | None = Field(None, max_length=1000)

    @field_validator("placeId", mode="before")
    @classmethod
    def _place_id(cls, v):
        return _id_to_str(v)

    @field_validator("status", mode="before")
    @classmethod
    def _status(cls, v):
        if v is None:
            return "visited"
        s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
        return {"wanttovisit": "want_to_visit"}.get(s, s)


class PlaceRating(BaseModel):
    placeId: str = Field(..., min_length=1, max_length=64)
    rating: int = Field(..., ge=1, le=5)

    @field_validator("placeId", mode="before")
    @classmethod
    def _place_id(cls, v):
        return _id_to_str(v)


class RecommendIn(BaseModel):
    """What Express sends for GET /ai/places/recommendations."""
    model_config = ConfigDict(extra="forbid")

    savedPlaces: list[SavedPlace] = Field(default_factory=list, max_length=1000)
    ratings: list[PlaceRating] = Field(default_factory=list, max_length=1000)
    limit: int = Field(10, ge=1, le=50)
    # Optional user location. With it every result has distanceKm; with radiusKm too,
    # farther places are left out.
    lat: float | None = Field(None, ge=-90, le=90)
    lng: float | None = Field(None, ge=-180, le=180)
    radiusKm: float | None = Field(None, gt=0, le=2000)

    @model_validator(mode="after")
    def _check(self):
        ids = [r.placeId for r in self.ratings]
        if len(ids) != len(set(ids)):
            raise ValueError("ratings: each placeId may appear only once")
        if (self.lat is None) != (self.lng is None):
            raise ValueError("lat and lng must be sent together")
        if self.radiusKm is not None and self.lat is None:
            raise ValueError("radiusKm needs lat and lng")
        return self


class Recommendation(BaseModel):
    placeId: str
    score: float
    reason: str
    distanceKm: float | None = None   # only when lat/lng were sent

# Recommendation endpoint contract (DAW-95 part 1)

Backend (DAW-101) ⇄ AI service. Internal only: the app never calls this.

| | |
|---|---|
| URL | `POST {AI_SERVICE_URL}/ai/places/recommend` (local: `http://127.0.0.1:8000/ai/places/recommend`) |
| Auth | Header `X-Internal-Key: <INTERNAL_API_KEY>`, the same key as memory search |
| Timeout (backend side) | 5 s → backend answers 503 "AI is not available right now" |
| Typical latency | < 50 ms (places embedded once at startup) |
| Health | `GET /health` → `{ "status": "ok", "recommender": { "embedder": "tfidf", "places": 362 } }` |

## Request

```json
{
  "savedPlaces": [
    { "placeId": 12, "status": "visited" },
    { "placeId": 40, "status": "want_to_visit" },
    { "placeId": 9001, "status": "visited",
      "name": "Grandma's house", "category": "beach", "city": "Alexandria - Agami",
      "description": "Quiet sandy beach" }
  ],
  "ratings": [ { "placeId": 77, "rating": 1 } ],
  "limit": 10
}
```

| Field | Type | Rules |
|---|---|---|
| `savedPlaces` | array, optional | max 1000. Only the caller's own saved places |
| `savedPlaces[].placeId` | int ≥ 1 | the `places.id` |
| `savedPlaces[].status` | `visited` \| `want_to_visit` | default `visited`; `Want to visit` / `wantToVisit` also accepted |
| `savedPlaces[].name/category/city/description` | string, optional | send these only for places users added themselves (not imported from the AI places file), so the model can still learn from them |
| `ratings` | array, optional | max 1000, one per placeId. The caller's rows of `recommendation_feedback` |
| `ratings[].rating` | int 1–5 | 1–2 = dislike (similar places drop), 4–5 = like |
| `limit` | int 1–50 | default 10 |

## Response `200`

```json
[ { "placeId": 33, "score": 0.4123, "reason": "Because you visited Dahab Lagoon" } ]
```

Sorted best first. Never contains saved or already-rated places. A user with nothing saved gets the
most popular places (`reason`: "Popular with visitors in …"). The backend turns `placeId`s into full
place objects and adds `reason`.

## Errors

| Code | When | Body |
|---|---|---|
| 401 | `X-Internal-Key` missing or wrong (checked before the body) | `{ "detail": "Unauthorized" }` |
| 422 | bad input | `{ "error": "Invalid request", "message": "limit: Input should be less than or equal to 50", "details": [ { "field": "limit", "message": "…" } ] }` |

## Place ids

Import `app/data/places.csv` keeping its `id` column as `places.id` (DAW-101 part 1), so ids match on
both sides (on PostgreSQL, then move the id sequence past the last id). If the DB must generate its own ids,
re-export `places.json` from the DB (same columns) and point `PLACES_PATH` at it.

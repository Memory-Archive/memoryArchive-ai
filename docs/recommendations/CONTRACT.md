# Recommendation endpoint contract 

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
    { "placeId": "12", "status": "visited" },
    { "placeId": "40", "status": "want_to_visit" },
    { "placeId": "3f2a9c1e-5b7d-4e8a-9c21-7d4e5f6a8b90", "status": "visited",
      "name": "Grandma's house", "category": "beach", "city": "Alexandria - Agami",
      "description": "Quiet sandy beach" }
  ],
  "ratings": [ { "placeId": "77", "rating": 1 } ],
  "limit": 10,
  "lat": 30.0444,
  "lng": 31.2357,
  "radiusKm": 10
}
```

| Field | Type | Rules |
|---|---|---|
| `savedPlaces` | array, optional | max 1000. Only the caller's own saved places |
| `savedPlaces[].placeId` | string, 1–64 chars | catalog place: its `provider_place_id` (e.g. `"12"`); place the user added: its `places.id` (UUID). Plain numbers are also accepted |
| `savedPlaces[].status` | `visited` \| `want_to_visit` | default `visited`; `Want to visit` / `wantToVisit` also accepted |
| `savedPlaces[].name/category/city/description` | string, optional | send these only for places users added themselves (not imported from the AI places file), so the model can still learn from them. Arabic is fine: common Arabic category and city words are understood |
| `ratings` | array, optional | max 1000, one per placeId. The caller's rows of `recommendation_feedback` |
| `ratings[].placeId` | string | same id rule as `savedPlaces[].placeId` (`recommendation_feedback.provider_place_id` can be sent as is) |
| `ratings[].rating` | int 1–5 | 1–2 = dislike (similar places drop), 4–5 = like |
| `limit` | int 1–50 | default 10 |
| `lat`, `lng` | number, optional | the user's location; send both or neither. Adds `distanceKm` to every result |
| `radiusKm` | number > 0, optional | needs `lat`/`lng`. Places farther than this are never suggested (popular fallback too). The result can then be shorter than `limit`, or empty |

## Response `200`

```json
[ { "placeId": "33", "score": 0.4123, "reason": "Because you visited Dahab Lagoon", "distanceKm": 4.2 } ]
```

Sorted best first. Never contains saved or already-rated places. A user with nothing saved gets the
most popular places (`reason`: "Popular with visitors in …"). `placeId` is always a catalog id
(string). `distanceKm` appears only when `lat`/`lng` were sent. The backend turns each `placeId` into
the full place (`WHERE provider = 'curated' AND provider_place_id = :placeId`) and adds `reason`.

## Errors

| Code | When | Body |
|---|---|---|
| 401 | `X-Internal-Key` missing or wrong (checked before the body) | `{ "detail": "Unauthorized" }` |
| 422 | bad input | `{ "error": "Invalid request", "message": "limit: Input should be less than or equal to 50", "details": [ { "field": "limit", "message": "…" } ] }` |

## Place ids

The backend's `places.id` is a UUID, so catalog ids live in `provider_place_id`:

1. Import `app/data/places.csv` into `places` with `provider = 'curated'` and
   `provider_place_id = <csv id>` (as text, e.g. `'12'`). The DB generates its own UUID `id`.
   The unique key on (`provider`, `provider_place_id`) stops duplicate imports.
2. Sending: for a catalog place send its `provider_place_id`; for a place the user added, send
   its UUID plus `name`/`category`/`city`/`description`.
3. Receiving: look each `placeId` up by (`provider = 'curated'`, `provider_place_id`).
4. Ratings: `recommendation_feedback.provider_place_id` already holds the catalog id, so send it as is.

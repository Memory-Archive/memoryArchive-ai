# Place recommendations (DAW-99 + DAW-129)

The second feature of the AI service, next to semantic memory search. It ranks places from
our catalog for a user, from what they saved and rated, with a one-line reason
("Because you visited Dahab Lagoon"). The backend calls it; the app never does.

| | |
|---|---|
| Endpoint | `POST /ai/places/recommend` (same service, port and `X-Internal-Key` as memory search). Contract: [CONTRACT.md](CONTRACT.md) |
| Model | [app/services/recommender.py](../../app/services/recommender.py) |
| Catalog | [app/data/places.json](../../app/data/places.json) and `places.csv` (362 places, for the DB import in DAW-101) |
| Tests | `tests/test_recommender.py` (model + dataset), `tests/test_places_api.py` (endpoint). Neither needs Qdrant |
| Evaluation | `scripts/evaluate_recommender.py` → [eval_comparison.md](eval_comparison.md) + `eval_results_<embedder>.md` |
| Dataset source | `scripts/places/build_places.py` + `places_cairo_alex.py` |

## Run

The places catalog is embedded once at startup, together with the memory-search model.

```bash
uvicorn app.main:app --port 8000
curl http://127.0.0.1:8000/health      # -> {"status":"ok","recommender":{"embedder":"tfidf","places":362}}
```

| Env var (`.env`) | Default | Meaning |
|---|---|---|
| `RECOMMENDER_EMBEDDER` | `tfidf` | `tfidf`, `e5` (the service's multilingual-e5-small), `msbert` (paraphrase-multilingual-MiniLM-L12-v2) or `sbert` (all-MiniLM-L6-v2). Keep `tfidf`: it scored best |
| `PLACES_PATH` | `app/data/places.json` | catalog file (e.g. a re-export from the DB) |

## How it scores

1. Each place is embedded from `category. category. city. name. description`.
2. User profile = weighted average of the places they liked: visited 1.0, want-to-visit 0.5,
   a rated suggestion they didn't save 0.75; rating 5 ×2, 4 ×1.5. Places rated 1–2 are left out.
3. Score = cosine(profile, place) + 0.15 × similarity to the closest 4–5★ place
   − 0.35 × similarity to the closest 1–2★ place.
4. Saved and already-rated places are never suggested. A user with nothing usable gets the
   most popular places ("Popular with visitors in Cairo").
5. The reason names the liked place most similar to the suggestion.

## Evaluation (AI-C5)

20 hand-built test users. One saved place is hidden; does it come back in the top 5?
Also checked with every saved place hidden in turn (120 trials, the more reliable number).

| Method | Hit rate@5 (main, 20) | Hit rate@5 (all, 120) | Precision@5 (all) |
|---|---|---|---|
| **TF-IDF** | **0.45** | **0.55** | **0.110** |
| multilingual-e5-small | 0.35 | 0.51 | 0.102 |
| Multilingual SBERT (paraphrase-multilingual-MiniLM-L12-v2) | 0.30 | 0.42 | 0.085 |
| Sentence-BERT (all-MiniLM-L6-v2) | 0.25 | 0.40 | 0.080 |
| Most popular (baseline) | 0.00 | 0.03 | 0.005 |

- **TF-IDF wins.** Place texts are short and full of exact words: areas ("Zamalek", "Downtown"),
  brands and dishes. TF-IDF matches them directly. It also needs no model download and loads in ~1 s.
- **e5 is a close second** on the 120 trials (61 vs 66 hits) and clearly beats MiniLM. It matches
  by meaning: it found KidZania, Izakaya and Siwa Salt Lakes, which TF-IDF missed, but it misses
  name/area matches like Cafe Riche, Kadoura and Brazilian Coffee Stores.
- **Multilingual SBERT** is only slightly better than English MiniLM (51 vs 48 hits) and well
  behind e5. The catalog is all English, so being multilingual gives no advantage here. If Arabic
  places or user-added Arabic text appear, e5 is the multilingual model to keep.
- **Limits.** The test users were written by the team, mostly as "area + theme", which favours exact
  word matching. The popularity scores are hand-assigned. 20 users is small.
- **Next step.** Since TF-IDF and e5 get different users right, a mix of both scores
  (e.g. 0.5 × TF-IDF + 0.5 × e5) is worth trying.

Re-run: `python scripts/evaluate_recommender.py` (all four) or `--embedder e5`.

## Dataset notes (for the DB import, DAW-101)

- Columns: `id, name, lat, lng, city, category, description, popularity, coord_precision`.
  The first 7 match the `places` table; `popularity` (1–5) is only used for users with nothing saved.
- Import keeping `id` so ids match on both sides. On PostgreSQL, **then move the id sequence past
  the last id** (`SELECT setval('places_id_seq', (SELECT max(id) FROM places));`), or the next place a
  user adds will clash with a catalog id. MySQL's AUTO_INCREMENT moves past inserted ids by itself.
- `coord_precision = area` (restaurants, cafes, desserts, malls): the pin is on the right
  street/district, not the exact door. Spot-check pins shown in the demo.
- To change the catalog: edit `scripts/places/*.py`, run `python scripts/places/build_places.py`.

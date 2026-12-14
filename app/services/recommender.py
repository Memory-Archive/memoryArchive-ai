"""Place recommendations (DAW-99 part A, served by POST /ai/places/recommend).

    Recommender(places, embedder="tfidf").recommend(saved_places, ratings=None, limit=10)
        -> [ {"placeId": int, "score": float, "reason": str}, ... ]

saved_places: the user's saved places. Each item is either
    - a place id (int)                              -> treated as "visited"
    - {"placeId": 12, "status": "visited"}          status: "visited" | "want_to_visit"
    - a place the user added themselves (its id is not in the catalog):
      {"placeId": 9001, "status": "visited", "name": "...", "category": "cafe",
       "city": "Cairo - Zamalek", "description": "..."}
      -> embedded on the fly from its text so it still shapes the profile.
ratings: optional 1-5 ratings, {placeId: rating} or [{"placeId": .., "rating": ..}].
    Can be for saved places OR for suggested places the user rated (DAW-101 part 2).

How it scores
-------------
1. Every catalog place is embedded from "category. category. city. name. description".
   Embedders (settings.recommender_embedder / RECOMMENDER_EMBEDDER):
       tfidf  (default) TF-IDF word/bigram vectors
       sbert  sentence-transformers/all-MiniLM-L6-v2
       msbert sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (multilingual SBERT)
       e5     the service's own model (settings.embedding_model, multilingual-e5-small)
   If the chosen model can't load, it falls back to TF-IDF (see Recommender.backend).
2. User profile = weighted average of liked places:
       saved visited = 1.0, saved want_to_visit = 0.5, rated suggestion (4-5) = 0.75
       rating 5 -> x2.0, 4 -> x1.5, 3 -> x1.0
       any place rated 1-2 is a dislike, not part of the profile
       a suggestion rated 3 (not saved) is neutral: just not shown again
3. score = cosine(profile, candidate)
         + 0.15 * max similarity to any 4-5 rated place   (boost)
         - 0.35 * max similarity to any 1-2 rated place   (penalty)
4. Saved and already-rated places are never suggested.
5. Reason = the liked place most similar to the candidate ("Because you visited Dahab Lagoon").
6. Nothing usable to build a profile from -> most popular places (popularity column).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "places.json"
EMBEDDERS = ("tfidf", "sbert", "msbert", "e5")

STATUS_WEIGHT = {"visited": 1.0, "want_to_visit": 0.5, "rated": 0.75}
RATING_MULT = {5: 2.0, 4: 1.5, 3: 1.0}
LIKE_BOOST = 0.15
DISLIKE_PENALTY = 0.35
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MSBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

Encoder = Callable[[list[str]], np.ndarray]


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------
def _place_text(p: dict) -> str:
    # Category is repeated so it weighs more than the free-text description.
    cat = p.get("category") or ""
    return f"{cat}. {cat}. {p.get('city') or ''}. {p.get('name') or ''}. {p.get('description') or ''}"


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def _sbert(texts: list[str], name: str = SBERT_MODEL) -> tuple[np.ndarray, Encoder]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name)
    enc = lambda t: model.encode(t, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
    return enc(texts), enc


def _e5(texts: list[str]) -> tuple[np.ndarray, Encoder]:
    # Reuses the model already loaded for memory search. Place-to-place similarity is a
    # symmetric task, so both sides get the "query: " prefix (as the e5 model card advises).
    from app.services.embedder import get_model

    model = get_model()
    enc = lambda t: model.encode([f"query: {x}" for x in t], normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
    return enc(texts), enc


def _tfidf(texts: list[str]) -> tuple[np.ndarray, Encoder]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform(texts).toarray()
    enc = lambda t: _normalise_rows(vec.transform(t).toarray())  # noqa: E731
    return _normalise_rows(m), enc


def _embed(texts: list[str], embedder: str) -> tuple[np.ndarray, Encoder, str]:
    embedder = (embedder or "tfidf").lower()
    if embedder not in EMBEDDERS:
        raise ValueError(f"unknown embedder {embedder!r}, use one of {EMBEDDERS}")
    if embedder != "tfidf":
        try:
            if embedder == "sbert":
                vectors, enc = _sbert(texts)
            elif embedder == "msbert":
                vectors, enc = _sbert(texts, MSBERT_MODEL)
            else:
                vectors, enc = _e5(texts)
            return np.asarray(vectors), enc, embedder
        except Exception:  # not installed, or model download blocked
            pass
    vectors, enc = _tfidf(texts)
    return vectors, enc, "tfidf"


# --------------------------------------------------------------------------
# Input normalisation
# --------------------------------------------------------------------------
@dataclass
class _Item:
    pid: int
    status: str            # visited | want_to_visit | rated
    name: str
    vec: np.ndarray
    rating: int | None = None


def _norm_status(s) -> str:
    s = str(s or "visited").strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("wanttovisit", "want", "wishlist"):
        s = "want_to_visit"
    return s if s in ("visited", "want_to_visit") else "visited"


def _norm_ratings(ratings) -> dict[int, int]:
    if not ratings:
        return {}
    if isinstance(ratings, dict):
        pairs = ratings.items()
    else:
        pairs = [(r["placeId"], r["rating"]) for r in ratings]
    return {int(k): int(v) for k, v in pairs}


# --------------------------------------------------------------------------
# Recommender
# --------------------------------------------------------------------------
class Recommender:
    def __init__(self, places: list[dict], embedder: str = "tfidf"):
        self.places = places
        self.ids = [int(p["id"]) for p in places]
        self.index = {pid: i for i, pid in enumerate(self.ids)}
        self.vectors, self._encode, self.backend = _embed([_place_text(p) for p in places], embedder)
        self.popularity = np.array([float(p.get("popularity", 0) or 0) for p in places])

    @classmethod
    def from_json(cls, path: Path | str = DATA_PATH, embedder: str = "tfidf") -> "Recommender":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f), embedder)

    # -- helpers -----------------------------------------------------------
    def _saved_items(self, saved_places: Iterable) -> list[_Item]:
        out = []
        for item in saved_places or []:
            if isinstance(item, dict):
                pid = int(item.get("placeId", item.get("id")))
                status = _norm_status(item.get("status"))
            else:
                pid, status, item = int(item), "visited", {}
            if pid in self.index:
                i = self.index[pid]
                out.append(_Item(pid, status, self.places[i]["name"], self.vectors[i]))
            elif item.get("category") or item.get("description"):
                vec = self._encode([_place_text(item)])[0]
                if np.linalg.norm(vec) > 0:
                    out.append(_Item(pid, status, item.get("name") or "a place you saved", vec))
            # else: unknown id with no text -> nothing to learn from, ignored
        return out

    def popular(self, exclude: set[int], limit: int) -> list[dict]:
        order = np.argsort(-self.popularity, kind="stable")
        out = []
        for i in order:
            pid = self.ids[i]
            if pid in exclude:
                continue
            p = self.places[i]
            out.append({
                "placeId": pid,
                "score": round(float(self.popularity[i]) / 5.0, 4),
                "reason": f"Popular with visitors in {p['city'].split(' - ')[0]}",
            })
            if len(out) >= limit:
                break
        return out

    # -- main entry --------------------------------------------------------
    def recommend(self, saved_places, ratings=None, limit: int = 10) -> list[dict]:
        limit = max(0, int(limit))
        ratings = _norm_ratings(ratings)
        items = self._saved_items(saved_places)
        saved_ids = {it.pid for it in items}
        for pid, r in ratings.items():          # rated suggestions that are not saved
            if pid not in saved_ids and pid in self.index:
                i = self.index[pid]
                items.append(_Item(pid, "rated", self.places[i]["name"], self.vectors[i]))
        for it in items:
            it.rating = ratings.get(it.pid)

        exclude = {int(p.get("placeId", p.get("id"))) if isinstance(p, dict) else int(p)
                   for p in (saved_places or [])} | set(ratings)

        liked, weights, disliked = [], [], []
        for it in items:
            if it.rating is not None and it.rating <= 2:
                disliked.append(it)
            elif it.status == "rated" and it.rating == 3:
                continue                        # neutral feedback
            else:
                liked.append(it)
                weights.append(STATUS_WEIGHT[it.status] * RATING_MULT.get(it.rating, 1.0))

        if not liked or limit == 0:
            return self.popular(exclude, limit)

        liked_vecs = np.vstack([it.vec for it in liked])
        profile = np.average(liked_vecs, axis=0, weights=weights)
        profile /= np.linalg.norm(profile) or 1.0

        scores = self.vectors @ profile
        sim_to_liked = self.vectors @ liked_vecs.T          # (n_places, n_liked)

        high = [j for j, it in enumerate(liked) if (it.rating or 0) >= 4]
        if high:
            scores += LIKE_BOOST * sim_to_liked[:, high].max(axis=1)
        if disliked:
            dis_vecs = np.vstack([it.vec for it in disliked])
            scores -= DISLIKE_PENALTY * (self.vectors @ dis_vecs.T).max(axis=1)

        # Tiny popularity tie-breaker so equal-similarity items prefer well-known places.
        scores += 0.01 * self.popularity / 5.0

        results = []
        for i in np.argsort(-scores, kind="stable"):
            pid = self.ids[i]
            if pid in exclude:
                continue
            anchor = liked[int(np.argmax(sim_to_liked[i]))]
            results.append({
                "placeId": pid,
                "score": round(float(scores[i]), 4),
                "reason": self._reason(anchor),
            })
            if len(results) >= limit:
                break
        return results

    @staticmethod
    def _reason(anchor: _Item) -> str:
        if anchor.rating is not None and anchor.rating >= 4:
            return f"Because you loved {anchor.name}"
        if anchor.status == "want_to_visit":
            return f"Because you want to visit {anchor.name}"
        if anchor.status == "rated":
            return f"Because you liked {anchor.name}"
        return f"Because you visited {anchor.name}"


# --------------------------------------------------------------------------
# The service's instance: built once (warmed at startup in main.lifespan)
# --------------------------------------------------------------------------
_instance: Recommender | None = None


def get_recommender() -> Recommender:
    global _instance
    if _instance is None:
        from app.core.config import settings

        _instance = Recommender.from_json(settings.places_path or DATA_PATH, settings.recommender_embedder)
    return _instance


def loaded() -> Recommender | None:
    return _instance

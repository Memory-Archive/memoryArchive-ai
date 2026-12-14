"""POST /ai/places/recommend (no Qdrant needed: the app's startup step is skipped,
the recommender loads on first use):  pytest tests/test_places_api.py -q"""
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services.recommender import DATA_PATH

PLACES = json.loads(DATA_PATH.read_text(encoding="utf-8"))
BY_NAME = {p["name"]: str(p["id"]) for p in PLACES}
CATEGORY = {str(p["id"]): p["category"] for p in PLACES}
H = {"x-internal-key": settings.internal_api_key}
URL = "/ai/places/recommend"


@pytest.fixture(scope="module")
def client():
    c = TestClient(app)           # not "with": skips lifespan (Qdrant)
    c.post(URL, headers=H, json={"savedPlaces": [{"placeId": 1}]})   # warm the model
    return c


def body(names, **kw):
    return {"savedPlaces": [{"placeId": BY_NAME[n], "status": "visited"} for n in names], **kw}


def post(client, b):
    return client.post(URL, headers=H, json=b)


def test_health_reports_recommender(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert r["recommender"]["places"] == len(PLACES)
    assert r["recommender"]["embedder"] == settings.recommender_embedder


def test_recommend_shape_and_limit(client):
    r = post(client, body(["Kadoura", "Fish Market"], limit=5))
    assert r.status_code == 200
    out = r.json()
    assert len(out) == 5
    assert all(set(x) == {"placeId", "score", "reason"} for x in out)
    assert all(CATEGORY[x["placeId"]] == "restaurant" for x in out)


def test_answers_fast(client):
    t = time.perf_counter()
    post(client, body(["Cafe Riche", "Groppi", "Al-Azhar Park"], limit=10))
    assert time.perf_counter() - t < 1.0


def test_empty_user_gets_popular(client):
    out = post(client, {"limit": 3}).json()
    assert len(out) == 3 and all(x["reason"].startswith("Popular") for x in out)


def test_status_spellings_accepted(client):
    b = {"savedPlaces": [{"placeId": BY_NAME["Naama Bay"], "status": "Want to visit"}], "limit": 3}
    out = post(client, b).json()
    assert out[0]["reason"] == "Because you want to visit Naama Bay"


def test_rating_a_suggestion_low_drops_similar(client):
    base = body(["Karnak Temple", "El Fishawy Cafe"], limit=50)
    before = [x["placeId"] for x in post(client, base).json()]
    after = [x["placeId"] for x in post(client, dict(base, ratings=[{"placeId": BY_NAME["Cafe Riche"], "rating": 1}])).json()]
    assert BY_NAME["Cafe Riche"] not in after          # rated places are not suggested again
    groppi = BY_NAME["Groppi"]
    rank = lambda lst: lst.index(groppi) if groppi in lst else 999
    assert rank(after) > rank(before)


def test_user_added_place_not_in_catalog(client):
    b = {"savedPlaces": [{"placeId": 999999, "status": "visited", "name": "My grandma's beach house",
                          "category": "beach", "city": "Alexandria - Agami",
                          "description": "Quiet sandy beach with clear water"}], "limit": 5}
    out = post(client, b).json()
    assert sum(CATEGORY[x["placeId"]] == "beach" for x in out) >= 3
    assert "My grandma's beach house" in out[0]["reason"]


@pytest.mark.parametrize("bad, field", [
    ({"limit": 0}, "limit"),
    ({"limit": 500}, "limit"),
    ({"savedPlaces": [{"placeId": ""}]}, "savedPlaces.0.placeId"),
    ({"lat": 30.0}, "body"),
    ({"radiusKm": 10}, "body"),
    ({"lat": 95, "lng": 31}, "lat"),
    ({"savedPlaces": [{"placeId": 1, "status": "maybe"}]}, "savedPlaces.0.status"),
    ({"ratings": [{"placeId": 1, "rating": 7}]}, "ratings.0.rating"),
    ({"ratings": [{"placeId": 1, "rating": 3}, {"placeId": 1, "rating": 4}]}, "body"),
    ({"savedPlace": []}, "savedPlace"),
])
def test_bad_input_is_clear_422(client, bad, field):
    r = post(client, bad)
    assert r.status_code == 422
    j = r.json()
    assert j["error"] == "Invalid request" and j["message"]
    assert any(d["field"] == field for d in j["details"]), j


@pytest.mark.parametrize("headers", [{}, {"x-internal-key": "wrong"}])
def test_missing_or_wrong_key_is_401(client, headers):
    # 401 even when the body is also invalid: the key is checked first
    assert client.post(URL, headers=headers, json={"limit": 999}).status_code == 401


def test_location_adds_distance_and_radius_filters(client):
    b = body(["Cafe Riche", "Groppi"], limit=5, lat=30.0444, lng=31.2357, radiusKm=10)
    out = post(client, b).json()
    assert out and all(set(x) == {"placeId", "score", "reason", "distanceKm"} for x in out)
    assert all(x["distanceKm"] <= 10 for x in out)


def test_uuid_and_int_place_ids_accepted(client):
    b = {"savedPlaces": [{"placeId": int(BY_NAME["Naama Bay"])},
                         {"placeId": "3f2a9c1e-5b7d-4e8a-9c21-7d4e5f6a8b90", "category": "beach"}], "limit": 3}
    r = post(client, b)
    assert r.status_code == 200
    assert all(isinstance(x["placeId"], str) for x in r.json())

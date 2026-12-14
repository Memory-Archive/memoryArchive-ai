"""Place recommender model + dataset (no Qdrant needed):  pytest tests/test_recommender.py -q"""
import json

import pytest

from app.services.recommender import DATA_PATH, Recommender

PLACES = json.loads(DATA_PATH.read_text(encoding="utf-8"))
# Place ids are strings in the recommender's input and output ("12").
BY_NAME = {p["name"]: str(p["id"]) for p in PLACES}
CATEGORY = {str(p["id"]): p["category"] for p in PLACES}
CITY = {str(p["id"]): p["city"] for p in PLACES}
REQUIRED = {"id", "name", "lat", "lng", "city", "category", "description"}


@pytest.fixture(scope="module")
def rec():
    return Recommender(PLACES)


def ids(*names):
    return [BY_NAME[n] for n in names]


# ---------------- dataset (DAW-98) ----------------
def test_dataset_shape():
    assert 350 <= len(PLACES) <= 400
    for p in PLACES:
        assert REQUIRED <= p.keys()
        assert 22 <= p["lat"] <= 31.7 and 24.7 <= p["lng"] <= 36.9, p["name"]
        assert p["description"].strip()
    assert len({p["id"] for p in PLACES}) == len(PLACES)


def test_dataset_is_mostly_cairo_alex_and_food():
    cairo_alex = [p for p in PLACES if p["city"].startswith(("Cairo", "Giza", "Alexandria"))]
    assert len(cairo_alex) / len(PLACES) >= 0.8
    food = [p for p in PLACES if p["category"] in ("restaurant", "cafe", "dessert")]
    old = [p for p in PLACES if p["category"] in ("historical site", "religious site", "museum")]
    assert len(food) > 3 * len(old)


# ---------------- acceptance test (DAW-89) ----------------
def test_beach_user_gets_mostly_beaches_with_reasons(rec):
    saved = [{"placeId": i, "status": "visited"} for i in ids("Dahab Lagoon", "Naama Bay", "Agiba Beach")]
    out = rec.recommend(saved, limit=10)
    assert len(out) == 10
    coastal = sum(CATEGORY[r["placeId"]] in ("beach", "dive site") for r in out)
    assert coastal >= 7, [CATEGORY[r["placeId"]] for r in out]
    for r in out:
        assert set(r) == {"placeId", "score", "reason"}
        assert r["reason"].startswith("Because you")


def test_cafe_lover_gets_cafes_and_food(rec):
    saved = ids("Cake Cafe - Zamalek", "Pottery Cafe", "Caffe Greco - Maadi", "Brazilian Coffee Stores")
    out = rec.recommend(saved, limit=10)
    food = sum(CATEGORY[r["placeId"]] in ("cafe", "dessert", "restaurant") for r in out)
    assert food >= 8, [CATEGORY[r["placeId"]] for r in out]


def test_park_lover_gets_parks(rec):
    out = rec.recommend(ids("Al-Azhar Park", "Orman Botanical Garden", "Montaza Palace Gardens"), limit=6)
    assert sum(CATEGORY[r["placeId"]] in ("park", "nature") for r in out) >= 4


def test_saved_places_are_excluded(rec):
    saved = ids("Karnak Temple", "Luxor Temple")
    out = rec.recommend(saved, limit=50)
    assert not set(saved) & {r["placeId"] for r in out}


def test_scores_sorted_and_limit(rec):
    out = rec.recommend(ids("Karnak Temple"), limit=5)
    assert len(out) == 5
    assert [r["score"] for r in out] == sorted((r["score"] for r in out), reverse=True)


def test_cold_start_returns_popular(rec):
    out = rec.recommend([], limit=5)
    assert len(out) == 5
    pops = {str(p["id"]): p["popularity"] for p in PLACES}
    assert all(pops[r["placeId"]] == 5 for r in out)
    assert all(r["reason"] for r in out)


def test_unknown_ids_fall_back_to_popular(rec):
    assert len(rec.recommend([999999], limit=3)) == 3


def test_low_rating_pushes_similar_places_down(rec):
    liked = {"placeId": BY_NAME["Karnak Temple"], "status": "visited"}
    disliked = {"placeId": BY_NAME["El Fishawy Cafe"], "status": "visited"}
    base = rec.recommend([liked, disliked], limit=400)
    penal = rec.recommend([liked, disliked], ratings={disliked["placeId"]: 1}, limit=400)
    rank = lambda out, n: [r["placeId"] for r in out].index(BY_NAME[n])
    assert rank(penal, "Cafe Riche") > rank(base, "Cafe Riche")


def test_high_rating_dominates_profile(rec):
    beach, museum = BY_NAME["Naama Bay"], BY_NAME["Luxor Museum"]
    saved = [{"placeId": beach, "status": "visited"}, {"placeId": museum, "status": "visited"}]
    out = rec.recommend(saved, ratings={beach: 5, museum: 3}, limit=5)
    assert CATEGORY[out[0]["placeId"]] == "beach"
    assert sum(r["reason"] == "Because you loved Naama Bay" for r in out) >= 4
    assert not any(CATEGORY[r["placeId"]] == "museum" for r in out)


def test_visited_outweighs_want_to_visit(rec):
    saved = [
        {"placeId": BY_NAME["Siwa Salt Lakes"], "status": "visited"},
        {"placeId": BY_NAME["Cafe Riche"], "status": "want_to_visit"},
    ]
    out = rec.recommend(saved, limit=3)
    assert CATEGORY[out[0]["placeId"]] == "oasis"


def test_accepts_plain_ids_and_string_rating_keys(rec):
    out = rec.recommend(ids("Blue Hole"), ratings={str(BY_NAME["Blue Hole"]): "5"}, limit=3)
    assert out and out[0]["reason"] == "Because you loved Blue Hole"


# ---------------- ids are strings (match places.provider_place_id) ----------------
def test_ids_are_strings_and_int_input_still_works(rec):
    as_int = rec.recommend([int(BY_NAME["Naama Bay"])], ratings={int(BY_NAME["Naama Bay"]): 5}, limit=3)
    as_str = rec.recommend([BY_NAME["Naama Bay"]], ratings={BY_NAME["Naama Bay"]: 5}, limit=3)
    assert as_int == as_str
    assert all(isinstance(r["placeId"], str) for r in as_str)


def test_uuid_ids_for_user_added_places(rec):
    uuid = "3f2a9c1e-5b7d-4e8a-9c21-7d4e5f6a8b90"
    saved = [{"placeId": uuid, "status": "visited", "name": "Our beach hut", "category": "beach",
              "city": "Alexandria - Agami", "description": "Quiet sandy beach"}]
    out = rec.recommend(saved, limit=5)
    assert uuid not in {r["placeId"] for r in out}
    assert sum(CATEGORY[r["placeId"]] == "beach" for r in out) >= 3


# ---------------- location ----------------
CAIRO_DOWNTOWN = (30.0444, 31.2357)


def test_radius_keeps_results_near_the_user(rec):
    lat, lng = CAIRO_DOWNTOWN
    beaches = ids("Dahab Lagoon", "Naama Bay")
    out = rec.recommend(beaches, limit=10, lat=lat, lng=lng, radius_km=25)
    assert out
    assert all(r["distanceKm"] <= 25 for r in out)
    assert all(CITY[r["placeId"]].startswith(("Cairo", "Giza")) for r in out)


def test_location_without_radius_only_adds_distance(rec):
    lat, lng = CAIRO_DOWNTOWN
    plain = rec.recommend(ids("Dahab Lagoon"), limit=5)
    located = rec.recommend(ids("Dahab Lagoon"), limit=5, lat=lat, lng=lng)
    assert [r["placeId"] for r in plain] == [r["placeId"] for r in located]
    assert all(r["distanceKm"] > 80 for r in located)           # the nearest beaches are well outside Cairo
    assert all("distanceKm" not in r for r in plain)


def test_popular_fallback_respects_radius(rec):
    lat, lng = 31.2001, 29.9187                                  # Alexandria
    out = rec.recommend([], limit=5, lat=lat, lng=lng, radius_km=20)
    assert len(out) == 5
    assert all(CITY[r["placeId"]].startswith("Alexandria") for r in out)


def test_radius_with_nothing_inside_returns_empty(rec):
    out = rec.recommend(ids("Cafe Riche"), limit=5, lat=26.0, lng=29.0, radius_km=1)   # middle of the desert
    assert out == []


# ---------------- Arabic user-added places ----------------
def test_arabic_user_added_beach_gets_beaches(rec):
    saved = [{"placeId": "u-1", "status": "visited", "name": "بيت جدتي",
              "category": "شاطئ", "city": "الإسكندرية", "description": "شاطئ هادئ"}]
    out = rec.recommend(saved, limit=5)
    assert out[0]["reason"] == "Because you visited بيت جدتي"
    assert sum(CATEGORY[r["placeId"]] == "beach" for r in out) >= 3


def test_arabic_cafe_in_description_only(rec):
    saved = [{"placeId": "u-2", "status": "visited", "name": "مكاني المفضل",
              "description": "مقهى صغير في الزمالك"}]
    out = rec.recommend(saved, limit=5)
    assert not out[0]["reason"].startswith("Popular")
    assert sum(CATEGORY[r["placeId"]] in ("cafe", "dessert") for r in out) >= 3

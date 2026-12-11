import uuid

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

H = {"x-internal-key": settings.internal_api_key}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def uid(prefix: str) -> str:
    
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def index(client, **memory):
    r = client.post("/ai/memories/index", headers=H, json=memory)
    assert r.status_code == 202


def search_ids(client, **body) -> list[str]:
    r = client.post("/ai/memories/search", headers=H, json=body)
    assert r.status_code == 200
    return [hit["memory_id"] for hit in r.json()["results"]]


def remove(client, *memory_ids):
    for mid in memory_ids:
        client.delete(f"/ai/memories/{mid}", headers=H)


# ---------- security: the key ----------

def test_missing_key_is_rejected(client):
    r = client.post("/ai/memories/search", json={"user_id": "a", "query": "beach"})
    assert r.status_code in (401, 422)


def test_wrong_key_is_rejected(client):
    r = client.post("/ai/memories/search", headers={"x-internal-key": "wrong"},
                    json={"user_id": "a", "query": "beach"})
    assert r.status_code == 401


# ---------- search works ----------

def test_owner_finds_own_memory(client):
    user, mem = uid("user"), uid("mem")
    index(client, memory_id=mem, owner_id=user, title="Beach day in Alexandria",
          description="Swimming in the sea", memory_date="2024-07-15")
    try:
        assert mem in search_ids(client, user_id=user, query="summer at the sea")
    finally:
        remove(client, mem)


# ---------- privacy ----------

def test_no_cross_user_leak(client):
    user_a, user_b, secret = uid("user"), uid("user"), uid("mem")
    index(client, memory_id=secret, owner_id=user_b, title="Secret beach trip",
          description="Swimming in the sea", memory_date="2024-07-15")
    try:
        assert secret not in search_ids(client, user_id=user_a, query="beach trip sea")
    finally:
        remove(client, secret)


def test_shared_collection_is_visible_only_to_members(client):
    owner, friend, mem, coll = uid("user"), uid("user"), uid("mem"), uid("coll")
    index(client, memory_id=mem, owner_id=owner, collection_ids=[coll],
          title="Trip to Luxor", description="Temples and the Nile", memory_date="2024-03-10")
    try:
        # friend is a member of the collection -> can find it
        assert mem in search_ids(client, user_id=friend, query="temples Nile",
                                 accessible_collection_ids=[coll])
        # same friend without the collection -> cannot
        assert mem not in search_ids(client, user_id=friend, query="temples Nile")
    finally:
        remove(client, mem)


def test_deleted_memory_disappears(client):
    user, mem = uid("user"), uid("mem")
    index(client, memory_id=mem, owner_id=user, title="Dinner in Zamalek",
          memory_date="2024-01-05")
    remove(client, mem)
    assert mem not in search_ids(client, user_id=user, query="dinner Zamalek")
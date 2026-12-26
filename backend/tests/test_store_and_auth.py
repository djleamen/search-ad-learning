"""Segment decay, history lookups and user identity."""
import importlib
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from fastapi.testclient import TestClient

from backend.store import DatabaseStore, UserEventStore
from backend.taxonomy_data import CATEGORY_LIST
from backend.tests.test_model_service import model_service_module


@pytest.fixture(name="store")
def _store(tmp_path, monkeypatch):
    monkeypatch.setenv("SEGMENT_DECAY_LAMBDA", "0.08")
    return UserEventStore(DatabaseStore("", tmp_path / "events.db"))


def _mostly(category):
    return {name: (0.81 if name == category else 0.01) for name in CATEGORY_LIST}


def _at(store, monkeypatch, when):
    monkeypatch.setattr(store, "_now", when.isoformat)


def test_old_interests_fade_even_though_every_search_touches_every_category(store, monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    _at(store, monkeypatch, start)
    for _ in range(5):
        store.record_search("u", "flights", "/Travel", _mostly("/Travel"), {}, [])
    assert store.get_top_segments("u", 1)[0]["category"] == "/Travel"
    assert store.get_top_segments("u", 1)[0]["score"] == pytest.approx(5 * 0.81)

    _at(store, monkeypatch, start + timedelta(days=60))
    store.record_search("u", "loans", "/Finance", _mostly("/Finance"), {}, [])
    top = store.get_top_segments("u", 2)
    assert top[0]["category"] == "/Finance"
    travel = {s["category"]: s["score"] for s in store.get_top_segments("u", 20)}["/Travel"]
    assert travel == pytest.approx(5 * 0.81 * 2.718281828 ** (-0.08 * 60) + 0.01)


def test_history_is_newest_first_with_the_latest_feedback(store, monkeypatch):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for minute, query in enumerate(["a1", "b2", "a1", "c3"]):
        _at(store, monkeypatch, start + timedelta(minutes=minute))
        store.record_search("u", query, "/Travel", _mostly("/Travel"), {}, [("tag", "/Travel", 1.0)])
        store.record_search("other", "secret", "/Travel", _mostly("/Travel"), {}, [])
    for minute, category in ((10, "/Games"), (11, "/Sports")):
        _at(store, monkeypatch, start + timedelta(minutes=minute))
        store.record_feedback("u", "a1", category, 1.0)

    items = store.get_recent_searches("u", limit=3)
    assert [item["query"] for item in items] == ["c3", "a1", "b2"]
    assert items[0]["feedback"] is None
    assert items[1]["feedback"]["category"] == "/Sports"
    assert store.get_cloud_words("u") == [{"tag": "tag", "category": "/Travel", "weight": 4.0}]


@pytest.fixture(name="main")
def _main(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'api.db'}")
    monkeypatch.setattr(model_service_module, "TaxonomyModelService",
                        lambda artifact_dir: None)
    module = importlib.reload(importlib.import_module("backend.main"))
    monkeypatch.setattr(module, "AUTH_JWT_SECRET", "s" * 32)
    return module


def test_user_id_header_is_only_accepted_without_require_auth_token(main, monkeypatch):
    client = TestClient(main.app)  # no lifespan: the model is not needed here
    header = {"X-User-Id": "someone"}
    token = jwt.encode({"sub": "someone"}, "s" * 32, algorithm="HS256")
    assert client.get("/history", headers=header).status_code == 200

    monkeypatch.setattr(main, "REQUIRE_AUTH_TOKEN", True)
    assert client.get("/history", headers=header).status_code == 401
    assert client.post("/history/clear", headers=header).status_code == 401
    bearer = {"Authorization": f"Bearer {token}"}
    assert client.get("/history", headers=bearer).status_code == 200

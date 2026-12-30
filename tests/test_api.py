import pandas as pd
import pytest
from fastapi.testclient import TestClient

import movierec.api as api


def fake_resources() -> dict:
    """DB 없이 쓸 가짜 데이터: 1~5번을 좋아하는 무리, 6~10번을 좋아하는 무리"""
    rows = []
    for user in range(1, 11):
        rows += [{"user_id": user, "movie_id": m, "rating": 5.0} for m in range(1, 6)]
    for user in range(11, 21):
        rows += [{"user_id": user, "movie_id": m, "rating": 5.0} for m in range(6, 11)]
    movies = pd.DataFrame({
        "movie_id": range(1, 11),
        "title": [f"Movie {i}" for i in range(1, 11)],
        "release_year": [2000] * 9 + [None],
    })
    return api.build_resources(pd.DataFrame(rows), movies)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "load_resources", fake_resources)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "n_movies": 10}


def test_movies_lists_catalog(client):
    movies = client.get("/movies").json()
    assert len(movies) == 10
    assert {"movie_id", "title", "release_year"} <= movies[0].keys()


def test_recommend_same_group(client):
    res = client.post("/recommend", json={"movie_ids": [1, 2, 3], "k": 2})
    assert res.status_code == 200
    body = res.json()
    assert {m["movie_id"] for m in body["recommendations"]} == {4, 5}
    assert body["unknown_movie_ids"] == []


def test_recommend_reports_unknown(client):
    body = client.post("/recommend", json={"movie_ids": [1, 999999], "k": 3}).json()
    assert body["unknown_movie_ids"] == [999999]
    assert len(body["recommendations"]) == 3


def test_recommend_rejects_empty(client):
    assert client.post("/recommend", json={"movie_ids": []}).status_code == 422

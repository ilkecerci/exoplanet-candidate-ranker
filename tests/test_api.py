"""API tests. Run from the project root: python -m pytest -v"""
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from app import DB_PATH, FEATURES, app

client = TestClient(app)


def rows(sql, params=()):
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, params)]


def valid_payload():
    """The 12 features of a real candidate, as a valid /predict request."""
    cand = rows("SELECT * FROM candidate_scores ORDER BY kepoi_name LIMIT 1")[0]
    return {f: cand[f] for f in FEATURES}


# --- API contract ---

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_top_candidates_are_sorted_and_limited():
    r = client.get("/candidates/top", params={"n": 5})
    assert r.status_code == 200
    scores = [c["planet_score"] for c in r.json()]
    assert len(scores) == 5
    assert scores == sorted(scores, reverse=True)


def test_top_candidates_rejects_invalid_n():
    assert client.get("/candidates/top", params={"n": 0}).status_code == 422
    assert client.get("/candidates/top", params={"n": 1000}).status_code == 422


def test_unknown_candidate_returns_404():
    assert client.get("/candidates/ABC").status_code == 404


# --- Missing and invalid data ---

def test_candidate_with_missing_data_is_not_scored():
    name = rows("SELECT kepoi_name FROM candidates_insufficient_data LIMIT 1")[0]["kepoi_name"]
    body = client.get(f"/candidates/{name}").json()
    assert body["status"] == "insufficient_data"
    assert body["planet_score"] is None


def test_predict_rejects_missing_feature():
    payload = valid_payload()
    del payload["koi_model_snr"]
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_rejects_physically_impossible_values():
    payload = valid_payload()
    payload["koi_period"] = -5
    assert client.post("/predict", json=payload).status_code == 422


# --- Consistency between the API and the batch scoring script ---

def test_predict_matches_batch_scores():
    """The same features must get the same score from /predict and from score_candidates.py."""
    for cand in rows("SELECT * FROM candidate_scores ORDER BY kepoi_name LIMIT 20"):
        r = client.post("/predict", json={f: cand[f] for f in FEATURES})
        assert r.status_code == 200, f"{cand['kepoi_name']}: {r.json()}"
        assert r.json()["planet_score"] == pytest.approx(cand["planet_score"], abs=1e-4)


# --- Model behavior (sanity checks, not accuracy) ---

def test_implausibly_large_candidates_score_low():
    giants = rows("SELECT planet_score FROM candidate_scores WHERE koi_prad > 20")
    share_low = sum(g["planet_score"] < 0.1 for g in giants) / len(giants)
    assert share_low > 0.8
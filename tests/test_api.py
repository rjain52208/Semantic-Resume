from fastapi.testclient import TestClient

from app.api.main import app


client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_search_endpoint():
    payload = {"query_text": "data scientist role", "top_k": 3, "method": "keyword"}
    resp = client.post("/search", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == payload["query_text"]
    assert "results" in body


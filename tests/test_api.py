import subprocess
import sys
from fastapi.testclient import TestClient
from api.main import app

subprocess.run([sys.executable, "step1_ingest_and_chunk.py"], check=True)
client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json().get("status") == "ok"


def test_grounded_retrieval_with_citations():
    res = client.post("/v1/retrieve", json={"query": "What solutions are offered?", "top_k": 3, "company": "default"})
    data = res.json()
    assert res.status_code == 200
    assert data["status"] == "GROUNDED"
    assert len(data["results"]) >= 1


def test_strict_tenant_isolation():
    res = client.post("/v1/retrieve", json={"query": "roi and labor savings", "top_k": 3, "company": "agentpress"})
    data = res.json()
    assert res.status_code == 200
    for item in data["results"]:
        assert "irukadark" not in item["source"].lower()


def test_fail_closed_abstention_on_unknown_query():
    res = client.post("/v1/retrieve", json={"query": "xyzzy_unknown_mars_colony_999", "top_k": 3, "company": "default"})
    data = res.json()
    assert res.status_code == 200
    assert data["status"] == "ABSTAIN_NO_EVIDENCE"
    assert data["results"] == []

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert "timestamp_utc" in body


def test_quality_gate_endpoint():
    response = client.get("/v1/quality-gate")
    assert response.status_code == 200
    body = response.json()
    assert body["gate_status"] in {"PASS", "FAIL", "WARN_NO_DB"}
    assert "checks" in body


def test_retrieve_endpoint_schema_and_guardrail():
    response = client.post("/v1/retrieve", json={"query": "RAG quality gate", "top_k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"GROUNDED", "ABSTAIN_NO_EVIDENCE"}
    assert body["audit_trace"]["policy"] == "zero_hallucination_abstain_on_empty"


def test_retrieve_rejects_empty_query():
    response = client.post("/v1/retrieve", json={"query": " ", "top_k": 3})
    assert response.status_code == 422
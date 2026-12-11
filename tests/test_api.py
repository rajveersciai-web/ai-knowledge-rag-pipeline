import os
import subprocess
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

subprocess.run([sys.executable, os.path.join(ROOT_DIR, "step1_ingest_and_chunk.py")], check=True)

from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json().get("status") == "healthy"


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
    assert data["status"] == "insufficient_evidence"
    assert data["results"] == []


def test_strict_pydantic_json_output_enforcement_and_retry_validation():
    from api.main import QueryResponse
    # Test model validator enforcement of insufficient_evidence on low confidence / invalid status
    payload = {
        "query": "test query",
        "status": "GROUNDED",
        "company": "default",
        "synthesized_answer": "test",
        "results": [],
        "confidence_score": 0.10,
        "semantic_score": 0.10,
        "audit_trace": {}
    }
    validated = QueryResponse(**payload)
    assert validated.status == "insufficient_evidence"
    assert validated.results == []



def test_semantic_cosine_similarity_ranking(monkeypatch):
    from step2_semantic_retrieval import cosine_similarity, retrieve_top_chunks

    # Verify cosine similarity calculation and relative ranking
    query_emb = [1.0, 0.0, 0.0]
    relevant_emb = [0.95, 0.05, 0.0]
    unrelated_emb = [0.0, 1.0, 0.0]

    sim_rel = cosine_similarity(query_emb, relevant_emb)
    sim_unrel = cosine_similarity(query_emb, unrelated_emb)
    assert sim_rel > sim_unrel
    assert sim_rel > 0.9
    assert sim_unrel == 0.0

    # Verify semantic retrieval ranking with mocked embeddings for conceptual query "company is bleeding"
    def mock_get_embedding(text):
        if any(w in text.lower() for w in ["bleeding", "capital", "cost", "labor", "invoice"]):
            return [1.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0]

    monkeypatch.setattr("step2_semantic_retrieval.get_embedding", mock_get_embedding)
    results = retrieve_top_chunks("company is bleeding capital", top_k=2, company="default")
    assert len(results) > 0
    top_score, top_row = results[0]
    assert top_score > 0.5


def test_embedding_api_unavailable_fallback(monkeypatch):
    # Simulate embedding API unavailability (returning None)
    monkeypatch.setattr("step2_semantic_retrieval.get_embedding", lambda text: None)

    res = client.post("/v1/retrieve", json={"query": "roi and labor savings", "top_k": 3, "company": "default"})
    data = res.json()
    assert res.status_code == 200
    assert data["status"] == "GROUNDED"
    assert len(data["results"]) >= 1
    for item in data["results"]:
        assert "content" in item
        assert len(item["content"]) > 0


def test_golden_master_upgrades_telemetry_and_rewrite():
    res = client.post("/v1/retrieve", json={"query": "What solutions are offered?", "top_k": 3, "company": "default"})
    data = res.json()
    assert res.status_code == 200
    assert "cache_hit" in data
    assert "tokens_saved_estimate" in data
    assert "query_rewritten" in data
    assert "confidence_score" in data
    assert "semantic_score" in data
    assert isinstance(data["results"], list)
    for res_item in data["results"]:
        assert "chunk_id" in res_item
        assert "source" in res_item
        assert "content" in res_item
        assert "relevance_score" in res_item

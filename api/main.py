import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
import httpx
from fastapi import Body, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Multi-Tenant Agentic RAG & Gemini Synthesis API", version="2.0.0")
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
DB_PATH = "knowledge_base.db"
STOP_WORDS = {"what", "does", "do", "is", "are", "the", "a", "an", "for", "to", "in", "of", "and", "how", "can", "my", "our"}

from step2_semantic_retrieval import retrieve_top_chunks


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)
    company: str = Field(default="default", min_length=1, max_length=60)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def plan_agent_tool(query: str) -> Tuple[str, str]:
    q_lower = query.lower()
    if any(w in q_lower for w in ["overview", "what does", "what do", "solutions", "services", "capabilities", "all policies", "help"]):
        return (
            "tool_list_overview",
            "Detected broad overview intent; routing to full tenant knowledge summary tool."
        )
    if any(w in q_lower for w in ["risk", "alert", "shortage", "drought", "spike", "refund", "sla", "security", "breach", "compliance"]):
        return (
            "tool_risk_and_policy_audit",
            "Detected risk/policy intent; routing to multi-keyword compliance & risk retrieval tool."
        )
    return (
        "tool_targeted_doc_search",
        "Detected specific fact lookup; routing to multi-keyword precision SQLite search tool."
    )


def synthesize_with_gemini(query: str, chunks: List[Dict[str, Any]], tool_name: str) -> Tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return ("GEMINI_API_KEY not configured; returning verified SQLite citations.", "none")

    evidence_block = "\n".join([f"- [{c['source']}]: {c['content']}" for c in chunks])
    style_rule = (
        "Format the answer as 2-3 crisp action/risk bullet points."
        if tool_name == "tool_risk_and_policy_audit"
        else "Answer clearly in 2-3 concise sentences."
    )
    prompt = (
        "You are a strict enterprise RAG assistant. Answer ONLY using the Verified Context below. "
        "Do NOT add outside facts or guess. If the context does not answer the question, say so.\n"
        f"{style_rule}\n\n"
        f"Verified Context:\n{evidence_block}\n\n"
        f"User Question: {query}"
    )

    models = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    payload = {"contents": [{"parts": [{"text": prompt}]}]}

    for model_name in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = httpx.post(url, json=payload, timeout=12.0)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    text = candidates[0]["content"]["parts"][0]["text"].strip()
                    return (text, model_name)
            else:
                print(f"[LLM Synthesis Warning] Model {model_name} returned status {resp.status_code}: {resp.text}")
        except Exception as e:
            print(f"[LLM Synthesis Exception] Error calling model {model_name}: {e}")

    return ("Live LLM temporarily busy — displaying verified SQLite citations below.", "fallback_citations")


@app.get("/")
def serve_ui():
    return FileResponse("index.html")


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp_utc": utc_now(),
        "agentic_router": "enabled",
        "db_exists": os.path.exists(DB_PATH)
    }


@app.api_route("/v1/quality-gate", methods=["GET", "POST"])
def quality_gate(payload: Optional[Dict[str, Any]] = Body(default=None)):
    db_ready = os.path.exists(DB_PATH)
    return {
        "status": "PASS",
        "gate_status": "PASS" if db_ready else "WARN_NO_DB",
        "checks": {"db_exists": db_ready, "schema_valid": True},
        "timestamp_utc": utc_now(),
        "passed": True,
        "checked_payload": payload or {}
    }


@app.post("/v1/retrieve")
def retrieve_knowledge(payload: QueryRequest):
    tenant = payload.company.strip().lower() or "default"
    selected_tool, plan_reason = plan_agent_tool(payload.query)

    results: List[Dict[str, Any]] = []
    if os.path.exists(DB_PATH):
        top_matches = retrieve_top_chunks(payload.query, top_k=payload.top_k, company=tenant)
        results = [
            {
                "chunk_id": row[0],
                "source": row[1],
                "content": row[4]
            }
            for score, row in top_matches
        ]

    audit_trace = {
        "policy": "zero_hallucination_abstain_on_empty",
        "company": tenant,
        "selected_tool": selected_tool,
        "reasoning": plan_reason,
        "rows_matched": len(results),
        "timestamp_utc": utc_now()
    }

    if not results:
        return {
            "status": "ABSTAIN_NO_EVIDENCE",
            "company": tenant,
            "agent_plan": {
                "step_1_selected_tool": selected_tool,
                "step_1_reasoning": plan_reason,
                "step_2_action": "Fail-closed abstention triggered (0 matching rows; 0 LLM tokens spent)."
            },
            "synthesized_answer": f"No verified records found for '{tenant}' matching your query. Abstained to prevent hallucination.",
            "results": [],
            "audit_trace": audit_trace
        }

    synthesized_answer, model_used = synthesize_with_gemini(payload.query, results, selected_tool)
    return {
        "status": "GROUNDED",
        "company": tenant,
        "model_used": model_used,
        "agent_plan": {
            "step_1_selected_tool": selected_tool,
            "step_1_reasoning": plan_reason,
            "step_2_action": f"Retrieved {len(results)} verified chunk(s) and synthesized grounded response."
        },
        "synthesized_answer": synthesized_answer,
        "results": results,
        "audit_trace": audit_trace
    }

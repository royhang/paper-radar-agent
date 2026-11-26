from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from paper_radar.config import Settings
from paper_radar.debate import DebateOrchestrator
from paper_radar.llm import DebateMockLLMClient
from paper_radar.retriever import LocalKBRetriever
from paper_radar.server import create_app
from paper_radar.verifier import verify_citations

KB_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


def test_local_kb_retriever_ranks_relevant_cards() -> None:
    retriever = LocalKBRetriever(KB_DIR)
    cards = retriever.search("MCP vs Function Calling", top_k=3)
    assert len(cards) == 3
    assert "mcp_vs_function_calling.md" in cards[0].source


def test_citation_verifier_flags_fabricated_references() -> None:
    retriever = LocalKBRetriever(KB_DIR)
    cards = retriever.search("Hybrid RAG", top_k=2)

    good = verify_citations(["Grounded claim [1] and [2]."], cards)
    assert good.passed is True
    assert good.grounding_score == 100.0

    hallucinated = verify_citations(["Claim [1] and fake paper [99]."], cards)
    assert hallucinated.passed is False
    assert hallucinated.hallucinated_citations == [99]
    assert hallucinated.grounding_score == 50.0


@pytest.mark.asyncio
async def test_debate_orchestrator_runs_two_rounds_and_verifies() -> None:
    orch = DebateOrchestrator(llm=DebateMockLLMClient(), kb_dir=KB_DIR, rounds=2)
    res = await orch.run("Hybrid RAG vs Long Context for codebase QA")
    assert len(res.evidence) == 3
    # 1 scout + 2*(advocate+skeptic) + 1 judge = 6 turns
    assert len(res.turns) == 6
    assert res.citation_report.passed is True
    assert res.citation_report.grounding_score == 100.0


def test_fastapi_debate_and_sse_stream() -> None:
    app = create_app(kb_dir=KB_DIR, settings=Settings(llm_provider="mock"))
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    resp = client.post("/api/v1/debate", json={"topic": "MCP vs Function Calling", "rounds": 2})
    assert resp.status_code == 200
    data = resp.json()
    assert data["citation_report"]["grounding_score"] == 100.0

    with client.stream("POST", "/api/v1/debate/stream", json={"topic": "Agent Memory", "rounds": 1}) as s:
        assert s.status_code == 200
        raw = "".join(s.iter_text())
    assert "event: evidence" in raw
    assert "event: turn" in raw
    assert "event: verifier" in raw
    assert "event: final" in raw

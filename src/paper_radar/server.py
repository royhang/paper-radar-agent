from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from paper_radar.config import Settings
from paper_radar.debate import DebateOrchestrator
from paper_radar.llm import BaseLLMClient, DebateMockLLMClient, OpenAICompatibleClient


class DebateRequest(BaseModel):
    topic: str = Field(..., min_length=2)
    rounds: int = Field(default=2, ge=1, le=4)


def build_llm(cfg: Settings) -> BaseLLMClient:
    if cfg.llm_provider == "openai" and cfg.api_key:
        return OpenAICompatibleClient(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            model=cfg.model,
        )
    return DebateMockLLMClient()


def create_app(
    kb_dir: Path | str = "knowledge_base",
    settings: Optional[Settings] = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    kb_path = Path(kb_dir).resolve()
    llm = build_llm(cfg)
    static_index = Path(__file__).parent / "static" / "index.html"

    app = FastAPI(title="PaperRadar Roundtable Debate API", version="0.1.0")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "provider": cfg.llm_provider, "kb_dir": str(kb_path)}

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        if static_index.is_file():
            return static_index.read_text(encoding="utf-8")
        return "<h1>PaperRadar Debate Arena</h1>"

    @app.post("/api/v1/debate")
    async def run_debate(req: DebateRequest) -> dict:
        orch = DebateOrchestrator(llm=llm, kb_dir=kb_path, rounds=req.rounds, enable_arxiv=cfg.enable_arxiv)
        res = await orch.run(req.topic)
        return res.model_dump()

    @app.post("/api/v1/debate/stream")
    async def stream_debate(req: DebateRequest) -> StreamingResponse:
        orch = DebateOrchestrator(llm=llm, kb_dir=kb_path, rounds=req.rounds, enable_arxiv=cfg.enable_arxiv)

        async def _gen():
            async for ev in orch.stream(req.topic):
                yield f"event: {ev.event_type}\ndata: {json.dumps(ev.model_dump(), ensure_ascii=False)}\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app

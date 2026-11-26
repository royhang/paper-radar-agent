from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import uvicorn

from paper_radar.config import Settings
from paper_radar.debate import DebateOrchestrator
from paper_radar.server import build_llm, create_app


async def _run_debate(topic: str, kb_dir: Path, rounds: int) -> None:
    cfg = Settings.from_env()
    orch = DebateOrchestrator(llm=build_llm(cfg), kb_dir=kb_dir, rounds=rounds, enable_arxiv=cfg.enable_arxiv)
    res = await orch.run(topic)
    print(f"=== Topic: {res.topic} ===")
    print("Evidence:")
    for c in res.evidence:
        print(f"  [{c.ref_id}] {c.title} ({c.source})")
    for t in res.turns:
        print(f"\n--- {t.speaker.upper()} (Round {t.round_num}) ---")
        print(t.content)
    print(f"\n[Citation Verifier] {res.citation_report.summary}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="paper-radar")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_deb = sub.add_parser("debate", help="Run multi-agent debate on a topic")
    p_deb.add_argument("topic", type=str)
    p_deb.add_argument("--kb", type=Path, default=Path("knowledge_base"))
    p_deb.add_argument("--rounds", type=int, default=2)

    p_srv = sub.add_parser("serve", help="Start FastAPI SSE Debate Arena UI")
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8001)
    p_srv.add_argument("--kb", type=Path, default=Path("knowledge_base"))

    args = parser.parse_args()
    if args.cmd == "debate":
        asyncio.run(_run_debate(args.topic, args.kb, args.rounds))
    elif args.cmd == "serve":
        uvicorn.run(create_app(kb_dir=args.kb), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

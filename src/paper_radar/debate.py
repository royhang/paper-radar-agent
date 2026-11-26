from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, Awaitable, Callable, List, Optional

from pydantic import BaseModel, Field

from paper_radar.llm import BaseLLMClient, ChatMessage
from paper_radar.retriever import EvidenceCard, LocalKBRetriever, fetch_arxiv_cards
from paper_radar.verifier import CitationReport, verify_citations


class DebateTurn(BaseModel):
    round_num: int
    speaker: str  # scout | advocate | skeptic | judge
    content: str


class DebateEvent(BaseModel):
    event_type: str  # evidence | turn | verifier | final | error
    data: dict = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DebateResult(BaseModel):
    topic: str
    evidence: List[EvidenceCard]
    turns: List[DebateTurn]
    verdict: str
    citation_report: CitationReport


EventCallback = Callable[[DebateEvent], Awaitable[None]]


class DebateOrchestrator:
    """Runs Scout -> 2-Round Parallel (Advocate || Skeptic) -> Judge -> CitationVerifier."""

    def __init__(
        self,
        llm: BaseLLMClient,
        kb_dir: Path = Path("knowledge_base"),
        rounds: int = 2,
        enable_arxiv: bool = False,
    ) -> None:
        self.llm = llm
        self.retriever = LocalKBRetriever(kb_dir)
        self.rounds = rounds
        self.enable_arxiv = enable_arxiv

    def _format_evidence(self, cards: List[EvidenceCard]) -> str:
        return "\n".join(
            f"[{c.ref_id}] {c.title} ({c.source}):\n{c.snippet}" for c in cards
        )

    async def run(
        self,
        topic: str,
        on_event: Optional[EventCallback] = None,
    ) -> DebateResult:
        async def _emit(ev: DebateEvent) -> None:
            if on_event is not None:
                await on_event(ev)

        cards = self.retriever.search(topic, top_k=3)
        if self.enable_arxiv:
            try:
                arxiv_cards = await fetch_arxiv_cards(topic, max_results=2, start_ref_id=len(cards) + 1)
                cards.extend(arxiv_cards)
            except Exception:
                pass

        await _emit(DebateEvent(event_type="evidence", data={"cards": [c.model_dump() for c in cards]}))
        ev_text = self._format_evidence(cards)
        turns: List[DebateTurn] = []

        # 1. Scout
        scout_msg = await self.llm.generate(
            [
                ChatMessage(role="system", content="ROLE: SCOUT. Summarize retrieved evidence with [k] citations."),
                ChatMessage(role="user", content=f"Topic: {topic}\n\nEvidence:\n{ev_text}"),
            ]
        )
        scout_turn = DebateTurn(round_num=0, speaker="scout", content=scout_msg)
        turns.append(scout_turn)
        await _emit(DebateEvent(event_type="turn", data=scout_turn.model_dump()))

        # 2. Multi-round parallel Advocate vs Skeptic
        transcript_so_far = scout_msg
        for r in range(1, self.rounds + 1):
            adv_task = self.llm.generate(
                [
                    ChatMessage(role="system", content="ROLE: ADVOCATE. Argue in favor with [k] citations."),
                    ChatMessage(role="user", content=f"Round {r}\nTopic: {topic}\nEvidence:\n{ev_text}\nContext:\n{transcript_so_far}"),
                ]
            )
            skep_task = self.llm.generate(
                [
                    ChatMessage(role="system", content="ROLE: SKEPTIC. Challenge assumptions & edge cases with [k] citations."),
                    ChatMessage(role="user", content=f"Round {r}\nTopic: {topic}\nEvidence:\n{ev_text}\nContext:\n{transcript_so_far}"),
                ]
            )
            adv_text, skep_text = await asyncio.gather(adv_task, skep_task)

            adv_turn = DebateTurn(round_num=r, speaker="advocate", content=adv_text)
            skep_turn = DebateTurn(round_num=r, speaker="skeptic", content=skep_text)
            turns.extend([adv_turn, skep_turn])
            await _emit(DebateEvent(event_type="turn", data=adv_turn.model_dump()))
            await _emit(DebateEvent(event_type="turn", data=skep_turn.model_dump()))
            transcript_so_far += f"\n\n{adv_text}\n\n{skep_text}"

        # 3. Judge
        verdict = await self.llm.generate(
            [
                ChatMessage(role="system", content="ROLE: JUDGE. Synthesize balanced decision matrix with [k] citations."),
                ChatMessage(role="user", content=f"Topic: {topic}\nEvidence:\n{ev_text}\nDebate:\n{transcript_so_far}"),
            ]
        )
        judge_turn = DebateTurn(round_num=self.rounds + 1, speaker="judge", content=verdict)
        turns.append(judge_turn)
        await _emit(DebateEvent(event_type="turn", data=judge_turn.model_dump()))

        # 4. Citation Hallucination Verifier
        report = verify_citations([t.content for t in turns], cards)
        await _emit(DebateEvent(event_type="verifier", data=report.model_dump()))

        result = DebateResult(
            topic=topic,
            evidence=cards,
            turns=turns,
            verdict=verdict,
            citation_report=report,
        )
        await _emit(DebateEvent(event_type="final", data=result.model_dump()))
        return result

    async def stream(self, topic: str) -> AsyncGenerator[DebateEvent, None]:
        queue: asyncio.Queue[Optional[DebateEvent]] = asyncio.Queue()

        async def _push(ev: DebateEvent) -> None:
            await queue.put(ev)

        async def _worker() -> None:
            try:
                await self.run(topic=topic, on_event=_push)
            except Exception as exc:
                await queue.put(DebateEvent(event_type="error", data={"error": str(exc)}))
            finally:
                await queue.put(None)

        task = asyncio.create_task(_worker())
        try:
            while True:
                ev = await queue.get()
                if ev is None:
                    break
                yield ev
        finally:
            await task

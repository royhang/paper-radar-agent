from __future__ import annotations

import re
from typing import List

from pydantic import BaseModel, Field

from paper_radar.retriever import EvidenceCard


class CitationReport(BaseModel):
    total_citations: int
    valid_citations: List[int] = Field(default_factory=list)
    hallucinated_citations: List[int] = Field(default_factory=list)
    grounding_score: float
    passed: bool
    summary: str


def verify_citations(texts: List[str], evidence_cards: List[EvidenceCard]) -> CitationReport:
    """Audit all [k] citation markers across debate turns against retrieved EvidenceCards."""
    valid_ids = {card.ref_id for card in evidence_cards}
    found: List[int] = []
    for txt in texts:
        for raw_num in re.findall(r"\[(\d+)\]", txt):
            found.append(int(raw_num))

    if not found:
        return CitationReport(
            total_citations=0,
            valid_citations=[],
            hallucinated_citations=[],
            grounding_score=0.0,
            passed=False,
            summary="No [k] citations found; claims are ungrounded.",
        )

    valid_used = sorted({n for n in found if n in valid_ids})
    hallucinated = sorted({n for n in found if n not in valid_ids})
    valid_count = sum(1 for n in found if n in valid_ids)
    score = round((valid_count / len(found)) * 100.0, 1)
    passed = len(hallucinated) == 0 and score >= 80.0

    summary = (
        f"Verified {valid_count}/{len(found)} citations against {len(valid_ids)} evidence cards "
        f"(grounding={score}%, hallucinated={hallucinated})."
    )
    return CitationReport(
        total_citations=len(found),
        valid_citations=valid_used,
        hallucinated_citations=hallucinated,
        grounding_score=score,
        passed=passed,
        summary=summary,
    )

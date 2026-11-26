from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

import httpx
from pydantic import BaseModel


class EvidenceCard(BaseModel):
    ref_id: int
    title: str
    source: str
    snippet: str
    score: float


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+", text.lower())


class LocalKBRetriever:
    """TF-IDF-weighted Markdown evidence retriever over knowledge_base/*.md."""

    def __init__(self, kb_dir: Path) -> None:
        self.kb_dir = kb_dir.resolve()
        self._docs: List[tuple[str, str, str]] = []
        self._load_docs()

    def _load_docs(self) -> None:
        if not self.kb_dir.is_dir():
            return
        for path in sorted(self.kb_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                continue
            first_line = text.splitlines()[0].lstrip("#").strip()
            self._docs.append((first_line or path.stem, path.name, text))

    def search(self, query: str, top_k: int = 3) -> List[EvidenceCard]:
        if not self._docs:
            return []
        q_tokens = set(_tokenize(query))
        n_docs = len(self._docs)

        doc_tokens_list = [_tokenize(f"{title} {body}") for title, _, body in self._docs]
        df = {}
        for toks in doc_tokens_list:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1

        scored = []
        for idx, (title, fname, body) in enumerate(self._docs):
            toks = doc_tokens_list[idx]
            score = 0.0
            for qt in q_tokens:
                tf = toks.count(qt)
                if tf > 0:
                    idf = math.log(1.0 + (n_docs + 1) / (df.get(qt, 0) + 1))
                    score += (1.0 + math.log(tf)) * idf
            # Boost even on partial match so debate always gets grounded evidence cards
            scored.append((score + 0.01 * (n_docs - idx), title, fname, body))

        scored.sort(key=lambda item: item[0], reverse=True)
        cards: List[EvidenceCard] = []
        for ref_idx, (sc, title, fname, body) in enumerate(scored[:top_k], start=1):
            cards.append(
                EvidenceCard(
                    ref_id=ref_idx,
                    title=title,
                    source=f"knowledge_base/{fname}",
                    snippet=body[:480],
                    score=round(sc, 4),
                )
            )
        return cards


async def fetch_arxiv_cards(query: str, max_results: int = 2, start_ref_id: int = 1) -> List[EvidenceCard]:
    """Optional live arXiv Atom API fetcher (disabled by default for deterministic offline runs)."""
    url = "https://export.arxiv.org/api/query"
    params = {"search_query": f"all:{query}", "start": 0, "max_results": max_results}
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    cards: List[EvidenceCard] = []
    for idx, entry in enumerate(root.findall("atom:entry", ns), start=start_ref_id):
        title = (entry.findtext("atom:title", default="", namespaces=ns) or "").strip().replace("\n", " ")
        summary = (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip().replace("\n", " ")
        link = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        cards.append(
            EvidenceCard(
                ref_id=idx,
                title=title,
                source=link or "arXiv",
                snippet=summary[:420],
                score=1.0,
            )
        )
    return cards

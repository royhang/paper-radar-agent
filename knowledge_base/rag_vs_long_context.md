# Hybrid RAG vs Long-Context Windows

- **Long-Context Windows (128K-1M tokens)** simplify prototypes by stuffing entire repositories or PDFs into the prompt, preserving global cross-file coherence without chunking boundaries.
- **Latency & Cost Reality**: Stuffing 200K tokens on every turn increases Time-To-First-Token (TTFT), raises inference cost quadratically/linearly depending on attention and KV cache hits, and suffers from **Context Rot** (middle-context recall degradation).
- **Hybrid RAG (BM25 + Dense Vector + RRF + Rerank)** keeps active context compact (2K-8K tokens), supports millions of documents, and yields verifiable source line citations.
- **Decision Rule**: Use Long-Context for one-off deep synthesis of <100K tokens; use Hybrid RAG + Rerank for multi-turn high-QPS systems and large codebases.

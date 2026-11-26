# Agent Memory Architecture & Context Engineering

- **Short-Term Memory**: Sliding message window combined with head/tail tool output truncation keeps recent observations crisp without blowing token budgets.
- **Long-Term Memory**: Episodic findings and user preferences persisted in SQLite or vector stores avoid repeating past mistakes across sessions.
- **Prompt Prefix Stability**: Keeping system instructions and sorted tool schemas identical across turns maximizes provider KV Cache hit rates, slashing latency and cost.
- **Memory Conflict Risk**: Stale facts stored in long-term memory can poison future decisions unless records carry timestamps, namespaces, and upsert semantics.

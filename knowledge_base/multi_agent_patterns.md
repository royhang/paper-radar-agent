# Single-Agent ReAct vs Multi-Agent Orchestration

- **Single-Agent ReAct** excels when subtasks are sequential and share one compact working memory. It avoids inter-agent handoff serialization overhead and prompt duplication.
- **Multi-Agent (Planner / Executor / Reviewer or Debate)** shines when distinct roles need isolated context windows, adversarial critique, or parallel exploration (e.g., Advocate vs Skeptic).
- **Failure Modes**: Unbounded multi-agent chatter multiplies token consumption and propagates early hallucinations unless backed by a structured verifier or deterministic state machine.
- **Guidance**: Start with deterministic workflows and single ReAct loops; promote to Multi-Agent only when role separation measurably improves evaluation pass rate.

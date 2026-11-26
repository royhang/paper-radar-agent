from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Dict, List

import httpx
from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str
    content: str


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(self, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(BaseLLMClient):
    """Async OpenAI-compatible chat client supporting OpenAI, DeepSeek, Qwen, or Ollama."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 45.0,
    ) -> None:
        if not api_key:
            raise ValueError("PAPER_RADAR_API_KEY is required when provider=openai")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    async def generate(self, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        body: Dict[str, object] = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                    resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                    resp.raise_for_status()
                    data = resp.json()
                    return str(data["choices"][0]["message"]["content"] or "")
            except (httpx.HTTPError, ValueError):
                if attempt == 2:
                    raise
                await asyncio.sleep(0.5 * (2**attempt))
        return ""


class DebateMockLLMClient(BaseLLMClient):
    """Deterministic multi-persona debate synthesizer grounded strictly in retrieved [1]..[N] evidence."""

    async def generate(self, messages: List[ChatMessage], temperature: float = 0.2) -> str:
        _ = temperature
        sys_prompt = "\n".join(m.content for m in messages if m.role == "system")
        user_prompt = "\n".join(m.content for m in messages if m.role == "user")

        if "ROLE: SCOUT" in sys_prompt:
            return (
                "已聚合检索证据 [1][2]：当前技术选型争论主要集中在跨系统标准化与复用性 [1]，"
                "以及端到端延迟、Token 成本与上下文治理的工程权衡 [2]。"
            )
        if "ROLE: ADVOCATE" in sys_prompt:
            if "Round 1" in user_prompt:
                return (
                    "【正方一辩 · 架构复用与演进视角】\n"
                    "我方主张优先采用标准化协议与显式工程分层 [1]。"
                    "通过解耦工具服务端与编排宿主，团队可以跨 IDE、内部 Copilot 与自动化流水线共享能力 [1]，"
                    "同时保持核心工作上下文精简可控，避免单次请求塞入过量无关信息导致延迟飙升 [2]。"
                )
            return (
                "【正方二辩 · 回应反方质疑】\n"
                "针对反方提出的集成复杂度问题，分层采用即可化解：将核心高频内部原语留在进程内，"
                "跨团队数据库与外部连接器采用标准协议挂载 [1]，并在高频检索场景配合混合检索将上下文维持在 2K-8K tokens [2]。"
            )
        if "ROLE: SKEPTIC" in sys_prompt:
            if "Round 1" in user_prompt:
                return (
                    "【反方一辩 · 延迟预算与复杂度质疑】\n"
                    "我方提醒警惕过度抽象带来的维护与延迟代价 [1]。"
                    "引入额外进程或网络协议协商会增加生命周期管理复杂度，而原生内置调用在紧耦合循环中延迟更低 [1]；"
                    "若分块边界切分不当，单纯依赖检索同样可能丢失跨文件全局语境 [2]。"
                )
            return (
                "【反方二辩 · 边界条件反驳】\n"
                "若团队规模较小且任务偏一次性全量分析（<100K tokens），直接长上下文或单 Agent 循环往往开发更快 [2][3]，"
                "无需一开始就上重型多智能体或复杂协议栈 [3]。"
            )
        if "ROLE: JUDGE" in sys_prompt:
            return (
                "### 裁判总结与工程决策矩阵\n"
                "- **结论建议**：采用**渐进式混合架构**——先用紧凑循环跑通闭环 [3]，再按场景边界拆分。\n"
                "- **何时选正方路线**：多团队复用连接器、高 QPS 且文档/代码规模大、需要可追溯行级引用时 [1][2]。\n"
                "- **何时选反方路线**：低延迟内部高频原语、一次性 <100K tokens 全局综合分析或小型单兵工具 [1][2][3]。\n"
                "- **落地检查点**：用黄金评测集对比延迟、Recall 与 Pass Rate，再决定是否引入更多智能体角色 [3]。"
            )
        return "Grounded response based on evidence [1]."

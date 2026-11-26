# PaperRadar-Agent

> **Multi-Agent Deep Research & Roundtable Debate Studio** — 结合 **Scout 证据检索 + 正反双智能体并行辩论 (`asyncio.gather`) + Judge 决策矩阵 + Citation Hallucination Verifier**，并附带双栏实时 SSE 辩论台 Web UI。

[![CI](https://github.com/royhang/paper-radar-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/royhang/paper-radar-agent/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 核心架构 (Architecture)

```mermaid
flowchart LR
    Q[Research / Design Topic] --> R[Scout + LocalKB / Optional arXiv]
    R --> E[(Evidence Cards 1..N)]
    E --> P1[Advocate 正方]
    E --> P2[Skeptic 反方]
    P1 <-->|2 Rounds asyncio.gather| P2
    P1 --> J[Judge 决策矩阵]
    P2 --> J
    J --> V[Citation Hallucination Verifier]
    V --> UI[FastAPI SSE Dual-Column Arena]
```

### 为什么这个项目有意思？
- **对抗式多智能体（Adversarial Multi-Agent）**：很多系统只用一个模型生成片面总结；`PaperRadar` 让 **Advocate**（架构演进派）和 **Skeptic**（工程成本与风险派）基于同一组证据卡片并行辩论两轮，再由 **Judge** 输出何时选正方、何时选反方的工程决策矩阵。
- **引用幻觉核验器（Citation Hallucination Verifier）**：自动提取所有 `[1][2]` 引用编号，核对是否在检索证据池 `[1..N]` 内，拦截大模型编造不存在文献的幻觉（计算 `grounding_score`）。
- **零门槛离线体验 + 一键切真实模型**：内置 `DebateMockLLMClient` 与技术知识库可直接跑通；配置 `.env` 后即可无缝切换 OpenAI / DeepSeek / 通义千问，并支持开启实时 arXiv Atom API 论文检索。

---

## 快速开始 (Quickstart)

```bash
git clone https://github.com/royhang/paper-radar-agent.git
cd paper-radar-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 运行全部测试
pytest -v

# 命令行运行一场圆桌辩论
paper-radar debate "Should production agents standardize on MCP or direct Function Calling?"

# 启动双栏 SSE 辩论台 Web UI
paper-radar serve --port 8001
# 浏览器打开 http://127.0.0.1:8001
```

### 接入真实 LLM 与在线 arXiv 检索
```bash
cp .env.example .env
# 设置 PAPER_RADAR_LLM_PROVIDER=openai、PAPER_RADAR_API_KEY、PAPER_RADAR_BASE_URL
# 如需实时抓取 arXiv 论文摘要：PAPER_RADAR_ENABLE_ARXIV=true
```

---

## 实测验证结果 (Offline Verified)

- `pytest -v`：**4 / 4 项测试通过**（本地知识库检索、虚假引用 `[99]` 拦截、两轮并发辩论、FastAPI + SSE 推流）。
- `paper-radar debate` 实测引用核验：**`22/22` 引用全部对齐证据卡片（`grounding=100.0%`，`hallucinated=[]`）**。


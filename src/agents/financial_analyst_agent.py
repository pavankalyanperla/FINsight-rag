"""
financial_analyst_agent.py
──────────────────────────
Agentic AI workflow – FinSight's multi-step Financial Analyst Agent.

The agent receives a high-level research task (e.g. "Analyse the credit
risk profile of Company X") and autonomously:

  Step 1  – Decompose the task into sub-questions
  Step 2  – Retrieve evidence for each sub-question from Endee
  Step 3  – Synthesise a structured analyst report with risk ratings

This demonstrates an agentic AI pattern where vector search is a core
capability invoked repeatedly within an LLM-driven reasoning loop.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

import anthropic
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

DEFAULT_INDEX = "finsight_docs"

_DECOMPOSE_SYSTEM = """\
You are a senior financial analyst. Given a research task, decompose it into
3–6 precise sub-questions that can be answered from financial documents.
Return ONLY a JSON array of strings. No preamble, no markdown fences.
Example: ["What is the revenue trend?", "What are the key risk factors?"]
"""

_SYNTHESIS_SYSTEM = """\
You are a senior financial analyst writing a structured research report.
Use ONLY the evidence provided. Be precise with numbers and cite sources.
Structure your report with these sections:
1. Executive Summary
2. Key Findings (with sub-sections per topic)
3. Risk Assessment (rate each risk: Low / Medium / High / Critical)
4. Investment / Credit Recommendation
5. Caveats & Data Gaps
"""


@dataclass
class AgentResult:
    task: str
    sub_questions: list[str] = field(default_factory=list)
    evidence: dict[str, list[dict]] = field(default_factory=dict)
    report: str = ""
    sources_used: list[str] = field(default_factory=list)


class FinancialAnalystAgent:
    """
    Agentic workflow that uses Endee for iterative retrieval.

    Usage
    -----
    agent = FinancialAnalystAgent()
    result = agent.run("Perform a credit risk analysis of HDFC Bank Q4 2024")
    print(result.report)
    """

    def __init__(
        self,
        index_name: str = DEFAULT_INDEX,
        top_k_per_question: int = 4,
    ) -> None:
        self.index_name = index_name
        self.top_k = top_k_per_question
        self._llm = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    # ------------------------------------------------------------------ #

    def run(self, task: str, verbose: bool = True) -> AgentResult:
        result = AgentResult(task=task)

        if verbose:
            print(f"\n🤖 FinSight Agent | Task: {task}")
            print("─" * 60)

        # Step 1: Decompose
        result.sub_questions = self._decompose(task)
        if verbose:
            print(f"\n📋 Sub-questions ({len(result.sub_questions)}):")
            for i, q in enumerate(result.sub_questions, 1):
                print(f"  {i}. {q}")

        # Step 2: Retrieve evidence for each sub-question
        if verbose:
            print("\n🔍 Retrieving evidence from Endee...")
        all_sources: set[str] = set()
        for q in result.sub_questions:
            hits = self._retrieve(q)
            result.evidence[q] = hits
            for h in hits:
                src = h.get("metadata", {}).get("source", "")
                if src:
                    all_sources.add(src)
            if verbose:
                print(f"  ✓ '{q[:60]}...' → {len(hits)} chunks")

        result.sources_used = list(all_sources)

        # Step 3: Synthesise report
        if verbose:
            print("\n📝 Synthesising analyst report...")
        result.report = self._synthesise(task, result.sub_questions, result.evidence)

        if verbose:
            print("\n✅ Report generated!")

        return result

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _decompose(self, task: str) -> list[str]:
        """Ask Claude to break the task into sub-questions."""
        import json

        resp = self._llm.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            system=_DECOMPOSE_SYSTEM,
            messages=[{"role": "user", "content": task}],
        )
        raw = resp.content[0].text.strip()
        # Strip accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        try:
            questions = json.loads(raw)
            if isinstance(questions, list):
                return [str(q) for q in questions]
        except Exception:
            logger.warning("Failed to parse sub-questions JSON: %s", raw)
        return [task]

    def _retrieve(self, question: str) -> list[dict[str, Any]]:
        """Retrieve relevant chunks from Endee for a single sub-question."""
        from src.utils.embedder import get_embedder
        from src.utils.endee_client import EndeeClient

        embedder = get_embedder()
        vec = embedder.embed(question)
        client = EndeeClient()
        return client.search(self.index_name, vec, top_k=self.top_k)

    def _synthesise(
        self,
        task: str,
        sub_questions: list[str],
        evidence: dict[str, list[dict[str, Any]]],
    ) -> str:
        """Build the final analyst report using all retrieved evidence."""

        # Format evidence blocks
        evidence_text_parts: list[str] = []
        for q, hits in evidence.items():
            snippets = []
            for h in hits:
                meta = h.get("metadata", {})
                snippets.append(
                    f"  [Source: {meta.get('source','?')} | score: {h.get('score',0):.3f}]\n"
                    f"  {meta.get('text','')[:400]}"
                )
            block = f"### Sub-question: {q}\n" + "\n".join(snippets)
            evidence_text_parts.append(block)

        evidence_text = "\n\n".join(evidence_text_parts)

        prompt = (
            f"Research Task: {task}\n\n"
            f"<evidence>\n{evidence_text}\n</evidence>\n\n"
            "Write a comprehensive, structured analyst report."
        )

        resp = self._llm.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2048,
            system=_SYNTHESIS_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

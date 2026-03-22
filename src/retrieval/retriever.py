"""
retriever.py
────────────
Retrieval engine for FinSight RAG.

Two retrieval modes
───────────────────
1. ``semantic_search``  – pure nearest-neighbour lookup in Endee
2. ``rag_query``        – retrieval + Anthropic Claude generation
                          (Retrieval-Augmented Generation)

The module also exposes:
* ``risk_clause_search`` – finds clauses semantically similar to a
  known risky pattern (e.g. "acceleration clause on default")
* ``compare_documents``  – side-by-side semantic diff of two documents
"""

from __future__ import annotations

import logging
import os
from typing import Any

import anthropic
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

TOP_K = int(os.getenv("RAG_TOP_K", 5))
DEFAULT_INDEX = "finsight_docs"

# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

def _format_context(hits: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "unknown")
        doc_type = meta.get("doc_type", "")
        text = meta.get("text", "")
        score = hit.get("score", 0.0)
        parts.append(
            f"[Source {i}: {source} | type: {doc_type} | relevance: {score:.3f}]\n{text}"
        )
    return "\n\n---\n\n".join(parts)


_SYSTEM_PROMPT = """\
You are FinSight, an expert AI financial analyst assistant.
You answer questions about financial documents using ONLY the context provided.
Always cite the source document name when referencing specific data.
If the context does not contain enough information, say so clearly.
Present numbers, percentages, and financial ratios precisely.
Flag any risk factors, red flags, or compliance concerns you notice.
"""


# ──────────────────────────────────────────────────────────────────────────────
# Core retrieval functions
# ──────────────────────────────────────────────────────────────────────────────

def semantic_search(
    query: str,
    top_k: int = TOP_K,
    index_name: str = DEFAULT_INDEX,
    doc_type_filter: str | None = None,
) -> list[dict[str, Any]]:
    """
    Pure semantic search – returns ranked chunks from Endee.

    Parameters
    ----------
    query           : natural language query
    top_k           : number of results
    index_name      : Endee index
    doc_type_filter : optional – restrict to a doc type e.g. "annual_report"
    """
    from src.utils.embedder import get_embedder
    from src.utils.endee_client import EndeeClient

    embedder = get_embedder()
    query_vec = embedder.embed(query)

    client = EndeeClient()
    filters = {"doc_type": doc_type_filter} if doc_type_filter else None
    hits = client.search(index_name, query_vec, top_k=top_k, filters=filters)
    return hits


def rag_query(
    question: str,
    top_k: int = TOP_K,
    index_name: str = DEFAULT_INDEX,
    doc_type_filter: str | None = None,
    conversation_history: list[dict] | None = None,
) -> dict[str, Any]:
    """
    RAG pipeline: retrieve relevant chunks → generate grounded answer.

    Returns
    -------
    {
        "answer":   str,
        "sources":  [{"source": str, "doc_type": str, "score": float}, ...],
        "context":  str   # raw context fed to the LLM
    }
    """
    # 1. Retrieve
    hits = semantic_search(question, top_k=top_k, index_name=index_name,
                           doc_type_filter=doc_type_filter)
    if not hits:
        return {
            "answer": "No relevant documents found. Please ingest financial documents first.",
            "sources": [],
            "context": "",
        }

    context = _format_context(hits)

    # 2. Build messages
    messages: list[dict] = []
    if conversation_history:
        messages.extend(conversation_history)

    user_content = (
        f"<financial_context>\n{context}\n</financial_context>\n\n"
        f"Question: {question}"
    )
    messages.append({"role": "user", "content": user_content})

    # 3. Generate with Claude
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=int(os.getenv("MAX_RESPONSE_TOKENS", 1024)),
        system=_SYSTEM_PROMPT,
        messages=messages,
    )
    answer = response.content[0].text

    sources = [
        {
            "source": h.get("metadata", {}).get("source", "unknown"),
            "doc_type": h.get("metadata", {}).get("doc_type", ""),
            "score": round(h.get("score", 0.0), 4),
        }
        for h in hits
    ]

    return {"answer": answer, "sources": sources, "context": context}


# ──────────────────────────────────────────────────────────────────────────────
# Specialised financial retrieval
# ──────────────────────────────────────────────────────────────────────────────

RISKY_CLAUSE_PATTERNS = [
    "acceleration clause upon default",
    "cross-default provisions with subsidiaries",
    "material adverse change clause",
    "negative pledge restriction on assets",
    "debt-to-equity covenant breach",
    "change of control provision",
    "prepayment penalty on early repayment",
    "interest rate step-up on downgrade",
]


def risk_clause_search(
    clause_text: str | None = None,
    pattern_name: str | None = None,
    top_k: int = 5,
    index_name: str = DEFAULT_INDEX,
) -> dict[str, Any]:
    """
    Search for chunks semantically similar to a risky financial clause.

    Either provide a custom ``clause_text`` or choose a ``pattern_name``
    from the built-in risky patterns.
    """
    if clause_text is None and pattern_name is None:
        raise ValueError("Provide either clause_text or pattern_name")

    if clause_text is None:
        # find matching pattern
        matches = [p for p in RISKY_CLAUSE_PATTERNS if pattern_name.lower() in p.lower()]
        clause_text = matches[0] if matches else pattern_name

    hits = semantic_search(clause_text, top_k=top_k, index_name=index_name)
    return {
        "query_clause": clause_text,
        "matches": hits,
    }


def compare_documents(
    topic: str,
    doc_a: str,
    doc_b: str,
    index_name: str = DEFAULT_INDEX,
) -> dict[str, Any]:
    """
    Semantic comparison of two documents on a specific financial topic.

    Retrieves the most relevant passage from each document and asks Claude
    to generate a structured comparison.
    """
    from src.utils.embedder import get_embedder
    from src.utils.endee_client import EndeeClient

    embedder = get_embedder()
    query_vec = embedder.embed(topic)
    client = EndeeClient()

    def _get_top(source_name: str) -> str:
        hits = client.search(index_name, query_vec, top_k=3)
        relevant = [
            h for h in hits
            if source_name.lower() in h.get("metadata", {}).get("source", "").lower()
        ]
        if not relevant:
            return "No relevant passages found."
        return relevant[0]["metadata"]["text"]

    passage_a = _get_top(doc_a)
    passage_b = _get_top(doc_b)

    prompt = (
        f"Compare these two financial document passages on the topic: **{topic}**\n\n"
        f"Document A ({doc_a}):\n{passage_a}\n\n"
        f"Document B ({doc_b}):\n{passage_b}\n\n"
        "Provide a structured comparison covering: key similarities, differences, "
        "risk implications, and a brief conclusion on which appears stronger."
    )

    anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    response = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )

    return {
        "topic": topic,
        "doc_a": {"name": doc_a, "passage": passage_a},
        "doc_b": {"name": doc_b, "passage": passage_b},
        "comparison": response.content[0].text,
    }

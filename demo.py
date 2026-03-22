#!/usr/bin/env python3
"""
demo.py
───────
End-to-end demonstration of FinSight RAG.

Run after starting Endee:
    python demo.py

Requires:
    - Endee running on localhost:8080
    - ANTHROPIC_API_KEY set in .env
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

load_dotenv()
console = Console()

SAMPLE_DIR = Path("data/sample_docs")
INDEX_NAME = "finsight_demo"

DEMO_QUESTIONS = [
    "What is the GNPA ratio of NICB and how has it changed from last year?",
    "What are the key risk factors disclosed in the annual report?",
    "What does the RBI circular say about prepayment penalties in microfinance loans?",
    "How is the bank's microfinance portfolio performing and what stress has been seen?",
    "What is the Capital Adequacy Ratio and CET1 ratio of the bank?",
]

RISK_QUERIES = [
    "concentration of loans in single sector leading to portfolio stress",
    "borrower overleveraging multiple loans default risk",
]


def check_endee() -> bool:
    from src.utils.endee_client import EndeeClient
    client = EndeeClient()
    if client.ping():
        rprint("[bold green]✓ Endee is running[/]")
        return True
    rprint("[bold red]✗ Endee not reachable. Please start Endee first.[/]")
    rprint("  See README for startup instructions.")
    return False


def check_api_key() -> bool:
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if key and key != "your_anthropic_api_key_here":
        rprint("[bold green]✓ Anthropic API key found[/]")
        return True
    rprint("[bold yellow]⚠ ANTHROPIC_API_KEY not set – skipping LLM steps[/]")
    return False


def ingest_samples():
    from src.ingestion.ingest import ingest_document

    console.print(Rule("[bold cyan]Step 1: Ingesting Sample Financial Documents[/]"))

    doc_types = {
        "nicb_annual_report_fy2024.txt": "annual_report",
        "nicb_q4_earnings_call_fy2024.txt": "earnings_call",
        "rbi_mfi_circular_2024_demo.txt": "rbi_circular",
    }

    for fname, dtype in doc_types.items():
        fpath = SAMPLE_DIR / fname
        if not fpath.exists():
            rprint(f"[yellow]Skipping missing file: {fname}[/]")
            continue
        with console.status(f"Ingesting {fname}…"):
            n = ingest_document(fpath, doc_type=dtype, index_name=INDEX_NAME)
        rprint(f"  ✓ [cyan]{fname}[/] → [bold]{n}[/] chunks")

    rprint()


def demo_semantic_search():
    from src.retrieval.retriever import semantic_search

    console.print(Rule("[bold cyan]Step 2: Semantic Search Demo[/]"))
    query = "microfinance portfolio stress overleveraging borrowers"
    rprint(f"Query: [italic]{query}[/]\n")

    hits = semantic_search(query, top_k=3, index_name=INDEX_NAME)
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        text = meta.get("text", "")[:200]
        source = meta.get("source", "?")
        score = hit.get("score", 0)
        console.print(
            Panel(f"{text}…", title=f"#{i} {source} | score={score:.4f}", border_style="dim")
        )
    rprint()


def demo_rag(has_api: bool):
    from src.retrieval.retriever import semantic_search, rag_query

    console.print(Rule("[bold cyan]Step 3: RAG Q&A Demo[/]"))

    for q in DEMO_QUESTIONS[:2]:
        rprint(f"\n❓ [bold]{q}[/]")
        if has_api:
            result = rag_query(q, top_k=4, index_name=INDEX_NAME)
            console.print(Panel(result["answer"], border_style="green"))
            srcs = ", ".join(s["source"] for s in result["sources"])
            rprint(f"[dim]Sources: {srcs}[/]")
        else:
            hits = semantic_search(q, top_k=2, index_name=INDEX_NAME)
            rprint("[dim](LLM generation skipped – showing top chunk)[/]")
            if hits:
                rprint(hits[0].get("metadata", {}).get("text", "")[:300] + "…")

    rprint()


def demo_risk_search():
    from src.retrieval.retriever import risk_clause_search

    console.print(Rule("[bold cyan]Step 4: Risk Clause Detection[/]"))

    for clause in RISK_QUERIES:
        rprint(f"\n⚠  Risk pattern: [italic red]{clause}[/]")
        result = risk_clause_search(clause_text=clause, top_k=2, index_name=INDEX_NAME)
        for hit in result["matches"]:
            meta = hit.get("metadata", {})
            rprint(
                f"  Match in [cyan]{meta.get('source','?')}[/] "
                f"(score={hit.get('score',0):.4f}): "
                f"{meta.get('text','')[:150]}…"
            )
    rprint()


def demo_agent(has_api: bool):
    if not has_api:
        rprint("[yellow]Skipping agent demo (no API key).[/]")
        return

    from src.agents.financial_analyst_agent import FinancialAnalystAgent

    console.print(Rule("[bold cyan]Step 5: Agentic Analyst Report[/]"))

    task = "Analyse the credit risk profile of Northern India Commercial Bank based on available documents"
    rprint(f"Task: [italic]{task}[/]\n")

    agent = FinancialAnalystAgent(index_name=INDEX_NAME)
    result = agent.run(task, verbose=True)

    console.print(Panel(result.report[:1500] + "…\n[dim](truncated)[/]",
                        title="📊 Analyst Report (preview)", border_style="blue"))
    rprint()


def main():
    console.print(Panel.fit(
        "[bold blue]FinSight RAG[/bold blue]\n"
        "AI-powered Financial Document Intelligence\n"
        "[dim]Powered by Endee Vector Database + Claude AI[/dim]",
        border_style="blue",
    ))
    rprint()

    if not check_endee():
        sys.exit(1)
    has_api = check_api_key()
    rprint()

    ingest_samples()
    demo_semantic_search()
    demo_rag(has_api)
    demo_risk_search()
    demo_agent(has_api)

    console.print(Rule("[bold green]Demo Complete![/bold green]"))
    rprint(
        "\n[bold]Try the CLI:[/]\n"
        "  python cli.py ask 'What is the capital adequacy ratio?' --index finsight_demo\n"
        "  python cli.py risk --pattern 'concentration risk'\n"
        "  python cli.py agent 'Assess regulatory compliance risk of NICB'\n"
    )


if __name__ == "__main__":
    main()

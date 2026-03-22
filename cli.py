"""
cli.py
──────
FinSight RAG – Command-Line Interface

Commands
────────
  ingest      Ingest financial documents into Endee
  ask         RAG query – ask a question about your documents
  search      Pure semantic search (no generation)
  risk        Search for risky financial clauses
  agent       Run the agentic Financial Analyst on a research task
  status      Check Endee connection and index status
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich import print as rprint
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()
app = typer.Typer(
    name="finsight",
    help="🏦 FinSight RAG – AI-powered Financial Document Intelligence",
    add_completion=False,
)
console = Console()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "WARNING"))


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _check_endee() -> bool:
    from src.utils.endee_client import EndeeClient
    client = EndeeClient()
    ok = client.ping()
    if not ok:
        rprint("[bold red]✗ Cannot reach Endee.[/] Is it running? See README for setup.")
    return ok


# ──────────────────────────────────────────────────────────────────────────────
# Commands
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def status():
    """Check Endee connection and list available indexes."""
    from src.utils.endee_client import EndeeClient

    client = EndeeClient()
    if client.ping():
        rprint("[bold green]✓ Endee is running[/]")
        indexes = client.list_indexes()
        if indexes:
            table = Table("Index Name", title="Available Indexes")
            for idx in indexes:
                table.add_row(idx)
            console.print(table)
        else:
            rprint("[yellow]No indexes yet. Use [bold]finsight ingest[/] to get started.[/]")
    else:
        rprint("[bold red]✗ Endee is not reachable[/]")
        raise typer.Exit(1)


@app.command()
def ingest(
    path: str = typer.Argument(..., help="Path to file or directory"),
    doc_type: str = typer.Option("general", "--type", "-t",
                                  help="Document type: annual_report | earnings_call | loan_agreement | rbi_circular | general"),
    index: str = typer.Option("finsight_docs", "--index", "-i", help="Endee index name"),
):
    """Ingest financial documents into the Endee vector database."""
    if not _check_endee():
        raise typer.Exit(1)

    from src.ingestion.ingest import ingest_document, ingest_directory

    p = Path(path)
    with console.status(f"[bold cyan]Ingesting {p.name}…[/]"):
        if p.is_dir():
            results = ingest_directory(p, doc_type=doc_type, index_name=index)
            table = Table("File", "Chunks", title="Ingestion Results")
            for fname, n in results.items():
                table.add_row(fname, str(n))
            console.print(table)
        else:
            n = ingest_document(p, doc_type=doc_type, index_name=index)
            rprint(f"[bold green]✓[/] Ingested [cyan]{p.name}[/] → [bold]{n}[/] chunks")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Your financial question"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of chunks to retrieve"),
    index: str = typer.Option("finsight_docs", "--index", "-i"),
    doc_type: str = typer.Option(None, "--type", "-t", help="Filter by document type"),
    show_sources: bool = typer.Option(True, "--sources/--no-sources"),
):
    """Ask a question about your financial documents (RAG)."""
    if not _check_endee():
        raise typer.Exit(1)

    from src.retrieval.retriever import rag_query

    with console.status("[bold cyan]Retrieving & generating answer…[/]"):
        result = rag_query(
            question,
            top_k=top_k,
            index_name=index,
            doc_type_filter=doc_type,
        )

    console.print(Panel(result["answer"], title="🤖 FinSight Answer", border_style="green"))

    if show_sources and result["sources"]:
        table = Table("Source", "Type", "Relevance", title="📄 Sources")
        for s in result["sources"]:
            table.add_row(s["source"], s["doc_type"], f"{s['score']:.4f}")
        console.print(table)


@app.command()
def search(
    query: str = typer.Argument(..., help="Semantic search query"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    index: str = typer.Option("finsight_docs", "--index", "-i"),
    doc_type: str = typer.Option(None, "--type", "-t"),
):
    """Pure semantic search – no generation, just ranked results."""
    if not _check_endee():
        raise typer.Exit(1)

    from src.retrieval.retriever import semantic_search

    with console.status("[bold cyan]Searching Endee…[/]"):
        hits = semantic_search(query, top_k=top_k, index_name=index, doc_type_filter=doc_type)

    if not hits:
        rprint("[yellow]No results found.[/]")
        return

    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        score = hit.get("score", 0)
        text = meta.get("text", "")[:300]
        source = meta.get("source", "?")
        console.print(
            Panel(
                f"[dim]{text}…[/]",
                title=f"[bold cyan]#{i}[/]  {source}  [green]score={score:.4f}[/]",
                border_style="dim",
            )
        )


@app.command()
def risk(
    clause: str = typer.Argument(
        None, help="Custom clause text to search for (or use --pattern)"
    ),
    pattern: str = typer.Option(None, "--pattern", "-p",
                                 help="Built-in risky clause pattern name"),
    top_k: int = typer.Option(5, "--top-k", "-k"),
    index: str = typer.Option("finsight_docs", "--index", "-i"),
    list_patterns: bool = typer.Option(False, "--list", "-l",
                                        help="List built-in risky clause patterns"),
):
    """Search documents for risky financial clauses."""
    from src.retrieval.retriever import RISKY_CLAUSE_PATTERNS, risk_clause_search

    if list_patterns:
        rprint("[bold yellow]Built-in risky clause patterns:[/]")
        for p in RISKY_CLAUSE_PATTERNS:
            rprint(f"  • {p}")
        return

    if not _check_endee():
        raise typer.Exit(1)

    with console.status("[bold red]Scanning for risky clauses…[/]"):
        result = risk_clause_search(
            clause_text=clause, pattern_name=pattern, top_k=top_k, index_name=index
        )

    rprint(f"\n[bold red]⚠ Risk Search:[/] [cyan]{result['query_clause']}[/]\n")
    for i, hit in enumerate(result["matches"], 1):
        meta = hit.get("metadata", {})
        score = hit.get("score", 0)
        text = meta.get("text", "")[:350]
        source = meta.get("source", "?")
        console.print(
            Panel(
                text,
                title=f"Match #{i} | {source} | relevance: {score:.4f}",
                border_style="red",
            )
        )


@app.command()
def agent(
    task: str = typer.Argument(..., help="Research task e.g. 'Analyse credit risk of Company X'"),
    index: str = typer.Option("finsight_docs", "--index", "-i"),
    output: str = typer.Option(None, "--output", "-o", help="Save report to file"),
):
    """
    Run the agentic Financial Analyst on a complex research task.

    The agent decomposes the task, retrieves evidence from Endee,
    and generates a structured analyst report.
    """
    if not _check_endee():
        raise typer.Exit(1)

    from src.agents.financial_analyst_agent import FinancialAnalystAgent

    analyst = FinancialAnalystAgent(index_name=index)
    result = analyst.run(task, verbose=True)

    console.print("\n")
    console.print(Panel(result.report, title="📊 Analyst Report", border_style="bold blue"))

    if result.sources_used:
        rprint(f"\n[dim]Sources consulted: {', '.join(result.sources_used)}[/]")

    if output:
        Path(output).write_text(result.report, encoding="utf-8")
        rprint(f"\n[green]Report saved to {output}[/]")


if __name__ == "__main__":
    app()

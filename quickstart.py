"""
quickstart.py
─────────────
Minimal quickstart — run this first to verify your setup
works end-to-end with the Endee vector database.

Steps:
  1. Ping Endee
  2. Create a test index
  3. Embed + upsert 3 sample sentences
  4. Search and verify results
  5. Clean up

Run: python quickstart.py
"""

import sys
from dotenv import load_dotenv

load_dotenv()


def main():
    print("\n🔧 FinSight RAG — Quickstart Check\n" + "=" * 40)

    # ── 1. Ping Endee ─────────────────────────────────────────────────────────
    print("\n[1/5] Pinging Endee...")
    from src.utils.endee_client import EndeeClient
    client = EndeeClient()
    if not client.ping():
        print("✗  Cannot reach Endee on localhost:8080")
        print("   → Start it with: docker compose up -d")
        sys.exit(1)
    print("✓  Endee is running")

    # ── 2. Create test index ──────────────────────────────────────────────────
    print("\n[2/5] Setting up test index...")
    from src.utils.embedder import get_embedder
    embedder = get_embedder()
    print(f"✓  Embedding model loaded (dim={embedder.dim})")

    INDEX = "finsight_quickstart_test"
    if client.index_exists(INDEX):
        client.delete_index(INDEX)
    client.create_index(INDEX, dim=embedder.dim, distance="cosine")
    print(f"✓  Index '{INDEX}' created")

    # ── 3. Embed + upsert ─────────────────────────────────────────────────────
    print("\n[3/5] Embedding & upserting sample financial sentences...")
    sentences = [
        "The bank's Gross NPA ratio improved to 2.4%, reflecting better asset quality.",
        "Microfinance portfolio showed elevated stress with PAR30 at 4.2%.",
        "Capital Adequacy Ratio stands at 16.8%, well above the regulatory minimum.",
    ]
    vectors = embedder.embed_batch(sentences)
    records = [
        {"id": f"qs_{i}", "vector": v, "metadata": {"text": s}}
        for i, (s, v) in enumerate(zip(sentences, vectors))
    ]
    client.upsert(INDEX, records)
    print(f"✓  Upserted {len(records)} vectors into Endee")

    # ── 4. Search ─────────────────────────────────────────────────────────────
    print("\n[4/5] Running semantic search...")
    query = "What is the non-performing loan ratio?"
    q_vec = embedder.embed(query)
    hits = client.search(INDEX, q_vec, top_k=2)

    print(f"   Query: '{query}'")
    for i, hit in enumerate(hits, 1):
        score = hit.get("score", 0)
        text = hit.get("metadata", {}).get("text", "")
        print(f"   #{i} (score={score:.4f}): {text}")

    assert len(hits) > 0, "Search returned no results!"
    print("✓  Semantic search working correctly")

    # ── 5. Cleanup ────────────────────────────────────────────────────────────
    print("\n[5/5] Cleaning up test index...")
    client.delete_index(INDEX)
    print(f"✓  Test index '{INDEX}' deleted")

    print("\n" + "=" * 40)
    print("✅  All checks passed! FinSight RAG is ready.")
    print("\nNext steps:")
    print("  python demo.py                     # Full demo")
    print("  python cli.py ingest data/sample_docs/ --type annual_report")
    print("  python cli.py ask 'What is the GNPA ratio?'")
    print("  python cli.py agent 'Analyse credit risk'\n")


if __name__ == "__main__":
    main()

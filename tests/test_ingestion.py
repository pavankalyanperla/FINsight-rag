"""
tests/test_ingestion.py
───────────────────────
Unit tests for the ingestion pipeline (no Endee or network required).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ingestion.ingest import clean_text, chunk_text


def test_clean_text_collapses_whitespace():
    raw = "Hello   World\n\n\n\nLine 2"
    cleaned = clean_text(raw)
    assert "\n\n\n" not in cleaned
    assert "Hello" in cleaned


def test_chunk_text_basic():
    words = " ".join([f"word{i}" for i in range(1000)])
    chunks = chunk_text(words, chunk_size=100, overlap=10)
    # Each chunk should have roughly 100 words
    for chunk in chunks:
        assert len(chunk.split()) <= 105  # allow small overshoot


def test_chunk_text_overlap():
    words = " ".join([f"w{i}" for i in range(300)])
    chunks = chunk_text(words, chunk_size=100, overlap=20)
    # Verify overlap: last words of chunk N should appear in chunk N+1
    if len(chunks) >= 2:
        tail_of_first = set(chunks[0].split()[-20:])
        head_of_second = set(chunks[1].split()[:20])
        assert len(tail_of_first & head_of_second) > 0


def test_chunk_text_non_empty():
    result = chunk_text("", chunk_size=100, overlap=10)
    assert result == [] or all(c.strip() for c in result)


if __name__ == "__main__":
    test_clean_text_collapses_whitespace()
    test_chunk_text_basic()
    test_chunk_text_overlap()
    test_chunk_text_non_empty()
    print("All tests passed ✓")

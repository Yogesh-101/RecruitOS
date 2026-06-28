"""Tests for honeypot detection."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.honeypot import honeypot_score


@pytest.fixture
def sample_candidates():
    with open("data/sample_candidates.json") as f:
        return json.load(f)


def test_honeypot_score_bounded(sample_candidates):
    for c in sample_candidates:
        score = honeypot_score(c)
        assert 0.0 <= score <= 1.0


def test_title_skill_mismatch_flagged(sample_candidates):
    """Non-tech title with many AI skills should have elevated honeypot score."""
    flagged = []
    for c in sample_candidates:
        title = c["profile"]["current_title"].lower()
        ai_count = sum(
            1 for s in c["skills"]
            if any(k in s["name"].lower() for k in ["llm", "nlp", "embedding", "pytorch", "rag", "vector"])
        )
        if title in {"hr manager", "accountant", "graphic designer"} and ai_count >= 6:
            flagged.append(honeypot_score(c))
    if flagged:
        assert max(flagged) >= 0.14  # at least one flag out of 7

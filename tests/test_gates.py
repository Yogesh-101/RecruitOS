"""Tests for Stage 1 hard gates."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.gates import apply_gates
from src.jd_parser import load_config


@pytest.fixture
def config():
    return load_config("config/jd_requirements.yaml")


@pytest.fixture
def sample_candidates():
    with open("data/sample_candidates.json") as f:
        return json.load(f)


def test_trap_title_with_ai_skills_disqualified(config, sample_candidates):
    """HR Manager with many AI skills should get gate score 0."""
    for c in sample_candidates:
        title = c["profile"]["current_title"].lower()
        ai_count = sum(
            1 for s in c["skills"]
            if any(k in s["name"].lower() for k in ["llm", "nlp", "embedding", "pytorch", "rag"])
        )
        if title == "hr manager" and ai_count >= 5:
            assert apply_gates(c, config) == 0.0


def test_tech_titles_pass_gates(config, sample_candidates):
    """Technical-titled candidates should pass gates with positive score."""
    passed = 0
    for c in sample_candidates:
        title = c["profile"]["current_title"].lower()
        if any(t in title for t in [
            "engineer", "scientist", "developer", "ml", "ai", "data",
            "recommendation", "nlp",
        ]):
            score = apply_gates(c, config)
            if score > 0.1:
                passed += 1
    assert passed > 0


def test_gate_scores_bounded(config, sample_candidates):
    for c in sample_candidates:
        score = apply_gates(c, config)
        assert 0.0 <= score <= 1.0

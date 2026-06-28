"""Wraps the official challenge validator."""

import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

VALIDATOR = Path(
    "/home/yogesh/Documents/[PUB] India_runs_data_and_ai_challenge"
    "/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"
    "/validate_submission.py"
)


def _import_validator():
    import importlib.util
    spec = importlib.util.spec_from_file_location("validate_submission", VALIDATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sample_submission_valid():
    """Official sample submission should pass format validation."""
    mod = _import_validator()
    sample = VALIDATOR.parent / "sample_submission.csv"
    errors = mod.validate_submission(str(sample))
    assert errors == [], f"Sample submission errors: {errors}"


def test_output_monotonic_scores(tmp_path):
    """Our output writer should produce monotonically non-increasing scores."""
    import csv
    from src.output import write_submission

    ranked = [
        ("CAND_0000001", 0.99, "reason 1"),
        ("CAND_0000002", 0.95, "reason 2"),
        ("CAND_0000003", 0.90, "reason 3"),
    ]
    out = tmp_path / "test.csv"
    write_submission(ranked, str(out), top_k=3)

    with open(out) as f:
        rows = list(csv.DictReader(f))
    scores = [float(r["score"]) for r in rows]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1]
    assert len(rows) == 3

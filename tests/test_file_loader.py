"""Tests for multi-format file loader."""

import csv
import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.file_loader import load_candidates_from_path, load_candidates_from_upload


def test_load_json_array():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump([{"candidate_id": "CAND_0000001", "profile": {"headline": "AI Engineer"}}], f)
        path = f.name
    try:
        data = load_candidates_from_path(path)
        assert len(data) == 1
        assert data[0]["candidate_id"] == "CAND_0000001"
    finally:
        Path(path).unlink()


def test_load_csv_flat_columns():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["candidate_id", "current_title", "summary", "skills", "years_of_experience"],
        )
        writer.writeheader()
        writer.writerow({
            "candidate_id": "CAND_CSV_001",
            "current_title": "ML Engineer",
            "summary": "Built retrieval systems in production.",
            "skills": "Python, FAISS, PyTorch",
            "years_of_experience": "6",
        })
        path = f.name
    try:
        data = load_candidates_from_path(path)
        assert len(data) == 1
        assert data[0]["profile"]["current_title"] == "ML Engineer"
        assert len(data[0]["skills"]) == 3
    finally:
        Path(path).unlink()


def test_reject_submission_csv():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"])
        writer.writeheader()
        writer.writerow({"candidate_id": "CAND_1", "rank": "1", "score": "0.9", "reasoning": "x"})
        path = f.name
    try:
        with pytest.raises(ValueError, match="submission CSV"):
            load_candidates_from_path(path)
    finally:
        Path(path).unlink()


def test_load_txt_resume():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Senior ML Engineer\n6 years experience\nSkills: Python, embeddings, retrieval")
        path = f.name
    try:
        data = load_candidates_from_path(path)
        assert len(data) == 1
        assert "ML Engineer" in data[0]["profile"]["headline"]
    finally:
        Path(path).unlink()

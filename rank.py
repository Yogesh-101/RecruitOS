#!/usr/bin/env python3
"""
RecruitOS IntentRank — Main CLI entry point.
Produces a ranked top-100 CSV from a candidates JSONL file.

Usage:
    python rank.py --candidates ./data/candidates.jsonl --out ./submission.csv
"""

import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="RecruitOS IntentRank: AI-powered candidate ranking"
    )
    parser.add_argument(
        "--candidates", required=True, type=str,
        help="Path to candidates.jsonl file"
    )
    parser.add_argument(
        "--out", required=True, type=str,
        help="Output CSV path for ranked top-100"
    )
    parser.add_argument(
        "--config", default="config/jd_requirements.yaml", type=str,
        help="Path to JD requirements YAML config"
    )
    parser.add_argument(
        "--artifacts-dir", default="artifacts", type=str,
        help="Directory for precomputed embeddings and indexes"
    )
    parser.add_argument(
        "--top-k", default=100, type=int,
        help="Number of candidates in final output"
    )
    args = parser.parse_args()

    start = time.time()
    print(f"[RecruitOS IntentRank] Starting ranking pipeline...")
    print(f"  Candidates: {args.candidates}")
    print(f"  Config:     {args.config}")
    print(f"  Output:     {args.out}")

    run_pipeline(
        candidates_path=args.candidates,
        output_path=args.out,
        config_path=args.config,
        artifacts_dir=args.artifacts_dir,
        top_k=args.top_k,
    )

    elapsed = time.time() - start
    print(f"[RecruitOS IntentRank] Done in {elapsed:.1f}s")


if __name__ == "__main__":
    main()

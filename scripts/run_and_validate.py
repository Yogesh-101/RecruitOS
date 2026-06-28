#!/usr/bin/env python3
"""Run full ranking + official validation + proxy anti-trap checks."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = Path(
    "/home/yogesh/Documents/[PUB] India_runs_data_and_ai_challenge"
    "/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"
    "/validate_submission.py"
)


def main():
    out = ROOT / "submission.csv"
    candidates = ROOT / "data" / "candidates.jsonl"

    print("=== Step 1: Rank 100K candidates ===")
    rc = subprocess.call([
        sys.executable, str(ROOT / "rank.py"),
        "--candidates", str(candidates),
        "--out", str(out),
    ], cwd=str(ROOT))
    if rc != 0:
        sys.exit(rc)

    print("\n=== Step 2: Official format validation ===")
    rc = subprocess.call([sys.executable, str(VALIDATOR), str(out)])
    if rc != 0:
        sys.exit(rc)

    print("\n=== Step 3: Proxy anti-trap validation ===")
    rc = subprocess.call([
        sys.executable, str(ROOT / "scripts" / "proxy_validate.py"),
        str(out),
        "--candidates", str(candidates),
    ], cwd=str(ROOT))
    sys.exit(rc)


if __name__ == "__main__":
    main()

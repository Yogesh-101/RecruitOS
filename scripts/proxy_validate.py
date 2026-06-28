#!/usr/bin/env python3
"""
Proxy validation: anti-trap checks on a submission CSV.
Run after ranking to verify no obvious traps in top-100.
"""

import argparse
import csv
import json
from collections import Counter


TRAP_TITLES = {
    "hr manager", "accountant", "civil engineer", "mechanical engineer",
    "sales executive", "customer support", "content writer",
    "graphic designer", "marketing manager", "operations manager",
}

AI_MARKERS = {"llm", "nlp", "embedding", "pytorch", "rag", "vector", "tensorflow"}


def load_candidates(path: str) -> dict:
    candidates = {}
    with open(path) as f:
        if path.endswith(".json"):
            for c in json.load(f):
                candidates[c["candidate_id"]] = c
        else:
            for line in f:
                if line.strip():
                    c = json.loads(line)
                    candidates[c["candidate_id"]] = c
    return candidates


def validate(submission_path: str, candidates_path: str):
    candidates = load_candidates(candidates_path)
    issues = []

    with open(submission_path) as f:
        rows = list(csv.DictReader(f))

    print(f"Checking {len(rows)} ranked candidates...\n")

    # 1. Keyword stuffer check
    stuffers = []
    for row in rows:
        cid = row["candidate_id"]
        c = candidates.get(cid)
        if not c:
            issues.append(f"Row {row['rank']}: {cid} not in candidate pool")
            continue
        title = c["profile"]["current_title"].lower()
        ai_count = sum(
            1 for s in c["skills"]
            if any(m in s["name"].lower() for m in AI_MARKERS)
        )
        if title in TRAP_TITLES and ai_count >= 5:
            stuffers.append((int(row["rank"]), cid, title, ai_count))

    if stuffers:
        issues.append(f"KEYWORD STUFFERS in top-100: {len(stuffers)}")
        for r, cid, t, n in stuffers[:5]:
            print(f"  [FAIL] Rank {r}: {cid} — {t} with {n} AI skills")
    else:
        print("  [PASS] No keyword-stuffers in top-100")

    # 2. Title distribution
    titles = Counter()
    for row in rows:
        c = candidates.get(row["candidate_id"])
        if c:
            titles[c["profile"]["current_title"]] += 1
    print(f"\n  Top titles in submission:")
    for t, n in titles.most_common(10):
        print(f"    {t}: {n}")

    # 3. Inactive check
    from datetime import datetime, date
    ref = date(2026, 6, 27)
    inactive = 0
    for row in rows:
        c = candidates.get(row["candidate_id"])
        if not c:
            continue
        sig = c["redrob_signals"]
        try:
            last = datetime.strptime(sig["last_active_date"], "%Y-%m-%d").date()
            days = (ref - last).days
        except ValueError:
            days = 999
        if days > 120 and sig.get("recruiter_response_rate", 0) < 0.15:
            inactive += 1

    pct = inactive / len(rows) * 100
    if pct > 5:
        issues.append(f"Inactive profiles: {inactive} ({pct:.1f}%)")
        print(f"\n  [WARN] {inactive} inactive profiles ({pct:.1f}%)")
    else:
        print(f"\n  [PASS] Inactive profiles: {inactive} ({pct:.1f}%)")

    # 4. AI-titled fraction
    ai_titled = sum(
        1 for row in rows
        if candidates.get(row["candidate_id"]) and any(
            k in candidates[row["candidate_id"]]["profile"]["current_title"].lower()
            for k in ["ai", "ml", "machine learning", "nlp", "data scientist"]
        )
    )
    print(f"\n  AI-titled candidates: {ai_titled}/{len(rows)} ({ai_titled/len(rows)*100:.0f}%)")

    # 5. India fraction
    india = sum(
        1 for row in rows
        if candidates.get(row["candidate_id"], {}).get("profile", {}).get("country") == "India"
    )
    print(f"  India-based: {india}/{len(rows)} ({india/len(rows)*100:.0f}%)")

    print(f"\n{'='*50}")
    if issues:
        print(f"FAILED: {len(issues)} issue(s)")
        for i in issues:
            print(f"  - {i}")
        return 1
    else:
        print("ALL PROXY CHECKS PASSED")
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", help="Path to submission CSV")
    parser.add_argument("--candidates", default="data/candidates.jsonl")
    args = parser.parse_args()
    raise SystemExit(validate(args.submission, args.candidates))

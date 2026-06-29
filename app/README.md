---
title: RecruitOS IntentRank
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "5.49.1"
app_file: app.py
python_version: "3.12"
pinned: false
license: mit
---

# RecruitOS IntentRank

Interactive demo for the Redrob Intelligent Candidate Discovery & Ranking Challenge.

Upload `sample_candidates.json` (or any small JSON/JSONL file) to see ranked results with per-candidate reasoning.

## Usage

1. Upload a candidates file (JSON array or JSONL)
2. Click **Rank Candidates** (or use bundled sample)
3. Review the ranked table with scores and reasoning

## Architecture

4-stage funnel: Hard Gates → Hybrid Recall → Multi-Signal Scoring → Cross-Encoder Rerank

See the main [GitHub repo](https://github.com/Yogesh-101/RecruitOS) for full documentation.

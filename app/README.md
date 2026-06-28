---
title: RecruitOS IntentRank
emoji: 🎯
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# RecruitOS IntentRank

Interactive demo for the Redrob Intelligent Candidate Discovery & Ranking Challenge.

Upload `sample_candidates.json` (or any small JSON/JSONL file) to see ranked results with per-candidate reasoning.

## Usage

1. Upload a candidates file (JSON array or JSONL)
2. Click **Rank Candidates**
3. Review the ranked table with scores and reasoning

## Architecture

4-stage funnel: Hard Gates → Hybrid Recall → Multi-Signal Scoring → Cross-Encoder Rerank

See the main [GitHub repo](https://github.com/yogesh/RecruitOS) for full documentation.

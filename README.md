# RecruitOS IntentRank

**We rank intent, not keywords.**

RecruitOS is a CPU-only, intent-aware hybrid ranking engine built for the [Redrob Intelligent Candidate Discovery & Ranking Challenge](https://redrob.ai). It ranks 100,000 candidates against a Senior AI Engineer job description and produces a top-100 shortlist with fact-based reasoning.

> *"The right answer to this JD is not 'find candidates whose skills section contains the most AI keywords.' That's a trap we've explicitly built into the dataset."* — Redrob JD, hackathon note

## Quick Start

```bash
# 1. Install dependencies (CPU-only PyTorch)
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Link challenge data
chmod +x scripts/setup_data.sh
./scripts/setup_data.sh

# 3. Precompute embeddings (one-time, ~30 min on 8-core CPU)
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/

# 4. Rank and produce submission
python rank.py --candidates data/candidates.jsonl --out submission.csv

# 5. Validate format
python scripts/validate_submission.py submission.csv
python scripts/proxy_validate.py submission.csv --candidates data/candidates.jsonl
```

## Architecture

```mermaid
flowchart TD
    Input[100K Candidates JSONL] --> S1[Stage 1: Hard Gates]
    S1 -->|"~15K pass"| S2[Stage 2: Hybrid Recall]
    S2 -->|"Top 2000"| S3[Stage 3: Multi-Signal Scorer]
    S3 -->|"Top 300 screened"| HP[Honeypot Shield]
    HP --> S4[Stage 4: Cross-Encoder Rerank]
    S4 -->|"Top 200"| S5[Stage 5: Reasoning + CSV]
    S5 --> Output[submission.csv Top 100]

    subgraph signals [Signal Fusion]
        SEM[Semantic 25%]
        TC[Title/Career 30%]
        SK[Skill Evidence 20%]
        JD[JD Alignment 25%]
        BAI[Behavioral Multiplier]
    end
    S3 --> signals
```

### Stage 1 — Hard Gates
Filters candidates using geography, title coherence, JD disqualifiers, and availability:
- **Zero-out** keyword-stuffers (e.g., HR Manager with 7+ AI skills)
- Penalize research-only profiles without production experience
- Penalize LangChain-only recent AI with no underlying ML depth
- Down-rank inactive candidates (180+ days inactive, <15% response rate)

### Stage 2 — Hybrid Recall
Combines three signals to recall top-2000:
```
recall = 0.55 × dense_cosine + 0.30 × BM25 + 0.15 × structured_prior + tier5_boost
```
- **Dense**: all-MiniLM-L6-v2 embeddings on career narratives (not skill lists) — CPU-optimized, 384-dim
- **BM25**: Lexical match on same narratives
- **Tier-5 rescue**: +0.1 boost for plain-language builders who describe recommendation/ranking work without buzzwords

### Stage 3 — Multi-Signal Scorer
Five components fused with behavioral multiplier:
| Component | Weight | What it measures |
|-----------|--------|------------------|
| Semantic recall | 25% | Hybrid recall score from Stage 2 |
| Title + Career | 30% | Title taxonomy + shipper signals in career text |
| Skill Evidence | 20% | proficiency × endorsements × duration × assessment |
| JD Alignment | 25% | Must-have checklist with evidence source weighting |
| Behavioral (BAI) | Multiplier | Response rate, recency, open-to-work, GitHub, interviews |

### Stage 4 — Cross-Encoder Rerank
`ms-marco-MiniLM-L-6-v2` pairwise scoring on top-200, blended 70/30 with Stage 3.

### Stage 5 — Reasoning
Fact-extracted, template-varied reasoning with honest gap acknowledgement. No LLM at runtime.

## Trap Handling

| Trap Type | Detection | Action |
|-----------|-----------|--------|
| Keyword stuffers | Non-AI title + 5+ AI skills | Gate score = 0 |
| Plain-language builders (Tier 5) | Career narrative ML patterns | Tier-5 rescue boost |
| Honeypots (~80) | Cross-field consistency (7 checks) | Penalize if suspicion > 0.5 |
| Inactive profiles | 180d+ inactive + low response | 95% penalty |
| Behavioral twins | Title/career component breaks ties | Title-weighted scoring |

## Compute Budget

| Step | Time (8-core CPU, 16GB) |
|------|-------------------------|
| Load JSONL + mmap embeddings | ~45s |
| Stage 1 gates | ~15s |
| Stage 2 hybrid recall + BM25 build | ~45s |
| Stage 3 feature scoring (2K) | ~20s |
| Stage 4 cross-encoder (200) | ~45s |
| Reasoning + CSV | ~10s |
| **Total** | **~3 min** (under 5 min limit) |

Constraints met: CPU-only, no network during ranking, ≤16GB RAM, ≤5GB artifacts.

## Why Not Pure Embeddings / Pure Rules?

- **Pure embeddings** reward keyword-stuffed profiles whose skill lists match the JD lexically
- **Pure rules** miss Tier-5 candidates who describe real ML work in plain language
- **Hybrid funnel** combines semantic understanding with recruiter judgment encoded as gates and evidence-weighted scoring

## Project Structure

```
RecruitOS/
├── rank.py                    # CLI entry point
├── config/jd_requirements.yaml
├── src/
│   ├── pipeline.py            # 4-stage orchestrator
│   ├── gates.py               # Hard gates + disqualifiers
│   ├── retrieval.py           # Hybrid dense + BM25 recall
│   ├── features.py              # Skill evidence, title/career, JD alignment
│   ├── behavioral.py            # Behavioral Availability Index
│   ├── honeypot.py              # Consistency shield
│   ├── reranker.py              # Cross-encoder rerank
│   ├── reasoning.py             # Fact-based reasoning
│   └── output.py                # CSV writer
├── scripts/precompute.py        # Offline embedding generation
├── artifacts/                   # Precomputed embeddings
├── app/                         # HuggingFace Spaces Gradio demo
└── tests/                       # Unit + validator tests
```

## HuggingFace Spaces Demo

Interactive demo at: `https://huggingface.co/spaces/Neo-01/recruitos-ranker`

### Deploy to HuggingFace Spaces

```bash
source .venv/bin/activate
pip install -U huggingface_hub

# One-time login (creates token at https://huggingface.co/settings/tokens)
hf auth login

# Deploy app/ to your Space
./scripts/deploy_hf_space.sh
# Or manually:
hf repos create recruitos-ranker --type space --space-sdk gradio
hf upload recruitos-ranker app/ . --repo-type space
# (uses your logged-in HF username automatically)
```

In the Space, click **Run on bundled sample (50 candidates)** or upload `sample_candidates.json`.

## Submission checklist

| Item | Location |
|------|----------|
| Code | https://github.com/Yogesh-101/RecruitOS |
| Ranked CSV | `submission.csv` (top 100) |
| Metadata | `submission_metadata.yaml` |
| Sandbox | https://huggingface.co/spaces/Neo-01/recruitos-ranker |
| Reproduce | `python scripts/precompute.py ... && python rank.py ...` |

```bash
# Full reproduce + validate
./scripts/setup_data.sh
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/
python rank.py --candidates data/candidates.jsonl --out submission.csv
python scripts/validate_submission.py submission.csv
python scripts/proxy_validate.py submission.csv
```

Rename `submission.csv` to your portal participant ID (e.g. `team_xxx.csv`) before upload if required.

See `submission_metadata.yaml` for team info, compute environment, and methodology summary.

## License

MIT

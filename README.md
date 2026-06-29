# RecruitOS IntentRank

**An intent-aware, CPU-only candidate ranking engine for the Redrob Intelligent Candidate Discovery & Ranking Challenge.**

RecruitOS ranks 100,000 candidate profiles against a Senior AI Engineer job description and produces a validated top-100 shortlist with fact-based reasoning. The system is designed to mirror how an experienced recruiter thinks: interpret what the job *means*, not just what keywords it contains.


|                 |                                                                              |
| --------------- | ---------------------------------------------------------------------------- |
| **Team**        | idk                                                                          |
| **GitHub**      | [Yogesh-101/RecruitOS](https://github.com/Yogesh-101/RecruitOS)              |
| **Live demo**   | [HuggingFace Space](https://huggingface.co/spaces/Neo-01/recruitos-ranker)   |
| **Target role** | Senior AI Engineer — Founding Team @ Redrob AI (Pune/Noida, hybrid, 5–9 yrs) |


---

## Executive Summary

Most naive rankers count AI keywords in skill lists. The Redrob challenge explicitly warns against this: keyword-stuffed HR Managers and Graphic Designers look perfect on paper but are traps. RecruitOS **IntentRank** avoids that failure mode through a four-stage funnel:

1. **Hard gates** — disqualify keyword-stuffers, research-only profiles, and inactive candidates
2. **Hybrid recall** — dense embeddings + BM25 on career *narratives* (not skill spam)
3. **Multi-signal scoring** — evidence-weighted skills, title trajectory, JD alignment, behavioral availability
4. **Cross-encoder rerank** — precision refinement on the top-200 candidates

**Result:** A submission with 94% AI-titled candidates, 97% India-based, 0 keyword-stuffers in the top-100, and full format validation passed.

> *"The right answer to this JD is not 'find candidates whose skills section contains the most AI keywords.' That's a trap we've explicitly built into the dataset."*  
> — Redrob JD, hackathon participant note

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [Architecture](#architecture)
- [Pipeline Stages](#pipeline-stages)
- [Trap & Honeypot Handling](#trap--honeypot-handling)
- [Design Decisions](#design-decisions)
- [Quick Start](#quick-start)
- [Full Reproduction](#full-reproduction)
- [Submission Deliverables](#submission-deliverables)
- [Live Demo (HuggingFace Space)](#live-demo-huggingface-space)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Compute Constraints](#compute-constraints)
- [Limitations](#limitations)
- [License](#license)

---

## Problem Statement

Recruiters must find the best-fit candidates from a pool of 100,000 profiles where:

- **Surface signals lie.** Candidates with 8+ AI skills in their skill list may be HR Managers or Accountants (keyword stuffing).
- **Hidden gems exist.** Strong builders describe production retrieval and ranking work in plain language without buzzwords (Tier-5 profiles).
- **Behavior matters.** A perfect-on-paper candidate who hasn't logged in for six months is not hireable today.
- **~80 honeypots** have subtly inconsistent profiles and must stay out of the top-100 (>10% = disqualification).

The evaluation weights **NDCG@10 at 50%** — top-10 precision is the decisive metric.

---

## Solution Overview

RecruitOS decomposes the job description into structured requirements (`config/jd_requirements.yaml`) and runs every candidate through a funnel that progressively narrows the pool:

```
100,000 candidates
    → Stage 1: Hard gates          (~74K above disqualification floor)
    → Stage 2: Hybrid recall       (top 2,000)
    → Stage 3: Multi-signal score  (ranked pool)
    → Honeypot shield              (top 300 screened)
    → Stage 4: Cross-encoder       (top 200 → 100)
    → Stage 5: Reasoning + CSV
```

No external API calls at ranking time. All models run locally on CPU.

---

## Architecture

```mermaid
flowchart TD
    subgraph input [Input]
        JD[JD Requirements YAML]
        Pool[100K candidates.jsonl]
    end

    subgraph stage0 [Stage 0 — Offline Precompute]
        Emb[all-MiniLM-L6-v2 embeddings]
        IDs[candidate_ids.json]
    end

    subgraph stage1 [Stage 1 — Hard Gates]
        Geo[Geography filter]
        Title[Title coherence]
        Disq[JD disqualifiers]
        Avail[Availability floor]
    end

    subgraph stage2 [Stage 2 — Hybrid Recall]
        Dense[Dense cosine similarity]
        BM25[BM25 lexical match]
        Prior[Structured prior]
        T5[Tier-5 rescue boost]
    end

    subgraph stage3 [Stage 3 — Multi-Signal Scorer]
        SEM[Semantic 25%]
        TC[Title/Career 30%]
        SK[Skill Evidence 20%]
        JDA[JD Alignment 25%]
        BAI[Behavioral multiplier]
    end

    subgraph stage4 [Stage 4 — Cross-Encoder Rerank]
        CE[ms-marco-MiniLM-L-6-v2]
    end

  subgraph output [Output]
        CSV[submission.csv — top 100]
    end

    Pool --> stage0
    JD --> stage2
    stage0 --> stage1
    stage1 --> stage2
    stage2 --> stage3
    stage3 --> HP[Honeypot Shield]
    HP --> stage4
    stage4 --> CSV
```



---

## Pipeline Stages

### Stage 0 — Offline Precompute

Run once before ranking (allowed per challenge rules; declared in `submission_metadata.yaml`):

```bash
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/
```


| Artifact                       | Description                       |
| ------------------------------ | --------------------------------- |
| `artifacts/embeddings.f16.npy` | 100K × 384-dim float16 embeddings |
| `artifacts/candidate_ids.json` | ID index for embedding alignment  |
| `artifacts/jd_embedding.npy`   | JD query embedding                |


BM25 index is built at runtime from candidate narratives (~30s).

**Models:** `all-MiniLM-L6-v2` (embedding), configured in `src/models_config.py`.

---

### Stage 1 — Hard Gates

Multiplicative filters applied to all 100K candidates (`src/gates.py`):


| Gate            | Rule                                        | Effect                                   |
| --------------- | ------------------------------------------- | ---------------------------------------- |
| Geography       | India OR willing to relocate OR Tier-1 city | Penalty if non-India and not relocatable |
| Keyword stuffer | Non-AI title + ≥5 AI skills                 | **Score = 0**                            |
| Trap title      | HR Manager, Accountant, etc.                | Heavy penalty (×0.05)                    |
| Research-only   | Research signals, no production language    | ×0.1                                     |
| LangChain-only  | LangChain without underlying ML depth       | ×0.15                                    |
| Title hopper    | ≥4 roles, avg tenure < 14 months            | ×0.3                                     |
| Inactive        | 180+ days since login + <15% response rate  | ×0.05                                    |


---

### Stage 2 — Hybrid Recall

Retrieves top-2,000 candidates (`src/retrieval.py`):

```
recall = 0.55 × dense_cosine + 0.30 × BM25 + 0.15 × structured_prior + tier5_boost
```

**Critical design choice:** Retrieval documents are built from `headline + summary + career descriptions` only — **skill lists are excluded** to prevent keyword-stuffed profiles from dominating semantic search.

**Tier-5 rescue:** +0.05–0.10 boost when career narratives contain product ML patterns (`recommendation`, `ranking model`, `semantic search`) without relying on skill-list buzzwords.

---

### Stage 3 — Multi-Signal Scorer

Fused scoring on top-2,000 candidates (`src/features.py`, `src/behavioral.py`):


| Component        | Weight         | Description                                                                   |
| ---------------- | -------------- | ----------------------------------------------------------------------------- |
| Semantic recall  | 25%            | Stage 2 hybrid score                                                          |
| Title + Career   | 30%            | Title taxonomy + shipper signals (`shipped`, `production`, `A/B test`)        |
| Skill Evidence   | 20%            | `proficiency × log(endorsements) × duration × assessment` — not keyword count |
| JD Alignment     | 25%            | Must-have checklist; career evidence > skill-list mention                     |
| Behavioral (BAI) | **Multiplier** | Response rate, recency, open-to-work, GitHub, interview completion            |


Final score: `(weighted_sum) × behavioral_multiplier × gate_score`

---

### Stage 4 — Cross-Encoder Rerank

Pairwise `(JD, candidate_narrative)` scoring on top-200 using `cross-encoder/ms-marco-MiniLM-L-6-v2` (`src/reranker.py`):

```
final = 0.7 × cross_encoder_score + 0.3 × stage3_score
```

Trap titles are deprioritized in the final shortlist assembly.

---

### Stage 5 — Reasoning & Output

Fact-extracted reasoning per candidate (`src/reasoning.py`):

- Pulls specific facts from profile fields (title, YoE, skills, location, signals)
- Acknowledges honest gaps (notice period, remote preference, missing GitHub)
- Varies template structure across ranks to avoid repetition
- **No LLM calls at runtime**

Output written to CSV with monotonic non-increasing scores (`src/output.py`).

---

## Trap & Honeypot Handling


| Trap type                        | Detection                        | Action                             |
| -------------------------------- | -------------------------------- | ---------------------------------- |
| Keyword stuffers                 | Non-AI title + 5+ AI skills      | Gate score = 0                     |
| Plain-language builders (Tier 5) | Career narrative ML patterns     | Tier-5 rescue boost                |
| Honeypots (~80)                  | 7 cross-field consistency checks | Penalize if suspicion > 0.5        |
| Inactive profiles                | 180d+ inactive + low response    | 95% penalty                        |
| Behavioral twins                 | Same signals, different titles   | Title/career component breaks ties |


Honeypot checks (`src/honeypot.py`): expert proficiency vs low assessment, career timeline vs stated YoE, skill duration anomalies, title-skill mismatch, impossible engagement stats.

---

## Design Decisions

### Why not pure embeddings?

Cosine similarity on skill-heavy profiles rewards keyword stuffers whose lists match the JD lexically.

### Why not pure rules?

Rule-based systems miss Tier-5 candidates who describe real ML work without using terms like "RAG" or "Pinecone."

### Why behavioral as a multiplier, not additive?

A candidate who is perfect on paper but unresponsive is not hireable. Multiplicative dampening matches recruiter reality.

### Why exclude skills from retrieval documents?

Skill lists are the primary vector for keyword stuffing in this dataset. Career narratives carry true intent signals.

### Why cross-encoder only on top-200?

NDCG@10 is weighted at 50%. Precision at the top matters most; cross-encoding 100K pairs would violate the 5-minute CPU budget.

---

## Quick Start

**Prerequisites:** Python 3.11+, 16 GB RAM, Linux/macOS, challenge dataset.

```bash
# Clone
git clone https://github.com/Yogesh-101/RecruitOS.git
cd RecruitOS

# Environment
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Link challenge data (adjust path to your bundle location)
chmod +x scripts/setup_data.sh
./scripts/setup_data.sh "$HOME/Documents/[PUB] India_runs_data_and_ai_challenge/[PUB] India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge"

# Precompute + rank
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/
python rank.py --candidates data/candidates.jsonl --out submission.csv

# Validate
python scripts/validate_submission.py submission.csv
python scripts/proxy_validate.py submission.csv --candidates data/candidates.jsonl
```

---

## Full Reproduction

For Stage 3 reviewers — end-to-end from a clean clone:

```bash
git clone https://github.com/Yogesh-101/RecruitOS.git
cd RecruitOS
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. Link official challenge data (not included in repo — 465 MB)
./scripts/setup_data.sh /path/to/India_runs_data_and_ai_challenge/India_runs_data_and_ai_challenge

# 2. Precompute embeddings (~30 min, one-time)
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/

# 3. Rank (~90 sec with precomputed artifacts)
python rank.py --candidates data/candidates.jsonl --out submission.csv

# 4. Validate
python scripts/validate_submission.py submission.csv
python scripts/proxy_validate.py submission.csv

# Or run all steps via helper script:
python scripts/run_and_validate.py
```

**Reproduce command** (as declared in `submission_metadata.yaml`):

```bash
python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/ && python rank.py --candidates data/candidates.jsonl --out submission.csv
```

---

## Submission Deliverables


| Deliverable          | Location                                                                                               | Status    |
| -------------------- | ------------------------------------------------------------------------------------------------------ | --------- |
| Source code          | [github.com/Yogesh-101/RecruitOS](https://github.com/Yogesh-101/RecruitOS)                             | Complete  |
| Ranked CSV (top 100) | `submission.csv`                                                                                       | Validated |
| Metadata             | `submission_metadata.yaml`                                                                             | Complete  |
| Live sandbox         | [huggingface.co/spaces/Neo-01/recruitos-ranker](https://huggingface.co/spaces/Neo-01/recruitos-ranker) | Deployed  |
| Blueprint            | This README                                                                                            | Complete  |


**Submission CSV format:**

```csv
candidate_id,rank,score,reasoning
CAND_0002025,1,0.9900,"Senior AI Engineer with 6 yrs at Apple; Built and shipped..."
```

Rename `submission.csv` to your portal participant ID (e.g. `team_xxx.csv`) before upload if required.

---

## Live Demo (HuggingFace Space)

**URL:** [https://huggingface.co/spaces/Neo-01/recruitos-ranker](https://huggingface.co/spaces/Neo-01/recruitos-ranker)

Interactive Gradio app for ranking small candidate sets without the full 100K pipeline.


| Feature             | Description                                     |
| ------------------- | ----------------------------------------------- |
| Bundled sample      | 50 candidates from official challenge bundle    |
| Multi-format upload | JSON, JSONL, CSV, TSV, PDF, TXT, Excel          |
| Multiple files      | Upload several resumes (PDFs) and rank together |


### Deploy / update the Space

```bash
source .venv/bin/activate
pip install -U huggingface_hub
hf auth login
./scripts/deploy_hf_space.sh
```

---

## Project Structure

```
RecruitOS/
├── rank.py                         # CLI entry point
├── submission.csv                    # Final ranked top-100 output
├── submission_metadata.yaml        # Hackathon submission metadata
├── requirements.txt
├── config/
│   └── jd_requirements.yaml        # Parsed JD: must-haves, disqualifiers, traps
├── src/
│   ├── pipeline.py                 # 4-stage orchestrator
│   ├── gates.py                    # Hard gates + disqualifiers
│   ├── retrieval.py                # Hybrid dense + BM25 recall
│   ├── features.py                 # Skill evidence, title/career, JD alignment
│   ├── behavioral.py               # Behavioral Availability Index (BAI)
│   ├── honeypot.py                 # Cross-field consistency shield
│   ├── reranker.py                 # Cross-encoder rerank
│   ├── reasoning.py                # Fact-based reasoning generator
│   ├── output.py                   # CSV writer (monotonic scores)
│   ├── document_builder.py         # Narrative document construction
│   ├── jd_parser.py                # JD YAML loader
│   ├── models_config.py            # Model identifiers (CPU-optimized)
│   └── file_loader.py              # Multi-format upload parser (demo)
├── scripts/
│   ├── precompute.py               # Offline embedding generation
│   ├── validate_submission.py      # Official format validator (bundled)
│   ├── proxy_validate.py           # Anti-trap quality checks
│   ├── setup_data.sh               # Link challenge data symlink
│   ├── deploy_hf_space.sh          # HuggingFace Space deploy helper
│   └── run_and_validate.py         # End-to-end reproduce + validate
├── artifacts/                      # Precomputed embeddings (gitignored)
├── data/                           # Symlinked challenge data (gitignored)
│   └── README.md                   # Data setup instructions
├── app/                            # HuggingFace Spaces Gradio demo
│   ├── app.py
│   ├── requirements.txt
│   ├── config/
│   ├── data/sample_candidates.json
│   └── src/                        # Mirrored pipeline modules
└── tests/
    ├── test_gates.py
    ├── test_honeypot.py
    ├── test_file_loader.py
    └── test_validate_submission.py
```

---

## Testing

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```


| Test suite                    | Coverage                                      |
| ----------------------------- | --------------------------------------------- |
| `test_gates.py`               | Keyword-stuffer disqualification, gate bounds |
| `test_honeypot.py`            | Honeypot score bounds, title-skill mismatch   |
| `test_file_loader.py`         | CSV, JSON, TXT parsing for demo uploads       |
| `test_validate_submission.py` | Output monotonicity, submission.csv validity  |


**11 tests** — all passing.

---

## Compute Constraints

All challenge constraints satisfied:


| Constraint | Requirement        | RecruitOS                            |
| ---------- | ------------------ | ------------------------------------ |
| Runtime    | ≤ 5 min            | ~90 sec (with precomputed artifacts) |
| Memory     | ≤ 16 GB            | ~8 GB peak observed                  |
| Compute    | CPU only           | No GPU                               |
| Network    | Off during ranking | No API calls                         |
| Disk       | ≤ 5 GB artifacts   | ~75 MB embeddings                    |



| Step                         | Time (8-core CPU, 16 GB) |
| ---------------------------- | ------------------------ |
| Load JSONL + mmap embeddings | ~45s                     |
| Stage 1 gates                | ~15s                     |
| Stage 2 hybrid recall + BM25 | ~45s                     |
| Stage 3 feature scoring (2K) | ~20s                     |
| Stage 4 cross-encoder (200)  | ~45s                     |
| Reasoning + CSV write        | ~10s                     |
| **Total ranking**            | **~3 min**               |
| Precompute (one-time)        | **~30 min**              |


---

## Limitations

- **No public ground truth** — weights calibrated via proxy validation and manual inspection, not labeled training data.
- **Precompute required** — reviewers must run `scripts/precompute.py` on first use; artifacts are not committed (74 MB, gitignored).
- **Challenge data not in repo** — `candidates.jsonl` (465 MB) must be linked via `scripts/setup_data.sh`.
- **Demo uploads (CSV/PDF)** — Gradio Space builds simplified profiles with default behavioral signals; full-quality ranking requires the official JSONL pool.
- **JD encoded manually** — `config/jd_requirements.yaml` is a structured interpretation of `job_description.docx`, not auto-parsed.

---

## AI Tools Declaration

Development used **Cursor IDE** and **Claude** for architecture discussion, scaffolding, and debugging. All ranking logic, weight tuning, and honeypot strategies are original engineering work. **No candidate data was sent to any external LLM during ranking.**

---

## License

MIT
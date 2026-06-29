"""
RecruitOS IntentRank — HuggingFace Spaces Demo (Gradio).
Upload candidates in JSON, JSONL, CSV, PDF, TXT, or Excel and see ranked results.
"""

import json
import time
import sys
from pathlib import Path

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent if (APP_DIR.parent / "src").exists() else APP_DIR
sys.path.insert(0, str(ROOT))

from src.jd_parser import load_config, build_jd_text
from src.document_builder import build_candidate_document
from src.gates import apply_gates
from src.features import skill_evidence_score, title_career_score, jd_alignment_score
from src.behavioral import behavioral_multiplier
from src.honeypot import honeypot_score
from src.reasoning import generate_reasoning
from src.file_loader import load_candidates_from_upload, SUPPORTED_EXTENSIONS


def rank_candidates(file_obj):
    """Run the full pipeline on uploaded candidates (small set, no precompute needed)."""
    if file_obj is None:
        return (
            "Please upload a file (JSON, JSONL, CSV, PDF, TXT, or Excel).",
            None,
        )

    start = time.time()
    try:
        candidates, load_note = load_candidates_from_upload(file_obj)
    except (ValueError, json.JSONDecodeError) as exc:
        return f"Could not read upload: {exc}", None

    if not candidates:
        return "No candidates found in uploaded file(s).", None

    config_path = APP_DIR / "config" / "jd_requirements.yaml"
    if not config_path.exists():
        config_path = ROOT / "config" / "jd_requirements.yaml"
    config = load_config(str(config_path))
    jd_text = build_jd_text(config)
    n = len(candidates)

    from sentence_transformers import SentenceTransformer, CrossEncoder
    from src.models_config import EMBEDDING_MODEL, CROSS_ENCODER_MODEL

    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    cross_model = CrossEncoder(CROSS_ENCODER_MODEL, max_length=512)

    documents = [build_candidate_document(c) for c in candidates]
    embeddings = embed_model.encode(documents, normalize_embeddings=True)
    jd_emb = embed_model.encode([jd_text], normalize_embeddings=True)[0]

    gate_scores = {c["candidate_id"]: apply_gates(c, config) for c in candidates}

    dense_scores = embeddings @ jd_emb
    results = []
    for i, c in enumerate(candidates):
        cid = c["candidate_id"]
        gs = gate_scores.get(cid, 0)
        if gs < 0.01:
            continue

        semantic = float(dense_scores[i])
        skill_ev = skill_evidence_score(c)
        title_career = title_career_score(c)
        jd_align = jd_alignment_score(c, config)
        bai = behavioral_multiplier(c)
        hp = honeypot_score(c)

        raw = (0.25 * semantic + 0.30 * title_career + 0.20 * skill_ev + 0.25 * jd_align)
        score = raw * bai * gs
        if hp > 0.5:
            score *= 0.1

        results.append((cid, score, c))

    results.sort(key=lambda x: (-x[1], x[0]))

    top50 = results[: min(50, len(results))]
    if top50:
        pairs = [(jd_text[:500], build_candidate_document(r[2])[:500]) for r in top50]
        rerank_scores = cross_model.predict(pairs)
        rmin, rmax = min(rerank_scores), max(rerank_scores)
        spread = rmax - rmin if rmax > rmin else 1.0

        reranked = []
        for (cid, s3, c), rs in zip(top50, rerank_scores):
            norm_rs = (float(rs) - rmin) / spread
            blended = 0.7 * norm_rs + 0.3 * s3
            reranked.append((cid, blended, c))
        reranked.sort(key=lambda x: (-x[1], x[0]))
        top_results = reranked
    else:
        top_results = top50

    rows = []
    for rank_idx, (cid, score, c) in enumerate(top_results[:100]):
        reason = generate_reasoning(c, rank_idx)
        p = c["profile"]
        rows.append([
            rank_idx + 1,
            cid,
            f"{score:.4f}",
            p.get("current_title", ""),
            f"{p.get('years_of_experience', 0):.1f}",
            p.get("location", ""),
            reason,
        ])

    elapsed = time.time() - start
    summary = (
        f"Ranked {len(top_results)} of {n} candidates in {elapsed:.1f}s. {load_note}"
    )
    return summary, rows


ARCHITECTURE = """
## RecruitOS IntentRank Architecture

**4-stage funnel that thinks like a senior recruiter, not a keyword counter.**

1. **Hard Gates** — Geography, title coherence, disqualifiers, availability
2. **Hybrid Recall** — Dense embeddings + BM25 on career narratives + Tier-5 rescue boost
3. **Multi-Signal Scorer** — Skill evidence, title/career trajectory, JD alignment, behavioral multiplier
4. **Cross-Encoder Rerank** — Pairwise scoring blended with Stage 3

## Supported uploads

| Format | Use case |
|--------|----------|
| `.json` / `.jsonl` | Full Redrob candidate pool (best results) |
| `.csv` / `.tsv` | Spreadsheet export with columns: `candidate_id`, `headline`, `summary`, `current_title`, `skills`, `years_of_experience`, `location` |
| `.pdf` | Resume / CV — text extracted into a single candidate profile |
| `.txt` | Plain-text resume |
| `.xlsx` | Excel roster with same columns as CSV |

Upload multiple files at once (e.g. several PDF resumes) to rank them together.
"""


def rank_sample():
    sample = APP_DIR / "data" / "sample_candidates.json"
    if not sample.exists():
        sample = ROOT / "data" / "sample_candidates.json"
    return rank_candidates(str(sample))


ACCEPTED_TYPES = sorted(SUPPORTED_EXTENSIONS)

with gr.Blocks(title="RecruitOS IntentRank", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# RecruitOS IntentRank")
    gr.Markdown(
        "Upload candidates as **JSON, JSONL, CSV, PDF, TXT, or Excel** "
        "to see AI-powered ranking with explanations."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload candidate file(s)",
                file_types=ACCEPTED_TYPES,
                file_count="multiple",
                type="filepath",
            )
            run_btn = gr.Button("Rank Candidates", variant="primary")
            sample_btn = gr.Button("Run on bundled sample (50 candidates)")
            summary_output = gr.Textbox(label="Summary", interactive=False)
        with gr.Column(scale=2):
            results_table = gr.Dataframe(
                headers=["Rank", "Candidate ID", "Score", "Title", "YoE", "Location", "Reasoning"],
                label="Ranked Candidates",
                wrap=True,
            )

    with gr.Accordion("Architecture & supported formats", open=False):
        gr.Markdown(ARCHITECTURE)

    run_btn.click(fn=rank_candidates, inputs=[file_input], outputs=[summary_output, results_table])
    sample_btn.click(fn=rank_sample, inputs=[], outputs=[summary_output, results_table])

if __name__ == "__main__":
    demo.launch()

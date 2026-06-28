"""
RecruitOS IntentRank Pipeline — orchestrates the 4-stage funnel.
"""

import json
import time
from pathlib import Path

from tqdm import tqdm

from src.jd_parser import load_config, build_jd_text
from src.document_builder import build_candidate_document
from src.gates import apply_gates, TRAP_TITLES
from src.retrieval import HybridRetriever
from src.features import skill_evidence_score, title_career_score, jd_alignment_score
from src.behavioral import behavioral_multiplier
from src.honeypot import honeypot_score
from src.reranker import Reranker
from src.reasoning import generate_reasoning
from src.output import write_submission


def run_pipeline(
    candidates_path: str,
    output_path: str,
    config_path: str = "config/jd_requirements.yaml",
    artifacts_dir: str = "artifacts",
    top_k: int = 100,
):
    config = load_config(config_path)
    jd_text = build_jd_text(config)

    # --- Load candidates ---
    t0 = time.time()
    print("[pipeline] Loading candidates...")
    candidates = []
    with open(candidates_path, "r") as f:
        content = f.read().strip()
    if content.startswith("["):
        candidates = json.loads(content)
    else:
        for line in content.split("\n"):
            if line.strip():
                candidates.append(json.loads(line))
    print(f"  Loaded {len(candidates)} candidates in {time.time()-t0:.1f}s")

    # --- Stage 1: Hard gates ---
    t1 = time.time()
    print("[pipeline] Stage 1: Applying hard gates...")
    gate_scores = {}
    for c in tqdm(candidates, desc="Gates"):
        gate_scores[c["candidate_id"]] = apply_gates(c, config)

    passed = {cid for cid, s in gate_scores.items() if s >= 0.01}
    print(f"  {len(passed)}/{len(candidates)} candidates passed gates in {time.time()-t1:.1f}s")

    # --- Stage 2: Hybrid recall ---
    t2 = time.time()
    print("[pipeline] Stage 2: Hybrid recall...")

    artifacts = Path(artifacts_dir)
    if not (artifacts / "embeddings.f16.npy").exists():
        print("  [WARN] Precomputed artifacts not found. Running inline precompute...")
        _inline_precompute(candidates, config, artifacts_dir)

    documents = [build_candidate_document(c) for c in candidates]
    retriever = HybridRetriever(artifacts_dir, documents=documents)
    recall_scores = retriever.score_all(jd_text, candidates, gate_scores)

    # Take top 2000 by recall score
    recall_top = sorted(recall_scores, key=recall_scores.get, reverse=True)[:2000]
    recall_set = set(recall_top)
    print(f"  Top-2000 recall candidates selected in {time.time()-t2:.1f}s")

    # --- Stage 3: Multi-signal scoring ---
    t3 = time.time()
    print("[pipeline] Stage 3: Multi-signal scoring...")
    cid_to_candidate = {c["candidate_id"]: c for c in candidates}
    stage3_scores = {}

    for cid in tqdm(recall_top, desc="Scoring"):
        c = cid_to_candidate[cid]

        semantic = recall_scores[cid]
        skill_ev = skill_evidence_score(c)
        title_career = title_career_score(c)
        jd_align = jd_alignment_score(c, config)
        bai = behavioral_multiplier(c)

        # Weighted combination with behavioral as multiplier
        raw = (0.25 * semantic + 0.30 * title_career + 0.20 * skill_ev + 0.25 * jd_align)
        stage3_scores[cid] = raw * bai

    print(f"  Stage 3 scoring done in {time.time()-t3:.1f}s")

    # --- Honeypot filtering on top 300 ---
    top300 = sorted(stage3_scores, key=stage3_scores.get, reverse=True)[:300]
    honeypot_cids = set()
    for cid in top300:
        c = cid_to_candidate[cid]
        hp = honeypot_score(c)
        if hp > 0.5:
            honeypot_cids.add(cid)
            stage3_scores[cid] *= 0.1

    print(f"  Flagged {len(honeypot_cids)} likely honeypots in top-300")

    # --- Stage 4: Cross-encoder rerank ---
    t4 = time.time()
    print("[pipeline] Stage 4: Cross-encoder reranking (top-200)...")
    reranker = Reranker()
    reranked = reranker.rerank(jd_text, candidates, stage3_scores, top_k=200)
    print(f"  Reranking done in {time.time()-t4:.1f}s")

    # --- Stage 5: Reasoning + output ---
    t5 = time.time()
    print("[pipeline] Stage 5: Generating reasoning and writing output...")

    # Prefer non-trap titles in final shortlist; fill remaining slots if needed
    preferred, filler = [], []
    for cid, score in reranked:
        title = cid_to_candidate[cid]["profile"]["current_title"].lower()
        if title in TRAP_TITLES:
            filler.append((cid, score))
        else:
            preferred.append((cid, score))
    final_ranked = (preferred + filler)[:top_k]

    ranked_output = []
    for rank_idx, (cid, score) in enumerate(final_ranked):
        c = cid_to_candidate[cid]
        reason = generate_reasoning(c, rank_idx)
        ranked_output.append((cid, score, reason))

    write_submission(ranked_output, output_path, top_k=top_k)
    print(f"  Output written in {time.time()-t5:.1f}s")
    print(f"[pipeline] Total pipeline time: {time.time()-t0:.1f}s")


def _inline_precompute(candidates: list[dict], config: dict, artifacts_dir: str):
    """Fallback: compute embeddings inline if precomputed artifacts are missing."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    from src.document_builder import build_candidate_document
    from src.models_config import EMBEDDING_MODEL, EMBED_BATCH_SIZE

    torch.set_num_threads(8)

    art = Path(artifacts_dir)
    art.mkdir(parents=True, exist_ok=True)

    # Build documents
    candidate_ids = [c["candidate_id"] for c in candidates]
    documents = [build_candidate_document(c) for c in tqdm(candidates, desc="Building docs")]

    with open(art / "candidate_ids.json", "w") as f:
        json.dump(candidate_ids, f)

    # Embeddings
    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(documents, batch_size=EMBED_BATCH_SIZE, show_progress_bar=True, normalize_embeddings=True)
    np.save(art / "embeddings.f16.npy", embeddings.astype(np.float16))

    # JD embedding
    jd_text = build_jd_text(config)
    jd_emb = model.encode([jd_text], normalize_embeddings=True)
    np.save(art / "jd_embedding.npy", jd_emb[0])

    print(f"  Inline precompute complete. Artifacts in {art}/")

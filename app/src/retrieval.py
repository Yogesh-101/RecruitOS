"""
Stage 2: Hybrid recall combining dense embeddings + BM25 + structured priors.
"""

import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi


TIER5_PATTERNS = [
    "recommendation", "ranking model", "semantic search", "vector",
    "matching", "search infrastructure", "retrieval system",
    "candidate matching", "relevance", "discovery",
    "hybrid search", "dense retrieval", "re-ranking",
]


class HybridRetriever:
    def __init__(self, artifacts_dir: str, documents: list[str] | None = None):
        art = Path(artifacts_dir)

        # Load precomputed embeddings (float16 → float32 for dot product)
        self.embeddings = np.load(art / "embeddings.f16.npy").astype(np.float32)
        self.jd_embedding = np.load(art / "jd_embedding.npy").astype(np.float32)

        with open(art / "candidate_ids.json") as f:
            self.candidate_ids = json.load(f)

        corpus_path = art / "bm25_corpus.json"
        if corpus_path.exists():
            with open(corpus_path) as f:
                corpus = json.load(f)
        elif documents is not None:
            corpus = [doc.lower().split() for doc in documents]
        else:
            raise ValueError(
                "BM25 corpus missing; pass documents aligned with candidate_ids.json"
            )
        self.bm25 = BM25Okapi(corpus)

        self.id_to_idx = {cid: i for i, cid in enumerate(self.candidate_ids)}

    def score_all(self, jd_text: str, candidates: list[dict], gate_scores: dict[str, float]) -> dict[str, float]:
        """Compute hybrid recall scores for all candidates that passed gates."""
        jd_tokens = jd_text.lower().split()
        bm25_scores = self.bm25.get_scores(jd_tokens)

        # Normalize BM25 scores to [0, 1]
        bm25_max = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
        bm25_norm = bm25_scores / bm25_max

        # Dense cosine similarity (embeddings are already L2-normalized)
        dense_scores = self.embeddings @ self.jd_embedding

        results = {}
        for candidate in candidates:
            cid = candidate["candidate_id"]
            gate_score = gate_scores.get(cid, 0)
            if gate_score < 0.01:
                continue

            idx = self.id_to_idx.get(cid)
            if idx is None:
                continue

            dense = float(dense_scores[idx])
            bm25_s = float(bm25_norm[idx])

            # Structured prior based on title/yoe/location
            prior = self._structured_prior(candidate)

            # Tier-5 rescue: career narrative mentions ML product patterns
            # without relying on skill keywords
            tier5_boost = self._tier5_boost(candidate)

            recall = (0.55 * dense + 0.30 * bm25_s + 0.15 * prior + tier5_boost)
            results[cid] = recall * gate_score

        return results

    def _structured_prior(self, candidate: dict) -> float:
        profile = candidate["profile"]
        score = 0.0

        title_lower = profile.get("current_title", "").lower()
        ai_titles = ["ai engineer", "ml engineer", "data scientist", "nlp",
                      "machine learning", "applied ml", "applied scientist",
                      "staff machine learning", "lead ai", "mlops"]
        if any(t in title_lower for t in ai_titles):
            score += 0.5

        yoe = profile.get("years_of_experience", 0)
        if 5 <= yoe <= 9:
            score += 0.3
        elif 4 <= yoe <= 12:
            score += 0.15

        location = profile.get("location", "").lower()
        if any(c in location for c in ["pune", "noida", "gurgaon", "gurugram", "delhi"]):
            score += 0.2
        elif any(c in location for c in ["bangalore", "bengaluru", "hyderabad", "mumbai", "chennai"]):
            score += 0.1

        return min(score, 1.0)

    def _tier5_boost(self, candidate: dict) -> float:
        career_text = " ".join(
            r.get("description", "") for r in candidate.get("career_history", [])
        ).lower()
        summary = candidate["profile"].get("summary", "").lower()
        narrative = career_text + " " + summary

        hits = sum(1 for p in TIER5_PATTERNS if p in narrative)
        if hits >= 3:
            return 0.1
        elif hits >= 2:
            return 0.05
        return 0.0

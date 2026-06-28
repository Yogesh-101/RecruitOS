"""
Stage 4: Cross-encoder reranking on top-K candidates.
Uses ms-marco-MiniLM for pairwise (JD, candidate_narrative) scoring.
"""

from sentence_transformers import CrossEncoder

from src.document_builder import build_candidate_document

from src.models_config import CROSS_ENCODER_MODEL

MODEL_NAME = CROSS_ENCODER_MODEL


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(MODEL_NAME, max_length=512)

    def rerank(
        self,
        jd_text: str,
        candidates: list[dict],
        stage3_scores: dict[str, float],
        top_k: int = 200,
    ) -> list[tuple[str, float]]:
        """Rerank top candidates using cross-encoder scores blended with stage3."""
        # Sort by stage3 score, take top_k for reranking
        sorted_cids = sorted(stage3_scores, key=stage3_scores.get, reverse=True)[:top_k]
        cid_to_candidate = {c["candidate_id"]: c for c in candidates}

        pairs = []
        valid_cids = []
        for cid in sorted_cids:
            c = cid_to_candidate.get(cid)
            if c is None:
                continue
            doc = build_candidate_document(c)
            pairs.append((jd_text[:500], doc[:500]))
            valid_cids.append(cid)

        if not pairs:
            return []

        rerank_scores = self.model.predict(pairs, show_progress_bar=True)

        # Normalize rerank scores to [0, 1]
        rmin, rmax = float(min(rerank_scores)), float(max(rerank_scores))
        spread = rmax - rmin if rmax > rmin else 1.0

        results = []
        for cid, rs in zip(valid_cids, rerank_scores):
            norm_rs = (float(rs) - rmin) / spread
            s3 = stage3_scores.get(cid, 0)
            blended = 0.7 * norm_rs + 0.3 * s3
            results.append((cid, blended))

        results.sort(key=lambda x: (-x[1], x[0]))
        return results

#!/usr/bin/env python3
"""
Precompute embeddings for all candidates (incremental, resumable).

Usage:
    python scripts/precompute.py --candidates data/candidates.jsonl --out artifacts/
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.document_builder import build_candidate_document
from src.models_config import EMBEDDING_MODEL, EMBED_BATCH_SIZE


def main():
    parser = argparse.ArgumentParser(description="Precompute embeddings")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", default="artifacts", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "embeddings.f16.npy"
    ids_path = out_dir / "candidate_ids.json"

    print("[precompute] Loading candidates...")
    candidate_ids = []
    documents = []
    with open(args.candidates, "r") as f:
        for line in tqdm(f, desc="Reading JSONL"):
            c = json.loads(line)
            candidate_ids.append(c["candidate_id"])
            documents.append(build_candidate_document(c))

    n = len(candidate_ids)
    print(f"[precompute] Loaded {n} candidates")

    with open(ids_path, "w") as f:
        json.dump(candidate_ids, f)

    from sentence_transformers import SentenceTransformer
    import torch

    torch.set_num_threads(8)
    print(f"[precompute] Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    dim = model.get_sentence_embedding_dimension()

    # Resume support
    start_idx = 0
    if emb_path.exists():
        existing = np.load(emb_path, mmap_mode="r")
        if existing.shape[0] == n:
            # Find first all-zero row (unfinished)
            for i in range(n):
                if not np.any(existing[i]):
                    start_idx = i
                    break
            else:
                start_idx = n
            if start_idx >= n:
                print("[precompute] Embeddings already complete, skipping encode.")
            else:
                print(f"[precompute] Resuming from index {start_idx}")
        else:
            emb_path.unlink()

    if start_idx < n:
        emb_mmap = np.lib.format.open_memmap(
            emb_path, mode="w+", dtype=np.float16, shape=(n, dim)
        )
        print(f"[precompute] Encoding (batch_size={EMBED_BATCH_SIZE})...")
        t0 = time.time()
        for i in tqdm(range(start_idx, n, EMBED_BATCH_SIZE), desc="Batches"):
            batch_docs = documents[i : i + EMBED_BATCH_SIZE]
            batch_emb = model.encode(
                batch_docs,
                batch_size=EMBED_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            emb_mmap[i : i + len(batch_emb)] = batch_emb.astype(np.float16)
            emb_mmap.flush()
        print(f"[precompute] Embeddings done in {time.time() - t0:.1f}s")

    from src.jd_parser import load_config, build_jd_text

    config = load_config("config/jd_requirements.yaml")
    jd_text = build_jd_text(config)
    jd_emb = model.encode([jd_text], normalize_embeddings=True)
    np.save(out_dir / "jd_embedding.npy", jd_emb[0])

    emb_size = emb_path.stat().st_size / 1e6
    print(f"[precompute] Artifacts saved to {out_dir}/")
    print(f"  embeddings.f16.npy: {emb_size:.1f} MB")
    print(f"  candidate_ids.json: {n} IDs")
    print(f"  jd_embedding.npy: {jd_emb.shape[1]}-dim")


if __name__ == "__main__":
    main()

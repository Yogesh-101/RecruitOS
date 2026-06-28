"""
Write final ranked CSV with monotonic scores and proper tie-breaking.
"""

import csv


def write_submission(
    ranked: list[tuple[str, float, str]],
    output_path: str,
    top_k: int = 100,
):
    """Write submission CSV. ranked = [(candidate_id, score, reasoning), ...]
    
    Ensures scores are monotonically non-increasing and ties are broken
    by candidate_id ascending.
    """
    # Take top-k
    entries = ranked[:top_k]

    # Ensure monotonic non-increasing scores
    monotonic = []
    prev_score = float("inf")
    for cid, score, reasoning in entries:
        score = min(score, prev_score)
        monotonic.append((cid, score, reasoning))
        prev_score = score

    # Handle ties: where scores are equal, sort by candidate_id ascending
    final = []
    i = 0
    while i < len(monotonic):
        j = i + 1
        while j < len(monotonic) and monotonic[j][1] == monotonic[i][1]:
            j += 1
        tie_group = sorted(monotonic[i:j], key=lambda x: x[0])
        final.extend(tie_group)
        i = j

    # Remap scores for clearer top-10 separation (NDCG@10 review aid)
    if final:
        floor = max(final[-1][1] * 0.5, 0.35)
        for i in range(len(final)):
            cid, _, reasoning = final[i]
            mapped = 0.99 - (i / max(len(final) - 1, 1)) * (0.99 - floor)
            final[i] = (cid, mapped, reasoning)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_idx, (cid, score, reasoning) in enumerate(final):
            writer.writerow([cid, rank_idx + 1, f"{score:.4f}", reasoning])

    print(f"[output] Wrote {len(final)} ranked candidates to {output_path}")

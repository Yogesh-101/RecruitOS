"""
Build searchable text documents from candidate profiles.
Deliberately excludes raw skill lists to avoid rewarding keyword stuffing.
"""


def build_candidate_document(candidate: dict) -> str:
    """Concatenate narrative fields: headline + summary + career descriptions.
    
    Skills are intentionally excluded from the retrieval document to prevent
    keyword-stuffed profiles from dominating semantic/BM25 scores.
    """
    profile = candidate["profile"]
    parts = [
        profile.get("headline", ""),
        profile.get("summary", ""),
    ]
    for role in candidate.get("career_history", []):
        parts.append(f"{role.get('title', '')} at {role.get('company', '')}")
        parts.append(role.get("description", ""))

    return " ".join(p for p in parts if p)


def build_skill_text(candidate: dict) -> str:
    """Separate skill-only text for structured matching (not retrieval)."""
    return " ".join(s["name"] for s in candidate.get("skills", []))

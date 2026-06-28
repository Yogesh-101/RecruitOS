"""
Stage 1: Hard gates that filter or heavily penalize candidates.
Returns a gate_score in [0, 1] where 0 = disqualified.
"""

from datetime import datetime, date

REFERENCE_DATE = date(2026, 6, 27)

TRAP_TITLES = {
    "hr manager", "accountant", "civil engineer", "mechanical engineer",
    "sales executive", "customer support", "content writer",
    "graphic designer", "marketing manager", "operations manager",
}

AI_SKILL_MARKERS = {
    "llm", "nlp", "embedding", "retrieval", "ranking", "pytorch",
    "tensorflow", "rag", "vector", "transformer", "deep learning",
    "fine-tuning", "fine-tun", "bert", "gpt", "machine learning",
    "milvus", "faiss", "pinecone", "weaviate", "qdrant",
}

RESEARCH_POSITIVE = {"research", "phd", "published", "paper", "academic", "lab"}
PRODUCTION_NEGATIVE = {"production", "deploy", "ship", "serve", "pipeline", "user", "shipped", "launched", "live"}

LANGCHAIN_REQUIRED = {"pytorch", "tensorflow", "faiss", "milvus", "embedding", "retrieval", "ranking", "vector"}


def _count_ai_skills(candidate: dict) -> int:
    count = 0
    for s in candidate.get("skills", []):
        name_lower = s["name"].lower()
        if any(marker in name_lower for marker in AI_SKILL_MARKERS):
            count += 1
    return count


def _career_text(candidate: dict) -> str:
    parts = []
    for role in candidate.get("career_history", []):
        parts.append(role.get("title", "").lower())
        parts.append(role.get("description", "").lower())
    return " ".join(parts)


def _skill_names_lower(candidate: dict) -> set[str]:
    return {s["name"].lower() for s in candidate.get("skills", [])}


def apply_gates(candidate: dict, config: dict) -> float:
    """Return a gate multiplier in [0, 1]. 0 means disqualified."""
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    score = 1.0

    # --- Geo gate ---
    country = profile.get("country", "")
    location = profile.get("location", "")
    willing = signals.get("willing_to_relocate", False)
    tier1_cities = config.get("tier1_cities", [])

    if country != "India":
        if not willing:
            score *= 0.1
        else:
            score *= 0.5
    else:
        in_tier1 = any(city.lower() in location.lower() for city in tier1_cities)
        if in_tier1:
            score *= 1.0
        elif willing:
            score *= 0.85
        else:
            score *= 0.7

    # --- Title coherence gate ---
    title_lower = profile.get("current_title", "").lower()
    ai_skill_count = _count_ai_skills(candidate)

    if title_lower in TRAP_TITLES and ai_skill_count >= 5:
        return 0.0

    high_value = config.get("high_value_titles", [])
    is_high_value = any(t.lower() in title_lower for t in high_value)
    if is_high_value:
        score *= 1.0
    elif title_lower in TRAP_TITLES:
        score *= 0.05
    else:
        has_tech = any(k in title_lower for k in [
            "engineer", "developer", "data", "analyst", "architect",
            "scientist", "ml", "ai", "nlp", "devops", "backend",
            "software", "fullstack", "full-stack", "tech", "sre",
        ])
        score *= 0.7 if has_tech else 0.25

    # --- YoE soft gate ---
    yoe = profile.get("years_of_experience", 0)
    if 5 <= yoe <= 9:
        score *= 1.0
    elif 4 <= yoe < 5 or 9 < yoe <= 12:
        score *= 0.8
    elif 3 <= yoe < 4 or 12 < yoe <= 15:
        score *= 0.5
    else:
        score *= 0.2

    # --- Research-only disqualifier ---
    career = _career_text(candidate)
    research_hits = sum(1 for w in RESEARCH_POSITIVE if w in career)
    production_hits = sum(1 for w in PRODUCTION_NEGATIVE if w in career)
    if research_hits >= 3 and production_hits == 0:
        score *= 0.1

    # --- LangChain-only disqualifier ---
    skills_lower = _skill_names_lower(candidate)
    has_langchain = any("langchain" in s for s in skills_lower)
    if has_langchain:
        overlap = sum(1 for kw in LANGCHAIN_REQUIRED if any(kw in s for s in skills_lower))
        if overlap < 2:
            score *= 0.15

    # --- Title hopper ---
    roles = candidate.get("career_history", [])
    if len(roles) >= 4:
        total_months = sum(r.get("duration_months", 0) for r in roles)
        avg_tenure = total_months / len(roles)
        if avg_tenure < 14:
            score *= 0.3

    # --- Availability floor ---
    last_active_str = signals.get("last_active_date", "")
    if last_active_str:
        try:
            last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
            days_inactive = (REFERENCE_DATE - last_active).days
        except ValueError:
            days_inactive = 999
    else:
        days_inactive = 999

    response_rate = signals.get("recruiter_response_rate", 0)
    if days_inactive > 180 and response_rate < 0.15:
        score *= 0.05
    elif days_inactive > 120 and response_rate < 0.2:
        score *= 0.2
    elif days_inactive > 90:
        score *= 0.6

    return max(score, 0.0)

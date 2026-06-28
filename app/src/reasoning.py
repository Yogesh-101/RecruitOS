"""
Generate fact-based reasoning strings for ranked candidates.
No LLM calls — purely template-driven with evidence extraction.
"""

import random

TEMPLATES = [
    "{title} with {yoe} yrs at {company}; {evidence}; strong on {skills}. {location_fit}. {concern}",
    "{yoe}-yr {title} ({company}); {evidence}; core skills: {skills}. {location_fit}. {concern}",
    "{title} ({yoe} yrs); {evidence}. Proficient in {skills}; {location_fit}. {concern}",
    "Currently {title} at {company} ({yoe} yrs exp); {evidence}; key strengths: {skills}. {location_fit}. {concern}",
    "{title} with {yoe} years of experience; {evidence}. Skills include {skills}. {location_fit}. {concern}",
]


def _extract_evidence(candidate: dict) -> str:
    """Extract a concrete evidence snippet from career history."""
    career = candidate.get("career_history", [])
    if not career:
        return "broad industry experience"

    recent = career[0]
    desc = recent.get("description", "")

    evidence_markers = [
        "built", "shipped", "deployed", "designed", "led", "implemented",
        "migrated", "owned", "architected", "trained", "created", "developed",
        "optimized", "managed", "integrated",
    ]

    sentences = desc.replace(". ", ".\n").split("\n")
    for sent in sentences:
        if any(m in sent.lower() for m in evidence_markers):
            clean = sent.strip().rstrip(".")
            if len(clean) > 120:
                clean = clean[:117] + "..."
            return clean

    return desc[:100].strip().rstrip(".") if desc else "relevant industry experience"


def _extract_top_skills(candidate: dict, n: int = 3) -> str:
    """Pick the top N AI-relevant skills by endorsements."""
    ai_markers = {
        "llm", "nlp", "embedding", "retrieval", "pytorch", "tensorflow",
        "rag", "vector", "faiss", "milvus", "pinecone", "transformer",
        "machine learning", "deep learning", "xgboost", "ranking",
        "elasticsearch", "opensearch", "recommendation", "bert",
    }
    ai_skills = [
        s for s in candidate.get("skills", [])
        if any(m in s["name"].lower() for m in ai_markers)
    ]
    ai_skills.sort(key=lambda s: s.get("endorsements", 0), reverse=True)
    names = [s["name"] for s in ai_skills[:n]]
    return ", ".join(names) if names else "general engineering skills"


def _location_fit(candidate: dict) -> str:
    profile = candidate["profile"]
    loc = profile.get("location", "")
    country = profile.get("country", "")
    signals = candidate["redrob_signals"]
    willing = signals.get("willing_to_relocate", False)
    work_mode = signals.get("preferred_work_mode", "")

    target_cities = ["Pune", "Noida"]
    in_target = any(c in loc for c in target_cities)

    if in_target:
        return f"Based in {loc} (target location)"
    elif country == "India" and willing:
        return f"Based in {loc}, willing to relocate"
    elif country == "India":
        return f"Based in {loc} ({work_mode} preference)"
    elif willing:
        return f"Based in {loc}, {country} — open to relocation"
    else:
        return f"Based in {loc}, {country} — relocation uncertain"


def _identify_concern(candidate: dict) -> str:
    """Surface one honest concern, if any."""
    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    concerns = []

    yoe = profile.get("years_of_experience", 0)
    if yoe < 5:
        concerns.append(f"slightly below target experience ({yoe:.0f} yrs vs 5-9 preferred)")
    elif yoe > 9:
        concerns.append(f"above target experience range ({yoe:.0f} yrs vs 5-9 preferred)")

    notice = signals.get("notice_period_days", 0)
    if notice > 90:
        concerns.append(f"long notice period ({notice} days)")

    response_rate = signals.get("recruiter_response_rate", 0)
    if response_rate < 0.3:
        concerns.append(f"low recruiter response rate ({response_rate:.0%})")

    github = signals.get("github_activity_score", -1)
    if github < 0:
        concerns.append("no GitHub activity linked")
    elif github < 20:
        concerns.append(f"limited GitHub activity (score: {github:.0f})")

    work_mode = signals.get("preferred_work_mode", "")
    if work_mode == "remote":
        concerns.append("prefers remote (role is hybrid)")

    if not concerns:
        return "No significant concerns identified"

    return "Concern: " + concerns[0]


def generate_reasoning(candidate: dict, rank: int) -> str:
    profile = candidate["profile"]
    title = profile.get("current_title", "Unknown")
    yoe = profile.get("years_of_experience", 0)
    company = profile.get("current_company", "")

    evidence = _extract_evidence(candidate)
    skills = _extract_top_skills(candidate)
    loc = _location_fit(candidate)
    concern = _identify_concern(candidate)

    # Vary template by rank to avoid repetition
    template = TEMPLATES[rank % len(TEMPLATES)]
    return template.format(
        title=title,
        yoe=f"{yoe:.0f}",
        company=company,
        evidence=evidence,
        skills=skills,
        location_fit=loc,
        concern=concern,
    )

"""
Stage 3: Multi-signal feature scoring.
Skill evidence, title/career trajectory, JD alignment.
"""

import math
import re

from src.gates import TRAP_TITLES

PROFICIENCY_WEIGHTS = {
    "beginner": 0.2,
    "intermediate": 0.5,
    "advanced": 0.8,
    "expert": 1.0,
}

AI_SKILL_MARKERS = {
    "llm", "nlp", "embedding", "retrieval", "ranking", "pytorch",
    "tensorflow", "rag", "vector", "transformer", "deep learning",
    "fine-tuning", "bert", "gpt", "machine learning", "milvus",
    "faiss", "pinecone", "weaviate", "qdrant", "opensearch",
    "elasticsearch", "sentence-transformer", "bge", "e5",
    "pgvector", "ndcg", "mrr", "xgboost", "lightgbm",
    "lora", "qlora", "peft", "hugging face", "langchain",
    "mlflow", "kubeflow", "sagemaker", "computer vision",
    "recommendation", "reinforcement learning", "cnn", "rnn",
    "attention", "diffusion", "stable diffusion", "generative",
}

HIGH_VALUE_TITLES = {
    "senior ai engineer", "ai engineer", "applied ml engineer",
    "ml engineer", "machine learning engineer", "staff machine learning engineer",
    "lead ai engineer", "senior nlp engineer", "nlp engineer",
    "senior data scientist", "data scientist", "research engineer",
    "applied scientist", "senior ml engineer", "mlops engineer",
}

SHIPPER_PATTERNS = [
    r"\bshipped\b", r"\bproduction\b", r"\bdeployed\b", r"\blaunched\b",
    r"\ba/b test", r"\breal user", r"\bend-to-end\b", r"\blive system",
    r"\bpipeline\b", r"\bserved?\b", r"\bscale\b", r"\blatency\b",
    r"\bthroughput\b", r"\bsla\b", r"\bmonitor", r"\bindex refresh",
    r"\bembedding drift", r"\boffline.online", r"\bonline.offline",
]


def skill_evidence_score(candidate: dict) -> float:
    """Score skills by evidence depth, not keyword count.
    
    Penalizes non-AI titles with many AI skills (stuffer signal).
    """
    skills = candidate.get("skills", [])
    assessments = candidate["redrob_signals"].get("skill_assessment_scores", {})
    yoe_months = candidate["profile"].get("years_of_experience", 0) * 12

    title_lower = candidate["profile"].get("current_title", "").lower()
    is_ai_title = any(t in title_lower for t in HIGH_VALUE_TITLES)

    total = 0.0
    ai_skill_scores = []
    for skill in skills:
        name_lower = skill["name"].lower()
        is_ai = any(marker in name_lower for marker in AI_SKILL_MARKERS)
        if not is_ai:
            continue

        prof = PROFICIENCY_WEIGHTS.get(skill.get("proficiency", "beginner"), 0.2)
        endorsements = skill.get("endorsements", 0)
        duration = min(skill.get("duration_months", 0), yoe_months + 6)

        assessment = assessments.get(skill["name"])
        if assessment is not None:
            assess_factor = assessment / 100.0
        else:
            assess_factor = 0.7

        per_skill = prof * math.log1p(endorsements) * (duration / max(yoe_months, 12)) * assess_factor
        ai_skill_scores.append(per_skill)

    if not ai_skill_scores:
        return 0.0

    # Aggregate: sum of top-8 skill scores, normalized
    ai_skill_scores.sort(reverse=True)
    total = sum(ai_skill_scores[:8])

    # Title coherence multiplier
    if not is_ai_title:
        total *= 0.3

    return min(total / 4.0, 1.0)


def title_career_score(candidate: dict) -> float:
    """Score based on title taxonomy and career trajectory signals."""
    profile = candidate["profile"]
    title_lower = profile.get("current_title", "").lower()

    if title_lower in TRAP_TITLES:
        return 0.02

    # Title value
    title_score = 0.0
    if any(t in title_lower for t in ["senior ai engineer", "lead ai engineer", "staff machine learning"]):
        title_score = 1.0
    elif any(t in title_lower for t in ["ai engineer", "ml engineer", "machine learning engineer", "applied ml"]):
        title_score = 0.85
    elif any(t in title_lower for t in ["nlp engineer", "senior nlp", "data scientist", "senior data scientist"]):
        title_score = 0.75
    elif any(t in title_lower for t in ["research engineer", "applied scientist", "mlops"]):
        title_score = 0.6
    elif any(t in title_lower for t in ["software engineer", "backend engineer", "data engineer", "senior software"]):
        title_score = 0.35
    elif any(t in title_lower for t in ["developer", "analyst", "devops"]):
        title_score = 0.2
    else:
        title_score = 0.05

    # Career narrative: shipper signals
    career_text = " ".join(
        r.get("description", "") for r in candidate.get("career_history", [])
    ).lower()

    shipper_hits = sum(1 for p in SHIPPER_PATTERNS if re.search(p, career_text))
    shipper_score = min(shipper_hits / 8.0, 1.0)

    # Penalty: architecture/tech lead without code signals recently
    recent_role = candidate["career_history"][0] if candidate.get("career_history") else {}
    recent_desc = recent_role.get("description", "").lower()
    if any(k in recent_desc for k in ["architecture", "tech lead", "principal"]):
        if not any(k in recent_desc for k in ["code", "implement", "build", "wrote", "python"]):
            shipper_score *= 0.5

    return 0.55 * title_score + 0.45 * shipper_score


def jd_alignment_score(candidate: dict, config: dict) -> float:
    """Check structured alignment against JD must-haves and nice-to-haves."""
    career_text = " ".join(
        r.get("description", "") for r in candidate.get("career_history", [])
    ).lower()
    summary = candidate["profile"].get("summary", "").lower()
    narrative = career_text + " " + summary
    skill_names = {s["name"].lower() for s in candidate.get("skills", [])}

    # Must-haves: score each concept
    must_have_scores = []
    for group in config.get("must_have_skills", []):
        keywords = [k.lower() for k in group.get("keywords", [])]
        patterns = [p.lower() for p in group.get("career_patterns", [])]

        skill_hit = any(any(kw in sn for kw in keywords) for sn in skill_names)
        career_hit = any(p in narrative for p in patterns)

        # Career evidence is worth more than skill-list mention
        if career_hit and skill_hit:
            must_have_scores.append(1.0)
        elif career_hit:
            must_have_scores.append(0.8)
        elif skill_hit:
            must_have_scores.append(0.5)
        else:
            must_have_scores.append(0.0)

    # Nice-to-haves
    nice_hits = 0
    for group in config.get("nice_to_have_skills", []):
        keywords = [k.lower() for k in group.get("keywords", [])]
        if any(any(kw in sn for kw in keywords) for sn in skill_names) or \
           any(kw in narrative for kw in keywords):
            nice_hits += 1

    must_avg = sum(must_have_scores) / max(len(must_have_scores), 1)
    nice_bonus = min(nice_hits / 5.0, 1.0) * 0.15

    return min(must_avg + nice_bonus, 1.0)

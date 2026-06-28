"""
Honeypot detection via cross-field consistency checks.
Conservative thresholds to avoid false positives on real candidates.
"""


def honeypot_score(candidate: dict) -> float:
    """Return a suspicion score in [0, 1]. Higher = more suspicious.
    
    Candidates with score > 0.5 are likely honeypots.
    """
    flags = 0
    total_checks = 7

    profile = candidate["profile"]
    signals = candidate["redrob_signals"]
    skills = candidate.get("skills", [])
    career = candidate.get("career_history", [])

    yoe = profile.get("years_of_experience", 0)
    yoe_months = yoe * 12

    # 1. Expert proficiency but low assessment score
    assessments = signals.get("skill_assessment_scores", {})
    for skill in skills:
        if skill["name"] in assessments:
            if skill.get("proficiency") == "expert" and assessments[skill["name"]] < 35:
                flags += 1
                break

    # 2. Career timeline vs stated YoE mismatch (> 3 years gap)
    total_career_months = sum(r.get("duration_months", 0) for r in career)
    if abs(total_career_months - yoe_months) > 36:
        flags += 1

    # 3. Skill duration exceeds career length significantly
    for skill in skills:
        if skill.get("duration_months", 0) > yoe_months + 24:
            flags += 1
            break

    # 4. Many expert skills with zero endorsements
    expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("endorsements", 0) == 0
    )
    if expert_zero >= 5:
        flags += 1

    # 5. Impossibly high interview stats with low engagement
    if (signals.get("interview_completion_rate", 0) > 0.95 and
            signals.get("offer_acceptance_rate", 0) > 0.95 and
            signals.get("recruiter_response_rate", 0) < 0.1):
        flags += 1

    # 6. Verified nothing but perfect scores
    if (not signals.get("verified_email", False) and
            not signals.get("verified_phone", False) and
            not signals.get("linkedin_connected", False) and
            signals.get("profile_completeness_score", 0) > 95):
        flags += 1

    # 7. Title-skill mismatch: non-tech title with 10+ AI skills
    title_lower = profile.get("current_title", "").lower()
    non_tech_titles = {
        "hr manager", "accountant", "civil engineer", "mechanical engineer",
        "sales executive", "customer support", "content writer",
        "graphic designer", "marketing manager", "operations manager",
    }
    ai_count = sum(
        1 for s in skills
        if any(m in s["name"].lower() for m in [
            "llm", "nlp", "embedding", "pytorch", "tensorflow", "rag",
            "vector", "transformer", "deep learning", "machine learning",
        ])
    )
    if title_lower in non_tech_titles and ai_count >= 6:
        flags += 1

    return flags / total_checks

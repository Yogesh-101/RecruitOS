"""
Behavioral Availability Index (BAI).
Applied as a multiplier (0.6–1.15) on top of skill-match scores.
"""

from datetime import datetime, date

REFERENCE_DATE = date(2026, 6, 27)


def behavioral_multiplier(candidate: dict) -> float:
    """Compute BAI as a multiplicative factor reflecting real-world hireability."""
    signals = candidate["redrob_signals"]
    components = []

    # 1. Recruiter response rate (0-1) → strong hire signal
    response_rate = signals.get("recruiter_response_rate", 0)
    components.append(0.3 * min(response_rate / 0.7, 1.0))

    # 2. Recency (days since last active)
    last_active_str = signals.get("last_active_date", "")
    try:
        last_active = datetime.strptime(last_active_str, "%Y-%m-%d").date()
        days_inactive = (REFERENCE_DATE - last_active).days
    except (ValueError, TypeError):
        days_inactive = 365

    if days_inactive <= 14:
        recency = 1.0
    elif days_inactive <= 30:
        recency = 0.9
    elif days_inactive <= 60:
        recency = 0.75
    elif days_inactive <= 120:
        recency = 0.5
    else:
        recency = 0.2
    components.append(0.2 * recency)

    # 3. Open to work flag
    open_to_work = signals.get("open_to_work_flag", False)
    components.append(0.1 * (1.0 if open_to_work else 0.4))

    # 4. Interview completion rate
    interview_rate = signals.get("interview_completion_rate", 0.5)
    components.append(0.15 * min(interview_rate / 0.8, 1.0))

    # 5. Saved by recruiters (social proof)
    saved = signals.get("saved_by_recruiters_30d", 0)
    components.append(0.1 * min(saved / 8.0, 1.0))

    # 6. GitHub activity (technical engagement)
    github = signals.get("github_activity_score", -1)
    if github < 0:
        github_score = 0.4
    else:
        github_score = min(github / 70.0, 1.0)
    components.append(0.1 * github_score)

    # 7. Profile completeness
    completeness = signals.get("profile_completeness_score", 50)
    components.append(0.05 * min(completeness / 85.0, 1.0))

    raw = sum(components)
    # Map raw [0, 1] → multiplier [0.6, 1.15]
    return 0.6 + raw * 0.55

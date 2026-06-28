"""
Parse the JD requirements YAML into structured objects used by the pipeline.
"""

import yaml
from pathlib import Path


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_jd_text(config: dict) -> str:
    """Build a single text representation of the JD for embedding/BM25 queries."""
    parts = [config.get("jd_summary", "")]
    for skill_group in config.get("must_have_skills", []):
        parts.append(" ".join(skill_group.get("keywords", [])))
        parts.append(" ".join(skill_group.get("career_patterns", [])))
    for skill_group in config.get("nice_to_have_skills", []):
        parts.append(" ".join(skill_group.get("keywords", [])))
    return " ".join(parts)


def get_must_have_keywords(config: dict) -> list[set[str]]:
    """Return a list of keyword sets, one per must-have concept."""
    result = []
    for group in config.get("must_have_skills", []):
        kws = set()
        for k in group.get("keywords", []):
            kws.add(k.lower())
        for p in group.get("career_patterns", []):
            kws.add(p.lower())
        result.append(kws)
    return result


def get_nice_to_have_keywords(config: dict) -> list[set[str]]:
    result = []
    for group in config.get("nice_to_have_skills", []):
        kws = set()
        for k in group.get("keywords", []):
            kws.add(k.lower())
        result.append(kws)
    return result

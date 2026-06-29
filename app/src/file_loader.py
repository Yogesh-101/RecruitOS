"""
Load candidate records from JSON, JSONL, CSV, TSV, PDF, TXT, or XLSX uploads.
Builds minimal Redrob-schema-compatible profiles when source data is partial.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".json", ".jsonl", ".ndjson", ".csv", ".tsv", ".txt", ".pdf", ".xlsx", ".xls",
}

COLUMN_ALIASES = {
    "candidate_id": ("candidate_id", "id", "cand_id", "candidate"),
    "headline": ("headline", "tagline"),
    "summary": ("summary", "bio", "about", "profile_summary", "description"),
    "current_title": ("current_title", "title", "job_title", "role"),
    "current_company": ("current_company", "company", "employer"),
    "location": ("location", "city", "region"),
    "country": ("country", "nation"),
    "years_of_experience": ("years_of_experience", "yoe", "experience_years", "experience"),
    "skills": ("skills", "skill_list", "technologies"),
    "career_text": ("career_text", "experience", "work_history", "career_history", "resume"),
}


def _default_signals() -> dict:
    return {
        "profile_completeness_score": 75.0,
        "signup_date": "2025-06-01",
        "last_active_date": "2026-06-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 1,
        "recruiter_response_rate": 0.6,
        "avg_response_time_hours": 48.0,
        "skill_assessment_scores": {},
        "connection_count": 100,
        "endorsements_received": 10,
        "notice_period_days": 60,
        "expected_salary_range_inr_lpa": {"min": 15.0, "max": 35.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 30.0,
        "search_appearance_30d": 20,
        "saved_by_recruiters_30d": 2,
        "interview_completion_rate": 0.8,
        "offer_acceptance_rate": 0.7,
        "verified_email": True,
        "verified_phone": False,
        "linkedin_connected": False,
    }


def _normalize_row(row: dict) -> dict:
    """Map flexible CSV/TSV column names to canonical keys."""
    lower = {k.lower().strip(): v for k, v in row.items() if k}
    out = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower and str(lower[alias]).strip():
                out[canonical] = str(lower[alias]).strip()
                break
    return out


def _parse_skills(raw: str) -> list[dict]:
    if not raw or not raw.strip():
        return []
    parts = re.split(r"[;,|]", raw)
    skills = []
    for name in parts:
        name = name.strip()
        if name:
            skills.append({
                "name": name,
                "proficiency": "intermediate",
                "endorsements": 5,
                "duration_months": 24,
            })
    return skills


def _coerce_yoe(value: str | float | int | None) -> float:
    if value is None or value == "":
        return 5.0
    try:
        return float(value)
    except (TypeError, ValueError):
        m = re.search(r"(\d+(?:\.\d+)?)", str(value))
        return float(m.group(1)) if m else 5.0


def _row_to_candidate(row: dict, index: int, source: str) -> dict:
    if "candidate_id" in row and isinstance(row.get("profile"), dict):
        return row

    mapped = _normalize_row(row)

    if "data" in {k.lower() for k in row} or "profile_json" in {k.lower() for k in row}:
        for key, val in row.items():
            if key.lower() in {"data", "profile_json", "candidate_json"} and val:
                try:
                    parsed = json.loads(val) if isinstance(val, str) else val
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    pass

    cid = mapped.get("candidate_id") or f"CAND_UPLOAD_{index:04d}"
    if not cid.startswith("CAND_"):
        cid = f"CAND_UPLOAD_{index:04d}"

    title = mapped.get("current_title", "Professional")
    summary = mapped.get("summary") or mapped.get("career_text") or mapped.get("headline", "")
    career_desc = mapped.get("career_text") or summary

    yoe = _coerce_yoe(mapped.get("years_of_experience"))

    return {
        "candidate_id": cid,
        "profile": {
            "anonymized_name": f"Candidate {index}",
            "headline": mapped.get("headline", title),
            "summary": summary[:4000] if summary else f"{title} profile imported from {source}.",
            "location": mapped.get("location", "India"),
            "country": mapped.get("country", "India"),
            "years_of_experience": yoe,
            "current_title": title,
            "current_company": mapped.get("current_company", "Unknown"),
            "current_company_size": "201-500",
            "current_industry": "Technology",
        },
        "career_history": [{
            "company": mapped.get("current_company", "Unknown"),
            "title": title,
            "start_date": "2020-01-01",
            "end_date": None,
            "duration_months": int(yoe * 12),
            "is_current": True,
            "industry": "Technology",
            "company_size": "201-500",
            "description": career_desc[:6000] if career_desc else summary[:6000],
        }],
        "education": [],
        "skills": _parse_skills(mapped.get("skills", "")),
        "redrob_signals": _default_signals(),
    }


def _load_json(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("JSON root must be an array of candidates.")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _load_csv(path: Path, delimiter: str = ",") -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")

    # Submission export format — not a candidate pool
    fields = {f.lower().strip() for f in reader.fieldnames}
    if fields >= {"candidate_id", "rank", "score"} and "headline" not in fields:
        raise ValueError(
            "This looks like a ranked submission CSV (rank/score), not a candidate pool. "
            "Upload JSON/JSONL or a CSV with profile columns (headline, summary, title, skills)."
        )

    rows = list(reader)
    return [_row_to_candidate(row, i + 1, path.name) for i, row in enumerate(rows)]


def _load_txt(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError("Text file is empty.")
    return [_text_to_candidate(text, path.stem)]


def _load_pdf(path: Path) -> list[dict]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF support requires pypdf. Install with: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = [p.extract_text() or "" for p in reader.pages]
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError(f"Could not extract text from PDF: {path.name}")
    return [_text_to_candidate(text, path.stem)]


def _load_xlsx(path: Path) -> list[dict]:
    try:
        import openpyxl
    except ImportError as exc:
        raise ValueError("Excel support requires openpyxl. Install with: pip install openpyxl") from exc

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    header = next(rows_iter, None)
    if not header:
        raise ValueError("Excel sheet is empty.")
    keys = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(header)]
    candidates = []
    for i, row in enumerate(rows_iter, start=1):
        if not any(cell is not None and str(cell).strip() for cell in row):
            continue
        row_dict = {keys[j]: row[j] for j in range(min(len(keys), len(row))) if row[j] is not None}
        candidates.append(_row_to_candidate(row_dict, i, path.name))
    wb.close()
    return candidates


def _text_to_candidate(text: str, name: str) -> dict:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    headline = lines[0][:200] if lines else "Uploaded profile"
    title = headline.split("|")[0].split("—")[0].strip()[:120] or "Professional"

    yoe = 5.0
    m = re.search(r"(\d+(?:\.\d+)?)\+?\s*years?", text, re.I)
    if m:
        yoe = float(m.group(1))

    skills = []
    skill_section = re.search(r"(skills|technologies|tech stack)\s*[:\-]?\s*(.+)", text, re.I | re.S)
    if skill_section:
        skills = _parse_skills(skill_section.group(2)[:500])

    return {
        "candidate_id": f"CAND_UPLOAD_{re.sub(r'[^A-Za-z0-9]', '_', name)[:20]}",
        "profile": {
            "anonymized_name": name[:80],
            "headline": headline,
            "summary": text[:4000],
            "location": "India",
            "country": "India",
            "years_of_experience": yoe,
            "current_title": title,
            "current_company": "Unknown",
            "current_company_size": "201-500",
            "current_industry": "Technology",
        },
        "career_history": [{
            "company": "Unknown",
            "title": title,
            "start_date": "2020-01-01",
            "end_date": None,
            "duration_months": int(yoe * 12),
            "is_current": True,
            "industry": "Technology",
            "company_size": "201-500",
            "description": text[:6000],
        }],
        "education": [],
        "skills": skills,
        "redrob_signals": _default_signals(),
    }


def load_candidates_from_path(path: str | Path) -> list[dict]:
    """Load one or more candidates from a file path."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"File not found: {p}")

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext in {".json", ".jsonl", ".ndjson"}:
        candidates = _load_json(p)
    elif ext == ".csv":
        candidates = _load_csv(p, delimiter=",")
    elif ext == ".tsv":
        candidates = _load_csv(p, delimiter="\t")
    elif ext == ".txt":
        candidates = _load_txt(p)
    elif ext == ".pdf":
        candidates = _load_pdf(p)
    elif ext in {".xlsx", ".xls"}:
        candidates = _load_xlsx(p)
    else:
        raise ValueError(f"Unsupported extension: {ext}")

    if not candidates:
        raise ValueError(f"No candidates found in {p.name}")

    return candidates


def resolve_upload_paths(file_obj) -> list[Path]:
    """Normalize Gradio File component output to a list of paths."""
    if file_obj is None:
        return []
    if isinstance(file_obj, (str, Path)):
        return [Path(file_obj)]
    if isinstance(file_obj, list):
        return [Path(f) for f in file_obj if f]
    if hasattr(file_obj, "name"):
        return [Path(file_obj.name)]
    return [Path(str(file_obj))]


def load_candidates_from_upload(file_obj) -> tuple[list[dict], str]:
    """Load candidates from Gradio upload (single or multiple files)."""
    paths = resolve_upload_paths(file_obj)
    if not paths:
        return [], ""

    all_candidates: list[dict] = []
    sources: list[str] = []

    for path in paths:
        loaded = load_candidates_from_path(path)
        all_candidates.extend(loaded)
        sources.append(f"{path.name} ({len(loaded)})")

    note = f"Loaded from: {', '.join(sources)}"
    return all_candidates, note

"""Notebook Reviewer: parse a .ipynb with nbformat, run static checks, and grade
it against the six-criterion rubric with the OpenAI API.

Pipeline::

    bytes ──parse_notebook──> ParsedNotebook ──static_analysis.analyze_notebook──> analysis (JSON)
                                     │                                               │
                                     └──── notebook_to_text ─────────────────────────┴──> AI (JSON mode) ──> report
                                                                          (offline: heuristic_rubric on the same analysis)

The final score is always computed here from the rubric with fixed weights,
so it is consistent between AI and offline modes.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import nbformat

from services import curriculum_manager as cm
from services import static_analysis as sa
from services.openai_client import get_client, get_model
from services.prompts import REVIEWER_SYSTEM_PROMPT, REVIEWER_USER_TEMPLATE

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_PROMPT_CHARS = 14_000
MAX_OUTPUT_CHARS = 400

RUBRIC_WEIGHTS: dict[str, int] = {
    "knowledge": 20,
    "coding": 20,
    "data_cleaning": 15,
    "modeling": 20,
    "documentation": 15,
    "visualization": 10,
}
RUBRIC_LABELS = {
    "knowledge": "Knowledge",
    "coding": "Coding",
    "data_cleaning": "Data Cleaning",
    "modeling": "Modeling",
    "documentation": "Documentation",
    "visualization": "Visualization",
}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@dataclass
class Cell:
    """One markdown or code cell with its text outputs and execution/error flags."""
    index: int
    cell_type: str  # "markdown" | "code"
    source: str
    outputs: list[str] = field(default_factory=list)
    has_error: bool = False
    executed: bool = False


@dataclass
class ParsedNotebook:
    """The notebook's markdown and code cells in order."""
    cells: list[Cell]

    @property
    def markdown_cells(self) -> list[Cell]:
        """Markdown cells only."""
        return [c for c in self.cells if c.cell_type == "markdown"]

    @property
    def code_cells(self) -> list[Cell]:
        """Code cells only."""
        return [c for c in self.cells if c.cell_type == "code"]

    @property
    def all_code(self) -> str:
        """All code joined in cell order."""
        return "\n".join(c.source for c in self.code_cells)

    @property
    def all_markdown(self) -> str:
        """All markdown joined in cell order."""
        return "\n".join(c.source for c in self.markdown_cells)

    def stats(self) -> dict[str, int]:
        """Basic counts: cells, executed cells, errors, lines of code, markdown words."""
        return {
            "total_cells": len(self.cells),
            "markdown_cells": len(self.markdown_cells),
            "code_cells": len(self.code_cells),
            "executed_code_cells": sum(c.executed for c in self.code_cells),
            "cells_with_errors": sum(c.has_error for c in self.code_cells),
            "lines_of_code": sum(len([l for l in c.source.splitlines() if l.strip()])
                                 for c in self.code_cells),
            "markdown_words": len(self.all_markdown.split()),
        }


def _output_text(output: dict[str, Any]) -> tuple[str, bool]:
    otype = output.get("output_type")
    if otype == "stream":
        return str(output.get("text", "")), False
    if otype == "error":
        return f"{output.get('ename', 'Error')}: {output.get('evalue', '')}", True
    if otype in ("execute_result", "display_data"):
        data = output.get("data", {})
        if "text/plain" in data:
            return str(data["text/plain"]), False
        if any(k.startswith("image/") for k in data):
            return "[image output]", False
        if "text/html" in data:
            return "[html output]", False
    return "", False


def parse_notebook(raw: bytes | str) -> ParsedNotebook:
    """Parse notebook bytes with nbformat. Raises ValueError for invalid files."""
    if isinstance(raw, bytes):
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError("Notebook is larger than 5 MB. Clear large outputs and try again.")
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("File is not UTF-8 text. Is it really a .ipynb notebook?") from exc
    try:
        nb = nbformat.reads(raw, as_version=4)
    except Exception as exc:
        raise ValueError(f"Could not read the notebook: {exc}") from exc

    cells: list[Cell] = []
    for i, c in enumerate(nb.cells):
        if c.cell_type not in ("markdown", "code"):
            continue
        cell = Cell(index=i, cell_type=c.cell_type, source=str(c.source))
        if c.cell_type == "code":
            cell.executed = c.get("execution_count") is not None
            for out in c.get("outputs", []):
                text, is_err = _output_text(out)
                cell.has_error = cell.has_error or is_err
                if text:
                    cell.outputs.append(text[:MAX_OUTPUT_CHARS])
        cells.append(cell)
    if not cells:
        raise ValueError("The notebook has no markdown or code cells.")
    return ParsedNotebook(cells=cells)


# ---------------------------------------------------------------------------
# Static analysis (cheap, deterministic signals)
# ---------------------------------------------------------------------------

def static_checks(nb: ParsedNotebook) -> dict[str, Any]:
    """Flat flags derived from the deterministic static analysis (see static_analysis.py)."""
    return sa.flags(sa.analyze_notebook(nb))


def heuristic_rubric(checks: dict[str, Any]) -> dict[str, int]:
    """Deterministic rubric used offline and as a sanity floor for the AI."""
    def pts(*flags: str, base: int = 30, each: int = 0) -> int:
        """Score from how many of ``flags`` are present: base + each per hit, capped at 100."""
        hit = sum(bool(checks.get(f)) for f in flags)
        each = each or (70 // max(1, len(flags)))
        return min(100, base + hit * each)

    documentation = 15 + int(min(1.0, checks["markdown_ratio"] / 0.35) * 30)
    documentation += int(min(1.0, checks["markdown_words"] / 300) * 40)
    documentation += 15 if checks["has_conclusion"] else 0

    coding = 40 + 20 * checks["execution_ratio"]
    coding += 15 if checks["cells_with_errors"] == 0 else -10 * min(3, checks["cells_with_errors"])
    coding += 15 if checks["uses_pipeline"] or checks["defines_functions"] else 0
    coding += 10 if checks["uses_pandas"] else 0

    modeling = pts("splits_data", "trains_model", "evaluates_model", "uses_sklearn",
                   base=15, each=20)
    if checks["possible_leakage"]:
        modeling -= 15

    # Offline we can only infer understanding from workflow coverage, so cap it at 85.
    knowledge = pts("inspects_data", "handles_missing", "encodes", "splits_data",
                    "evaluates_model", "has_conclusion", base=25, each=10)

    rubric = {
        "knowledge": knowledge,
        "coding": round(coding),
        "data_cleaning": pts("handles_missing", "handles_duplicates", "handles_outliers",
                             "cleans_categories", "encodes", base=20, each=16),
        "modeling": modeling,
        "documentation": documentation,
        "visualization": 85 if checks["visualizes"] else 25,
    }
    return {k: int(max(0, min(100, v))) for k, v in rubric.items()}


def weighted_score(rubric: dict[str, int]) -> int:
    """Overall score (0-100) from the six rubric scores and RUBRIC_WEIGHTS."""
    total = sum(RUBRIC_WEIGHTS.values())
    return round(sum(rubric.get(k, 0) * w for k, w in RUBRIC_WEIGHTS.items()) / total)


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

def notebook_to_text(nb: ParsedNotebook, max_chars: int = MAX_PROMPT_CHARS) -> str:
    """Compact, ordered text rendering of the notebook for the LLM."""
    parts: list[str] = []
    for c in nb.cells:
        if c.cell_type == "markdown":
            parts.append(f"[Cell {c.index} | MARKDOWN]\n{c.source.strip()}")
        else:
            block = f"[Cell {c.index} | CODE]\n{c.source.strip()}"
            if c.outputs:
                block += "\n[Output]\n" + "\n".join(o.strip() for o in c.outputs)[:MAX_OUTPUT_CHARS]
            parts.append(block)
    text = "\n\n".join(parts)
    if len(text) > max_chars:
        head = text[: int(max_chars * 0.7)]
        tail = text[-int(max_chars * 0.3):]
        text = f"{head}\n\n[... middle of notebook truncated ...]\n\n{tail}"
    return text


# ---------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------

REVIEW_MAX_TOKENS = 1200


def review_notebook(nb: ParsedNotebook, analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a full feedback report. Never raises for AI/network problems.

    Step 1 (always, deterministic): static analysis of structure and ML workflow.
    Step 2: the analysis JSON + notebook text go to OpenAI for qualitative grading.
            Without a key (or on failure) a rule-based rubric is used instead.
    """
    analysis = analysis or sa.analyze_notebook(nb)
    checks = sa.flags(analysis)
    client = get_client()
    if client is not None:
        try:
            return _ai_review(client, nb, analysis, checks)
        except Exception as exc:
            from services.ai_errors import describe_ai_error, estimate_tokens, log_ai_failure

            info = describe_ai_error(exc, get_model())
            log_ai_failure(info, "reviewer.grade", estimate_tokens(build_review_prompt(nb, analysis)),
                           REVIEW_MAX_TOKENS)
            report = _offline_review(checks, analysis)
            report["note"] = (f"The AI reviewer is temporarily unavailable ({info.title}: {info.provider} "
                              f"{info.model}), so this report uses the static analysis and automated "
                              f"checks only. {info.retry_text()}")
            report["ai_error"] = info.as_dict()
            return report
    return _offline_review(checks, analysis)


def build_review_prompt(nb: ParsedNotebook, analysis: dict[str, Any]) -> str:
    """The user message sent to the LLM: static analysis JSON first, then the notebook."""
    return REVIEWER_USER_TEMPLATE.format(
        static_analysis=json.dumps(analysis, indent=1),
        notebook_text=notebook_to_text(nb),
        lesson_titles="\n".join(f"- {t}" for t in cm.lesson_titles()),
    )


def _ai_review(client, nb: ParsedNotebook, analysis: dict[str, Any],
               checks: dict[str, Any]) -> dict[str, Any]:
    from services.ai_errors import log_ai_success

    prompt = build_review_prompt(nb, analysis)
    started = time.perf_counter()
    resp = client.chat.completions.create(
        model=get_model(),
        messages=[{"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=REVIEW_MAX_TOKENS,
        response_format={"type": "json_object"},
    )
    log_ai_success("reviewer.grade", get_model(), getattr(resp, "usage", None), time.perf_counter() - started)
    data = json.loads(resp.choices[0].message.content or "{}")
    return normalise_report(data, checks, mode="ai", analysis=analysis)


def normalise_report(data: dict[str, Any], checks: dict[str, Any], mode: str,
                     analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate/clean an AI response so the UI can always rely on its shape."""
    fallback = heuristic_rubric(checks)
    raw_rubric = data.get("rubric") or {}
    rubric = {}
    for key in RUBRIC_WEIGHTS:
        try:
            rubric[key] = int(max(0, min(100, round(float(raw_rubric.get(key))))))
        except (TypeError, ValueError):
            rubric[key] = fallback[key]

    def as_list(value: Any, limit: int = 6) -> list[str]:
        """Coerce a model field to a clean list of non-empty strings."""
        if isinstance(value, str):
            value = [value]
        return [str(v).strip() for v in (value or []) if str(v).strip()][:limit]

    next_title = str(data.get("recommended_next_lesson") or "")
    lesson = cm.find_lesson_by_title(next_title) or _suggest_lesson(checks)
    return {
        "mode": mode,
        "score": weighted_score(rubric),
        "rubric": rubric,
        "summary": str(data.get("summary") or "").strip(),
        "strengths": as_list(data.get("strengths")),
        "weaknesses": as_list(data.get("weaknesses")),
        "recommended_topics": as_list(data.get("recommended_topics"), 4),
        "recommended_next_lesson": {"id": lesson["id"], "title": lesson["title"],
                                    "path_title": lesson["path_title"]} if lesson else None,
        "checks": checks,
        "analysis": analysis,
    }


def _suggest_lesson(checks: dict[str, Any]) -> dict[str, Any] | None:
    """Pick the earliest gap in the ML workflow."""
    order = [
        ("handles_missing", "ml-02-01"),
        ("handles_duplicates", "ml-02-02"),
        ("encodes", "ml-03-02"),
        ("visualizes", "da-03-01"),
        ("splits_data", "ml-05-01"),
        ("scales", "ml-04-01"),
        ("evaluates_model", "ml-10-01"),
        ("uses_pipeline", "ml-11-01"),
    ]
    for flag, lesson_id in order:
        if not checks.get(flag):
            return cm.get_lesson(lesson_id)
    return cm.get_lesson("ml-07-01")


_STRENGTH_TEXT = {
    "inspects_data": "You inspect the data before working with it (head/info/describe).",
    "handles_missing": "You detect and handle missing values.",
    "handles_duplicates": "You check for and remove duplicate records.",
    "handles_outliers": "You investigate outliers instead of ignoring them.",
    "encodes": "You encode categorical variables so models can use them.",
    "scales": "You scale numeric features.",
    "splits_data": "You keep a separate test set for honest evaluation.",
    "evaluates_model": "You evaluate your model with appropriate metrics.",
    "uses_pipeline": "You use scikit-learn Pipelines / ColumnTransformer, which prevents leakage.",
    "visualizes": "You use charts to explore and explain the data.",
    "has_conclusion": "You finish with written conclusions or findings.",
}
_WEAKNESS_TEXT = {
    "handles_missing": "No missing-value handling found. Check `df.isna().sum()` and impute or drop with a justification.",
    "handles_duplicates": "No duplicate check found. Add `df.duplicated().sum()` and `drop_duplicates()`.",
    "handles_outliers": "Outliers aren't investigated. Use a boxplot or the IQR rule and decide how to treat them.",
    "encodes": "Categorical columns don't appear to be encoded. Use one-hot encoding for nominal features.",
    "splits_data": "No train/test split found. Evaluate on data the model hasn't seen with `train_test_split`.",
    "evaluates_model": "No evaluation metrics found. Report MAE/RMSE/R² (regression) or precision/recall/F1 (classification).",
    "visualizes": "No charts found. Add at least one labelled plot that supports a finding.",
    "has_conclusion": "Add a final markdown cell with conclusions, limitations and next steps.",
}


def _offline_review(checks: dict[str, Any], analysis: dict[str, Any] | None = None) -> dict[str, Any]:
    strengths = [t for k, t in _STRENGTH_TEXT.items() if checks.get(k)]
    weaknesses = [t for k, t in _WEAKNESS_TEXT.items() if not checks.get(k)]
    if checks["cells_with_errors"]:
        weaknesses.insert(0, f"{checks['cells_with_errors']} code cell(s) end in an error. "
                             "Fix them and use *Restart & Run All* before submitting.")
    if checks["possible_leakage"]:
        weaknesses.insert(0, "A scaler/encoder/imputer seems to be fitted before the train/test "
                             "split, which leaks test data into training. Split first, or use a Pipeline.")
    if checks["markdown_ratio"] < 0.2:
        weaknesses.append("Very little markdown. Explain *why* you do each step, not just *what*.")
    data = {
        "rubric": heuristic_rubric(checks),
        "summary": ("This report is based on automated checks of your notebook's structure and "
                    "code. Add an OpenAI API key for detailed, line-by-line instructor feedback."),
        "strengths": strengths[:5] or ["You submitted a notebook. That's the first step!"],
        "weaknesses": weaknesses[:5] or ["Great coverage! Ask the AI Instructor to challenge you with a harder dataset."],
        "recommended_topics": [],
    }
    report = normalise_report(data, checks, mode="offline", analysis=analysis)
    if report["recommended_next_lesson"]:
        report["recommended_topics"] = [report["recommended_next_lesson"]["title"]]
    return report


# ---------------------------------------------------------------------------
# Report export (stored in the Supabase 'reports' bucket and offered as download)
# ---------------------------------------------------------------------------

def report_markdown(filename: str, report: dict[str, Any], student_name: str = "",
                    student_id: str = "") -> str:
    """Human-readable Markdown version of a review report."""
    lines = ["# ML Mentor AI: Notebook Review", "",
             f"**Notebook:** {filename}  "]
    if student_name or student_id:
        lines.append(f"**Learner:** {student_name} ({student_id})  " if student_id
                     else f"**Learner:** {student_name}  ")
    lines += [f"**Reviewer:** {'AI instructor' if report.get('mode') == 'ai' else 'Automated checks'}",
              "", f"## Notebook Score: {report['score']}/100", "",
              "| Criterion | Score | Weight |", "|---|---|---|"]
    lines += [f"| {RUBRIC_LABELS[k]} | {v}/100 | {RUBRIC_WEIGHTS[k]}% |"
              for k, v in report["rubric"].items()]
    if report.get("summary"):
        lines += ["", "## Summary", report["summary"]]
    lines += ["", "## Strengths"] + [f"- {s}" for s in report.get("strengths", [])]
    lines += ["", "## Areas for Improvement"] + [f"- {w}" for w in report.get("weaknesses", [])]
    if report.get("recommended_topics"):
        lines += ["", "## Recommended Topics"] + [f"- {t}" for t in report["recommended_topics"]]
    analysis = report.get("analysis")
    if analysis:
        cov = analysis["workflow_coverage"]
        lines += ["", "## Static Analysis",
                  f"Workflow steps detected: {cov['steps_detected']}/{cov['steps_total']}"]
        if cov["missing_steps"]:
            lines.append("Missing: " + ", ".join(s.replace("_", " ") for s in cov["missing_steps"]))
        if analysis["risks"].get("leakage_detail"):
            lines.append(f"Warning: {analysis['risks']['leakage_detail']}")
    nxt = report.get("recommended_next_lesson")
    if nxt:
        lines += ["", "## Recommended Next Lesson", f"{nxt['title']} ({nxt['path_title']})"]
    return "\n".join(lines) + "\n"

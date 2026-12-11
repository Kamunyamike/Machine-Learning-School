"""Home dashboard data: the merged recent-activity feed and one recommended next step.

Both functions are pure: they take the summary from progress_tracker.get_summary()
and return plain dicts, so they are easy to test and the Home page only renders.
"""

from __future__ import annotations

from typing import Any

from services import curriculum_manager as cm
from services import dataset_mentor as dm

PAGE_PATHS = {
    "lesson": "pages/2_Learning_Paths.py",
    "instructor": "pages/3_AI_Instructor.py",
    "lab": "pages/4_Dataset_Lab.py",
    "review": "pages/5_Notebook_Review.py",
    "workspace": "pages/7_Dataset_Workspace.py",
    "progress": "pages/6_My_Progress.py",
}


def recent_activity(summary: dict[str, Any], limit: int = 6) -> list[dict[str, str]]:
    """Newest-first feed of lessons, generated datasets, uploads and notebook reviews.

    Each item: ``{"when": iso timestamp, "kind": str, "text": str}``.
    """
    items: list[dict[str, str]] = []
    for row in summary.get("progress_rows", []):
        lesson = cm.get_lesson(row["lesson"])
        if not lesson:
            continue
        verb = "Completed" if row["status"] == "completed" else "Started"
        items.append({"when": row.get("updated_at") or "", "kind": "Lesson",
                      "text": f"{verb} {lesson['title']}"})
    for d in summary.get("datasets", []):
        items.append({"when": d.get("created_at") or "", "kind": "Dataset Lab",
                      "text": f"Generated {d['domain']} dataset ({d['difficulty']}, {d['rows']:,} rows)"})
    for u in summary.get("uploads", []):
        stage = dm.step(u.get("journey_stage", 0))
        items.append({"when": u.get("updated_at") or u.get("created_at") or "", "kind": "Workspace",
                      "text": f"{u['filename']}: step {u.get('journey_stage', 0) + 1}, {stage.title}"})
    uploads = {u["id"]: u["filename"] for u in summary.get("uploads", [])}
    for d in summary.get("decisions", []):
        subject = f" on {d['subject']}" if d.get("subject") else ""
        items.append({"when": d.get("created_at") or "", "kind": "Decision",
                      "text": f"{d['choice']}{subject} ({uploads.get(d['upload_id'], 'dataset')})"})
    for r in summary.get("reviews", []):
        items.append({"when": r.get("created_at") or "", "kind": "Review",
                      "text": f"Reviewed {r['filename']}: {r['score']}/100"})
    items.sort(key=lambda i: i["when"], reverse=True)
    return items[:limit]


def next_step(summary: dict[str, Any], recommended: dict[str, Any] | None) -> dict[str, str]:
    """One concrete recommendation with a reason and a target page.

    Returns ``{"title", "reason", "action", "page"}``; ``page`` is a key of PAGE_PATHS.
    """
    done = summary.get("lessons_completed", 0)
    reviews = summary.get("reviews", [])
    uploads = summary.get("uploads", [])

    if done == 0 and recommended:
        return {"title": f"Start {recommended['title']}",
                "reason": "Your first lesson sets up everything that follows.",
                "action": "Open lesson", "page": "lesson"}
    if reviews and reviews[0]["score"] < 60:
        return {"title": f"Revise {reviews[0]['filename']}",
                "reason": f"Your latest review scored {reviews[0]['score']}/100. Apply the feedback "
                          "and resubmit to see the improvement.",
                "action": "Open Notebook Review", "page": "review"}
    active = next((u for u in uploads if u.get("journey_stage", 0) < dm.STEP_COUNT - 1), None)
    if active:
        stage = dm.step(active["journey_stage"])
        return {"title": f"Continue with {active['filename']}",
                "reason": f"You are on step {active['journey_stage'] + 1} of {dm.STEP_COUNT}: "
                          f"{stage.title}.",
                "action": "Open Dataset Workspace", "page": "workspace"}
    if done >= 3 and not reviews:
        return {"title": "Submit a notebook for review",
                "reason": f"You've completed {done} lessons. Instructor feedback on your own code is "
                          "the fastest way to improve.",
                "action": "Open Notebook Review", "page": "review"}
    if done >= 2 and not uploads and summary.get("datasets_generated", 0) == 0:
        return {"title": "Practise on a real dataset",
                "reason": "Upload your own data or generate a realistic practice dataset and "
                          "apply what you've learned.",
                "action": "Open Dataset Workspace", "page": "workspace"}
    if recommended:
        return {"title": f"Continue {recommended['title']}",
                "reason": f"Next in {recommended['path_title']}, Module {recommended['module_number']}: "
                          f"{recommended['module_title']}.",
                "action": "Open lesson", "page": "lesson"}
    return {"title": "Build a capstone project",
            "reason": "You've completed the curriculum. Apply it end to end on your own dataset.",
            "action": "Open Dataset Workspace", "page": "workspace"}

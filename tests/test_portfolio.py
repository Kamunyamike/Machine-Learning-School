"""Portfolio export: notebook runner, publication-quality notebook, readiness, README and repository zip."""

from __future__ import annotations

import io
import json
import tempfile
import zipfile

import nbformat
import pandas as pd
import pytest

from services import dataset_generator as dg
from services import dataset_profiler as dp
from services import decision_journal as dj
from services import notebook_builder as nbb
from services import notebook_runner as runner
from services import portfolio as pf
from services import project_coach as pc

SECTIONS = ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8.", "## 9.")
REASON = ("The data shows this is right, so I chose it over the alternative; I expect it to improve the "
          "test score and will check it against the baseline.")


@pytest.fixture(scope="module")
def project() -> nbb.ProjectInput:
    ds = dg.generate_dataset("WASH", "Intermediate", 700, seed=3)
    data = dg.to_csv_bytes(ds)
    df = dp.read_dataset("wash.csv", data)
    p = dp.profile_dataset(df, "wash.csv")
    D: list = []
    for i, (t, s, c, o) in enumerate([
        ("target", "", "child_diarrhoea_2wks", ""),
        ("duplicates", "", "Drop duplicates by ID column", ""),
        ("missing_values", "minutes_to_water_round_trip", "Fill with the median", ""),
        ("encoding", "water_source", "One-hot encoding", ""),
        ("model", "", "Random Forest", "Accuracy 0.87 equals the baseline 0.87; next I will add class weights."),
    ]):
        D.append({"id": i + 1, "upload_id": 1, "decision_type": t, "subject": s, "choice": c, "reason": REASON,
                  "outcome": o, "details": dj.make_details(t, s, c, df, p, D),
                  "created_at": f"2026-12-11T10:{i:02d}:00+00:00"})
    return nbb.ProjectInput(p, D, "wash.csv", "csv", data, {"student_name": "Amina Otieno"},
                            {"title": "Water sources and child diarrhoea",
                             "problem_statement": "Which household water factors are linked to child diarrhoea?",
                             "key_findings": "Unprotected wells stand out.", "what_i_learned": "Baselines matter."})


@pytest.fixture(scope="module")
def built(project) -> nbb.BuiltNotebook:
    pytest.importorskip("sklearn")
    pytest.importorskip("matplotlib")
    return nbb.build(project, execute=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _nb(*sources: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in sources])


def test_runner_captures_stdout_last_expression_and_dataframes() -> None:
    nb = _nb("x = 2\nprint('hello')", "x * 21", "import pandas as pd\npd.DataFrame({'a': [1, 2]})")
    res = runner.execute(nb)
    assert res.complete and res.executed == 3 and res.namespace["x"] == 2
    assert nb.cells[0].outputs[0]["text"] == "hello\n"
    assert nb.cells[1].outputs[0]["data"]["text/plain"] == "42"
    assert "text/html" in nb.cells[2].outputs[0]["data"]
    assert [c.execution_count for c in nb.cells] == [1, 2, 3]


def test_runner_stops_at_errors_and_records_them() -> None:
    nb = _nb("a = 1", "1 / 0", "b = 2")
    res = runner.execute(nb)
    assert res.stopped_at == 1 and "ZeroDivisionError" in res.error and "b" not in res.namespace
    assert nb.cells[1].outputs[0]["output_type"] == "error"


def test_runner_stops_quietly_on_a_missing_optional_module(monkeypatch) -> None:
    monkeypatch.setattr(runner, "OPTIONAL_MODULES", ("not_a_real_module_xyz",))
    res = runner.execute(_nb("import not_a_real_module_xyz", "c = 3"))
    assert res.missing_module == "not_a_real_module_xyz" and res.error is None and not res.complete


def test_runner_reports_other_missing_modules_as_errors() -> None:
    res = runner.execute(_nb("import another_missing_module_xyz"))
    assert res.missing_module is None and "ModuleNotFoundError" in res.error


def test_runner_collects_tagged_figures() -> None:
    pytest.importorskip("matplotlib")
    nb = _nb("import matplotlib.pyplot as plt\nfig, ax = plt.subplots()\nax.plot([1, 2])")
    nb.cells[0].metadata["figure"] = "demo"
    res = runner.execute(nb, {"unused": 1})
    assert res.figures["demo"].startswith(b"\x89PNG")
    assert any(o.get("data", {}).get("image/png") for o in nb.cells[0].outputs)


# ---------------------------------------------------------------------------
# Notebook
# ---------------------------------------------------------------------------

def test_quick_notebook_is_valid_and_documented(project) -> None:
    raw = nbb.to_bytes_quick(project.profile, project.decisions, project.learner, project.filename)
    nb = nbformat.reads(raw.decode(), as_version=4)
    nbformat.validate(nb)
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert all(s in md for s in SECTIONS) and "> *Why:*" in md


def test_executed_notebook_has_results_and_no_errors(built) -> None:
    nb = built.notebook
    nbformat.validate(nb)
    assert built.run.complete and built.run.error is None
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs if o["output_type"] == "error"]
    assert errors == []
    assert {"target", "evaluation", "importance"} <= set(built.run.figures)
    text = "\n".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "Baseline accuracy:" in text and "Model balanced accuracy:" in text
    assert built.observations and nb.metadata["kernelspec"]["name"] == "python3"


def test_notebook_does_not_embed_the_temporary_data_path(built) -> None:
    raw = built.to_bytes().decode()
    text = "\n".join([c.source for c in built.notebook.cells] + [
        str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", ""))
        for c in built.notebook.cells if c.cell_type == "code" for o in c.outputs])
    assert tempfile.gettempdir() not in text          # figures are base64, which can contain any letters
    assert 'Path("data")' in text
    assert json.loads(raw)["nbformat"] == 4


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

def test_readiness_lists_every_section(project) -> None:
    checks = pf.readiness(project)
    assert [c.section for c in checks] == ["Dataset summary", "Problem statement", "Decision log", "Cleaning log",
                                          "EDA", "Modeling", "Evaluation", "Reflections"]
    assert all(c.done for c in checks if c.section in ("Problem statement", "Decision log", "Evaluation"))
    empty = nbb.ProjectInput(project.profile, [], "wash.csv")
    assert [c.section for c in pf.readiness(empty) if not c.done][:2] == ["Problem statement", "Decision log"]
    assert all(c.action for c in pf.readiness(empty) if not c.done)


def test_readme_links_figures_and_reports(project, built) -> None:
    text = pf.readme(project, built)
    assert text.startswith("# Water sources and child diarrhoea")
    for name in built.run.figures:
        assert f"(figures/{name}.png)" in text
    for part in ("## Data", "## Cleaning", "## Exploratory analysis", "## Modeling and evaluation",
                 "## Reflections", "### What I learned", "reports/decision_log.md", "pip install -r"):
        assert part in text


def test_repository_zip_layout(project, built) -> None:
    z = zipfile.ZipFile(io.BytesIO(pf.repository(project, built)))
    root = "water-sources-and-child-diarrhoea/"
    names = set(z.namelist())
    for f in ("README.md", "notebooks/water-sources-and-child-diarrhoea.ipynb", "reports/decision_log.md",
              "reports/cleaning_log.md", "reports/data_dictionary.md", "requirements.txt", ".gitignore",
              "data/README.md", "figures/evaluation.png"):
        assert root + f in names
    assert root + "data/wash.csv" not in names
    assert "data/*" in z.read(root + ".gitignore").decode()
    with_data = zipfile.ZipFile(io.BytesIO(pf.repository(project, built, include_data=True)))
    assert pd.read_csv(with_data.open(root + "data/wash.csv")).shape[0] == project.profile["rows"]


@pytest.mark.parametrize("text, expected", [("Predicting X from Y!", "predicting-x-from-y"), ("", "ml-project")])
def test_slug(text, expected) -> None:
    assert pf.slug(text) == expected


def test_outcome_recorded_twice_is_flagged_as_leakage() -> None:
    """Titanic-style data: `alive` is `survived` recorded again; it must be flagged, not reported as a finding."""
    from services import portfolio_analysis as pa

    rows = 200
    df = pd.DataFrame({"survived": [i % 3 == 0 for i in range(rows)], "sex": ["male", "female"] * (rows // 2),
                       "age": [20 + i % 40 for i in range(rows)]})
    df["survived"] = df["survived"].astype(int)
    df["alive"] = df["survived"].map({1: "yes", 0: "no"})
    p = dp.profile_dataset(df, "titanic.csv")
    assert pa.leaks(df, p, "survived", "classification") == ["alive"]
    obs = pa.observations(df, p, "survived", "classification")
    assert any(o.startswith("Warning: `alive` determines `survived`") for o in obs)
    assert not any(o.startswith("By `alive`") for o in obs)
    assert "alive" not in [c["column"] for c in pa.category_rates(df, p, "survived", "classification")]
    assert pa.leaks(df, p, "survived", "regression") == []


def test_near_perfect_model_is_a_warning_not_a_success() -> None:
    verdict, _, details = pc.evaluation_result({"predicted_choice": pc.EVAL_OPTIONS[0], "expectation": "99%"},
                                               {"accuracy": 1.0, "baseline_accuracy": 0.6, "balanced_accuracy": 1.0},
                                               "classification")
    assert verdict == pc.EVAL_OPTIONS[0] and "warning sign" in details["takeaway"]


def test_coordinates_are_not_suggested_as_targets() -> None:
    df = pd.DataFrame({"carat": [0.2 + i / 100 for i in range(60)], "price": [300 + 7 * i for i in range(60)],
                       "x": [3 + i / 50 for i in range(60)], "y": [3 + i / 49 for i in range(60)],
                       "z": [2 + i / 70 for i in range(60)]})
    assert [c["column"] for c in dp.profile_dataset(df, "diamonds.csv")["target_candidates"]][0] == "price"


def test_dropped_columns_do_not_break_the_build(project) -> None:
    """Real-data regression: a column dropped while cleaning must not be used by EDA or modeling afterwards."""
    pytest.importorskip("sklearn")
    df = dp.read_dataset("wash.csv", project.data)
    decisions = list(project.decisions)
    for col in dj.subjects("missing_values", project.profile, decisions):
        decisions.append({"id": 900 + len(decisions), "upload_id": 1, "decision_type": "missing_values",
                          "subject": col, "choice": "Drop the column", "reason": REASON, "outcome": "",
                          "details": dj.make_details("missing_values", col, "Drop the column", df, project.profile,
                                                     decisions),
                          "created_at": f"2026-12-11T11:{len(decisions):02d}:00+00:00"})
    built = nbb.build(nbb.ProjectInput(project.profile, decisions, "wash.csv", "csv", project.data), execute=True)
    assert built.run.complete and built.run.error is None


def test_real_world_file_shapes_load_in_the_exported_notebook(tmp_path) -> None:
    """Latin-1 and semicolon files: the notebook must read them the way the app did."""
    df = pd.DataFrame({"région": ["Nyéri", "Kisumu"] * 30, "revenu": range(60), "défaut": [0, 1, 1] * 20})
    latin = df.to_csv(index=False).encode("latin-1")
    semi = df.to_csv(index=False, sep=";").encode("utf-8")
    assert dp.read_options("a.csv", latin) == ", encoding='latin-1'"
    assert dp.read_options("a.csv", semi) == ", sep=';'"
    assert dp.load_code("a.csv", latin) == "df = pd.read_csv('a.csv', encoding='latin-1')"
    for data in (latin, semi):
        p = dp.profile_dataset(dp.read_dataset("a.csv", data), "a.csv")
        nb = nbb.build(nbb.ProjectInput(p, [], "a.csv", "csv", data), execute=True)
        assert nb.run.complete and nb.run.error is None, nb.run.error


def test_wide_files_keep_the_last_column_for_the_target() -> None:
    wide = pd.DataFrame({f"f{i}": range(50) for i in range(90)})
    wide["label"] = [0, 1] * 25
    p = dp.profile_dataset(wide, "wide.csv")
    assert len(p["column_profiles"]) == dp.MAX_PROFILE_COLUMNS
    assert p["target_candidates"][0]["column"] == "label"

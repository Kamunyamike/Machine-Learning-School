"""Deterministic static analysis of a Jupyter notebook.

Runs BEFORE any call to OpenAI. The structured result is:
  1. shown to the learner immediately after upload,
  2. embedded as JSON in the reviewer prompt, so the LLM grades against facts,
  3. used by the offline (no-API-key) rubric.

Code is analysed with Python's ``ast`` module, so detections come from real
imports, function calls and constructors rather than text that only appears
in comments or strings. Cells that do not parse (e.g. stray magics or syntax
errors) fall back to regular expressions, and are listed in
``risks.unparsed_cells``. The notebook is never executed.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # avoid a runtime import cycle with notebook_reviewer
    from services.notebook_reviewer import ParsedNotebook

ANALYSIS_VERSION = 1

# --- vocabularies -----------------------------------------------------------
LOADERS = {"read_csv", "read_excel", "read_json", "read_parquet", "read_sql", "read_table",
           "read_stata", "read_spss", "load_dataset", "make_classification", "make_regression",
           "make_blobs", "fetch_openml"}
INSPECTION = {"head", "tail", "info", "describe", "value_counts", "nunique", "sample"}
INSPECTION_ATTRS = {"shape", "dtypes", "columns"}
MISSING = {"isna", "isnull", "notna", "fillna", "dropna", "interpolate", "SimpleImputer",
           "KNNImputer", "IterativeImputer"}
DUPLICATES = {"duplicated", "drop_duplicates"}
OUTLIERS = {"quantile", "clip", "zscore", "boxplot", "box", "IsolationForest", "winsorize"}
CATEGORY_CLEANING = {"strip", "lower", "upper", "title", "replace"}
ENCODERS = {"get_dummies", "OneHotEncoder", "LabelEncoder", "OrdinalEncoder", "TargetEncoder",
            "LabelBinarizer"}
SCALERS = {"StandardScaler", "MinMaxScaler", "RobustScaler", "Normalizer", "MaxAbsScaler"}
TRANSFORMERS = SCALERS | ENCODERS | {"SimpleImputer", "KNNImputer", "IterativeImputer", "PCA"}
SPLITTERS = {"train_test_split"}
CROSS_VALIDATION = {"cross_val_score", "cross_validate", "cross_val_predict", "KFold",
                    "StratifiedKFold", "GridSearchCV", "RandomizedSearchCV", "learning_curve"}
PIPELINES = {"Pipeline", "make_pipeline", "ColumnTransformer", "make_column_transformer"}
ESTIMATORS = {"LinearRegression", "LogisticRegression", "Ridge", "RidgeCV", "Lasso", "LassoCV",
              "ElasticNet", "SGDClassifier", "SGDRegressor", "SVC", "SVR", "LinearSVC",
              "GaussianNB", "MultinomialNB", "KMeans", "DBSCAN", "Sequential", "XGBClassifier",
              "XGBRegressor", "LGBMClassifier", "LGBMRegressor", "CatBoostClassifier",
              "CatBoostRegressor"}
ESTIMATOR_SUFFIX = re.compile(r"(Classifier|Regressor|Regression)$")
FIT_METHODS = {"fit", "fit_transform", "fit_predict"}
METRICS = {"accuracy_score", "precision_score", "recall_score", "f1_score", "roc_auc_score",
           "r2_score", "mean_squared_error", "mean_absolute_error", "root_mean_squared_error",
           "mean_absolute_percentage_error", "classification_report", "confusion_matrix",
           "ConfusionMatrixDisplay", "RocCurveDisplay", "PrecisionRecallDisplay", "log_loss",
           "balanced_accuracy_score"}
PLOT_MODULES = {"plt", "sns", "px", "go", "matplotlib", "seaborn", "plotly", "alt"}
PANDAS_PLOT_METHODS = {"plot", "hist", "boxplot"}            # df.plot(), df["x"].hist(), ...
PLOT_HOUSEKEEPING = {"show", "savefig", "figure", "subplots", "tight_layout", "title", "xlabel",
                     "ylabel", "legend", "xticks", "yticks", "set_title", "suptitle", "close"}
PLOT_LIBRARY = {"plt": "matplotlib", "matplotlib": "matplotlib", "sns": "seaborn",
                "seaborn": "seaborn", "px": "plotly", "go": "plotly", "plotly": "plotly",
                "alt": "altair"}
VIZ_LIBRARIES = {"matplotlib", "seaborn", "plotly", "altair", "bokeh"}

WORKFLOW_STEPS = ["data_loading", "data_inspection", "missing_values", "duplicates", "outliers",
                  "category_cleaning", "encoding", "scaling", "train_test_split",
                  "model_training", "evaluation", "visualization"]

# Regex fallbacks for cells that do not parse.
FALLBACK_PATTERNS = {
    "data_loading": r"read_csv|read_excel|load_dataset|make_classification|make_regression",
    "data_inspection": r"\.head\(|\.info\(|\.describe\(|\.shape\b",
    "missing_values": r"\.isna\(|\.isnull\(|\.fillna\(|\.dropna\(|Imputer",
    "duplicates": r"duplicated\(|drop_duplicates\(",
    "outliers": r"quantile\(|\.clip\(|zscore|boxplot|px\.box",
    "category_cleaning": r"\.str\.(strip|lower|upper|title)\(",
    "encoding": r"get_dummies|OneHotEncoder|LabelEncoder|OrdinalEncoder",
    "scaling": r"StandardScaler|MinMaxScaler|RobustScaler",
    "train_test_split": r"train_test_split\(",
    "model_training": r"\.fit\(",
    "evaluation": r"accuracy_score|r2_score|mean_squared_error|classification_report|confusion_matrix",
    "visualization": r"plt\.|sns\.|px\.|\.plot\(",
    "cross_validation": r"cross_val|KFold|GridSearchCV",
    "pipeline": r"Pipeline\(|make_pipeline|ColumnTransformer",
}


@dataclass
class _CellFacts:
    index: int
    parsed: bool = True
    imports: set[str] = field(default_factory=set)
    calls: list[tuple[str, str, int, ast.Call | None]] = field(default_factory=list)  # (root, name, line, node)
    attrs: set[str] = field(default_factory=set)
    names: set[str] = field(default_factory=set)
    functions: int = 0
    assigned_from: dict[str, str] = field(default_factory=dict)  # var -> constructor name


def _call_parts(func: ast.expr) -> tuple[str, str]:
    """(root, name) for ``plt.plot`` → ("plt", "plot"); ``fit`` on ``StandardScaler()`` → ("StandardScaler", "fit")."""
    if isinstance(func, ast.Name):
        return func.id, func.id
    if isinstance(func, ast.Attribute):
        node: ast.expr = func.value
        while True:
            if isinstance(node, ast.Attribute):
                node = node.value
            elif isinstance(node, ast.Call):
                node = node.func
            elif isinstance(node, ast.Subscript):
                node = node.value
            else:
                break
        root = node.id if isinstance(node, ast.Name) else ""
        return root, func.attr
    return "", ""


def _strip_magics(source: str) -> str:
    return "\n".join("" if line.lstrip().startswith(("%", "!", "?")) else line
                     for line in source.splitlines())


def _facts_for_cell(index: int, source: str) -> _CellFacts:
    facts = _CellFacts(index=index)
    try:
        tree = ast.parse(_strip_magics(source))
    except SyntaxError:
        facts.parsed = False
        return facts
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            facts.imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            facts.imports.add(node.module.split(".")[0])
            facts.names.update(a.asname or a.name for a in node.names)
        elif isinstance(node, ast.Call):
            root, name = _call_parts(node.func)
            facts.calls.append((root, name, getattr(node, "lineno", 0), node))
        elif isinstance(node, ast.Attribute):
            facts.attrs.add(node.attr)
        elif isinstance(node, ast.Name):
            facts.names.add(node.id.lower())
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            facts.functions += 1
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            _, ctor = _call_parts(node.value.func)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    facts.assigned_from[target.id] = ctor
    return facts


def _step(cells: set[int], **extra: Any) -> dict[str, Any]:
    return {"detected": bool(cells), "cells": sorted(cells), **extra}


def analyze_notebook(nb: "ParsedNotebook") -> dict[str, Any]:
    """Structured, deterministic facts about the notebook (JSON-serialisable)."""
    code_cells = nb.code_cells
    facts = [_facts_for_cell(c.index, c.source) for c in code_cells]
    by_index = {c.index: c for c in code_cells}

    found: dict[str, set[int]] = {k: set() for k in
                                  WORKFLOW_STEPS + ["cross_validation", "pipeline"]}
    loaders, estimators, metrics, viz_libs = set(), set(), set(), set()
    fit_calls = plot_calls = 0
    split_info: dict[str, Any] = {"stratified": False, "random_state": False, "test_size": None}
    split_pos: tuple[int, int] | None = None
    transformer_fits: list[tuple[int, int, str]] = []
    libraries: set[str] = set()

    for f in facts:
        libraries |= f.imports
        if not f.parsed:
            src = by_index[f.index].source
            for step, pat in FALLBACK_PATTERNS.items():
                if re.search(pat, src):
                    found[step].add(f.index)
            continue
        for root, name, line, node in f.calls:
            if name in LOADERS:
                found["data_loading"].add(f.index); loaders.add(name)
            if name in INSPECTION:
                found["data_inspection"].add(f.index)
            if name in MISSING:
                found["missing_values"].add(f.index)
            if name in DUPLICATES:
                found["duplicates"].add(f.index)
            if name in OUTLIERS:
                found["outliers"].add(f.index)
            if name in CATEGORY_CLEANING and isinstance(node.func, ast.Attribute):
                inner = node.func.value
                if name == "replace" or (isinstance(inner, ast.Attribute) and inner.attr == "str"):
                    found["category_cleaning"].add(f.index)
            if name in ENCODERS or (name == "map" and node.args and isinstance(node.args[0], ast.Dict)):
                found["encoding"].add(f.index)
            if name in SCALERS:
                found["scaling"].add(f.index)
            if name in SPLITTERS:
                found["train_test_split"].add(f.index)
                kw = {k.arg for k in node.keywords}
                split_info["stratified"] |= "stratify" in kw
                split_info["random_state"] |= "random_state" in kw
                for k in node.keywords:
                    if k.arg == "test_size" and isinstance(k.value, ast.Constant):
                        split_info["test_size"] = k.value.value
                split_pos = split_pos or (f.index, line)
            if name in CROSS_VALIDATION:
                found["cross_validation"].add(f.index)
            if name in PIPELINES:
                found["pipeline"].add(f.index)
            if root == name and (name in ESTIMATORS or ESTIMATOR_SUFFIX.search(name)):
                estimators.add(name)
            if name in FIT_METHODS:
                receiver_ctor = f.assigned_from.get(root, root)
                if receiver_ctor in TRANSFORMERS:
                    transformer_fits.append((f.index, line, receiver_ctor))
                else:
                    fit_calls += 1
                    found["model_training"].add(f.index)
            if name in METRICS or (name == "score" and root not in ("", "self")):
                found["evaluation"].add(f.index); metrics.add(name)
            is_plot = root in PLOT_MODULES or (name in PANDAS_PLOT_METHODS and root not in ("", "self"))
            if is_plot:
                found["visualization"].add(f.index)
                if name not in PLOT_HOUSEKEEPING:
                    plot_calls += 1
                viz_libs.add(PLOT_LIBRARY.get(root, "pandas"))
        if f.attrs & INSPECTION_ATTRS:
            found["data_inspection"].add(f.index)
        if "iqr" in f.names:
            found["outliers"].add(f.index)

    image_outputs = sum(o in ("[image output]",) or o.startswith("<Figure")
                        for c in code_cells for o in c.outputs)
    if image_outputs and not found["visualization"]:
        found["visualization"] |= {c.index for c in code_cells
                                   if any(o == "[image output]" for o in c.outputs)}

    # Leakage: a scaler/encoder/imputer fitted before the first train_test_split.
    leakage_detail = None
    if split_pos:
        early = [t for t in transformer_fits if (t[0], t[1]) < split_pos]
        if early:
            cell, _, ctor = early[0]
            leakage_detail = (f"{ctor} is fitted in cell {cell} before train_test_split "
                              f"(cell {split_pos[0]}): test data may leak into training.")

    stats = nb.stats()
    md = nb.all_markdown
    headings = [l.lstrip("#").strip() for l in md.splitlines() if re.match(r"^\s*#{1,6}\s", l)]
    first = nb.cells[0] if nb.cells else None
    workflow = {
        "data_loading": _step(found["data_loading"], functions=sorted(loaders)),
        "data_inspection": _step(found["data_inspection"]),
        "missing_values": _step(found["missing_values"]),
        "duplicates": _step(found["duplicates"]),
        "outliers": _step(found["outliers"]),
        "category_cleaning": _step(found["category_cleaning"]),
        "encoding": _step(found["encoding"]),
        "scaling": _step(found["scaling"]),
        "train_test_split": _step(found["train_test_split"], **split_info),
        "cross_validation": _step(found["cross_validation"]),
        "pipeline": _step(found["pipeline"]),
        "model_training": _step(found["model_training"], estimators=sorted(estimators),
                                fit_calls=fit_calls),
        "evaluation": _step(found["evaluation"], metrics=sorted(metrics)),
        "visualization": _step(found["visualization"], plot_calls=plot_calls,
                               image_outputs=image_outputs,
                               libraries=sorted(viz_libs | (libraries & VIZ_LIBRARIES))),
    }
    covered = sum(workflow[s]["detected"] for s in WORKFLOW_STEPS)
    return {
        "version": ANALYSIS_VERSION,
        "structure": {
            "total_cells": stats["total_cells"],
            "markdown_cells": stats["markdown_cells"],
            "code_cells": stats["code_cells"],
            "executed_code_cells": stats["executed_code_cells"],
            "unexecuted_code_cells": stats["code_cells"] - stats["executed_code_cells"],
            "cells_with_errors": stats["cells_with_errors"],
            "lines_of_code": stats["lines_of_code"],
            "functions_defined": sum(f.functions for f in facts),
        },
        "documentation": {
            "markdown_words": stats["markdown_words"],
            "markdown_ratio": round(stats["markdown_cells"] / max(1, stats["total_cells"]), 2),
            "headings": len(headings),
            "section_titles": headings[:15],
            "has_title": bool(first and first.cell_type == "markdown"
                              and re.match(r"^\s*#\s", first.source)),
            "has_conclusion": bool(re.search(
                r"conclusion|summary|findings|insight|next steps|recommendation|limitation",
                md, re.IGNORECASE)),
        },
        "libraries": sorted(libraries),
        "workflow": workflow,
        "workflow_coverage": {"steps_detected": covered, "steps_total": len(WORKFLOW_STEPS),
                              "missing_steps": [s for s in WORKFLOW_STEPS
                                                if not workflow[s]["detected"]]},
        "risks": {
            "cells_with_errors": stats["cells_with_errors"],
            "unexecuted_code_cells": stats["code_cells"] - stats["executed_code_cells"],
            "possible_leakage": leakage_detail is not None,
            "leakage_detail": leakage_detail,
            "unparsed_cells": [f.index for f in facts if not f.parsed],
        },
    }


def flags(analysis: dict[str, Any]) -> dict[str, Any]:
    """Flat boolean/number view used by the offline rubric and strength/weakness text."""
    w, s, d, r = (analysis["workflow"], analysis["structure"], analysis["documentation"],
                  analysis["risks"])
    libs = set(analysis["libraries"])
    return {
        "uses_pandas": "pandas" in libs,
        "uses_sklearn": "sklearn" in libs,
        "inspects_data": w["data_inspection"]["detected"],
        "handles_missing": w["missing_values"]["detected"],
        "handles_duplicates": w["duplicates"]["detected"],
        "handles_outliers": w["outliers"]["detected"],
        "cleans_categories": w["category_cleaning"]["detected"],
        "encodes": w["encoding"]["detected"],
        "scales": w["scaling"]["detected"],
        "splits_data": w["train_test_split"]["detected"] or w["cross_validation"]["detected"],
        "trains_model": w["model_training"]["detected"],
        "evaluates_model": w["evaluation"]["detected"],
        "uses_pipeline": w["pipeline"]["detected"],
        "visualizes": w["visualization"]["detected"],
        "defines_functions": s["functions_defined"] > 0,
        "has_conclusion": d["has_conclusion"],
        "possible_leakage": r["possible_leakage"],
        "total_cells": s["total_cells"],
        "markdown_cells": analysis["structure"]["markdown_cells"],
        "code_cells": s["code_cells"],
        "executed_code_cells": s["executed_code_cells"],
        "cells_with_errors": s["cells_with_errors"],
        "lines_of_code": s["lines_of_code"],
        "markdown_words": d["markdown_words"],
        "markdown_ratio": d["markdown_ratio"],
        "execution_ratio": round(s["executed_code_cells"] / max(1, s["code_cells"]), 2),
    }

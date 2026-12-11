"""Execute a generated notebook in-process and store its outputs.

GitHub renders a notebook with the outputs saved in it, so a portfolio
notebook should be executed before it is shared. This runner is a small,
dependency-free stand-in for a Jupyter kernel, used ONLY for notebooks that
ML Mentor AI generates itself (never for learner-uploaded code):

* runs code cells in order in one namespace;
* captures printed text, the value of a cell's last expression (DataFrames
  as HTML tables) and matplotlib figures (PNG);
* stops at the first error, recording it like Jupyter does; a missing
  optional library (e.g. scikit-learn) stops execution quietly instead;
* never changes the working directory: ``overrides`` replaces variables
  such as DATA_PATH right after the cell that defines them.

Plotting uses one process-wide lock because matplotlib's pyplot is global.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import threading
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any

import nbformat

_LOCK = threading.Lock()
OPTIONAL_MODULES = ("sklearn",)


@dataclass
class RunResult:
    """What happened when the notebook ran."""

    executed: int = 0
    stopped_at: int | None = None          # index of the first cell that did not complete
    missing_module: str | None = None
    error: str | None = None
    namespace: dict[str, Any] = field(default_factory=dict)
    figures: dict[str, bytes] = field(default_factory=dict)   # cell tag -> first PNG

    @property
    def complete(self) -> bool:
        """True when every code cell ran."""
        return self.stopped_at is None


def _split_last_expression(source: str) -> tuple[ast.Module, ast.Expression | None]:
    tree = ast.parse(source)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
        return tree, last
    return tree, None


def _rich(value: Any) -> dict[str, str]:
    data = {"text/plain": repr(value)}
    to_html = getattr(value, "to_html", None)
    if callable(to_html) and hasattr(value, "shape"):
        try:
            frame = value.to_frame() if getattr(value, "ndim", 2) == 1 else value
            data["text/html"] = frame.to_html(max_rows=20, max_cols=20, border=0, classes="dataframe")
        except Exception:
            pass
    return data


def _figures(plt: Any) -> list[bytes]:
    images = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
        images.append(buf.getvalue())
    plt.close("all")
    return images


def execute(nb: nbformat.NotebookNode, overrides: dict[str, Any] | None = None) -> RunResult:
    """Run every code cell of ``nb`` in place, filling outputs and execution counts."""
    overrides = overrides or {}
    result = RunResult()
    with _LOCK:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        plt.close("all")
        ns: dict[str, Any] = {"__name__": "__main__"}
        count = 0
        code_cells = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
        for i, cell in code_cells:
            cell.outputs, cell.execution_count = [], None
        for i, cell in code_cells:
            stdout = io.StringIO()
            try:
                body, last = _split_last_expression(cell.source)
                with contextlib.redirect_stdout(stdout), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exec(compile(body, f"<cell {i}>", "exec"), ns)
                    value = eval(compile(last, f"<cell {i}>", "eval"), ns) if last is not None else None
            except ModuleNotFoundError as exc:
                if exc.name and exc.name.split(".")[0] in OPTIONAL_MODULES:
                    result.stopped_at, result.missing_module = i, exc.name.split(".")[0]
                    plt.close("all")
                    break
                result.stopped_at, result.error = i, f"{type(exc).__name__}: {exc}"
                cell.outputs = [nbformat.v4.new_output("error", ename=type(exc).__name__, evalue=str(exc),
                                                       traceback=traceback.format_exc().splitlines())]
                break
            except Exception as exc:
                result.stopped_at, result.error = i, f"{type(exc).__name__}: {exc}"
                count += 1
                cell.execution_count = count
                cell.outputs = [nbformat.v4.new_output("error", ename=type(exc).__name__, evalue=str(exc),
                                                       traceback=traceback.format_exc().splitlines()[-6:])]
                plt.close("all")
                break
            count += 1
            cell.execution_count = count
            outputs = []
            if stdout.getvalue():
                outputs.append(nbformat.v4.new_output("stream", name="stdout", text=stdout.getvalue()))
            for png in _figures(plt):
                outputs.append(nbformat.v4.new_output("display_data",
                                                      data={"image/png": base64.b64encode(png).decode("ascii"),
                                                            "text/plain": "<Figure>"}))
                tag = cell.metadata.get("figure")
                if tag and tag not in result.figures:
                    result.figures[tag] = png
            if value is not None and not _is_matplotlib(value):
                outputs.append(nbformat.v4.new_output("execute_result", data=_rich(value), execution_count=count))
            cell.outputs = outputs
            for name, replacement in overrides.items():
                if name in ns:
                    ns[name] = replacement
            result.executed += 1
        result.namespace = ns
    return result


def _is_matplotlib(value: Any) -> bool:
    module = type(value).__module__ or ""
    if module.startswith("matplotlib"):
        return True
    return isinstance(value, (list, tuple)) and bool(value) and \
        all((type(v).__module__ or "").startswith("matplotlib") for v in value)

"""The DomainTemplate type shared by all Dataset Lab domain definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

GENERAL = "General"
DEVELOPMENT = "M&E and Development"


@dataclass(frozen=True)
class DomainTemplate:
    """Everything the Dataset Lab needs for one domain: builder, target, project text and exercises."""
    title: str
    builder: Callable[[np.random.Generator, int], pd.DataFrame]
    id_column: str
    target: str
    task_type: str  # "classification" (binary or multiclass) | "regression"
    project: str    # one-line suggested project, e.g. "Predict household income"
    description: str
    exercises: list[str] = field(default_factory=list)
    advanced_exercises: list[str] = field(default_factory=list)
    learning_objectives: list[str] = field(default_factory=list)
    category: str = GENERAL

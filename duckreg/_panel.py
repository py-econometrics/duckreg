"""Panel design and coefficient conventions shared by the estimators."""

import numpy as np
import pandas as pd


def _mundlak_columns(covariates: list[str], time_col: str | None) -> list[str]:
    columns = list(covariates) + [f"avg_{name}_unit" for name in covariates]
    if time_col is not None:
        columns.extend(f"avg_{name}_time" for name in covariates)
    return columns


def _event_estimates(
    coef: np.ndarray, columns: list[str], cohorts: list[int], n_times: int
) -> dict[str, pd.DataFrame]:
    """Restore event time -1 as a zero in each cohort's reported estimates."""
    estimates = pd.Series(coef.ravel(), index=columns)
    result = {}
    for cohort in cohorts:
        names = [f"treatment_time_{cohort}_{i}" for i in range(n_times)]
        values = [
            0.0 if i == cohort - 1 else estimates[name] for i, name in enumerate(names)
        ]
        result[str(cohort)] = pd.DataFrame({"est": values}, index=names)
    return result

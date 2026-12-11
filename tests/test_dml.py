import numpy as np
import pandas as pd
import pytest

from duckreg.estimators import DuckDML
from tests.utils import create_duckdb_database


def generate_data_multivariate(n, n_towns, n_days, true_betas, seed=None):
    rng = np.random.default_rng(seed)

    df = pd.DataFrame(
        {
            "town_id": rng.integers(0, n_towns, n),
            "day_id": rng.integers(0, n_days, n),
        }
    )

    # Nonlinear function of covariates
    g_z = (
        0.5 * df["town_id"] + 0.01 * df["day_id"] * df["town_id"] + np.sin(df["day_id"])
    )

    # Treatment correlated with fixed effects and each other
    df["X1"] = 0.2 * df["town_id"] + 0.1 * df["day_id"] + rng.standard_normal(n)
    df["X2"] = (
        0.3 * df["town_id"]
        - 0.05 * df["day_id"]
        + 0.5 * df["X1"]
        + rng.standard_normal(n)
    )

    # Errors
    errors = rng.normal(0, 2, n)

    df["Y"] = true_betas[0] * df["X1"] + true_betas[1] * df["X2"] + g_z + errors
    return df


@pytest.mark.parametrize(
    ("treatments", "true_betas"),
    [("X1", [1.5, 0.0]), (["X1", "X2"], [1.5, -0.8])],
)
def test_dml(tmp_path, treatments, true_betas):
    df = generate_data_multivariate(10_000, 50, 20, true_betas, seed=42)
    model = DuckDML(
        db_name=create_duckdb_database(df, tmp_path / "dml.db"),
        table_name="data",
        outcome_var="Y",
        treatment_var=treatments,
        discrete_covars=["town_id", "day_id"],
        seed=42,
        n_bootstraps=10,
    )
    model.fit()
    result = model.summary()
    expected = true_betas[:1] if isinstance(treatments, str) else true_betas
    np.testing.assert_allclose(result["point_estimate"], expected, atol=0.2)
    assert np.isfinite(result["standard_error"]).all()
    assert len(result["standard_error"]) == len(expected)

import numpy as np
import pandas as pd

from duckreg.estimators import DuckDML
from tests.utils import create_duckdb_database


def test_dml_analytic_vcov(tmp_path):
    rng = np.random.default_rng(42)
    n = 10_000
    df = pd.DataFrame({"town_id": rng.integers(0, 10, n)})
    df["X"] = rng.standard_normal(n) + 0.5 * df["town_id"]
    df["Y"] = 2.0 * df["X"] + df["town_id"] + rng.standard_normal(n)

    model = DuckDML(
        db_name=create_duckdb_database(df, tmp_path / "analytic.db"),
        table_name="data",
        outcome_var="Y",
        treatment_var="X",
        discrete_covars=["town_id"],
        seed=42,
        n_bootstraps=0,
    )
    model.fit()
    model.fit_vcov()

    # Reconstruct leave-one-out residuals from individual observations.
    groups = df.groupby("town_id")
    size = groups["X"].transform("size")
    x = (df["X"] - groups["X"].transform("mean")) * size / (size - 1)
    y = (df["Y"] - groups["Y"].transform("mean")) * size / (size - 1)
    beta = (x @ y) / (x @ x)
    # The analytic approximation uses one residual variance per town.
    variance = (y - beta * x).pow(2).groupby(df["town_id"]).transform("mean")
    hc1 = n / (n - 1) * (variance @ x.pow(2)) / (x @ x) ** 2
    np.testing.assert_allclose(model.point_estimate, [beta])
    np.testing.assert_allclose(model.vcov, [[hc1]])
    np.testing.assert_allclose(model.summary()["standard_error"], [np.sqrt(hc1)])

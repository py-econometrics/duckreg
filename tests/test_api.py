import pytest
import ibis
import numpy as np
import pandas as pd

import duckreg
from duckreg.estimators import DuckLogisticRegression, DuckRegression


def test_public_api_exports_estimators():
    assert duckreg.DuckRegression is DuckRegression
    assert duckreg.DuckLogisticRegression is DuckLogisticRegression
    assert hasattr(duckreg, "DuckRidge")


def test_duck_regression_rejects_formula_fixed_effects():
    with pytest.raises(NotImplementedError, match="Fixed effects"):
        DuckRegression(
            db_name=":memory:",
            table_name="data",
            formula="Y ~ D | unit",
            cluster_col="",
            seed=42,
            n_bootstraps=0,
        )


def test_glm_bootstrap_fails_explicitly():
    model = DuckLogisticRegression(
        db_name=":memory:",
        table_name="data",
        formula="y ~ x",
        seed=42,
        n_bootstraps=1,
    )
    with pytest.raises(NotImplementedError, match="Bootstrap is not implemented"):
        model.bootstrap()


def test_duck_regression_accepts_ibis_backend_connection(tmp_path):
    df = pd.DataFrame(
        {
            "Y": [1.0, 2.0, 2.0, 4.0],
            "D": [0.0, 1.0, 0.0, 1.0],
            "f1": [0.0, 0.0, 1.0, 1.0],
        }
    )
    con = ibis.duckdb.connect(tmp_path / "api.db")
    con.create_table("data", df, overwrite=True)

    model = DuckRegression(
        db_name=None,
        connection=con,
        table_name="data",
        formula="Y ~ D + f1",
        cluster_col="",
        seed=42,
        n_bootstraps=0,
    )
    model.fit()

    X = np.c_[np.ones(len(df)), df[["D", "f1"]].values]
    expected = np.linalg.lstsq(X, df["Y"].values, rcond=None)[0]
    np.testing.assert_allclose(model.point_estimate, expected)
    assert "data" in con.list_tables()


def test_queries_can_be_called_before_and_after_compression():
    model = DuckRegression(":memory:", "data", "Y ~ D", None, 42, n_bootstraps=0)
    model.conn.execute("CREATE TABLE data AS SELECT 1 AS y, 0 AS d")
    assert model.queries() == {}
    model.fit()
    assert model.queries() == {"agg_query": model.agg_query}
    assert model.queries() == {"agg_query": model.agg_query}


@pytest.mark.parametrize("ownership", ["owned", "keep_open", "borrowed"])
def test_fit_respects_connection_ownership_on_failure(monkeypatch, ownership):
    backend = ibis.duckdb.connect() if ownership == "borrowed" else None
    model = DuckRegression(
        None,
        "missing",
        "Y ~ D",
        None,
        42,
        connection=backend,
        keep_connection_open=ownership == "keep_open",
    )
    closed = []
    monkeypatch.setattr(model.conn, "close", lambda: closed.append(True))

    def fail():
        raise ValueError("compression failed")

    monkeypatch.setattr(model, "compress_data", fail)
    try:
        with pytest.raises(ValueError, match="compression failed"):
            model.fit()
        assert closed == ([True] if ownership == "owned" else [])
    finally:
        model.backend.disconnect()


@pytest.mark.parametrize("estimator", [DuckRegression, duckreg.DBRegression])
def test_integer_outcomes_and_similarly_named_covariates(estimator):
    model = estimator(":memory:", "data", "Y ~ mean_Y_lag", None, 42, n_bootstraps=0)
    model.conn.execute(
        "CREATE TABLE data AS SELECT * FROM "
        "(VALUES (1, 0), (3, 0), (4, 1), (6, 1)) AS t(Y, mean_Y_lag)"
    )
    model.fit()
    np.testing.assert_allclose(model.point_estimate, [2, 3])
    model.fit_vcov()
    np.testing.assert_allclose(model.vcov, [[1, -1], [-1, 2]])

import ibis
import numpy as np
import pandas as pd
import pytest

from duckreg import DuckRidge, ridge_closed_form, ridge_closed_form_batch, wls


@pytest.mark.parametrize("column_weights", [False, True])
@pytest.mark.parametrize("outcomes", [1, 2])
def test_wls_matches_repeated_rows(column_weights, outcomes):
    X = np.c_[np.ones(4), [0, 1, 2, 4]]
    y = np.array([1, 1, 2, 2], dtype=float)
    if outcomes > 1:
        y = np.c_[y, y**2]
    n = np.array([1, 3, 0, 2])
    repeated = np.repeat(np.arange(len(n)), n)
    expected = np.linalg.lstsq(X[repeated], y[repeated], rcond=None)[0]
    result = wls(X, y, n[:, None] if column_weights else n)
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("shape", [(24, 4), (4, 8)])
@pytest.mark.parametrize("column", [False, True])
def test_ridge_path_matches_augmented_least_squares(shape, column):
    rng = np.random.default_rng(42)
    X = rng.normal(size=shape)
    X[:, -1] = X[:, 0]
    y = rng.normal(size=shape[0])
    n = rng.integers(1, 5, size=len(y))
    grid = np.array([3.0, 0.0, 0.01, 1.0, 3.0])
    if column:
        n, y = n[:, None], y[:, None]
    path = ridge_closed_form_batch(X, y, n, grid)
    assert path.shape == (len(grid), X.shape[1])
    for row, penalty in zip(path, grid, strict=True):
        single = ridge_closed_form(X, y, n, penalty)
        np.testing.assert_allclose(row, single.ravel(), atol=1e-11)


def test_ridge_cv_matches_individual_observations():
    rng = np.random.default_rng(1)
    obs = np.arange(36)
    x = rng.choice([0.0, 1.0, 2.0, 3.0], p=[0.6, 0.2, 0.15, 0.05], size=len(obs))
    y = 0.5 + x * 0.3 + rng.normal(size=len(obs))
    X = np.c_[np.ones(len(obs)), x]
    grid = [0.01, 1.0, 5.0, 20.0, 100.0]
    folds = (obs + 1) % 3
    errors = []
    for fold in range(3):
        test = folds == fold
        train_X, train_y = X[~test], y[~test]
        path = np.array(
            [
                np.linalg.solve(
                    train_X.T @ train_X + penalty * np.eye(2), train_X.T @ train_y
                )
                for penalty in grid
            ]
        )
        errors.append(np.mean((X[test] @ path.T - y[test, None]) ** 2, axis=0))

    con = ibis.duckdb.connect()
    try:
        con.create_table("data", pd.DataFrame({"obs": obs, "x": x, "y": y}))
        model = DuckRidge(
            None, "data", "y ~ x", grid, cv_folds=3, rowid_col="obs", connection=con
        )
        model.fit()
        np.testing.assert_allclose(model.cv_scores, np.mean(errors, axis=0))
        assert model.best_lambda == 1.0
        np.testing.assert_allclose(
            model.point_estimate, np.linalg.solve(X.T @ X + np.eye(2), X.T @ y)
        )
        # A second fit on a caller-owned connection must see the original table.
        model.fit()
        assert "cv_folds" not in con.list_tables()
        model.fit("path")
        assert "cv_scores" not in model.summary()
        assert "fold_id" not in model.df_compressed
        assert len(model.df_compressed) == len(np.unique(x))
        model.fit("single")
        assert "lambda_path_coefs" not in model.summary()
    finally:
        con.disconnect()


def test_ridge_rejects_empty_folds():
    con = ibis.duckdb.connect()
    try:
        con.create_table("data", pd.DataFrame({"x": [0, 1], "y": [1, 2]}))
        model = DuckRidge(
            None, "data", "y ~ x", cv_folds=3, rowid_col="x", connection=con
        )
        with pytest.raises(ValueError, match="at least one observation"):
            model.fit()
    finally:
        con.disconnect()

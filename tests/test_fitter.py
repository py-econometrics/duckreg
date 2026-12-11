import numpy as np
import pytest

from duckreg.estimators import DuckRegression
from tests.utils import create_duckdb_database, generate_sample_data


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    data = generate_sample_data(1_000_000, seed=42)
    path = tmp_path_factory.mktemp("fitter") / "data.db"
    return data, create_duckdb_database(data, path)


@pytest.mark.parametrize("formula", ["Y ~ D", "Y ~ D + f1", "Y ~ D + f1 + f2"])
def test_fitters(sample, formula):
    data, db_path = sample
    model = DuckRegression(
        db_name=db_path,
        table_name="data",
        formula=formula,
        cluster_col="",
        n_bootstraps=0,
        seed=42,
    )
    model.fit()
    model.fit_vcov()
    assert model.df_compressed["count"].sum() == len(data)

    columns = [x.strip() for x in formula.split("~")[1].split("+")]
    X = np.column_stack([np.ones(len(data)), data[columns]])
    y = data["Y"].to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    scores = X * (y - X @ beta)[:, None]
    bread = np.linalg.inv(X.T @ X)
    hc1 = len(y) / (len(y) - X.shape[1]) * bread @ (scores.T @ scores) @ bread

    result = model.summary()
    np.testing.assert_allclose(result["point_estimate"], beta, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(
        result["standard_error"], np.sqrt(np.diag(hc1)), rtol=1e-7
    )

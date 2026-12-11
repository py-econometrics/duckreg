"""Compare bootstrap fits with explicit copies of the sampled observations."""

import ibis
import numpy as np
import pandas as pd
import pytest

import duckreg as dr
from duckreg import _bootstrap


@pytest.fixture
def db():
    backend = ibis.duckdb.connect()
    try:
        yield backend
    finally:
        backend.disconnect()


@pytest.fixture
def recorded_draws(monkeypatch):
    """Keep the individual estimates as well as the public covariance."""
    estimates = []
    solve = _bootstrap.wls

    def record(*args):
        beta = solve(*args)
        estimates.append(beta.ravel())
        return beta

    monkeypatch.setattr(_bootstrap, "wls", record)
    return estimates


def _check_draws(model, recorded, expected):
    np.testing.assert_allclose(recorded, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(model.vcov, np.cov(np.array(expected).T), atol=1e-10)


@pytest.mark.parametrize("estimator", [dr.DuckRegression, dr.DBRegression])
@pytest.mark.parametrize("cluster", [None, "", "school"])
def test_ols_resamples_observations_or_clusters(db, estimator, cluster, recorded_draws):
    # Covariate cells have unequal sizes and within-cell outcome variation.
    df = pd.DataFrame(
        {
            "key": [19, 38, 12, 79, 91, 60, 22, 44, 54],
            "school": ["c", "a", "b", "a", "d", "c", "c", "d", "d"],
            "x": [0, 0, 0, 1, 0, 1, 0, 2, 1],
            "y": [1, 3, 7, 9, 7, 1, 3, 8, 3],
            "z": [2, 1, 5, 2, 5, 2, 3, 5, 8],
        }
    )
    db.create_table("data", df)
    model = estimator(
        None,
        "data",
        "y + z ~ x",
        cluster,
        12,
        n_bootstraps=19,
        rowid_col="key",
        connection=db,
    )
    model.fit()

    key = cluster or "key"
    groups = sorted(df[key].unique())
    rng = np.random.default_rng(12)
    expected = []
    for _ in range(19):
        ids = rng.choice(groups, len(groups), replace=True)
        sample = df.set_index(key).loc[ids]
        X = np.column_stack([np.ones(len(sample)), sample.x])
        expected.append(np.linalg.lstsq(X, sample[["y", "z"]], rcond=None)[0].ravel())
    _check_draws(model, recorded_draws, expected)
    assert db.list_tables() == ["data"]


@pytest.mark.parametrize("estimator", [dr.DuckRegression, dr.DBRegression])
def test_iid_view_without_rowid_preserves_duplicates_and_order(
    db, estimator, monkeypatch
):
    df = pd.DataFrame({"x": [0, 0, 1, 1, 0, 1], "y": [1, 1, 8, 5, 9, 3]})
    db.create_table("observations", df)
    db.raw_sql("CREATE VIEW data AS SELECT * FROM observations")
    kwargs = dict(connection=db, seed=49, n_bootstraps=13, cluster_col=None)
    first = estimator(None, "data", "y ~ x", **kwargs)
    first.fit()
    # Change both storage order and how the replicates are divided into batches.
    db.create_table("observations", df.iloc[::-1], overwrite=True)
    monkeypatch.setattr(_bootstrap, "_BATCH_ROWS", 15)
    second = estimator(None, "data", "y ~ x", **kwargs)
    second.fit()
    np.testing.assert_allclose(first.vcov, second.vcov, atol=1e-12)
    assert first.vcov[1, 1] > 0
    assert sorted(db.list_tables()) == ["data", "observations"]


def _panel():
    rng = np.random.default_rng(21)
    unit = np.repeat([10, 20, 40, 60, 70, 90, 110, 140], 6)
    period = np.tile(np.arange(6), 8)
    x, z, error = rng.normal(size=(3, len(unit)))
    return pd.DataFrame(
        {
            "u": unit,
            "t": period,
            "region": np.repeat(["B", "B", "A", "C"], 12),
            "x": x,
            "z": z,
            "y": 0.7 * x - 0.2 * z + error + 0.01 * unit + 12 * period,
        }
    )


def _panel_refit(df, kind):
    cols = ["x"] if kind == "demean" else ["x", "z"]
    unit = df.groupby("u")[cols].transform("mean")
    period = df.groupby("t")[cols].transform("mean")
    if kind == "demean":
        design = df[cols] - unit - period + df[cols].mean()
    else:
        design = np.column_stack([df[cols], unit])
        if kind == "two_way":
            design = np.column_stack([design, period])
    X = np.column_stack([np.ones(len(df)), design])
    return np.linalg.lstsq(X, df.y, rcond=None)[0]


@pytest.mark.parametrize("api", ["Duck", "DB"])
@pytest.mark.parametrize("kind", ["one_way", "two_way", "demean"])
@pytest.mark.parametrize("cluster", [None, "region"])
def test_panel_draws_refit_the_entire_design(db, api, kind, cluster, recorded_draws):
    df = _panel()
    db.create_table("panel", df.sample(frac=1, random_state=42))
    kwargs = dict(
        connection=db,
        unit_col="u",
        time_col=None if kind == "one_way" else "t",
        cluster_col=cluster,
        seed=6,
        n_bootstraps=12,
    )
    if kind == "demean":
        cls = getattr(dr, api + "DoubleDemeaning")
        model = cls(None, "panel", "y", "x", **kwargs)
    else:
        cls = getattr(dr, api + "Mundlak")
        model = cls(None, "panel", "y", ["x", "z"], **kwargs)
    model.fit()

    key = cluster or "u"
    groups = sorted(df[key].unique())
    rng = np.random.default_rng(6)
    expected = []
    for _ in range(12):
        ids = rng.choice(groups, len(groups), replace=True)
        draw = df.set_index(key, drop=False).loc[ids].reset_index(drop=True)
        expected.append(_panel_refit(draw, kind))
    _check_draws(model, recorded_draws, expected)
    assert db.list_tables() == ["panel"]


@pytest.mark.parametrize(
    "cls", [dr.DuckMundlak, dr.DBMundlak, dr.DuckDoubleDemeaning, dr.DBDoubleDemeaning]
)
def test_unit_bootstrap_absorbs_common_time_shocks(db, cls):
    df = _panel()
    db.create_table("unit_avgs", pd.DataFrame({"untouched": [7]}))
    variances = []
    for shock, cluster, threads in [(0, None, 1), (100, "u", 4)]:
        db.raw_sql(f"SET threads = {threads}")
        data = df.assign(y=df.y + shock * np.sin(df.t))
        db.create_table(
            "panel", data.sample(frac=1, random_state=threads), overwrite=True
        )
        model = cls(
            None,
            "panel",
            "y",
            ["x"] if cls in (dr.DuckMundlak, dr.DBMundlak) else "x",
            unit_col="u",
            time_col="t",
            cluster_col=cluster,
            connection=db,
            seed=3,
            n_bootstraps=15,
        )
        model.fit()
        variances.append(model.vcov[1, 1])
    assert variances[0] > 0
    np.testing.assert_allclose(*variances, rtol=1e-10)
    assert db.table("unit_avgs").execute().untouched.tolist() == [7]


@pytest.mark.parametrize("cls", [dr.DuckMundlakEventStudy, dr.DBMundlakEventStudy])
def test_event_bootstrap_tracks_reference_and_cluster_multiplicity(db, cls):
    df = _panel()
    df["d"] = ((df.u <= 60) & (df.t >= 2)).astype(int)
    # Each region includes one treated and one control unit.
    df["pair"] = df.u.map({u: i % 4 for i, u in enumerate(sorted(df.u.unique()))})
    db.create_table("panel", df)
    model = cls(
        None,
        "panel",
        "y",
        "d",
        "u",
        "t",
        "pair",
        seed=3,
        n_bootstraps=17,
        connection=db,
    )
    model.fit()
    rng = np.random.default_rng(3)
    effects = []
    for _ in range(17):
        ids = rng.choice(4, 4, replace=True)
        draw = df.set_index("pair").loc[ids]
        means = draw.groupby([draw.u <= 60, "t"]).y.mean().unstack()
        difference = means.loc[True] - means.loc[False]
        effects.append(difference - difference[1])
    np.testing.assert_allclose(model.vcov["2"], np.cov(np.array(effects).T), atol=1e-10)
    assert model.vcov["2"][1, 1] == 0


def test_failed_bootstrap_releases_duckdb_tables(db, monkeypatch):
    db.create_table("data", _panel())
    model = dr.DuckRegression(
        None, "data", "y ~ x", "u", 9, connection=db, n_bootstraps=4
    )

    def fail(*args):
        raise RuntimeError("test failure")

    monkeypatch.setattr(_bootstrap, "wls", fail)
    with pytest.raises(RuntimeError, match="test failure"):
        model.fit()
    assert db.list_tables() == ["data"]


@pytest.mark.parametrize(
    "cls", [dr.DuckRegression, dr.DBRegression, dr.DuckDML, dr.DBDML]
)
def test_single_draw_cannot_estimate_covariance(db, cls):
    db.create_table("panel", _panel())
    if cls in (dr.DuckDML, dr.DBDML):
        model = cls(None, "panel", "y", "x", ["u"], 3, n_bootstraps=1, connection=db)
    else:
        model = cls(None, "panel", "y ~ x", None, 3, n_bootstraps=1, connection=db)
    with pytest.raises(ValueError, match="at least two draws"):
        model.fit()

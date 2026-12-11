import numpy as np
import pandas as pd

from ._bootstrap import _event_bootstrap, _ols_bootstrap, _panel_bootstrap
from ._dml import _CompressedDML
from ._panel import _event_estimates, _mundlak_columns
from .duckreg import DuckReg, _add_outcome_means, _linear_data, wls

################################################################################


class DuckRegression(DuckReg):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        formula: str,
        cluster_col: str,
        seed: int,
        n_bootstraps: int = 100,
        rowid_col: str = "rowid",
        fitter: str = "numpy",
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            n_bootstraps=n_bootstraps,
            fitter=fitter,
            **kwargs,
        )
        self.formula = formula
        self.cluster_col = cluster_col
        self.rowid_col = rowid_col
        self._parse_formula()

    def _parse_formula(self):
        lhs, rhs = self.formula.split("~")
        if "|" in rhs:
            raise NotImplementedError(
                "Fixed effects in DuckRegression formulas are not supported. "
                "Use DuckMundlak or DuckDoubleDemeaning for panel fixed-effect designs."
            )

        self.outcome_vars = [x.strip() for x in lhs.split("+")]
        self.covars = [x.strip() for x in rhs.split("+")]
        self.strata_cols = self.covars

        if not self.outcome_vars:
            raise ValueError("No outcome variables found in the formula")

    def prepare_data(self):
        # No preparation needed for simple regression
        pass

    def compress_data(self):
        groups = ", ".join(self.strata_cols)
        sums = [f"SUM({name}) AS sum_{name}" for name in self.outcome_vars]
        squares = [f"SUM(POW({name}, 2)) AS sum_{name}_sq" for name in self.outcome_vars]
        self.agg_query = f"""
        SELECT {groups}, COUNT(*) AS count, {", ".join(sums + squares)}
        FROM {self.table_name}
        GROUP BY {groups}
        """
        self.df_compressed = self.conn.execute(self.agg_query).fetchdf()
        # DuckDB resolves names case-insensitively. Pandas needs the formula's spelling.
        self.df_compressed.columns = [
            *self.strata_cols, "count",
            *(f"sum_{name}" for name in self.outcome_vars),
            *(f"sum_{name}_sq" for name in self.outcome_vars),
        ]
        _add_outcome_means(self.df_compressed, self.outcome_vars)

    def collect_data(self, data: pd.DataFrame):
        return _linear_data(data, self.outcome_vars, self.covars)

    def estimate(self):
        y, X, n = self.collect_data(self.df_compressed)
        return wls(X, y, n).flatten()

    def fit_vcov(self):
        """compressed estimation of the heteroskedasticity-robust variance covariance matrix"""
        self.se = "hc1"
        y, X, n = self.collect_data(data=self.df_compressed)
        betahat = wls(X, y, n).flatten()
        # only works for single outcome for now
        self.n_bootstraps = 0  # disable bootstrap
        yprime = self.df_compressed[f"sum_{self.outcome_vars[0]}"].values.reshape(-1, 1)
        yprimeprime = self.df_compressed[
            f"sum_{self.outcome_vars[0]}_sq"
        ].values.reshape(-1, 1)
        yhat = (X @ betahat).reshape(-1, 1)
        rss_g = (yhat**2) * n.reshape(-1, 1) - 2 * yhat * yprime + yprimeprime
        bread = np.linalg.inv(X.T @ np.diag(n.flatten()) @ X)
        meat = X.T @ np.diag(rss_g.flatten()) @ X
        n_nk = n.sum() / (n.sum() - X.shape[1])
        self.vcov = n_nk * (bread @ meat @ bread)

    def bootstrap(self):
        self.se = "bootstrap"
        return _ols_bootstrap(self)

    def summary(self):
        if self.n_bootstraps > 0 or (hasattr(self, "se") and self.se == "hc1"):
            return {
                "point_estimate": self.point_estimate,
                "standard_error": np.sqrt(np.diag(self.vcov)),
            }
        return {"point_estimate": self.point_estimate}


################################################################################


def _add_intercept(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    return np.c_[np.ones(X.shape[0]), X]


def _sigmoid(eta: np.ndarray) -> np.ndarray:
    eta = np.asarray(eta, dtype=float)
    out = np.empty_like(eta, dtype=float)
    pos = eta >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    exp_eta = np.exp(eta[~pos])
    out[~pos] = exp_eta / (1.0 + exp_eta)
    return out


def _softmax(eta: np.ndarray) -> np.ndarray:
    eta = eta - np.max(eta, axis=1, keepdims=True)
    exp_eta = np.exp(eta)
    return exp_eta / exp_eta.sum(axis=1, keepdims=True)


def _sql_literal(value):
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return repr(value)


def _solve_step(info: np.ndarray, score: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """Solve a Newton/Fisher scoring step with a tiny ridge fallback."""
    try:
        return np.linalg.solve(info, score)
    except np.linalg.LinAlgError:
        return np.linalg.solve(info + ridge * np.eye(info.shape[0]), score)


def _weighted_logistic_irls(
    X: np.ndarray,
    successes: np.ndarray,
    totals: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    beta = np.zeros(X.shape[1])
    successes = successes.astype(float)
    totals = totals.astype(float)
    for _ in range(max_iter):
        p = np.clip(_sigmoid(X @ beta), 1e-9, 1 - 1e-9)
        score = X.T @ (successes - totals * p)
        info = X.T @ ((totals * p * (1 - p))[:, None] * X)
        step = _solve_step(info, score)
        max_step = np.max(np.abs(step))
        if max_step > 5:
            step = step * (5 / max_step)
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            return beta_new
        beta = beta_new
    return beta


def _weighted_poisson_irls(
    X: np.ndarray,
    y_sum: np.ndarray,
    totals: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    mean_y = np.maximum(y_sum.sum() / max(totals.sum(), 1.0), 1e-8)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(mean_y)
    y_sum = y_sum.astype(float)
    totals = totals.astype(float)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = np.exp(eta)
        score = X.T @ (y_sum - totals * mu)
        info = X.T @ ((totals * mu)[:, None] * X)
        step = _solve_step(info, score)
        max_step = np.max(np.abs(step))
        if max_step > 5:
            step = step * (5 / max_step)
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            return beta_new
        beta = beta_new
    return beta


def _multinomial_info(X, totals, probs):
    """Fisher information for the nonbaseline classes of a multinomial logit."""
    p = X.shape[1]
    classes = probs.shape[1]
    info = np.empty((classes * p, classes * p))
    for k in range(classes):
        rows = slice(k * p, (k + 1) * p)
        for j in range(k + 1):
            cols = slice(j * p, (j + 1) * p)
            w = totals * probs[:, k] * (float(k == j) - probs[:, j])
            block = X.T @ (w[:, None] * X)
            info[rows, cols] = block
            if j != k:
                info[cols, rows] = block.T
    return info


def _multinomial_vcov(X, counts, beta):
    probs = _softmax(np.c_[X @ beta.T, np.zeros(len(X))])[:, :-1]
    return np.linalg.inv(_multinomial_info(X, counts.sum(axis=1), probs))


def _multinomial_irls(
    X: np.ndarray,
    class_counts: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    """Baseline-category multinomial logit IRLS on grouped class counts."""
    G, p = X.shape
    K = class_counts.shape[1]
    K1 = K - 1
    beta = np.zeros((K1, p))
    totals = class_counts.sum(axis=1)

    for _ in range(max_iter):
        eta = X @ beta.T
        probs = _softmax(np.c_[eta, np.zeros(G)])[:, :K1]
        score = (class_counts[:, :K1] - totals[:, None] * probs).T @ X
        info = _multinomial_info(X, totals, probs)
        step = _solve_step(info, score.reshape(-1)).reshape(K1, p)
        max_step = np.max(np.abs(step))
        if max_step > 5:
            step = step * (5 / max_step)
        beta_new = beta + step
        if np.max(np.abs(step)) < tol:
            return beta_new
        beta = beta_new
    return beta


X_MIN_PILOT = 200


class _CanonicalGLM:
    """Compressed canonical-link GLM base class.

    The exact estimator runs IRLS on grouped sufficient statistics. The
    `one_step` estimator follows Lumley's large-data trick: fit a pilot model on
    a subsample and take one full-data Fisher scoring step using compressed
    score and information.
    """

    family = None

    def __init__(
        self,
        db_name: str | None,
        table_name: str,
        formula: str,
        seed: int,
        n_bootstraps: int = 0,
        method: str = "one_step",
        subsample_exponent: float = 5 / 9,
        max_iter: int = 100,
        tol: float = 1e-10,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            n_bootstraps=n_bootstraps,
            **kwargs,
        )
        if method not in {"one_step", "irls"}:
            raise ValueError("method must be 'one_step' or 'irls'")
        self.formula = formula
        self.method = method
        self.subsample_exponent = subsample_exponent
        self.max_iter = max_iter
        self.tol = tol
        self._parse_formula()

    def _parse_formula(self):
        lhs, rhs = self.formula.split("~")
        if "|" in rhs:
            raise NotImplementedError("GLM fixed effects are not implemented yet")
        self.outcome_var = lhs.strip()
        self.covars = [x.strip() for x in rhs.split("+") if x.strip()]

        if self.family == "poisson":
            # DuckDB identifiers are case-insensitive, including quoted names.
            used_names = {name.casefold() for name in self.covars} | {"count", "sum_y"}
            self._variance_column = "_duckreg_var_y"
            while self._variance_column.casefold() in used_names:
                self._variance_column += "_"

    def prepare_data(self):
        """The compressed counts give the sample size without a separate scan."""

    def collect_data(self, data: pd.DataFrame):
        X = _add_intercept(data[self.covars].to_numpy())
        return X, data["sum_y"].to_numpy(dtype=float), data["count"].to_numpy(dtype=float)

    def _pilot_data(self):
        n = int(np.ceil(self.n_obs ** self.subsample_exponent))
        n = min(max(n, X_MIN_PILOT), self.n_obs)
        cols = [self.outcome_var] + self.covars
        fraction = min(1.0, n / max(self.n_obs, 1))
        df = self._sample(cols, fraction, n)
        X = _add_intercept(df[self.covars].to_numpy())
        return X, df[self.outcome_var].to_numpy(dtype=float), np.ones(len(df))

    def _mean_info(self, X, totals, beta):
        if self.family == "logistic":
            mu = np.clip(_sigmoid(X @ beta), 1e-9, 1 - 1e-9)
            var = mu * (1 - mu)
        elif self.family == "poisson":
            mu = np.exp(np.clip(X @ beta, -30, 30))
            var = mu
        else:
            raise ValueError("unknown family")
        return mu, X.T @ ((totals * var)[:, None] * X)

    def _score_info(self, beta: np.ndarray, data: pd.DataFrame | None = None):
        X, y_sum, totals = self.collect_data(self.df_compressed if data is None else data)
        mu, info = self._mean_info(X, totals, beta)
        return X.T @ (y_sum - totals * mu), info

    def estimate(self):
        solver = _weighted_logistic_irls if self.family == "logistic" else _weighted_poisson_irls
        if self.method == "irls":
            return solver(*self.collect_data(self.df_compressed), self.max_iter, self.tol)
        beta = solver(*self._pilot_data(), self.max_iter, self.tol)
        score, info = self._score_info(beta)
        return beta + _solve_step(info, score)

    def fit_vcov(self, robust: bool = False):
        """Compute model-based covariance, or rowwise HC0 if robust=True."""
        X, y_sum, totals = self.collect_data(self.df_compressed)
        mu, info = self._mean_info(X, totals, self.point_estimate)
        bread = np.linalg.inv(info)
        if not robust:
            self.vcov = bread
        else:
            # Within-cell scores can cancel even when their squares are large.
            if self.family == "logistic":
                rss = y_sum * (1 - mu) ** 2 + (totals - y_sum) * mu**2
            else:
                # Center the second moment to avoid subtracting large raw moments.
                var_y = self.df_compressed[self._variance_column].to_numpy(dtype=float)
                rss = totals * (var_y + (y_sum / totals - mu) ** 2)
            meat = X.T @ (rss[:, None] * X)
            self.vcov = bread @ meat @ bread
        return self.vcov

    def bootstrap(self):
        raise NotImplementedError(
            "Bootstrap is not implemented for compressed GLM estimators yet. "
            "Use fit_vcov() with n_bootstraps=0."
        )

    def summary(self):
        out = {"point_estimate": self.point_estimate}
        if hasattr(self, "vcov"):
            out["standard_error"] = np.sqrt(np.diag(self.vcov))
        return out


class _DuckCanonicalGLM(_CanonicalGLM, DuckReg):
    def compress_data(self):
        group_by_cols = ", ".join(self.covars)
        second_moment = ""
        if self.family == "poisson":
            second_moment = f", VAR_POP({self.outcome_var}) AS {self._variance_column}"
        self.agg_query = f"""
        SELECT {group_by_cols}, COUNT(*) AS count,
               SUM({self.outcome_var}) AS sum_y{second_moment}
        FROM {self.table_name}
        GROUP BY {group_by_cols}
        """
        self.df_compressed = self.conn.execute(self.agg_query).fetchdf()
        self.n_obs = int(self.df_compressed["count"].sum())

    def _sample(self, cols, fraction, n):
        table = self.conn.table(self.table_name)
        return self.conn.to_pandas(
            table.select(cols).sample(fraction, seed=self.seed).limit(n)
        )


class DuckLogisticRegression(_DuckCanonicalGLM):
    family = "logistic"


class DuckPoissonRegression(_DuckCanonicalGLM):
    family = "poisson"


class DuckMultinomialLogisticRegression(DuckReg):
    """Compressed multinomial logit for moderate numbers of labels."""

    def __init__(
        self,
        db_name: str,
        table_name: str,
        formula: str,
        seed: int,
        n_bootstraps: int = 0,
        labels: list | None = None,
        baseline=None,
        max_iter: int = 100,
        tol: float = 1e-10,
        **kwargs,
    ):
        super().__init__(db_name, table_name, seed, n_bootstraps, **kwargs)
        self.formula = formula
        self.labels = labels
        self.baseline = baseline
        self.max_iter = max_iter
        self.tol = tol
        self._parse_formula()

    def _parse_formula(self):
        lhs, rhs = self.formula.split("~")
        if "|" in rhs:
            raise NotImplementedError("GLM fixed effects are not implemented yet")
        self.outcome_var = lhs.strip()
        self.covars = [x.strip() for x in rhs.split("+") if x.strip()]

    def prepare_data(self):
        if self.labels is None:
            self.labels = [
                x[0]
                for x in self.conn.execute(
                    f"SELECT DISTINCT {self.outcome_var} FROM {self.table_name} ORDER BY {self.outcome_var}"
                ).fetchall()
            ]
        if self.baseline is None:
            self.baseline = self.labels[-1]
        self.labels = [x for x in self.labels if x != self.baseline] + [self.baseline]

    def compress_data(self):
        group_by_cols = ", ".join(self.covars)
        count_exprs = ", ".join(
            [
                f"SUM(CASE WHEN {self.outcome_var} = {_sql_literal(label)} THEN 1 ELSE 0 END) AS class_{j}"
                for j, label in enumerate(self.labels)
            ]
        )
        self.agg_query = f"""
        SELECT {group_by_cols}, COUNT(*) AS count, {count_exprs}
        FROM {self.table_name}
        GROUP BY {group_by_cols}
        """
        self.df_compressed = self.conn.execute(self.agg_query).fetchdf()

    def collect_data(self, data: pd.DataFrame):
        X = _add_intercept(data[self.covars].values)
        counts = data[[f"class_{j}" for j in range(len(self.labels))]].values.astype(float)
        return X, counts

    def estimate(self):
        X, counts = self.collect_data(self.df_compressed)
        return _multinomial_irls(X, counts, self.max_iter, self.tol)

    def fit_vcov(self):
        X, counts = self.collect_data(self.df_compressed)
        self.vcov = _multinomial_vcov(X, counts, self.point_estimate)
        return self.vcov

    def bootstrap(self):
        raise NotImplementedError(
            "Bootstrap is not implemented for compressed multinomial logit yet. "
            "Use fit_vcov() with n_bootstraps=0."
        )

    def summary(self):
        out = {
            "labels": self.labels[:-1],
            "baseline": self.baseline,
            "point_estimate": self.point_estimate,
        }
        if hasattr(self, "vcov"):
            out["standard_error"] = np.sqrt(np.diag(self.vcov)).reshape(
                len(self.labels) - 1, -1
            )
        return out


class DuckPoissonMultinomialRegression(DuckReg):
    """Many-label multinomial/count model via label-wise Poisson regressions."""

    def __init__(
        self,
        db_name: str,
        table_name: str,
        count_col: str,
        label_col: str,
        covars: list[str],
        seed: int,
        n_bootstraps: int = 0,
        labels: list | None = None,
        max_iter: int = 100,
        tol: float = 1e-10,
        **kwargs,
    ):
        super().__init__(db_name, table_name, seed, n_bootstraps, **kwargs)
        self.count_col = count_col
        self.label_col = label_col
        self.covars = covars
        self.labels = labels
        self.max_iter = max_iter
        self.tol = tol

    def prepare_data(self):
        if self.labels is None:
            self.labels = [
                x[0]
                for x in self.conn.execute(
                    f"SELECT DISTINCT {self.label_col} FROM {self.table_name} ORDER BY {self.label_col}"
                ).fetchall()
            ]

    def compress_data(self):
        group_by_cols = ", ".join([self.label_col] + self.covars)
        self.agg_query = f"""
        SELECT {group_by_cols}, COUNT(*) AS rows, SUM({self.count_col}) AS sum_y
        FROM {self.table_name}
        GROUP BY {group_by_cols}
        """
        self.df_compressed = self.conn.execute(self.agg_query).fetchdf()

    def collect_data(self, label):
        data = self.df_compressed[self.df_compressed[self.label_col] == label]
        X = _add_intercept(data[self.covars].values)
        return X, data["sum_y"].values.astype(float), data["rows"].values.astype(float)

    def estimate(self):
        coefs = []
        for label in self.labels:
            X, y_sum, totals = self.collect_data(label)
            coefs.append(_weighted_poisson_irls(X, y_sum, totals, self.max_iter, self.tol))
        return pd.DataFrame(coefs, index=self.labels, columns=["Intercept"] + self.covars)

    def bootstrap(self):
        raise NotImplementedError(
            "Bootstrap is not implemented for the label-wise Poisson decomposition yet."
        )

    def summary(self):
        return {"point_estimate": self.point_estimate}


################################################################################


class DuckDML(_CompressedDML, DuckReg):
    """Leave-one-out partialling out using SQL sufficient statistics."""

    def compress_data(self):
        y = self.outcome_var
        x_vars = self.treatment_vars
        group_by_cols = ", ".join(self.discrete_covars)

        # Aggregations
        aggs = [
            "COUNT(*) as n_g",
            f"SUM({y}) as sum_y",
            f"SUM(POW({y}, 2)) as sum_y_sq",
        ]
        # Sums of X and XY
        for x in x_vars:
            aggs.append(f"SUM({x}) as sum_{x}")
            aggs.append(f"SUM({y} * {x}) as sum_{self.outcome_var}_{x}")

        # Sums of Cross-products XX
        for i, x1 in enumerate(x_vars):
            for x2 in x_vars[i:]:
                aggs.append(f"SUM({x1} * {x2}) as sum_{x1}_{x2}")

        self.agg_query = f"""
        SELECT
            {group_by_cols},
            {", ".join(aggs)}
        FROM {self.table_name}
        GROUP BY {group_by_cols}
        HAVING COUNT(*) > 1
        """
        self.df_compressed = self.conn.execute(self.agg_query).fetchdf()

    def fit_vcov(self):
        """Approximate HC1 under homoskedasticity within each stratum."""
        self.se = "hc1"
        df = self.df_compressed
        xtx, xty = self.collect_data()
        k = len(self.treatment_vars)
        try:
            bread = np.linalg.inv(xtx.sum(axis=0))
        except np.linalg.LinAlgError:
            self.vcov = np.full((k, k), np.nan)
            return

        beta = bread @ xty.sum(axis=0)
        self.point_estimate = beta
        n = df["n_g"].to_numpy(dtype=float)
        sum_y = df["sum_y"].to_numpy(dtype=float)
        sum_y_sq = df["sum_y_sq"].to_numpy(dtype=float)
        yty = n / (n - 1) ** 2 * (n * sum_y_sq - sum_y**2)

        # Reconstruct the sum of squared leave-one-out residuals in each cell.
        rss = yty - 2 * (xty @ beta) + np.einsum("i,gij,j->g", beta, xtx, beta)
        meat = np.einsum("g,gij->ij", rss / n, xtx)
        total = n.sum()
        self.vcov = (total / (total - k)) * (bread @ meat @ bread)

    def summary(self):
        if self.n_bootstraps > 0 or (hasattr(self, "se") and self.se == "hc1"):
            return {
                "point_estimate": self.point_estimate,
                "standard_error": np.sqrt(np.diag(self.vcov)),
            }
        return {"point_estimate": self.point_estimate}


################################################################################
class DuckMundlak(DuckReg):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        outcome_var: str,
        covariates: list,
        seed: int,
        unit_col: str,
        time_col: str = None,
        n_bootstraps: int = 100,
        cluster_col: str = None,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            n_bootstraps=n_bootstraps,
            **kwargs,
        )
        self.outcome_var = outcome_var
        self.covariates = covariates
        self.unit_col = unit_col
        self.time_col = time_col
        self.cluster_col = cluster_col

    def prepare_data(self):
        # Only the point estimate uses full-sample means. Keep them local
        # to this query so that multiple fits can share one connection.
        means = []
        joins = []
        columns = [f"t.{name}" for name in [self.outcome_var, *self.covariates]]
        for kind, key in [("unit", self.unit_col), ("time", self.time_col)]:
            if key is None:
                continue
            averages = [f"AVG({x}) AS avg_{x}_{kind}" for x in self.covariates]
            means.append(
                f"{kind}_avgs AS (SELECT {key}, {', '.join(averages)} "
                f"FROM {self.table_name} GROUP BY {key})"
            )
            joins.append(f"JOIN {kind}_avgs ON t.{key} = {kind}_avgs.{key}")
            columns.extend(f"{kind}_avgs.avg_{x}_{kind}" for x in self.covariates)
        self.design_matrix_query = f"""
        WITH {", ".join(means)}
        SELECT {", ".join(columns)}
        FROM {self.table_name} t
        {" ".join(joins)}
        """

    @property
    def rhs(self) -> list[str]:
        return _mundlak_columns(self.covariates, self.time_col)

    def compress_data(self):
        columns = ", ".join(self.rhs)
        self.compress_query = f"""
        SELECT {columns}, COUNT(*) AS count, SUM({self.outcome_var}) AS sum_{self.outcome_var}
        FROM ({self.design_matrix_query}) AS design_matrix
        GROUP BY {columns}
        """
        self.df_compressed = self.conn.execute(self.compress_query).fetchdf()
        _add_outcome_means(self.df_compressed, [self.outcome_var])

    def collect_data(self, data: pd.DataFrame):
        return _linear_data(data, [self.outcome_var], self.rhs)

    def estimate(self):
        y, X, n = self.collect_data(data=self.df_compressed)
        return wls(X, y, n)

    def bootstrap(self):
        return _panel_bootstrap(self, self.covariates)


################################################################################
class DuckMundlakEventStudy(DuckReg):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        outcome_var: str,
        treatment_col: str,
        unit_col: str,
        time_col: str,
        cluster_col: str,
        pre_treat_interactions: bool = True,
        n_bootstraps: int = 100,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            n_bootstraps=n_bootstraps,
            **kwargs,
        )
        self.table_name = table_name
        self.outcome_var = outcome_var
        self.treatment_col = treatment_col
        self.unit_col = unit_col
        self.time_col = time_col
        self.num_periods = None
        self.cohorts = None
        self.time_dummies = None
        self.post_treatment_dummies = None
        self.transformed_query = None
        self.compression_query = None
        self.cluster_col = cluster_col or unit_col
        self.pre_treat_interactions = pre_treat_interactions

    @staticmethod
    def _reference_period(cohort):
        """Absolute time period used as the event-study normalization.

        Event-study coefficients are reported relative to period -1, i.e. the
        period immediately before treatment begins for each adoption cohort.
        With absolute time indexing, that reference period is ``cohort - 1``.
        """

        return cohort - 1

    def prepare_data(self):
        # Create cohort data using CTE instead of temp table
        self.cohort_cte = f"""
        WITH cohort_data AS (
            SELECT *,
                   CASE WHEN cohort_min = 2147483647 THEN NULL ELSE cohort_min END as cohort,
                   CASE WHEN cohort_min IS NOT NULL AND cohort_min != 2147483647 THEN 1 ELSE 0 END as ever_treated
            FROM (
                SELECT *,
                       (SELECT MIN({self.time_col})
                        FROM {self.table_name} AS p2
                        WHERE p2.{self.unit_col} = p1.{self.unit_col} AND p2.{self.treatment_col} = 1
                       ) as cohort_min
                FROM {self.table_name} p1
            )
        )
        """
        #  retrieve_num_periods_and_cohorts using CTE
        self.num_periods = self.conn.execute(
            f"{self.cohort_cte} SELECT MAX({self.time_col}) FROM cohort_data"
        ).fetchone()[0]
        cohorts = self.conn.execute(
            f"{self.cohort_cte} SELECT DISTINCT cohort FROM cohort_data WHERE cohort IS NOT NULL"
        ).fetchall()
        self.cohorts = [row[0] for row in cohorts]
        # generate_time_dummies
        self.time_dummies = ",\n".join(
            [
                f"CASE WHEN {self.time_col} = {i} THEN 1 ELSE 0 END AS time_{i}"
                for i in range(self.num_periods + 1)
            ]
        )
        # generate cohort dummies
        cohort_intercepts = []
        for cohort in self.cohorts:
            cohort_intercepts.append(
                f"CASE WHEN cohort = {cohort} THEN 1 ELSE 0 END AS cohort_{cohort}"
            )
        self.cohort_intercepts = ",\n".join(cohort_intercepts)

        # generate_treatment_dummies
        treatment_dummies = []
        for cohort in self.cohorts:
            reference_period = self._reference_period(cohort)
            for i in range(self.num_periods + 1):
                if i == reference_period:
                    continue
                treatment_dummies.append(
                    f"""CASE WHEN cohort = {cohort} AND
                        {self.time_col} = {i}
                        {f"AND {self.treatment_col} == 1" if not self.pre_treat_interactions else ""}
                        THEN 1 ELSE 0 END AS treatment_time_{cohort}_{i}"""
                )
        self.treatment_dummies = ",\n".join(treatment_dummies)

        #  create_transformed_query using CTE instead of temp table
        self.design_matrix_cte = f"""
        {self.cohort_cte},
        transformed_panel_data AS (
            SELECT
                p.{self.unit_col},
                p.{self.time_col},
                p.{self.treatment_col},
                p.{self.outcome_var},
                {f"p.{self.cluster_col}," if self.cluster_col != self.unit_col else ""}
                -- Intercept (constant term)
                1 AS intercept,
                -- cohort intercepts
                {self.cohort_intercepts},
                -- Time dummies for each period
                {self.time_dummies},
                -- Treated group interacted with treatment time dummies
                {self.treatment_dummies}
            FROM cohort_data p
        )
        """

    def compress_data(self):
        # Pre-compute RHS columns to avoid repeated string operations
        cohort_cols = [f"cohort_{cohort}" for cohort in self.cohorts]
        time_cols = [f"time_{i}" for i in range(self.num_periods + 1)]
        treatment_cols = [
            f"treatment_time_{cohort}_{i}"
            for cohort in self.cohorts
            for i in range(self.num_periods + 1)
            if i != self._reference_period(cohort)
        ]

        rhs_cols = ["intercept"] + cohort_cols + time_cols + treatment_cols
        rhs_clause = ", ".join(rhs_cols)

        # Use single query with CTE instead of temp table
        self.compression_query = f"""
        {self.design_matrix_cte}
        SELECT
            {rhs_clause},
            COUNT(*) AS count,
            SUM({self.outcome_var}) AS sum_{self.outcome_var}
        FROM transformed_panel_data
        GROUP BY {rhs_clause}
        """

        self.df_compressed = self.conn.execute(self.compression_query).fetchdf()
        _add_outcome_means(self.df_compressed, [self.outcome_var])

        # Store for later use
        self.rhs_cols = rhs_cols

    def collect_data(self, data: pd.DataFrame):
        return _linear_data(
            data, [self.outcome_var], self.rhs_cols, include_intercept=False
        )

    def _event_study_from_compressed(self, data: pd.DataFrame) -> dict[str, pd.DataFrame]:
        y, X, n = self.collect_data(data)
        return _event_estimates(
            wls(X, y, n), self.rhs_cols, self.cohorts, int(self.num_periods) + 1
        )

    def estimate(self):
        return self._event_study_from_compressed(self.df_compressed)

    def bootstrap(self):
        table = self.backend.sql(
            f"{self.design_matrix_cte} SELECT * FROM transformed_panel_data"
        )
        return _event_bootstrap(self, table)

    def summary(self) -> dict:
        """Summary of event study regression (overrides the parent class method)

        Returns:
            dict of event study coefficients and their standard errors
        """
        if self.n_bootstraps > 0:
            summary_tables = {}
            for c in self.point_estimate.keys():
                point_estimate = self.point_estimate[c]
                se = np.sqrt(np.diag(self.vcov[c]))
                summary_tables[c] = pd.DataFrame(
                    np.c_[point_estimate, se],
                    columns=["point_estimate", "se"],
                    index=point_estimate.index,
                )
            return summary_tables
        return {"point_estimate": self.point_estimate}


################################################################################
class DuckDoubleDemeaning(DuckReg):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        outcome_var: str,
        treatment_var: str,
        unit_col: str,
        time_col: str,
        seed: int,
        n_bootstraps: int = 100,
        cluster_col: str = None,
        **kwargs,
    ):
        super().__init__(
            db_name=db_name,
            table_name=table_name,
            seed=seed,
            n_bootstraps=n_bootstraps,
            **kwargs,
        )
        self.outcome_var = outcome_var
        self.treatment_var = treatment_var
        self.unit_col = unit_col
        self.time_col = time_col
        self.cluster_col = cluster_col

    def prepare_data(self):
        x = self.treatment_var
        self.double_demean_query = f"""
        WITH unit_means AS (
            SELECT {self.unit_col}, AVG({x}) AS unit_mean
            FROM {self.table_name} GROUP BY {self.unit_col}
        ), time_means AS (
            SELECT {self.time_col}, AVG({x}) AS time_mean
            FROM {self.table_name} GROUP BY {self.time_col}
        ), overall AS (
            SELECT AVG({x}) AS grand_mean FROM {self.table_name}
        )
        SELECT t.{self.outcome_var},
               t.{x} - u.unit_mean - p.time_mean + o.grand_mean AS ddot_{x}
        FROM {self.table_name} t
        JOIN unit_means u ON t.{self.unit_col} = u.{self.unit_col}
        JOIN time_means p ON t.{self.time_col} = p.{self.time_col}
        CROSS JOIN overall o
        """

    def compress_data(self):
        self.compress_query = f"""
        SELECT
            ddot_{self.treatment_var},
            COUNT(*) as count,
            SUM({self.outcome_var}) as sum_{self.outcome_var}
        FROM ({self.double_demean_query}) AS double_demeaned
        GROUP BY ddot_{self.treatment_var}
        """
        self.df_compressed = self.conn.execute(self.compress_query).fetchdf()
        _add_outcome_means(self.df_compressed, [self.outcome_var])

    def collect_data(self, data: pd.DataFrame):
        return _linear_data(data, [self.outcome_var], [f"ddot_{self.treatment_var}"])

    def estimate(self):
        y, X, n = self.collect_data(data=self.df_compressed)
        return wls(X, y, n)

    def bootstrap(self):
        return _panel_bootstrap(self, [self.treatment_var], demean=True)

from abc import ABC, abstractmethod
from typing import Any

import ibis
import numpy as np
import pandas as pd


def _looks_like_ibis_backend(obj: Any) -> bool:
    return all(hasattr(obj, name) for name in ("execute", "sql", "table"))


def _is_select_query(query: str) -> bool:
    query_start = query.lstrip().lower()
    return query_start.startswith(("select", "with"))


class IbisQueryResult:
    """Small result wrapper matching the DuckDB calls used by duckreg."""

    def __init__(self, dataframe: pd.DataFrame | None = None, cursor: Any = None):
        self._dataframe = dataframe
        self._cursor = cursor

    def _materialize(self) -> pd.DataFrame:
        if self._dataframe is not None:
            return self._dataframe

        if hasattr(self._cursor, "fetchdf"):
            self._dataframe = self._cursor.fetchdf()
            return self._dataframe

        if hasattr(self._cursor, "df"):
            self._dataframe = self._cursor.df()
            return self._dataframe

        rows = self._cursor.fetchall()
        description = getattr(self._cursor, "description", None) or []
        columns = [col[0] for col in description] or None
        self._dataframe = pd.DataFrame(rows, columns=columns)
        return self._dataframe

    def fetchdf(self) -> pd.DataFrame:
        return self._materialize()

    def df(self) -> pd.DataFrame:
        return self.fetchdf()

    def fetchall(self) -> list[tuple]:
        df = self._materialize()
        return list(df.itertuples(index=False, name=None))

    def fetchone(self) -> tuple | None:
        return next(self._materialize().itertuples(index=False, name=None), None)


class IbisConnectionAdapter:
    """DuckDB-like execution facade over an Ibis backend."""

    def __init__(self, backend: Any):
        self.backend = backend

    @property
    def backend_name(self) -> str:
        module_parts = type(self.backend).__module__.split(".")
        if len(module_parts) >= 3 and module_parts[:2] == ["ibis", "backends"]:
            return module_parts[2]
        return type(self.backend).__name__

    def execute(
        self, query: str, params: list | tuple | None = None
    ) -> IbisQueryResult:
        if params is None and _is_select_query(query):
            dataframe = self.backend.sql(query).execute(limit=None)
            if isinstance(dataframe, pd.Series):
                dataframe = dataframe.to_frame()
            elif not isinstance(dataframe, pd.DataFrame):
                dataframe = pd.DataFrame([[dataframe]])
            return IbisQueryResult(dataframe=dataframe)

        kwargs = {"parameters": params} if params is not None else {}
        cursor = self.backend.raw_sql(query, **kwargs)
        return IbisQueryResult(cursor=cursor)

    def table(self, table_name: str):
        try:
            return self.backend.table(table_name)
        except Exception:
            return self.backend.sql(f"SELECT * FROM {table_name}")

    def to_pandas(self, expr) -> pd.DataFrame:
        return self.backend.to_pandas(expr, limit=None)

    def close(self):
        if hasattr(self.backend, "disconnect"):
            self.backend.disconnect()


def _connect_ibis_backend(
    db_name: str | None, connection: Any = None
) -> tuple[Any, bool]:
    if (
        connection is not None
        and db_name is not None
        and _looks_like_ibis_backend(db_name)
    ):
        raise ValueError(
            "Pass an Ibis backend through either db_name or connection, not both"
        )

    if connection is None and _looks_like_ibis_backend(db_name):
        return db_name, False

    if connection is not None:
        if isinstance(connection, str):
            return ibis.connect(connection), True
        if not _looks_like_ibis_backend(connection):
            raise TypeError(
                "connection must be an Ibis backend or an Ibis connection URL"
            )
        return connection, False

    if db_name is not None and "://" in db_name:
        return ibis.connect(db_name), True

    database = ":memory:" if db_name is None else db_name
    try:
        return ibis.duckdb.connect(database), True
    except ImportError as exc:
        raise ImportError(
            "DuckDB-style db_name connections require the Ibis DuckDB backend. "
            "Install duckreg with the duckdb extra or pass an explicit Ibis backend."
        ) from exc


class DuckReg(ABC):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        seed: int,
        n_bootstraps: int = 100,
        fitter="numpy",
        keep_connection_open=False,
        connection=None,
    ):
        self.db_name = db_name
        self.table_name = table_name
        self.n_bootstraps = n_bootstraps
        self.seed = seed
        backend, owns_connection = _connect_ibis_backend(db_name, connection)
        self.conn = IbisConnectionAdapter(backend)
        self.backend = backend
        self._owns_connection = owns_connection
        self.rng = np.random.default_rng(seed)
        self.fitter = fitter
        self.keep_connection_open = keep_connection_open

    def _close_connection(self):
        if self._owns_connection and not self.keep_connection_open:
            self.conn.close()

    @abstractmethod
    def prepare_data(self):
        pass

    @abstractmethod
    def compress_data(self):
        pass

    @abstractmethod
    def collect_data(self):
        pass

    @abstractmethod
    def estimate(self):
        pass

    @abstractmethod
    def bootstrap(self):
        pass

    def fit(self):
        try:
            self.prepare_data()
            self.compress_data()
            self.point_estimate = self.estimate()
            if self.n_bootstraps > 0:
                self.vcov = self.bootstrap()
        finally:
            self._close_connection()

    def summary(self) -> dict:
        """Summary of regression

        Returns:
            dict
        """
        if self.n_bootstraps > 0:
            return {
                "point_estimate": self.point_estimate,
                "standard_error": np.sqrt(np.diag(self.vcov)),
            }
        return {"point_estimate": self.point_estimate}

    def queries(self) -> dict:
        """Return the SQL statements prepared so far."""
        return {name: sql for name, sql in vars(self).items() if "query" in name}


def _add_outcome_means(data: pd.DataFrame, outcomes: list[str]) -> None:
    """Compute cell means, including when an integer SUM arrives as Decimal."""
    for name in outcomes:
        total = f"sum_{name}"
        if data[total].dtype == object:
            data[total] = data[total].astype(float)
        data[f"mean_{name}"] = data[total] / data["count"]


def _linear_data(
    data: pd.DataFrame,
    outcomes: list[str],
    covariates: list[str],
    *,
    include_intercept: bool = True,
):
    """Select outcomes in formula order, without matching similarly named covariates."""
    y = data[[f"mean_{name}" for name in outcomes]].to_numpy(dtype=float)
    X = data[covariates].to_numpy(dtype=float)
    if include_intercept:
        X = np.column_stack((np.ones(len(data)), X))
    return y, X, data["count"].to_numpy()


def _weighted_data(X: np.ndarray, y: np.ndarray, n: np.ndarray):
    """Scale the rows of X and y while preserving the outcome dimensions."""
    X, y = np.asarray(X), np.asarray(y)
    weights = np.asarray(n, dtype=float)
    if weights.ndim == 2 and weights.shape[1] == 1:
        weights = weights[:, 0]
    if X.ndim != 2 or y.ndim not in (1, 2) or len(y) != len(X):
        raise ValueError("X must be a matrix and y must have one row per observation")
    if weights.shape != (len(X),):
        raise ValueError("Expected one frequency weight per observation")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Frequency weights must be finite and nonnegative")
    scale = np.sqrt(weights)
    return X * scale[:, None], y * (scale if y.ndim == 1 else scale[:, None])


def wls(X: np.ndarray, y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Weighted least squares with frequency weights and one or more outcomes."""
    Xn, yn = _weighted_data(X, y, n)
    return np.linalg.lstsq(Xn, yn, rcond=None)[0]


def ridge_closed_form(
    X: np.ndarray, y: np.ndarray, n: np.ndarray, lam: float
) -> np.ndarray:
    """Solve ridge by augmenting the weighted design with sqrt(lam) times I."""
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("The ridge penalty must be finite and nonnegative")
    Xn, yn = _weighted_data(X, y, n)
    k = Xn.shape[1]
    design = np.vstack([Xn, np.sqrt(lam) * np.eye(k)])
    outcome = np.concatenate([yn, np.zeros((k, *yn.shape[1:]))])
    return np.linalg.lstsq(design, outcome, rcond=None)[0]


def ridge_closed_form_batch(
    X: np.ndarray, y: np.ndarray, n: np.ndarray, lambda_grid: np.ndarray
) -> np.ndarray:
    """Fit a single-outcome ridge path with one SVD of the weighted design.

    Returns one coefficient row per penalty, in the order supplied.
    """
    penalties = np.asarray(lambda_grid, dtype=float)
    if penalties.ndim != 1 or not penalties.size:
        raise ValueError("lambda_grid must be a nonempty vector")
    if not np.isfinite(penalties).all() or (penalties < 0).any():
        raise ValueError("Ridge penalties must be finite and nonnegative")
    Xn, yn = _weighted_data(X, y, n)
    if yn.ndim == 2 and yn.shape[1] != 1:
        raise ValueError("The ridge path requires a single outcome")

    U, s, Vt = np.linalg.svd(Xn, full_matrices=False)
    # The augmented design has singular values sqrt(s**2 + lambda).
    # Match lstsq's rank cutoff, including at lambda=0 for collinear columns.
    denom = s**2 + penalties[:, None]
    rcond = np.finfo(s.dtype).eps * sum(Xn.shape)
    cutoff = rcond**2 * denom.max(axis=1, keepdims=True, initial=0)
    factors = np.divide(s, denom, out=np.zeros_like(denom), where=denom > cutoff)
    return (factors * (U.T @ yn.ravel())) @ Vt

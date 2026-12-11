"""Leave-one-out calculations shared by the SQL and Ibis DML estimators."""

import numpy as np
import pandas as pd
from tqdm import tqdm


def _solve(xtx: np.ndarray, xty: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return np.full_like(xty, np.nan)


class _CompressedDML:
    def __init__(
        self,
        db_name: str | None,
        table_name: str,
        outcome_var: str,
        treatment_var: str | list[str],
        discrete_covars: list[str],
        seed: int,
        n_bootstraps: int = 200,
        **kwargs,
    ):
        super().__init__(db_name, table_name, seed, n_bootstraps, **kwargs)
        self.outcome_var = outcome_var
        self.treatment_vars = (
            [treatment_var] if isinstance(treatment_var, str) else list(treatment_var)
        )
        self.discrete_covars = list(discrete_covars)

    def prepare_data(self):
        pass

    def collect_data(self, data: pd.DataFrame | None = None):
        """Return the leave-one-out X'X and X'y contributions of each stratum."""
        df = self.df_compressed if data is None else data
        n = df["n_g"].to_numpy(dtype=float)
        # A leave-one-out residual is n/(n - 1) times the within-group deviation.
        scale = n / (n - 1) ** 2
        names = self.treatment_vars
        sums = df[[f"sum_{x}" for x in names]].to_numpy(dtype=float)
        sum_y = df["sum_y"].to_numpy(dtype=float)
        xtx = np.empty((len(df), len(names), len(names)))
        xty = np.empty_like(sums)
        for i, x in enumerate(names):
            xy = df[f"sum_{self.outcome_var}_{x}"].to_numpy(dtype=float)
            xty[:, i] = scale * (n * xy - sums[:, i] * sum_y)
            for j in range(i, len(names)):
                xx = df[f"sum_{x}_{names[j]}"].to_numpy(dtype=float)
                xtx[:, i, j] = scale * (n * xx - sums[:, i] * sums[:, j])
                xtx[:, j, i] = xtx[:, i, j]
        return xtx, xty

    def estimate(self):
        xtx, xty = self.collect_data()
        return _solve(xtx.sum(axis=0), xty.sum(axis=0))

    def bootstrap(self):
        """Resample strata by their multiplicities, keeping their moments fixed."""
        if self.n_bootstraps < 2:
            raise ValueError("Bootstrapping requires at least two draws")
        # GROUP BY has no guaranteed order. Associate each RNG position with
        # the same stratum regardless of the backend's scan order.
        ordered = self.df_compressed.sort_values(self.discrete_covars)
        xtx, xty = self.collect_data(ordered)
        groups = len(xtx)
        estimates = np.empty((self.n_bootstraps, len(self.treatment_vars)))
        for b in tqdm(range(self.n_bootstraps), desc="Bootstrapping"):
            sampled = self.rng.choice(groups, size=groups, replace=True)
            weights = np.bincount(sampled, minlength=groups)
            estimates[b] = _solve(
                np.einsum("g,gij->ij", weights, xtx),
                np.einsum("g,gi->i", weights, xty),
            )
        self.vcov = np.atleast_2d(np.cov(estimates.T))
        return self.vcov

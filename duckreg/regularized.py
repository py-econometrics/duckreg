import numpy as np
import pandas as pd

from .duckreg import (
    DuckReg,
    _add_outcome_means,
    ridge_closed_form,
    ridge_closed_form_batch,
)


class DuckRidge(DuckReg):
    def __init__(
        self,
        db_name: str,
        table_name: str,
        formula: str,
        lambda_grid=None,
        cv_folds: int = 5,
        seed: int = 42,
        n_bootstraps: int = 0,  # Disable by default - ridge SEs are complex
        rowid_col: str = "rowid",
        fitter: str = "ridge",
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
        self.lambda_grid = (
            np.logspace(-4, 2, 50)
            if lambda_grid is None
            else np.asarray(lambda_grid, dtype=float)
        )
        self.cv_folds = cv_folds
        self.rowid_col = rowid_col
        self.best_lambda = None
        self.cv_scores = None
        self.lambda_path_coefs = None
        self._parse_formula()

    def _parse_formula(self):
        lhs, rhs = self.formula.split("~")
        if "|" in rhs:
            raise NotImplementedError("Fixed effects not yet supported in DuckRidge")
        self.outcome_vars = [name.strip() for name in lhs.split("+") if name.strip()]
        if len(self.outcome_vars) != 1:
            raise ValueError("DuckRidge requires exactly one outcome variable")
        self.covars = [name.strip() for name in rhs.split("+") if name.strip()]
        if not self.covars:
            raise ValueError("DuckRidge requires at least one covariate")
        self.strata_cols = self.covars

    def prepare_data(self):
        """Fold assignments are computed in the compression query."""

    def compress_data(self, *, include_folds=None):
        """Group the observations by covariates and, for CV, by fold."""
        if include_folds is None:
            include_folds = self.cv_folds > 1
        groups = ", ".join(self.strata_cols)
        source = self.table_name
        outcome = self.outcome_vars[0]
        variance = ""
        if include_folds:
            source = f"""(
                SELECT {groups}, {outcome},
                       ROW_NUMBER() OVER (ORDER BY {self.rowid_col}) % {self.cv_folds} AS fold_id
                FROM {self.table_name}
            ) AS folds"""
            groups += ", fold_id"
            variance = f", VAR_POP({outcome}) AS var_{outcome}"

        self.compress_query = f"""
        SELECT {groups}, COUNT(*) AS count, SUM({outcome}) AS sum_{outcome},
               SUM(POW({outcome}, 2)) AS sum_{outcome}_sq{variance}
        FROM {source}
        GROUP BY {groups}
        """
        self.df_compressed = self.conn.execute(self.compress_query).fetchdf()
        _add_outcome_means(self.df_compressed, self.outcome_vars)

    def collect_data(self, data: pd.DataFrame, include_intercept: bool = True):
        y = data[[f"mean_{self.outcome_vars[0]}"]].to_numpy(dtype=float)
        X = data[self.covars].to_numpy(dtype=float)
        if include_intercept:
            X = np.c_[np.ones(len(data)), X]
        return y, X, data[["count"]].to_numpy()

    def estimate(self, lam: float = 0.1):
        """Estimate ridge regression for single lambda"""
        y, X, n = self.collect_data(self.df_compressed)
        betahat = ridge_closed_form(X, y, n, lam)
        return betahat.flatten()

    def fit_lambda_path(self):
        """Fit ridge regression across the penalty grid."""
        y, X, n = self.collect_data(self.df_compressed)
        self.lambda_path_coefs = ridge_closed_form_batch(X, y, n, self.lambda_grid)
        return self.lambda_path_coefs

    def cross_validate(self):
        """Choose the penalty that minimizes the average held-out fold MSE."""
        if self.cv_folds <= 1:
            raise ValueError("cv_folds must be > 1 for cross-validation")
        data = self.df_compressed
        if data["fold_id"].nunique() != self.cv_folds:
            raise ValueError(
                "Every cross-validation fold needs at least one observation"
            )

        cv_errors = np.empty((len(self.lambda_grid), self.cv_folds))
        for fold in range(self.cv_folds):
            held_out = data["fold_id"] == fold
            y, X, n = self.collect_data(data.loc[~held_out])
            path = ridge_closed_form_batch(X, y, n, self.lambda_grid)

            test = data.loc[held_out]
            y_test, X_test, n_test = self.collect_data(test)
            weights = n_test[:, 0] / n_test.sum()
            # Each row in a cell has the same prediction. Its mean squared
            # error is the within-cell variance plus the squared error of the mean.
            within = weights @ test[f"var_{self.outcome_vars[0]}"].to_numpy()
            for i, beta in enumerate(path):
                residual = y_test[:, 0] - X_test @ beta
                cv_errors[i, fold] = within + weights @ residual**2

        self.cv_scores = cv_errors.mean(axis=1)
        self.best_lambda = self.lambda_grid[np.argmin(self.cv_scores)]
        return self.best_lambda, self.cv_scores

    def fit(self, lambda_selection="cv"):
        try:
            if lambda_selection not in {"cv", "path", "single"}:
                raise ValueError("lambda_selection must be 'cv', 'path', or 'single'")
            if self.lambda_grid.ndim != 1 or not self.lambda_grid.size:
                raise ValueError("lambda_grid must be a nonempty vector")
            self.best_lambda = self.cv_scores = self.lambda_path_coefs = None
            use_cv = lambda_selection == "cv" and self.cv_folds > 1
            self.prepare_data()
            self.compress_data(include_folds=use_cv)
            if use_cv:
                self.cross_validate()
                self.point_estimate = self.estimate(self.best_lambda)
            elif lambda_selection == "path":
                self.fit_lambda_path()
                self.point_estimate = self.lambda_path_coefs[len(self.lambda_grid) // 2]
            else:
                self.point_estimate = self.estimate(self.lambda_grid[0])
        finally:
            self._close_connection()

    def bootstrap(self):
        """Bootstrap for ridge - placeholder (complex due to bias correction)"""
        raise NotImplementedError(
            "Bootstrap SEs not yet implemented for ridge regression"
        )

    def summary(self) -> dict:
        """Summary of ridge regression results"""
        result = {"point_estimate": self.point_estimate}

        if self.best_lambda is not None:
            result["best_lambda"] = self.best_lambda

        if self.cv_scores is not None:
            result["cv_scores"] = self.cv_scores
            result["lambda_grid"] = self.lambda_grid

        if self.lambda_path_coefs is not None:
            result["lambda_path_coefs"] = self.lambda_path_coefs
            result["lambda_grid"] = self.lambda_grid

        return result

    def plot_cv_curve(self):
        """Plot cross-validation curve (requires matplotlib)"""
        if self.cv_scores is None:
            raise ValueError("Must run cross-validation first")

        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 6))
            plt.semilogx(self.lambda_grid, self.cv_scores, "bo-")
            plt.axvline(
                self.best_lambda,
                color="red",
                linestyle="--",
                label=f"Best λ = {self.best_lambda:.4f}",
            )
            plt.xlabel("Regularization parameter (λ)")
            plt.ylabel("Cross-validation error")
            plt.title("Ridge Regression Cross-Validation")
            plt.legend()
            plt.grid(True)
            plt.show()
        except ImportError:
            print("matplotlib not available - cannot plot CV curve")

    def plot_coefficient_path(self):
        """Plot coefficient paths across lambda values"""
        if self.lambda_path_coefs is None:
            raise ValueError("Must fit lambda path first")

        try:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(10, 6))
            for i in range(self.lambda_path_coefs.shape[1]):
                plt.semilogx(
                    self.lambda_grid, self.lambda_path_coefs[:, i], label=f"β_{i}"
                )

            if self.best_lambda is not None:
                plt.axvline(
                    self.best_lambda,
                    color="red",
                    linestyle="--",
                    label=f"Best λ = {self.best_lambda:.4f}",
                )

            plt.xlabel("Regularization parameter (λ)")
            plt.ylabel("Coefficient value")
            plt.title("Ridge Regression Coefficient Paths")
            plt.legend()
            plt.grid(True)
            plt.show()
        except ImportError:
            print("matplotlib not available - cannot plot coefficient paths")

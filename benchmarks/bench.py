"""Compare the same OLS model and HC1 standard errors on compressed and raw data."""

from argparse import ArgumentParser
from statistics import median
from timeit import repeat

import ibis
import numpy as np
import pandas as pd
import pyfixest as pf

from duckreg import DuckRegression


def compare(rows):
    rng = np.random.default_rng(12345)
    d = rng.integers(2, size=rows)
    f1, f2 = rng.integers(20, size=(2, rows))
    y = d + f1 + 2 * f2 + rng.normal(size=rows)
    data = pd.DataFrame({"Y": y, "D": d, "f1": f1, "f2": f2})
    formula = "Y ~ D + f1 + f2"
    db = ibis.duckdb.connect()

    def compressed():
        model = DuckRegression(
            None, "data", formula, None, seed=42, n_bootstraps=0, connection=db
        )
        model.fit()
        model.fit_vcov()
        result = model.summary()
        return np.column_stack([result["point_estimate"], result["standard_error"]])

    def uncompressed():
        model = pf.feols(formula, data, vcov="hetero")
        return np.column_stack([model.coef(), model.se()])

    try:
        db.create_table("data", data)
        # Warm up both methods and check all coefficients and standard errors.
        np.testing.assert_allclose(compressed(), uncompressed(), rtol=1e-6, atol=1e-9)
        print(f"OLS with HC1, {rows:,} rows, median of five fits after warmup")
        for name, fit in [("duckreg", compressed), ("pyfixest", uncompressed)]:
            trials = repeat(fit, repeat=5, number=1)
            print(f"{name:<10} {1e3 * median(trials):8.2f} ms")
    finally:
        db.disconnect()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    compare(parser.parse_args().rows)

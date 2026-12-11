"""Time three isolated operations on deterministic, synthetic inputs."""

from contextlib import redirect_stderr
from io import StringIO
from statistics import median
from timeit import repeat

import numpy as np
import pandas as pd

from duckreg import DuckDML, ridge_closed_form_batch
from duckreg.bitmap_utils import LongPanelBitPacker, make_one_shot_binary_adoption_panel


def measure(label, operation):
    operation()  # Warm up imports, allocators and the numerical libraries.
    trials = repeat(operation, number=1, repeat=5)
    print(f"{label:<32} {1e3 * median(trials):8.2f} ms")


def benchmark_dml():
    rng = np.random.default_rng(67)
    x, z, error = rng.normal(size=(3, 10_000))
    data = pd.DataFrame(
        {"g": np.arange(len(x)) % 1000, "x": x, "z": z, "y": x + 2 * z + error}
    )
    model = DuckDML(
        ":memory:", "data", "y", ["x", "z"], ["g"], seed=12, n_bootstraps=100
    )
    try:
        model.backend.create_table("data", data)
        model.compress_data()
    finally:
        model.conn.close()
    # Draw the same groups even if the database returns them in a different order.
    model.df_compressed = model.df_compressed.sort_values("g").reset_index(drop=True)

    def bootstrap():
        model.rng = np.random.default_rng(12)
        model.bootstrap()

    with redirect_stderr(StringIO()):  # Hide the progress bar during the repeats.
        measure("DML bootstrap, 100 draws", bootstrap)


def main():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(8000, 12))
    y = rng.normal(size=(8000, 1))
    n = rng.integers(1, 8, size=(8000, 1))
    grid = np.logspace(-4, 2, 50)
    panel = make_one_shot_binary_adoption_panel(
        num_units=5000, num_periods=30, num_treated=2500
    )

    print("Median of five runs after warmup")
    measure("Ridge path, 50 penalties", lambda: ridge_closed_form_batch(X, y, n, grid))
    measure("Pack panel, 5000 x 30", lambda: LongPanelBitPacker().fit_transform(panel))
    benchmark_dml()


if __name__ == "__main__":
    main()

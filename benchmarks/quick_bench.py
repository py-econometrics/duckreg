"""Profile the stages of an OLS fit on an existing DuckDB data table."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import ibis

from duckreg import DuckRegression


def quick_benchmark(database):
    db = ibis.duckdb.connect(database, read_only=True)
    try:
        model = DuckRegression(
            None,
            "data",
            "Y ~ D + f1 + f2",
            None,
            seed=42,
            n_bootstraps=0,
            connection=db,
        )
        for stage in (model.prepare_data, model.compress_data, model.estimate):
            start = perf_counter()
            stage()
            print(f"{stage.__name__:<15} {perf_counter() - start:.4f} s")
        print(
            f"Compressed {model.df_compressed['count'].sum():,} rows "
            f"to {len(model.df_compressed):,} cells"
        )
        print(model.agg_query)
    finally:
        db.disconnect()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "database", nargs="?", type=Path, default=Path("large_dataset.db")
    )
    quick_benchmark(parser.parse_args().database)

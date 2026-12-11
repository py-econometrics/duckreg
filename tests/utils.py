import duckdb
import numpy as np
import pandas as pd


# Generate sample data
def generate_sample_data(N=10_000_000, seed=42):
    rng = np.random.default_rng(seed)
    D = rng.choice([0, 1], size=(N, 1))
    X = rng.choice(range(20), (N, 2), True)
    Y = D + X @ np.array([1, 2]).reshape(2, 1) + rng.normal(size=(N, 1))
    Y2 = -1 * D + X @ np.array([1, 2]).reshape(2, 1) + rng.normal(size=(N, 1))
    df = pd.DataFrame(
        np.concatenate([Y, Y2, D, X], axis=1), columns=["Y", "Y2", "D", "f1", "f2"]
    )
    return df


def create_duckdb_database(df, db_name):
    """Create a fresh database in the test's temporary directory."""
    with duckdb.connect(str(db_name)) as con:
        con.register("sample_data", df)
        con.execute("CREATE TABLE data AS SELECT * FROM sample_data")
    return str(db_name)

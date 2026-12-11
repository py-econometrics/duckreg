"""Pairs bootstrap shared by the SQL and Ibis linear estimators."""

from contextlib import nullcontext

import ibis
import numpy as np
from tqdm import tqdm

from .duckreg import wls

# Approximate joined rows per batch. A single draw can exceed this budget.
_BATCH_ROWS = 100_000


def _column(table, name):
    """Respect DuckDB's case-insensitive SQL names when building Ibis expressions."""
    if name not in table.columns:
        matches = [key for key in table.columns if key.casefold() == name.casefold()]
        if len(matches) == 1:
            name = matches[0]
    return table[name]


def _sampling_frame(model, table, xs, ys, unit, time):
    """Assign stable, dense sampling positions without copying IDs into Python."""
    columns = {
        key: _column(table, name).cast("float64") for key, name in (xs | ys).items()
    }
    cluster = model.cluster_col or unit
    if not cluster:
        # Keep all observations, including ties and repeated outcomes within X.
        # Views need no physical rowid. Equal rows are interchangeable in a draw.
        order = list(columns.values())
        if model.rowid_col != "rowid" or any(
            c.casefold() == "rowid" for c in table.columns
        ):
            order.insert(0, _column(table, model.rowid_col))
        return table.select(
            **columns, freq=ibis.literal(1), pos=ibis.row_number().over(order_by=order)
        )

    if unit is not None:
        columns["unit_id"] = _column(table, unit)
        if time is not None:
            columns["period"] = _column(table, time)
    rows = table.select(**columns, cluster_id=_column(table, cluster))
    if unit is None:
        # The design stays fixed for OLS and event studies. Reduce it once per
        # cluster, so repeated draws never need the original outcome rows.
        rows = rows.group_by("cluster_id", *xs).aggregate(
            freq=rows.count(), **{y: rows[y].sum() for y in ys}
        )
    else:
        rows = rows.mutate(freq=ibis.literal(1))
    return rows.mutate(pos=ibis.dense_rank().over(order_by=rows.cluster_id))


def _resample(rng, groups, draws):
    """A sparse table of multiplicities for independent samples of size groups."""
    counts = np.empty((draws, groups), dtype=np.int64)
    for row in counts:
        sample = rng.choice(groups, size=groups, replace=True)
        row[:] = np.bincount(sample, minlength=groups)
    draw, pos = np.nonzero(counts)
    return ibis.memtable({"draw": draw, "pos": pos, "mult": counts[draw, pos]})


def _panel_design(rows, xs, has_time, demean):
    """Recompute the design using the observations present in each draw."""

    def mean(x, *keys):
        window = ibis.window(group_by=[rows.draw, *keys])
        total = (rows[x] * rows.mult).sum().over(window)
        return total / rows.mult.sum().over(window)

    units = {f"unit_{x}": mean(x, rows.unit_id) for x in xs}
    periods = {f"time_{x}": mean(x, rows.period) for x in xs} if has_time else {}
    if demean:
        (x,) = xs
        residual = rows[x] - units[f"unit_{x}"] - periods[f"time_{x}"] + mean(x)
        return rows.mutate(residual=residual), ["residual"]
    return rows.mutate(**units, **periods), [*xs, *units, *periods]


def _coefficient_draws(
    model,
    table,
    covariates,
    outcomes,
    *,
    unit=None,
    time=None,
    demean=False,
    intercept=True,
):
    """Join draw weights in the backend and return one coefficient vector per draw."""
    if model.n_bootstraps < 2:
        raise ValueError("Bootstrapping requires at least two draws")
    xs = {f"x{i}": name for i, name in enumerate(covariates)}
    ys = {f"y{i}": name for i, name in enumerate(outcomes)}
    frame = _sampling_frame(model, table, xs, ys, unit, time)
    # DuckDB can spill a temporary table to disk. Other backends may be read-only.
    local = model.conn.backend_name == "duckdb"
    with frame.cache() if local else nullcontext(frame) as source:
        stats = source.aggregate(n=source.count(), groups=source.pos.max() + 1)
        size, groups = model.backend.execute(stats).iloc[0]
        if not size:
            raise ValueError("Cannot bootstrap an empty sample")
        batch = max(1, _BATCH_ROWS // int(size))
        results = []
        for start in tqdm(
            range(0, model.n_bootstraps, batch), disable=batch >= model.n_bootstraps
        ):
            count = min(batch, model.n_bootstraps - start)
            weights = _resample(model.rng, int(groups), count)
            rows = source.inner_join(weights, "pos")
            design = list(xs)
            if unit is not None:
                rows, design = _panel_design(rows, xs, time is not None, demean)
            cells = rows.group_by("draw", *design).aggregate(
                n=(rows.freq * rows.mult).sum(),
                **{y: (rows[y] * rows.mult).sum() for y in ys},
            )
            if start == 0 and local:
                model.bootstrap_query = str(model.backend.compile(cells))
            try:
                data = model.backend.execute(cells, limit=None)
            finally:
                # Ibis leaves each batch registered on these in-process backends.
                if local:
                    model.backend.con.unregister(weights.get_name())
                elif model.conn.backend_name == "datafusion":
                    model.backend.drop_table(weights.get_name(), force=True)
            for _, draw in data.groupby("draw", sort=True):
                n = draw["n"].to_numpy(dtype=float)
                X = draw[design].to_numpy(dtype=float)
                if intercept:
                    X = np.column_stack([np.ones(len(n)), X])
                y = draw[list(ys)].to_numpy(dtype=float) / n[:, None]
                results.append(wls(X, y, n).ravel())
    return np.asarray(results)


def _ols_bootstrap(model):
    draws = _coefficient_draws(
        model, model.conn.table(model.table_name), model.covars, model.outcome_vars
    )
    return np.atleast_2d(np.cov(draws.T))


def _panel_bootstrap(model, covariates, *, demean=False):
    draws = _coefficient_draws(
        model,
        model.conn.table(model.table_name),
        covariates,
        [model.outcome_var],
        unit=model.unit_col,
        time=model.time_col,
        demean=demean,
    )
    return np.atleast_2d(np.cov(draws.T))


def _event_bootstrap(model, table):
    draws = _coefficient_draws(
        model, table, model.rhs_cols, [model.outcome_var], intercept=False
    )
    positions = {name: i for i, name in enumerate(model.rhs_cols)}
    result = {}
    for cohort in model.cohorts:
        estimates = np.zeros((len(draws), int(model.num_periods) + 1))
        for t in range(estimates.shape[1]):
            if t != model._reference_period(cohort):
                estimates[:, t] = draws[:, positions[f"treatment_time_{cohort}_{t}"]]
        result[str(cohort)] = np.atleast_2d(np.cov(estimates.T))
    return result

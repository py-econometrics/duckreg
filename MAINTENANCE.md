# duckreg maintenance queue

Start with missing observations and unbalanced panels. The SQL and Ibis interfaces can
agree on the same wrong answer. Check both against a fit on the original observations.

## 1. Estimates and standard errors

- [ ] **Use one estimation sample throughout a fit.**
  In both linear estimators, `COUNT(*)` counts missing outcomes and `SUM(y)` skips them. With
  `x = [0, 0, 1, 1]` and `y = [2, NULL, 4, 4]`, both return a slope of 3. Complete cases give
  2. Filter jointly on the required columns before computing counts, moments, folds or draws.
  Report how many rows were dropped and test missing regressors, multiple outcomes and
  all-missing groups.
- [ ] **Guard unbalanced panels.**
  In the example below, both double-demeaning implementations give a treatment coefficient of
  2.17647. OLS with unit and time indicators gives 2. Check for duplicates and gaps before
  using the one-pass formula. Reject unsupported panels or iterate the projections to
  convergence. Compare with a dummy-variable fit on the same rows.

  | Unit | Periods | Treatment | Outcome |
  | --- | --- | --- | --- |
  | 10 | 1, 2 | 0, 1 | 1, 4 |
  | 20 | 0, 1, 2 | 0, 1, 1 | 2, 3, 5 |
  | 40 | 0, 1, 2 | 0, 0, 0 | 3, 4, 3 |

- [ ] **Make inference options explicit.**
  [#25](https://github.com/py-econometrics/duckreg/issues/25) is a good place to specify
  supported covariance estimators by model. Multi-outcome OLS currently fails in `fit_vcov`
  after flattening the coefficients. Reject that request early until cross-outcome moments are
  available. Reject ignored bootstrap requests on `DuckRidge`.

## 2. Memory and runtime

- [ ] **Remove the dense diagonal matrices from linear HC1.**
  Review [PR #38](https://github.com/py-econometrics/duckreg/pull/38) first. At 10,000 cells
  each float64 diagonal costs 800 MB. Scale rows with `X.T @ (weights[:, None] * X)`. Check
  both square and rectangular designs against row-level HC1 and record peak memory.
- [ ] **Bound the event-study design by observed periods.**
  Both long-panel estimators generate columns from zero through `max(time)`. Three years
  ending in 2025 create 2,026 time columns. Map observed periods to indices, preserve the
  original labels and test the omitted period at event time −1. Cover never-treated panels and
  treatment reversals, especially where [bitmap interactions](duckreg/bitmap_utils.py) assume
  absorbing adoption.
- [ ] **Measure peak memory after bitmap packing.**
  `BitmapPanel` retains dense outcomes and treatments alongside both bitmap orientations.
  [Bitmap event studies](duckreg/bitpacking.py) also rebuild the same design for each draw.
  Cache the design, then measure whether point estimates can dispense with the dense arrays.
  Check a partial 64-bit word and a bootstrap draw that omits a cohort.

## 3. Interfaces and maintenance

- [ ] **Share formula and identifier validation.**
  Reject empty terms and reserve collision-free internal names for counts and moments.
  Exercise `count`, `sum_y`, `y + y_sq`, mixed case and quoted columns on both interfaces.
  Document the unique ordering key required for [ridge CV](duckreg/regularized.py) on a view
  and the current penalty on the intercept.
- [ ] **Report GLM convergence and validate class labels.**
  IRLS returns its last iterate when the iteration budget runs out. Expose iteration count and
  convergence status. Test separation, a deliberately short run, an absent multinomial
  baseline and omitted labels.
- [ ] **Refresh the API examples and dependency checks.**
  The generated documentation still includes a removed `demean` module. Regenerate it from the
  public exports and show which models support analytic and bootstrap inference. Revisit the
  [Ibis compatibility bounds](https://github.com/py-econometrics/duckreg/pull/34) when a fresh
  wheel can create a table and fit a model without them.

## Bootstrap checks

The [bootstrap tests](tests/test_bootstrap.py) replay the same observations and clusters in
ordinary least squares, Mundlak and double demeaning. The [DML tests](tests/test_dml.py)
replay the sampled strata. These cover the ordering problem in
[PR #37](https://github.com/py-econometrics/duckreg/pull/37) and the sampling errors in
[#24](https://github.com/py-econometrics/duckreg/issues/24) and
[#36](https://github.com/py-econometrics/duckreg/issues/36).

In the [time-shock example](https://github.com/py-econometrics/duckreg/issues/35), adding
a common period effect previously raised the treatment standard error from about 0.08 to
0.19. With the means recomputed for each draw, both panel estimators give 0.08116 with
and without the shock, using 400 draws and seed 1.

## Local benchmark reference

[The benchmark](benchmarks/perf_summary.py) times each operation five times after warmup.
These are median times on the same Linux machine with Python 3.12 and one BLAS thread. The
timings exclude data generation and DML compression.

| Operation | 0.4.2 | Cleanup branch |
| --- | ---: | ---: |
| Ridge path, 8,000 cells, 12 columns, 50 penalties | 32.27 ms | 1.01 ms |
| Pack 5,000 units over 30 periods | 121.02 ms | 13.63 ms |
| DML, 1,000 strata, two treatments, 100 draws | 36.70 ms | 3.88 ms |

Run from the repository root. The second command checks the OLS coefficients and HC1 standard
errors against pyfixest before timing either fit.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --no-dev --extra test python -m benchmarks.perf_summary
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked --no-dev --extra test python -m benchmarks.bench
```

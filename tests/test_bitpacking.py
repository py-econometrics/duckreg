import ibis
import numpy as np
import pandas as pd

import duckreg
from duckreg.bitpacking import (
    BitmapMundlak,
    BitmapMundlakEventStudy,
)
from duckreg.bitmap_utils import (
    LongPanelBitPacker,
    bitmap_translation_table,
    make_one_shot_binary_adoption_panel,
    make_staggered_binary_adoption_panel,
)
from duckreg.dbreg import DBMundlak, DBMundlakEventStudy


def _make_con(tmp_path, data, table="data"):
    con = ibis.duckdb.connect(tmp_path / "bitpacking.db")
    con.create_table(table, data, overwrite=True)
    return con


def test_bitpacking_exports():
    assert duckreg.BitmapMundlak is BitmapMundlak
    assert duckreg.BitmapMundlakEventStudy is BitmapMundlakEventStudy


def test_long_panel_bitpacker_supports_low_cardinality_outcomes():
    data = pd.DataFrame(
        {
            "unit_id": np.repeat(np.arange(4), 5),
            "time_id": np.tile(np.arange(5), 4),
            "Y_it": [
                0,
                1,
                2,
                3,
                0,
                1,
                1,
                0,
                2,
                3,
                2,
                0,
                3,
                1,
                0,
                3,
                2,
                1,
                0,
                2,
            ],
            "W_it": [
                0,
                0,
                1,
                1,
                1,
                0,
                1,
                1,
                1,
                1,
                0,
                0,
                0,
                1,
                1,
                0,
                0,
                0,
                0,
                0,
            ],
        }
    )
    panel = LongPanelBitPacker(max_outcome_cardinality=4).fit_transform(data)

    np.testing.assert_array_equal(panel.outcome_values, np.array([0, 1, 2, 3]))
    assert set(panel.unit_outcome_bits["outcome_value"]) == {1.0, 2.0, 3.0}

    table = bitmap_translation_table(panel)
    assert "Y_values" in table.columns
    assert table.loc[0, "Y_values"] == "01230"


def test_bitmap_mundlak_matches_dbmundlak_for_binary_outcome(tmp_path):
    data = make_one_shot_binary_adoption_panel(
        num_units=120,
        num_treated=60,
        num_periods=12,
        treatment_start=5,
        seed=123,
    )
    bitmap = BitmapMundlak.from_long(data).fit()

    con = _make_con(tmp_path, data)
    db = DBMundlak(
        db_name=None,
        connection=con,
        table_name="data",
        outcome_var="Y_it",
        covariates=["W_it"],
        unit_col="unit_id",
        time_col="time_id",
        cluster_col="unit_id",
        seed=42,
        n_bootstraps=0,
    )
    db.fit()

    np.testing.assert_allclose(
        bitmap.point_estimate.to_numpy(),
        db.point_estimate.reshape(-1),
        rtol=1e-10,
        atol=1e-10,
    )


def test_bitmap_mundlak_matches_dbmundlak_for_low_cardinality_outcome(tmp_path):
    rng = np.random.default_rng(456)
    n_units = 90
    n_times = 8
    unit = np.repeat(np.arange(n_units), n_times)
    time = np.tile(np.arange(n_times), n_units)
    treatment = ((unit % 3 == 0) & (time >= 3)).astype(int)
    y = rng.integers(0, 4, size=len(unit))
    data = pd.DataFrame(
        {
            "unit_id": unit,
            "time_id": time,
            "Y_it": y,
            "W_it": treatment,
        }
    )
    panel = LongPanelBitPacker(max_outcome_cardinality=4).fit_transform(data)
    bitmap = BitmapMundlak(panel).fit()

    con = _make_con(tmp_path, data)
    db = DBMundlak(
        db_name=None,
        connection=con,
        table_name="data",
        outcome_var="Y_it",
        covariates=["W_it"],
        unit_col="unit_id",
        time_col="time_id",
        cluster_col="unit_id",
        seed=42,
        n_bootstraps=0,
    )
    db.fit()

    np.testing.assert_allclose(
        bitmap.point_estimate.to_numpy(),
        db.point_estimate.reshape(-1),
        rtol=1e-10,
        atol=1e-10,
    )


def test_bitmap_mundlak_unit_cluster_bootstrap_summary():
    data = make_one_shot_binary_adoption_panel(
        num_units=120,
        num_treated=60,
        num_periods=12,
        treatment_start=5,
        seed=321,
    )
    bitmap = BitmapMundlak.from_long(
        data,
        seed=1234,
        n_bootstraps=10,
    ).fit()
    summary = bitmap.summary()

    assert list(summary["standard_error"].index) == list(bitmap.point_estimate.index)
    assert np.isfinite(summary["standard_error"]).all()
    assert (summary["standard_error"] >= 0).all()


def test_bitmap_event_study_matches_dbmundlak_event_study(tmp_path):
    data = make_staggered_binary_adoption_panel(
        num_units=120,
        num_periods=12,
        treatment_start_cohorts=(4, 7),
        num_treated=(35, 45),
        seed=789,
    )
    bitmap = BitmapMundlakEventStudy.from_long(
        data,
        pre_treat_interactions=True,
    ).fit()

    con = _make_con(tmp_path, data)
    db = DBMundlakEventStudy(
        db_name=None,
        connection=con,
        table_name="data",
        outcome_var="Y_it",
        treatment_col="W_it",
        unit_col="unit_id",
        time_col="time_id",
        cluster_col="unit_id",
        seed=42,
        pre_treat_interactions=True,
        n_bootstraps=0,
    )
    db.fit()

    assert bitmap.point_estimate.keys() == db.point_estimate.keys()
    for cohort in bitmap.point_estimate:
        np.testing.assert_allclose(
            bitmap.point_estimate[cohort]["est"].to_numpy(),
            db.point_estimate[cohort]["est"].to_numpy(),
            rtol=1e-10,
            atol=1e-10,
        )


def test_bitmap_event_study_unit_cluster_bootstrap_summary():
    data = make_staggered_binary_adoption_panel(
        num_units=160,
        num_periods=12,
        treatment_start_cohorts=(4, 7),
        num_treated=(50, 60),
        seed=987,
    )
    bitmap = BitmapMundlakEventStudy.from_long(
        data,
        pre_treat_interactions=True,
        seed=1234,
        n_bootstraps=10,
    ).fit()
    summary = bitmap.summary()

    assert set(summary) == set(bitmap.point_estimate)
    for cohort, table in summary.items():
        assert list(table.columns) == ["point_estimate", "se"]
        assert list(table.index) == list(bitmap.point_estimate[cohort].index)
        assert np.isfinite(table["se"]).all()
        assert (table["se"] >= 0).all()


def test_packed_words_match_both_panel_orientations():
    # Exercise the high bit, full words, partial words and nonbinary outcomes.
    rng = np.random.default_rng(123)
    y = rng.choice([-1.5, 0.0, 2.0], size=(65, 128))
    w = rng.integers(0, 2, size=y.shape)
    w[63, 63] = w[64, 127] = 1
    w[0] = 0
    units, times = np.indices(y.shape)
    data = pd.DataFrame(
        {
            "unit_id": units.ravel(),
            "time_id": times.ravel(),
            "Y_it": y.ravel(),
            "W_it": w.ravel(),
        }
    )
    panel = LongPanelBitPacker().fit_transform(data.sample(frac=1, random_state=1))

    def word(values):
        return sum(int(bit) << j for j, bit in enumerate(values))

    for treatment, outcomes, W, Y in [
        (panel.unit_bits, panel.unit_outcome_bits, w, y),
        (panel.time_bits, panel.time_outcome_bits, w.T, y.T),
    ]:
        assert treatment["w_bits"].dtype == outcomes["y_bits"].dtype == np.uint64
        assert len(treatment) == len(W) * ((W.shape[1] + 63) // 64)
        planes = {(i, k, v): bits for i, k, v, bits in outcomes.itertuples(index=False)}
        for i, k, bits, valid in treatment.itertuples(index=False):
            segment = slice(k * 64, (k + 1) * 64)
            assert bits == word(W[i, segment])
            assert valid == (1 << len(W[i, segment])) - 1
            for v in (-1.5, 2.0):
                assert planes.get((i, k, v), 0) == word(Y[i, segment] == v)
    for cohort, k, mask in panel.cohort_masks.itertuples(index=False):
        assert mask == word(panel.cohorts[k * 64 : (k + 1) * 64] == cohort)


def test_zero_outcome_planes_and_point_estimate_without_bootstrap_caches():
    data = make_one_shot_binary_adoption_panel(
        num_units=65, num_treated=25, num_periods=17
    )
    data["Y_it"] = 0
    panel = LongPanelBitPacker().fit_transform(data)
    for frame in (panel.unit_outcome_bits, panel.time_outcome_bits):
        assert frame.empty and frame["y_bits"].dtype == np.uint64
    model = BitmapMundlak(panel).fit()
    np.testing.assert_allclose(model.point_estimate, 0)
    assert not hasattr(model, "_unit_w")
    event = BitmapMundlakEventStudy(panel).fit()
    assert not hasattr(event, "_unit_cohort_codes")
    for coefs in event.point_estimate.values():
        np.testing.assert_allclose(coefs["est"], 0)

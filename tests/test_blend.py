import numpy as np
import pandas as pd

from f1pred.model import ModelSpec, empirical_rates, pool

KEYS = np.array(["r1"] * 4 + ["r2"] * 4)
MODEL = pd.DataFrame({"p_win": [0.7, 0.2, 0.05, 0.05, 0.25, 0.25, 0.25, 0.25],
                      "p_podium": [0.9, 0.8, 0.7, 0.6, 0.75, 0.75, 0.75, 0.75]})
BASE = pd.DataFrame({"p_win": [0.1, 0.6, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1],
                     "p_podium": [0.5, 0.9, 0.9, 0.7, 0.9, 0.8, 0.7, 0.6]})


def test_pool_sums_per_race_and_weight_ends_are_the_inputs():
    for w in (0.0, 0.3, 1.0):
        out = pool(MODEL, BASE, w, KEYS)
        sums = out.groupby(KEYS).sum()
        assert np.allclose(sums["p_win"], 1.0)
        assert np.allclose(sums["p_podium"], 3.0, atol=1e-3)
    assert np.allclose(pool(MODEL, BASE, 0.0, KEYS)["p_win"], MODEL["p_win"])
    assert np.allclose(pool(MODEL, BASE, 1.0, KEYS)["p_win"], BASE["p_win"])


def test_pool_moves_toward_the_baseline():
    mid = pool(MODEL, BASE, 0.5, KEYS)["p_win"]
    assert MODEL["p_win"][1] < mid[1] < BASE["p_win"][1]


def test_empirical_rates_are_smoothed_and_cap_the_slot():
    train = pd.DataFrame({"grid_f": [1, 1, 2, 2, 30, np.nan],
                          "win": [1, 0, 0, 0, 0, 0], "podium": [1, 1, 1, 0, 0, 0]})
    r = empirical_rates(train, "grid_f", cap=20, alpha=1.0)
    assert r["win"][1] == (1 + 1 / 6) / (2 + 1)
    assert set(r["win"].index) == {1, 2, 20}  # 30 and missing both count as slot 20


def test_spec_without_weight_ignores_the_baseline():
    spec = ModelSpec("logreg", ["x"], blend_col="grid_f", blend_weight=0.0)
    train = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "grid_f": [2, 1, 2, 1], "win": [0, 1, 0, 1],
                          "podium": [0, 1, 0, 1], "era": [0] * 4, "season": [2020] * 4})
    assert "base" not in spec.fit(train, 2020)
    spec.blend_weight = 0.5
    assert "base" in spec.fit(train, 2020)


def test_wet_boost_scales_only_the_rain_columns():
    from f1pred.model import ColumnBoost
    X = np.ones((2, 3))
    out = ColumnBoost((1,), 3.0).fit_transform(X)
    assert (out[:, 1] == 3).all() and (out[:, [0, 2]] == 1).all()
    spec = ModelSpec("logreg", ["ds_pos", "drv_wet_skill"], params={"C": 0.03, "wet_boost": 10})
    assert spec.make()[2].idx == (1,)
    assert "wet_boost" not in ModelSpec("lgbm", ["x"], params={"wet_boost": 3}).make().get_params()


def test_logreg_explanations_work_with_the_rain_boost_step():
    from f1pred.explain import contributions
    spec = ModelSpec("logreg", ["x", "drv_wet_skill"], params={"C": 0.1})
    train = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "drv_wet_skill": [0.1, 0.3, np.nan, 0.2],
                          "win": [0, 1, 0, 1], "podium": [0, 1, 0, 1], "era": [0] * 4,
                          "season": [2020] * 4})
    out = contributions(spec, spec.fit(train, 2020), train)
    assert out.shape == (4, 2) and np.allclose(out.mean(), 0)

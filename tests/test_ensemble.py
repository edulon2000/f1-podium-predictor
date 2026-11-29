import numpy as np
import pandas as pd

from f1pred.model import Ensemble, ModelSpec


def _races(seed: int, n_races: int = 12, n_drivers: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        x = rng.normal(size=n_drivers)
        order = np.argsort(-(x + rng.normal(scale=0.5, size=n_drivers)))
        pos = np.empty(n_drivers, int)
        pos[order] = np.arange(1, n_drivers + 1)
        for d in range(n_drivers):
            rows.append({"season": 2020, "round": r + 1, "race_idx": r, "driver_id": f"d{d}",
                         "x": x[d], "z": rng.normal(), "era": 0, "finish_pos": pos[d],
                         "win": int(pos[d] == 1), "podium": int(pos[d] <= 3)})
    return pd.DataFrame(rows)


DATA = _races(1)
TRAIN, TEST = DATA[DATA.race_idx < 10], DATA[DATA.race_idx >= 10].reset_index(drop=True)
A = ModelSpec("logreg", ["x"], params={"C": 1.0})
B = ModelSpec("logreg", ["x", "z"], params={"C": 0.1})


def _norm(df: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    g = [test["season"], test["round"]]
    def share(col: str) -> pd.Series:
        return df[col] / df[col].groupby(g).transform("sum")
    return pd.DataFrame({"p_win": share("p_win"), "p_podium": 3 * share("p_podium")})


def test_single_member_matches_the_member_after_normalising():
    alone = _norm(A.predict(A.fit(TRAIN, 2020), TEST), TEST)
    ens = Ensemble([A]).as_predictor()(TRAIN, TEST)
    assert np.allclose(ens["p_win"], alone["p_win"])
    assert np.allclose(ens["p_podium"], alone["p_podium"])


def test_two_members_average_and_keep_race_totals():
    pa = _norm(A.predict(A.fit(TRAIN, 2020), TEST), TEST)
    pb = _norm(B.predict(B.fit(TRAIN, 2020), TEST), TEST)
    ens = Ensemble([A, B]).as_predictor()(TRAIN, TEST)
    assert np.allclose(ens["p_win"], (pa["p_win"] + pb["p_win"]) / 2)
    sums = ens.groupby([TEST["season"], TEST["round"]]).sum()
    assert np.allclose(sums["p_win"], 1.0)
    assert np.allclose(sums["p_podium"], 3.0, atol=1e-3)


def test_features_are_the_union_and_the_first_member_explains():
    ens = Ensemble([A, B])
    assert ens.features == ["x", "z"]
    assert ens.explainer is A and ens.kind == "ensemble"


def test_config_with_an_ensemble_list_loads_every_member():
    from f1pred.predict import model_meta, spec_from_config
    cfg = {"ensemble": [
        {"kind": "logreg", "feature_set": "base", "params": {"C": 0.03}, "same_era_weight": 1.0,
         "blend": {"col": "grid_f", "weight": 0.1}},
        {"kind": "rank", "feature_set": "cond", "params": {"n_estimators": 200},
         "same_era_weight": 1.0},
    ]}
    spec = spec_from_config("t2", cfg)
    assert isinstance(spec, Ensemble) and [m.kind for m in spec.members] == ["logreg", "rank"]
    assert spec.members[0].blend_weight == 0.1 and spec.members[1].feature_set == "cond"
    meta = model_meta(spec)
    assert meta["kind"] == "ensemble" and meta["members"][0]["blend"]["col"] == "grid_f"
    single = spec_from_config("t1", {"kind": "logreg", "params": {"C": 0.03},
                                     "same_era_weight": 1.0})
    assert isinstance(single, ModelSpec) and single.feature_set == "base"

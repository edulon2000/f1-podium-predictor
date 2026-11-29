"""Models.

- "logreg" / "lgbm": one binary classifier per target (win, podium); probabilities are later
  normalised inside each race.
- "rank": a LightGBM learning-to-rank model (lambdarank) that scores drivers *against each other
  within a race*. Scores become win probabilities with a softmax whose temperature is fitted on
  the training races, and podium probabilities come from the same scores via Plackett–Luce
  sampling — so win and podium chances are always consistent with each other.

Blend: optionally, the model's probabilities are pooled with a simple, calibrated baseline —
P(win | grid slot) after qualifying, P(win | championship position) before — learned on the same
training races: p ∝ p_model^(1−w) · p_baseline^w inside each race (log-linear pooling). The
weight w is chosen on the tuning seasons (scripts/run_evaluation.py); w = 0 is the plain model.

Ensemble: an equal-weight average of several of the models above (see `Ensemble`).

Era weighting: rows from the same regulation era as the race being predicted get weight
`same_era_weight`; older eras get 1. On 2023–24 this means "2022+ rows count more", the closest
analogue to "2026 rows count more" that can actually be validated before 2026.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1pred.features import era_of

# Rain features: "wet_boost" lets the logistic regression give them more weight. Rain races are
# rare (~3 a season), so the regularisation shrinks these coefficients the most.
WET_FEATURES = {"drv_wet_skill", "team_wet_skill", "wx_rain_d1", "wx_rain_d2", "wet_prob_d1",
                "wet_prob_d2", "drv_wet_x_d1", "drv_wet_x_d2", "team_wet_x_d1", "team_wet_x_d2"}


class ColumnBoost(BaseEstimator, TransformerMixin):
    """Multiply some (already standardised) columns by k. With an L2 penalty this divides their
    penalty by k², i.e. the model may give them a larger weight if the data supports it."""

    def __init__(self, idx: tuple[int, ...] = (), k: float = 1.0):
        self.idx = idx
        self.k = k

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]  # marks it fitted (pipeline slices check this)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        if self.idx and self.k != 1.0:
            X[:, list(self.idx)] *= self.k
        return X

LGBM_DEFAULTS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     verbose=-1, n_jobs=4)
RACE = ["season", "round"]
TEMPERATURES = np.exp(np.linspace(np.log(0.1), np.log(5.0), 40))
PODIUM_DRAWS = 4000


def era_weights(train: pd.DataFrame, target_season: int, same_era_weight: float) -> np.ndarray:
    target_era = int(era_of(target_season)[0])
    return np.where(train["era"].to_numpy() == target_era, same_era_weight, 1.0)


def relevance(finish: pd.Series) -> np.ndarray:
    """Ranking label: winner 3, second 2, third 1, everyone else 0."""
    f = finish.to_numpy(dtype=float)
    return np.select([f == 1, f == 2, f == 3], [3, 2, 1], 0)


def empirical_rates(train: pd.DataFrame, col: str, cap: int = 20, alpha: float = 1.0) -> dict:
    """P(win | col = k) and P(podium | col = k) from the training rows, smoothed toward the
    overall rate by `alpha` pseudo-rows (col capped at `cap`; missing = `cap`)."""
    k = train[col].clip(upper=cap).fillna(cap).round()
    n = k.value_counts()
    base_w, base_p = float(train["win"].mean()), float(train["podium"].mean())
    rate_w = (train.groupby(k)["win"].sum() + alpha * base_w) / (n + alpha)
    rate_p = (train.groupby(k)["podium"].sum() + alpha * base_p) / (n + alpha)
    return {"col": col, "cap": cap, "win": rate_w, "podium": rate_p,
            "base_w": base_w, "base_p": base_p}


def empirical_predict(rates: dict, test: pd.DataFrame) -> pd.DataFrame:
    k = test[rates["col"]].clip(upper=rates["cap"]).fillna(rates["cap"]).round()
    return pd.DataFrame({"p_win": k.map(rates["win"]).fillna(rates["base_w"]).to_numpy(),
                         "p_podium": k.map(rates["podium"]).fillna(rates["base_p"]).to_numpy()})


def _per_race(p: np.ndarray, keys: np.ndarray, total: float) -> np.ndarray:
    p = np.clip(p, 1e-6, None)
    sums = pd.Series(p).groupby(keys).transform("sum").to_numpy()
    return np.clip(p / sums * total, None, 1 - 1e-6)


def pool(model: pd.DataFrame, base: pd.DataFrame, w: float, keys: np.ndarray) -> pd.DataFrame:
    """Log-linear pooling inside each race: p ∝ p_model^(1−w) · p_base^w (win sums to 1,
    podium to 3). Both inputs are normalised per race first."""
    out = {}
    for col, total in (("p_win", 1.0), ("p_podium", 3.0)):
        pm = _per_race(model[col].to_numpy(dtype=float), keys, total)
        pb = _per_race(base[col].to_numpy(dtype=float), keys, total)
        out[col] = _per_race(np.exp((1 - w) * np.log(pm) + w * np.log(pb)), keys, total)
    return pd.DataFrame(out)


def race_keys(df: pd.DataFrame) -> np.ndarray:
    return df[RACE].astype(str).agg("-".join, axis=1).to_numpy()


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


def fit_temperature(scores: np.ndarray, races: np.ndarray, win: np.ndarray) -> float:
    """Temperature maximising the likelihood of the actual winners on the training races."""
    best_t, best_ll = 1.0, -np.inf
    groups = [np.flatnonzero(races == r) for r in np.unique(races)]
    groups = [g for g in groups if win[g].sum() == 1]
    for t in TEMPERATURES:
        ll = sum(np.log(max(_softmax(scores[g] / t)[win[g] == 1][0], 1e-9)) for g in groups)
        if ll > best_ll:
            best_t, best_ll = float(t), ll
    return best_t


def podium_probabilities(strength: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """P(top 3) under Plackett–Luce with the given log-strengths (Gumbel-max sampling)."""
    n = len(strength)
    if n <= 3:
        return np.ones(n)
    g = rng.gumbel(size=(PODIUM_DRAWS, n)) + strength[None, :]
    top3 = np.argpartition(-g, 3, axis=1)[:, :3]
    counts = np.bincount(top3.ravel(), minlength=n)
    return counts / PODIUM_DRAWS


@dataclass
class ModelSpec:
    kind: str  # "logreg" | "lgbm" | "rank"
    features: list[str]
    same_era_weight: float = 1.0
    params: dict = field(default_factory=dict)
    feature_set: str = "base"
    blend_col: str | None = None  # "grid_f" (after qualifying) / "ds_pos" (before)
    blend_weight: float = 0.0

    def make(self):
        if self.kind == "logreg":
            # the imputer keeps the feature columns first (indicators are appended after them)
            idx = tuple(i for i, f in enumerate(self.features) if f in WET_FEATURES)
            return make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                StandardScaler(),
                ColumnBoost(idx, float(self.params.get("wet_boost", 1.0))),
                LogisticRegression(C=self.params.get("C", 0.1), max_iter=2000),
            )
        tree_params = {k: v for k, v in self.params.items() if k != "wet_boost"}
        if self.kind == "lgbm":
            return LGBMClassifier(**{**LGBM_DEFAULTS, **tree_params})
        if self.kind == "rank":
            return LGBMRanker(objective="lambdarank", **{**LGBM_DEFAULTS, **tree_params})
        raise ValueError(self.kind)

    def fit(self, train: pd.DataFrame, target_season: int) -> dict:
        fitted = self._fit_model(train, target_season)
        if self.blend_col and self.blend_weight > 0:
            fitted["base"] = empirical_rates(train, self.blend_col)
        return fitted

    def _fit_model(self, train: pd.DataFrame, target_season: int) -> dict:
        w = era_weights(train, target_season, self.same_era_weight)
        if self.kind == "rank":
            train = train.assign(_w=w).sort_values(["race_idx", "driver_id"])
            X = train[self.features].astype(float)
            groups = train.groupby("race_idx", sort=True).size().to_numpy()
            m = self.make()
            m.fit(X, relevance(train["finish_pos"]), group=groups,
                  sample_weight=train["_w"].to_numpy())
            t = fit_temperature(m.predict(X), train["race_idx"].to_numpy(), train["win"].to_numpy())
            return {"win": m, "podium": m, "temperature": t}
        X = train[self.features].astype(float)
        fitted = {}
        for y in ("win", "podium"):
            m = self.make()
            if self.kind == "logreg":
                m.fit(X, train[y].astype(int), logisticregression__sample_weight=w)
            else:
                m.fit(X, train[y].astype(int), sample_weight=w)
            fitted[y] = m
        return fitted

    def predict(self, fitted: dict, test: pd.DataFrame) -> pd.DataFrame:
        out = self._predict_model(fitted, test)
        if "base" in fitted:
            out = pool(out, empirical_predict(fitted["base"], test), self.blend_weight,
                       race_keys(test))
        return out

    def _predict_model(self, fitted: dict, test: pd.DataFrame) -> pd.DataFrame:
        X = test[self.features].astype(float)
        if self.kind == "rank":
            scores = fitted["win"].predict(X) / fitted["temperature"]
            p_win = np.zeros(len(test))
            p_pod = np.zeros(len(test))
            rng = np.random.default_rng(0)
            keys = race_keys(test)
            for k in np.unique(keys):
                idx = np.flatnonzero(keys == k)
                p_win[idx] = _softmax(scores[idx])
                p_pod[idx] = podium_probabilities(scores[idx], rng)
            return pd.DataFrame({"p_win": p_win, "p_podium": p_pod})
        return pd.DataFrame({"p_win": fitted["win"].predict_proba(X)[:, 1],
                             "p_podium": fitted["podium"].predict_proba(X)[:, 1]})

    def as_predictor(self):
        def predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
            return self.predict(self.fit(train, int(test["season"].iloc[0])), test)
        return predict


@dataclass
class Ensemble:
    """Equal-weight average of several models.

    Each member is fitted on its own; its win and podium chances are normalised inside each race
    (sum 1 and 3) and the ensemble is their plain mean. Nothing is tuned: when no single model is
    best in every era, the average is rarely the worst and often close to the best.
    The per-driver "why" comes from the first member (the average of different models has no
    common scale for feature effects).
    """

    members: list[ModelSpec]
    kind: str = "ensemble"

    @property
    def features(self) -> list[str]:
        return list(dict.fromkeys(f for m in self.members for f in m.features))

    @property
    def explainer(self) -> ModelSpec:
        return self.members[0]

    def fit(self, train: pd.DataFrame, target_season: int) -> list[dict]:
        return [m.fit(train, target_season) for m in self.members]

    def predict(self, fitted: list[dict], test: pd.DataFrame) -> pd.DataFrame:
        keys = race_keys(test)
        out = {}
        for col, total in (("p_win", 1.0), ("p_podium", 3.0)):
            parts = [_per_race(m.predict(f, test)[col].to_numpy(dtype=float), keys, total)
                     for m, f in zip(self.members, fitted, strict=True)]
            out[col] = np.mean(parts, axis=0)
        return pd.DataFrame(out)

    def as_predictor(self):
        def predict(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
            return self.predict(self.fit(train, int(test["season"].iloc[0])), test)
        return predict

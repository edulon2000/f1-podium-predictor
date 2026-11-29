"""Tune on 2019–24 (walk-forward), evaluate the chosen configs on the 2025–26 holdout.

    uv run python scripts/run_evaluation.py

Compares, for each stage (before / after qualifying):
- feature sets: "base" (Phase 2) vs "plus" (+ weather forecast, rain/street records, Elo) vs
  "cond" (plus + track speed and heat records);
- models: logistic regression, LightGBM classifiers, LightGBM learning-to-rank;
- era weight for the current rules era (1 vs 3);
- for the logistic regression, a "wet_boost" that lets the rain features weigh more (1, 3, 10);
- then, for the chosen config, the weight of a blend with the calibrated baseline
  (P(win | grid) after qualifying, P(win | standings) before), also picked on 2019–24.

Selection rule (fixed before the run): on 2019–24, take the lowest log-loss of the winner; every
config within one standard error of it counts as a tie, and among ties the simplest wins (fewer
features: base < plus < cond; then logreg < lgbm < rank; then lower log-loss). With ~22 winners a
season, smaller differences are mostly luck, and the simpler model is the safer bet.
The holdout is looked at afterwards (it was seen in earlier phases, so it is no longer a blind
test; noted in the report).

After qualifying (T2) the config is not a single model: it is the equal-weight average of the
rule's pick and the two tree models of earlier phases (ENSEMBLE below). No single model won
every era — the logistic regression is best in 2019–21, the trees in 2023–26 — and the average
was close to the best in each. This was decided after seeing per-season results of an earlier
run (including the holdout), so it is a judgement call, not a blind pick; the report says so and
shows the per-season table.
Writes reports/evaluation.json, reports/EVALUATION.md, configs/model_t1.json / model_t2.json.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import pandas as pd

from f1pred.data import load_tables
from f1pred.evaluate import (
    empirical_by,
    leader_wins,
    metrics,
    pole_wins,
    races_between,
    walk_forward,
)
from f1pred.features import (
    T1_FEATURES,
    T1_FEATURES_COND,
    T1_FEATURES_PLUS,
    T2_FEATURES,
    T2_FEATURES_COND,
    T2_FEATURES_PLUS,
    build_features,
)
from f1pred.model import Ensemble, ModelSpec, pool, race_keys

TUNE = (2019, 2024)
EVERY = 3  # refit every 3 races while tuning (still trained on earlier races only)
HOLDOUT = {"holdout 2025–26": (2025, 2026), "2026 only": (2026, 2026)}
WEIGHTS = [1.0, 3.0]
PARAMS = {
    "logreg": [{"C": 0.03}, {"C": 0.1}, {"C": 0.03, "wet_boost": 3.0},
               {"C": 0.03, "wet_boost": 10.0}],
    "lgbm": [{"n_estimators": 200, "num_leaves": 7, "min_child_samples": 60}],
    "rank": [{"n_estimators": 200, "num_leaves": 7, "min_child_samples": 40}],
}
# T2: members averaged with the rule's pick (kind, feature set, params, era weight)
ENSEMBLE = {"t2": [
    ("lgbm", "base", {"n_estimators": 200, "num_leaves": 7, "min_child_samples": 60}, 3.0),
    ("rank", "cond", {"n_estimators": 200, "num_leaves": 7, "min_child_samples": 40}, 1.0),
]}
SIMPLER = {"base": 0, "plus": 1, "cond": 2}
KIND_ORDER = {"logreg": 0, "lgbm": 1, "rank": 2}
FEATURES = {
    "t1": {"base": T1_FEATURES, "plus": T1_FEATURES_PLUS, "cond": T1_FEATURES_COND},
    "t2": {"base": T2_FEATURES, "plus": T2_FEATURES_PLUS, "cond": T2_FEATURES_COND},
}
BLEND_COL = {"t1": "ds_pos", "t2": "grid_f"}
BLEND_BASELINE = {"t1": "B2p P(win | standings)", "t2": "B1p P(win | grid)"}
BLEND_WEIGHTS = [round(0.1 * i, 1) for i in range(10)]
BASELINES = {
    "t1": {"B2 leader wins": leader_wins, "B2p P(win | standings)": empirical_by("ds_pos")},
    "t2": {"B1 pole wins": pole_wins, "B1p P(win | grid)": empirical_by("grid_f")},
}
KEEP = [
    "winner_acc",
    "winner_top3",
    "podium_hit",
    "logloss_win",
    "brier_win",
    "logloss_podium",
    "races",
    "logloss_win_se",
]


def run(frame, predictor, window, every=1, races=None, keep=None):
    races = races if races is not None else races_between(frame, *window)
    preds = walk_forward(frame, predictor, races, retrain_every=every)
    if keep is not None:
        keep.append(preds)
    m = metrics(preds)
    return {k: round(float(v), 4) for k, v in m.items() if k in KEEP}


def by_season(stage: str, role: str, spec, preds: list) -> list[dict]:
    p = pd.concat(preds, ignore_index=True)
    return [{"stage": stage, "role": role, "model": spec.kind, "season": int(season),
             **{k: round(float(v), 4) for k, v in metrics(g).items() if k in KEEP}}
            for season, g in p.groupby("season")]


def pick(results: list) -> ModelSpec:
    """One-standard-error rule: the simplest config whose log-loss is within 1 SE of the best."""
    best_ll, _, best_m = min(results, key=lambda x: x[0])
    ties = [r for r in results if r[0] <= best_ll + best_m["logloss_win_se"]]
    ties.sort(key=lambda r: (SIMPLER[r[1].feature_set], KIND_ORDER[r[1].kind], r[0]))
    return ties[0][1]


def wet_races(frame, window) -> list[tuple[int, int]]:
    wet = frame[frame["wet_race"].astype("boolean").fillna(False).astype(bool)]
    keys = set(zip(wet.season, wet["round"], strict=True))
    return [r for r in races_between(frame, *window) if r in keys]


def describe(spec) -> dict:
    if isinstance(spec, Ensemble):
        return {"kind": "ensemble", "ensemble": [describe(m) for m in spec.members]}
    out = {
        "kind": spec.kind,
        "feature_set": spec.feature_set,
        "params": spec.params,
        "same_era_weight": spec.same_era_weight,
    }
    if spec.blend_weight:
        out["blend"] = {"col": spec.blend_col, "weight": spec.blend_weight}
    return out


def tune_blend(frame, spec: ModelSpec, stage: str) -> tuple[float, list[dict]]:
    """Blend weight with the calibrated baseline, chosen on the tuning seasons by log-loss.

    Pooling is applied to walk-forward predictions, exactly as ModelSpec.predict does it."""
    races = races_between(frame, *TUNE)
    pm = walk_forward(frame, spec.as_predictor(), races, retrain_every=EVERY)
    pb = walk_forward(frame, BASELINES[stage][BLEND_BASELINE[stage]], races)
    assert (pm[["season", "round", "driver_id"]].to_numpy()
            == pb[["season", "round", "driver_id"]].to_numpy()).all()
    rows = []
    for w in BLEND_WEIGHTS:
        mixed = pm.copy()
        mixed[["p_win", "p_podium"]] = pool(pm, pb, w, race_keys(pm)).to_numpy()
        m = metrics(mixed)
        rows.append({"stage": stage, "weight": w,
                     **{k: round(float(v), 4) for k, v in m.items() if k in KEEP}})
    best = min(rows, key=lambda r: r["logloss_win"])["weight"]
    return best, rows


def main() -> None:
    t0 = time.time()
    frame = build_features(load_tables())
    report: dict = {"tuning": [], "holdout": [], "chosen": {}, "blend": [], "by_season": []}

    for stage, sets in FEATURES.items():
        results: list[tuple[float, ModelSpec, dict]] = []
        for (fset, feats), (kind, plist) in itertools.product(sets.items(), PARAMS.items()):
            for params, w in itertools.product(plist, WEIGHTS):
                if "wet_boost" in params and fset == "base":
                    continue  # the base set has no rain features
                spec = ModelSpec(kind, feats, same_era_weight=w, params=params, feature_set=fset)
                m = run(frame, spec.as_predictor(), TUNE, every=EVERY)
                report["tuning"].append({"stage": stage, **describe(spec), **m})
                results.append((m["logloss_win"], spec, m))
                print(
                    f"[{time.time() - t0:5.0f}s] tune {stage} {fset:4s} {kind:6s} w={w} {params}: "
                    f"top1={m['winner_acc']:.3f} top3={m['winner_top3']:.3f} "
                    f"ll={m['logloss_win']:.3f}",
                    flush=True,
                )
        for name, pred in BASELINES[stage].items():
            report["tuning"].append({"stage": stage, "kind": name, **run(frame, pred, TUNE)})

        results.sort(key=lambda x: x[0])
        model_only = pick(results)
        w, rows = tune_blend(frame, model_only, stage)
        report["blend"] += rows
        print(f"[{time.time() - t0:5.0f}s] blend {stage}: weight {w}", flush=True)
        rule = ModelSpec(model_only.kind, model_only.features, model_only.same_era_weight,
                         model_only.params, model_only.feature_set,
                         blend_col=BLEND_COL[stage] if w else None, blend_weight=w)
        chosen, members = rule, []
        if stage in ENSEMBLE:
            members = [next(s for _, s, _ in results
                            if (s.kind, s.feature_set, s.params, s.same_era_weight) == m)
                       for m in ENSEMBLE[stage]]
            chosen = Ensemble([rule, *members])
            m = run(frame, chosen.as_predictor(), TUNE, every=EVERY)
            report["tuning"].append({"stage": stage, **describe(chosen), **m})
            print(f"[{time.time() - t0:5.0f}s] tune {stage} ensemble: ll={m['logloss_win']:.3f}",
                  flush=True)
        report["chosen"][stage] = describe(chosen)
        Path("configs").mkdir(exist_ok=True)
        Path(f"configs/model_{stage}.json").write_text(
            json.dumps(describe(chosen), indent=2), encoding="utf-8"
        )
        best_base = next(s for _, s, _ in results if s.feature_set == "base")
        best_plus = next(s for _, s, _ in results if s.feature_set == "plus")
        lowest = results[0][1]
        # Holdout: the chosen config, the same model without the blend, the best "plus" and the
        # best "base" configs (earlier phases), and the baselines.
        contenders = {"chosen": chosen}
        if chosen is not rule:
            contenders["rule pick"] = rule
        if rule.blend_weight:
            contenders["model only"] = model_only
        for spec in members:
            contenders[f"ensemble member {spec.kind}"] = spec
        for role, spec in (("lowest log-loss", lowest), ("best plus", best_plus),
                           ("best base", best_base)):
            if all(spec is not c for c in [model_only, *members, *contenders.values()]):
                contenders[role] = spec
        windows = {label: (window, None) for label, window in HOLDOUT.items()}
        wet = wet_races(frame, (2025, 2026))
        windows[f"wet races 2025–26 ({len(wet)})"] = ((2025, 2026), wet)
        # per-season record of the chosen config and its parts (tuning + holdout seasons)
        if members:
            for role, spec in (("chosen", chosen), ("rule pick", rule),
                               *((f"ensemble member {s.kind}", s) for s in members)):
                kept: list = []
                run(frame, spec.as_predictor(), TUNE, every=EVERY, keep=kept)
                run(frame, spec.as_predictor(), (2025, 2026), keep=kept)
                report["by_season"] += by_season(stage, role, spec, kept)
            print(f"[{time.time() - t0:5.0f}s] by season {stage} done", flush=True)
        for label, (window, races) in windows.items():
            for role, spec in contenders.items():
                report["holdout"].append(
                    {
                        "stage": stage,
                        "window": label,
                        "role": role,
                        "model": spec.kind,
                        **describe(spec),
                        **run(frame, spec.as_predictor(), window, races=races),
                    }
                )
            for name, pred in BASELINES[stage].items():
                report["holdout"].append(
                    {
                        "stage": stage,
                        "window": label,
                        "role": "baseline",
                        "model": name,
                        **run(frame, pred, window, races=races),
                    }
                )
            print(f"[{time.time() - t0:5.0f}s] holdout {stage} {label} done", flush=True)

    Path("reports").mkdir(exist_ok=True)
    Path("reports/evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report)
    print(f"done in {time.time() - t0:.0f}s")


def write_markdown(report: dict) -> None:
    h = pd.DataFrame(report["holdout"])
    tu = pd.DataFrame(report["tuning"])
    lines = [
        "# Evaluation",
        "",
        "Walk-forward: every race is predicted by a model trained only on earlier races.",
        f"Configs were chosen on {TUNE[0]}–{TUNE[1]} (log-loss of the winner, simplest config "
        "within one standard error), then evaluated on the 2025–26 holdout.",
        "",
        "- `winner_acc`: the favourite won. `winner_top3`: the winner was among our 3 most "
        "likely. `podium_hit`: share of the podium in our predicted top 3. `logloss_win`: "
        "−log P(actual winner), lower is better.",
        "- Feature sets: `base` = Phase 2; `plus` = + weather forecast, rain/street records, "
        "racecraft, Elo ratings; `cond` = plus + track speed and heat records.",
        "- Blend: the chosen model pooled with the calibrated baseline (P(win | grid) after "
        "qualifying, P(win | standings) before); weight picked on the tuning seasons, "
        "0 = model only.",
        "- After qualifying the chosen config is an equal-weight ensemble: the rule's pick "
        "(`rule pick`) averaged with the two tree models of earlier phases "
        "(`ensemble member ...`). Chosen after seeing per-season results that include the "
        "holdout, so the holdout numbers for it are optimistic.",
        "",
    ]
    for stage, title in (("t1", "Before qualifying (T1)"), ("t2", "After qualifying (T2)")):
        lines += [f"## {title}", "", f"Chosen: `{json.dumps(report['chosen'][stage])}`", ""]
        for window in h[h.stage == stage].window.unique():
            sub = h[(h.stage == stage) & (h.window == window)]
            cols = ["role", "model", "feature_set", "same_era_weight"] + KEEP
            lines += [
                f"### {window}",
                "",
                sub[[c for c in cols if c in sub]].to_markdown(index=False, floatfmt=".3f"),
                "",
            ]
        bl = pd.DataFrame(report.get("blend", []))
        if len(bl):
            lines += [
                f"<details><summary>Blend weight ({TUNE[0]}–{TUNE[1]})</summary>",
                "",
                bl[bl.stage == stage].drop(columns="stage").to_markdown(index=False,
                                                                         floatfmt=".3f"),
                "",
                "</details>",
                "",
            ]
        bs = pd.DataFrame(report.get("by_season", []))
        if len(bs) and (bs.stage == stage).any():
            piv = bs[bs.stage == stage].pivot_table(index="season", columns="role",
                                                     values="logloss_win")
            lines += [
                "### Log-loss of the winner by season (chosen config and its parts)",
                "",
                f"Refit every {EVERY} races on {TUNE[0]}–{TUNE[1]}, every race on 2025–26.",
                "",
                piv.to_markdown(floatfmt=".3f"),
                "",
            ]
        sub = tu[tu.stage == stage].sort_values("logloss_win")
        cols = ["kind", "feature_set", "params", "same_era_weight"] + KEEP
        lines += [
            f"<details><summary>Tuning grid ({TUNE[0]}–{TUNE[1]})</summary>",
            "",
            sub[[c for c in cols if c in sub]].to_markdown(index=False, floatfmt=".3f"),
            "",
            "</details>",
            "",
        ]
    old = Path("reports/EVALUATION.md")
    notes = ""
    if old.exists() and "## Reading the results" in old.read_text(encoding="utf-8"):
        notes = old.read_text(encoding="utf-8").split("## Reading the results", 1)[1]
        notes = "## Reading the results" + notes
    Path("reports/EVALUATION.md").write_text("\n".join(lines) + "\n" + notes, encoding="utf-8")


if __name__ == "__main__":
    main()

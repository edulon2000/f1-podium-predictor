# Evaluation

Walk-forward: every race is predicted by a model trained only on earlier races.
Configs were chosen on 2023–2024 (log-loss of the winner), then evaluated once on the 2025–26 holdout.

- `winner_acc`: the favourite won. `winner_top3`: the winner was among our 3 most likely. `podium_hit`: share of the podium in our predicted top 3. `logloss_win`: −log P(actual winner), lower is better.
- Feature sets: `base` = Phase 2; `plus` = + weather forecast, rain/street records, racecraft, Elo ratings; `cond` = plus + track speed and heat records.
- Blend: the chosen model pooled with the calibrated baseline (P(win | grid) after qualifying, P(win | standings) before); weight picked on the tuning seasons, 0 = model only.

## Before qualifying (T1)

Chosen: `{"kind": "logreg", "feature_set": "cond", "params": {"C": 0.03}, "same_era_weight": 1.0, "blend": {"col": "ds_pos", "weight": 0.1}}`

### holdout 2025–26

| role       | model                  | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:-----------|:-----------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| chosen     | logreg                 | cond          |             1.000 |        0.178 |         0.756 |        0.607 |         1.736 |       0.819 |            0.238 |  45.000 |
| model only | logreg                 | cond          |             1.000 |        0.178 |         0.733 |        0.585 |         1.748 |       0.821 |            0.238 |  45.000 |
| best plus  | logreg                 | plus          |             1.000 |        0.200 |         0.756 |        0.607 |         1.756 |       0.831 |            0.238 |  45.000 |
| best base  | logreg                 | base          |             1.000 |        0.289 |         0.733 |        0.600 |         1.766 |       0.830 |            0.237 |  45.000 |
| baseline   | B2 leader wins         | nan           |           nan     |        0.267 |         0.311 |        0.518 |         5.066 |       1.467 |            0.949 |  45.000 |
| baseline   | B2p P(win | standings) | nan           |           nan     |        0.267 |         0.756 |        0.570 |         1.877 |       0.827 |            0.263 |  45.000 |

### 2026 only

| role       | model                  | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:-----------|:-----------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| chosen     | logreg                 | cond          |             1.000 |        0.238 |         0.667 |        0.540 |         1.882 |       0.839 |            0.243 |  21.000 |
| model only | logreg                 | cond          |             1.000 |        0.238 |         0.619 |        0.540 |         1.917 |       0.846 |            0.242 |  21.000 |
| best plus  | logreg                 | plus          |             1.000 |        0.286 |         0.619 |        0.556 |         1.896 |       0.854 |            0.243 |  21.000 |
| best base  | logreg                 | base          |             1.000 |        0.286 |         0.619 |        0.556 |         1.875 |       0.848 |            0.238 |  21.000 |
| baseline   | B2 leader wins         | nan           |           nan     |        0.333 |         0.429 |        0.429 |         4.605 |       1.333 |            1.077 |  21.000 |
| baseline   | B2p P(win | standings) | nan           |           nan     |        0.333 |         0.619 |        0.460 |         1.932 |       0.821 |            0.271 |  21.000 |

<details><summary>Blend weight (2023–24)</summary>

|   weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|---------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
|    0.000 |        0.609 |         0.739 |        0.543 |         1.322 |       0.552 |            0.285 |  46.000 |
|    0.100 |        0.609 |         0.739 |        0.522 |         1.320 |       0.550 |            0.279 |  46.000 |
|    0.200 |        0.609 |         0.739 |        0.522 |         1.323 |       0.550 |            0.277 |  46.000 |
|    0.300 |        0.609 |         0.739 |        0.529 |         1.330 |       0.552 |            0.276 |  46.000 |
|    0.400 |        0.609 |         0.761 |        0.522 |         1.343 |       0.557 |            0.276 |  46.000 |
|    0.500 |        0.609 |         0.761 |        0.543 |         1.362 |       0.564 |            0.276 |  46.000 |
|    0.600 |        0.609 |         0.761 |        0.543 |         1.387 |       0.575 |            0.278 |  46.000 |
|    0.700 |        0.609 |         0.783 |        0.536 |         1.419 |       0.589 |            0.280 |  46.000 |
|    0.800 |        0.609 |         0.783 |        0.536 |         1.459 |       0.609 |            0.283 |  46.000 |
|    0.900 |        0.609 |         0.783 |        0.543 |         1.507 |       0.634 |            0.288 |  46.000 |

</details>

<details><summary>Tuning grid (2023–24)</summary>

| kind                   | feature_set   | params                                                                                  |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:-----------------------|:--------------|:----------------------------------------------------------------------------------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| logreg                 | cond          | {'C': 0.03}                                                                             |             1.000 |        0.609 |         0.739 |        0.543 |         1.322 |       0.552 |            0.283 |  46.000 |
| logreg                 | plus          | {'C': 0.03}                                                                             |             1.000 |        0.609 |         0.761 |        0.536 |         1.329 |       0.551 |            0.279 |  46.000 |
| logreg                 | base          | {'C': 0.03}                                                                             |             1.000 |        0.587 |         0.739 |        0.522 |         1.336 |       0.549 |            0.279 |  46.000 |
| logreg                 | plus          | {'C': 0.03}                                                                             |             3.000 |        0.565 |         0.739 |        0.522 |         1.352 |       0.554 |            0.286 |  46.000 |
| logreg                 | cond          | {'C': 0.03}                                                                             |             3.000 |        0.565 |         0.739 |        0.529 |         1.354 |       0.556 |            0.290 |  46.000 |
| logreg                 | base          | {'C': 0.03}                                                                             |             3.000 |        0.565 |         0.739 |        0.536 |         1.357 |       0.551 |            0.286 |  46.000 |
| rank                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.522 |         0.761 |        0.471 |         1.397 |       0.585 |            0.345 |  46.000 |
| lgbm                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.587 |         0.761 |        0.485 |         1.406 |       0.587 |            0.285 |  46.000 |
| lgbm                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.587 |         0.761 |        0.500 |         1.410 |       0.584 |            0.294 |  46.000 |
| lgbm                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.609 |         0.761 |        0.507 |         1.413 |       0.594 |            0.286 |  46.000 |
| lgbm                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.609 |         0.783 |        0.485 |         1.419 |       0.582 |            0.298 |  46.000 |
| lgbm                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.609 |         0.717 |        0.478 |         1.428 |       0.592 |            0.280 |  46.000 |
| lgbm                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.543 |         0.783 |        0.471 |         1.429 |       0.585 |            0.294 |  46.000 |
| rank                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.565 |         0.739 |        0.522 |         1.442 |       0.606 |            0.357 |  46.000 |
| rank                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.522 |         0.739 |        0.471 |         1.450 |       0.602 |            0.353 |  46.000 |
| rank                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.609 |         0.761 |        0.500 |         1.451 |       0.603 |            0.345 |  46.000 |
| rank                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.500 |         0.739 |        0.478 |         1.471 |       0.618 |            0.361 |  46.000 |
| rank                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.565 |         0.783 |        0.522 |         1.482 |       0.608 |            0.360 |  46.000 |
| B2p P(win | standings) | nan           | nan                                                                                     |           nan     |        0.609 |         0.783 |        0.551 |         1.565 |       0.664 |            0.294 |  46.000 |
| rank                   | base          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.587 |         0.783 |        0.493 |         1.664 |       0.626 |            0.497 |  46.000 |
| rank                   | plus          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.609 |         0.739 |        0.529 |         1.758 |       0.667 |            0.491 |  46.000 |
| rank                   | base          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.565 |         0.739 |        0.500 |         1.804 |       0.658 |            0.495 |  46.000 |
| rank                   | plus          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.565 |         0.783 |        0.514 |         1.878 |       0.679 |            0.512 |  46.000 |
| rank                   | cond          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.587 |         0.717 |        0.478 |         2.061 |       0.713 |            0.514 |  46.000 |
| rank                   | cond          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.565 |         0.739 |        0.478 |         2.099 |       0.720 |            0.541 |  46.000 |
| B2 leader wins         | nan           | nan                                                                                     |           nan     |        0.565 |         0.565 |        0.493 |         3.003 |       0.870 |            1.054 |  46.000 |

</details>

## After qualifying (T2)

Chosen: `{"kind": "rank", "feature_set": "cond", "params": {"n_estimators": 200, "num_leaves": 7, "min_child_samples": 40}, "same_era_weight": 1.0}`

### holdout 2025–26

| role      | model             | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:----------|:------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| chosen    | rank              | cond          |             1.000 |        0.667 |         0.911 |        0.674 |         0.965 |       0.495 |            0.220 |  45.000 |
| best plus | rank              | plus          |             1.000 |        0.600 |         0.911 |        0.652 |         0.986 |       0.516 |            0.224 |  45.000 |
| best base | lgbm              | base          |             3.000 |        0.622 |         0.933 |        0.704 |         1.059 |       0.546 |            0.197 |  45.000 |
| baseline  | B1 pole wins      | nan           |           nan     |        0.689 |         0.756 |        0.681 |         2.149 |       0.622 |            0.627 |  45.000 |
| baseline  | B1p P(win | grid) | nan           |           nan     |        0.689 |         0.933 |        0.681 |         1.163 |       0.520 |            0.212 |  45.000 |

### 2026 only

| role      | model             | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:----------|:------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| chosen    | rank              | cond          |             1.000 |        0.667 |         0.857 |        0.651 |         1.036 |       0.489 |            0.211 |  21.000 |
| best plus | rank              | plus          |             1.000 |        0.667 |         0.857 |        0.619 |         0.938 |       0.460 |            0.221 |  21.000 |
| best base | lgbm              | base          |             3.000 |        0.762 |         0.905 |        0.667 |         0.997 |       0.474 |            0.191 |  21.000 |
| baseline  | B1 pole wins      | nan           |           nan     |        0.714 |         0.857 |        0.603 |         1.974 |       0.571 |            0.749 |  21.000 |
| baseline  | B1p P(win | grid) | nan           |           nan     |        0.714 |         0.905 |        0.603 |         1.248 |       0.499 |            0.222 |  21.000 |

<details><summary>Blend weight (2023–24)</summary>

|   weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|---------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
|    0.000 |        0.674 |         0.935 |        0.659 |         1.057 |       0.478 |            0.262 |  46.000 |
|    0.100 |        0.674 |         0.935 |        0.659 |         1.057 |       0.475 |            0.259 |  46.000 |
|    0.200 |        0.674 |         0.891 |        0.645 |         1.070 |       0.477 |            0.255 |  46.000 |
|    0.300 |        0.674 |         0.891 |        0.652 |         1.095 |       0.483 |            0.254 |  46.000 |
|    0.400 |        0.674 |         0.891 |        0.667 |         1.131 |       0.493 |            0.252 |  46.000 |
|    0.500 |        0.630 |         0.891 |        0.667 |         1.179 |       0.508 |            0.247 |  46.000 |
|    0.600 |        0.630 |         0.848 |        0.659 |         1.238 |       0.526 |            0.243 |  46.000 |
|    0.700 |        0.630 |         0.848 |        0.659 |         1.310 |       0.550 |            0.242 |  46.000 |
|    0.800 |        0.543 |         0.848 |        0.652 |         1.386 |       0.578 |            0.240 |  46.000 |
|    0.900 |        0.543 |         0.848 |        0.652 |         1.464 |       0.612 |            0.244 |  46.000 |

</details>

<details><summary>Tuning grid (2023–24)</summary>

| kind              | feature_set   | params                                                                                  |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |
|:------------------|:--------------|:----------------------------------------------------------------------------------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|
| rank              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.674 |         0.935 |        0.659 |         1.057 |       0.478 |            0.262 |  46.000 |
| lgbm              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.652 |         0.891 |        0.667 |         1.067 |       0.475 |            0.235 |  46.000 |
| lgbm              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.674 |         0.913 |        0.667 |         1.078 |       0.505 |            0.226 |  46.000 |
| rank              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.652 |         0.935 |        0.630 |         1.086 |       0.492 |            0.264 |  46.000 |
| rank              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.674 |         0.870 |        0.652 |         1.092 |       0.493 |            0.252 |  46.000 |
| lgbm              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.674 |         0.891 |        0.652 |         1.093 |       0.494 |            0.227 |  46.000 |
| rank              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.674 |         0.870 |        0.623 |         1.104 |       0.480 |            0.258 |  46.000 |
| lgbm              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.652 |         0.935 |        0.659 |         1.106 |       0.510 |            0.232 |  46.000 |
| lgbm              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             1.000 |        0.609 |         0.891 |        0.652 |         1.108 |       0.512 |            0.225 |  46.000 |
| logreg            | cond          | {'C': 0.03}                                                                             |             1.000 |        0.652 |         0.870 |        0.609 |         1.116 |       0.481 |            0.242 |  46.000 |
| logreg            | base          | {'C': 0.03}                                                                             |             1.000 |        0.674 |         0.848 |        0.609 |         1.119 |       0.467 |            0.241 |  46.000 |
| lgbm              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60}                         |             3.000 |        0.652 |         0.891 |        0.630 |         1.121 |       0.504 |            0.234 |  46.000 |
| logreg            | plus          | {'C': 0.03}                                                                             |             1.000 |        0.674 |         0.848 |        0.609 |         1.125 |       0.476 |            0.243 |  46.000 |
| rank              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             3.000 |        0.674 |         0.913 |        0.623 |         1.138 |       0.514 |            0.259 |  46.000 |
| rank              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40}                         |             1.000 |        0.674 |         0.870 |        0.638 |         1.144 |       0.514 |            0.268 |  46.000 |
| logreg            | base          | {'C': 0.03}                                                                             |             3.000 |        0.652 |         0.848 |        0.594 |         1.165 |       0.468 |            0.246 |  46.000 |
| logreg            | cond          | {'C': 0.03}                                                                             |             3.000 |        0.674 |         0.870 |        0.601 |         1.167 |       0.484 |            0.251 |  46.000 |
| logreg            | plus          | {'C': 0.03}                                                                             |             3.000 |        0.674 |         0.848 |        0.601 |         1.168 |       0.475 |            0.254 |  46.000 |
| rank              | base          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.652 |         0.870 |        0.630 |         1.450 |       0.543 |            0.360 |  46.000 |
| rank              | base          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.652 |         0.870 |        0.616 |         1.544 |       0.561 |            0.411 |  46.000 |
| rank              | cond          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.630 |         0.891 |        0.638 |         1.557 |       0.586 |            0.400 |  46.000 |
| B1p P(win | grid) | nan           | nan                                                                                     |           nan     |        0.543 |         0.848 |        0.652 |         1.558 |       0.651 |            0.251 |  46.000 |
| rank              | plus          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.674 |         0.935 |        0.652 |         1.562 |       0.571 |            0.421 |  46.000 |
| rank              | plus          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             3.000 |        0.652 |         0.913 |        0.623 |         1.618 |       0.612 |            0.390 |  46.000 |
| rank              | cond          | {'n_estimators': 400, 'num_leaves': 15, 'min_child_samples': 30, 'learning_rate': 0.02} |             1.000 |        0.652 |         0.913 |        0.638 |         1.626 |       0.599 |            0.401 |  46.000 |
| B1 pole wins      | nan           | nan                                                                                     |           nan     |        0.543 |         0.543 |        0.652 |         3.154 |       0.913 |            0.723 |  46.000 |

</details>

## Reading the results — Phase 4 update (written by hand, 2026-11-29)

Changes since Phase 3: the wet-race label now comes from the tyres raced (≥ 10% of laps on
intermediates/wets, 2023+) instead of a rain sensor that fired on drizzle; a `cond` feature set
adds each driver/team's record on fast vs slow tracks and in hot vs cool races; and the chosen
model can be blended with the calibrated grid/standings baseline.

- **Chosen:** `cond` for both stages (best log-loss on 2023–24). Blend weight 0.1 before
  qualifying, **0 after qualifying** — the ranking model already uses the grid, pooling with
  P(win | grid) only made it worse on 2023–24.
- **Holdout 2025–26 (45 races), paired with the previous config:** log-loss 1.756 → 1.736 before
  qualifying and 0.986 → 0.965 after; favourite won 27 → 30 of 45 after qualifying (pole: 31).
  Both gains are **inside the noise** (bootstrap 95% intervals −0.09…+0.05 and −0.12…+0.09);
  2026 alone is worse after qualifying (0.938 → 1.036). Adopted because it won where it was
  chosen and did not lose on the holdout, not because it is a proven improvement.
- With ~22 winners a season, differences of a few hundredths in log-loss cannot be separated
  from luck; the next useful step is more evaluation races (tuning on 2019–24), not more features.

## Reading the results (written by hand, Phase 3 — 2026-11-08)

Targets agreed before Phase 3, checked on the 2025–26 test races (44 races, never used for tuning):

| Target | Result | Met? |
|---|---|---|
| Winner among our top 3, **before** qualifying ≥ 90% | 77.3% (standings baseline 75.0%) | ❌ |
| Winner among our top 3, after qualifying ≥ 90% | 90.9% (grid baseline 93.2%) | ✅ but not better than the grid |
| Exact winner after qualifying ≥ 70% (beat pole) | 61.4% (pole 68.2%) | ❌ |
| Confidence score (log-loss) after qualifying < 1.00 | **0.976** (grid baseline 1.176, Phase 2 model 1.055) | ✅ |
| Podium places guessed > 75% | 68.2% | ❌ |

What moved the numbers:

- **The biggest gain was a data fix**, not a new feature: Jolpica sometimes publishes
  qualifying positions without lap times; falling back to OpenF1's laps lifted the Phase 2
  model from 56.8% to 61.4% exact winners and from 1.06 to 1.055 log-loss on the same test.
- The **ranking model** with the new condition features gives the best-calibrated
  probabilities so far (0.976), i.e. it puts more chance on the eventual winner on average,
  but it still names the exact winner less often than “the pole-sitter wins”.
- **Weather, rain/street records and Elo ratings barely helped** on these test races: before
  qualifying the new features change log-loss from 1.768 to 1.763 and leave the top-3 rate at
  77.3%. 2025–26 had few races where rain changed the result, and the ratings largely repeat
  what standings and recent form already say.
- Before qualifying the problem is genuinely hard: about a third of the time the winner is
  someone the form guide does not single out, and nothing measured before qualifying sees it.

Next ideas (Phase 4): use practice long-run pace more aggressively (it is the only
same-weekend signal before qualifying), team upgrade/package timing, a decision rule that backs
the pole-sitter unless the model is clearly more confident in someone else (tuned on 2023–24),
and a comparison against bookmaker odds as the real benchmark.

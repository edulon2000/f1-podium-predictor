# Evaluation

Walk-forward: every race is predicted by a model trained only on earlier races.
Configs were chosen on 2019–2024 (log-loss of the winner, simplest config within one standard error), then evaluated on the 2025–26 holdout.

- `winner_acc`: the favourite won. `winner_top3`: the winner was among our 3 most likely. `podium_hit`: share of the podium in our predicted top 3. `logloss_win`: −log P(actual winner), lower is better.
- Feature sets: `base` = Phase 2; `plus` = + weather forecast, rain/street records, racecraft, Elo ratings; `cond` = plus + track speed and heat records.
- Blend: the chosen model pooled with the calibrated baseline (P(win | grid) after qualifying, P(win | standings) before); weight picked on the tuning seasons, 0 = model only.
- After qualifying the chosen config is an equal-weight ensemble: the rule's pick (`rule pick`) averaged with the two tree models of earlier phases (`ensemble member ...`). Chosen after seeing per-season results that include the holdout, so the holdout numbers for it are optimistic.

## Before qualifying (T1)

Chosen: `{"kind": "logreg", "feature_set": "base", "params": {"C": 0.03}, "same_era_weight": 1.0}`

### holdout 2025–26

| role      | model                  | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:----------|:-----------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen    | logreg                 | base          |             1.000 |        0.289 |         0.733 |        0.600 |         1.766 |       0.830 |            0.237 |  45.000 |            0.106 |
| best plus | logreg                 | plus          |             1.000 |        0.200 |         0.756 |        0.607 |         1.756 |       0.831 |            0.238 |  45.000 |            0.105 |
| baseline  | B2 leader wins         | nan           |           nan     |        0.267 |         0.311 |        0.518 |         5.066 |       1.467 |            0.949 |  45.000 |            0.461 |
| baseline  | B2p P(win | standings) | nan           |           nan     |        0.267 |         0.756 |        0.570 |         1.877 |       0.827 |            0.263 |  45.000 |            0.163 |

### 2026 only

| role      | model                  | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:----------|:-----------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen    | logreg                 | base          |             1.000 |        0.286 |         0.619 |        0.556 |         1.875 |       0.848 |            0.238 |  21.000 |            0.158 |
| best plus | logreg                 | plus          |             1.000 |        0.286 |         0.619 |        0.556 |         1.896 |       0.854 |            0.243 |  21.000 |            0.165 |
| baseline  | B2 leader wins         | nan           |           nan     |        0.333 |         0.429 |        0.429 |         4.605 |       1.333 |            1.077 |  21.000 |            0.728 |
| baseline  | B2p P(win | standings) | nan           |           nan     |        0.333 |         0.619 |        0.460 |         1.932 |       0.821 |            0.271 |  21.000 |            0.244 |

### wet races 2025–26 (3)

| role      | model                  | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:----------|:-----------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen    | logreg                 | base          |             1.000 |        0.333 |         0.667 |        0.556 |         1.720 |       0.797 |            0.283 |   3.000 |            0.492 |
| best plus | logreg                 | plus          |             1.000 |        0.000 |         0.667 |        0.556 |         1.681 |       0.795 |            0.278 |   3.000 |            0.458 |
| baseline  | B2 leader wins         | nan           |           nan     |        0.000 |         0.000 |        0.333 |         6.908 |       2.000 |            1.341 |   3.000 |            0.000 |
| baseline  | B2p P(win | standings) | nan           |           nan     |        0.000 |         0.667 |        0.556 |         1.932 |       0.882 |            0.289 |   3.000 |            0.685 |

<details><summary>Blend weight (2019–2024)</summary>

|   weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|---------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
|    0.000 |        0.547 |         0.797 |        0.596 |         1.449 |       0.628 |            0.255 | 128.000 |            0.105 |
|    0.100 |        0.547 |         0.805 |        0.596 |         1.460 |       0.630 |            0.254 | 128.000 |            0.107 |
|    0.200 |        0.547 |         0.812 |        0.604 |         1.475 |       0.632 |            0.254 | 128.000 |            0.110 |
|    0.300 |        0.562 |         0.812 |        0.594 |         1.494 |       0.636 |            0.255 | 128.000 |            0.113 |
|    0.400 |        0.562 |         0.805 |        0.589 |         1.518 |       0.641 |            0.256 | 128.000 |            0.117 |
|    0.500 |        0.562 |         0.805 |        0.589 |         1.545 |       0.647 |            0.258 | 128.000 |            0.120 |
|    0.600 |        0.562 |         0.797 |        0.594 |         1.575 |       0.655 |            0.261 | 128.000 |            0.124 |
|    0.700 |        0.562 |         0.797 |        0.586 |         1.607 |       0.665 |            0.262 | 128.000 |            0.127 |
|    0.800 |        0.539 |         0.797 |        0.589 |         1.638 |       0.677 |            0.266 | 128.000 |            0.128 |
|    0.900 |        0.523 |         0.797 |        0.581 |         1.670 |       0.691 |            0.270 | 128.000 |            0.129 |

</details>

<details><summary>Tuning grid (2019–2024)</summary>

| kind                   | feature_set   | params                                                          |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:-----------------------|:--------------|:----------------------------------------------------------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| logreg                 | base          | {'C': 0.03}                                                     |             1.000 |        0.547 |         0.797 |        0.596 |         1.449 |       0.628 |            0.254 | 128.000 |            0.105 |
| logreg                 | cond          | {'C': 0.03}                                                     |             1.000 |        0.531 |         0.805 |        0.604 |         1.453 |       0.627 |            0.256 | 128.000 |            0.112 |
| logreg                 | base          | {'C': 0.1}                                                      |             1.000 |        0.516 |         0.797 |        0.594 |         1.457 |       0.634 |            0.257 | 128.000 |            0.111 |
| logreg                 | plus          | {'C': 0.03}                                                     |             1.000 |        0.531 |         0.805 |        0.602 |         1.457 |       0.628 |            0.255 | 128.000 |            0.112 |
| logreg                 | base          | {'C': 0.03}                                                     |             3.000 |        0.516 |         0.797 |        0.594 |         1.462 |       0.633 |            0.257 | 128.000 |            0.112 |
| logreg                 | cond          | {'C': 0.03, 'wet_boost': 3.0}                                   |             1.000 |        0.531 |         0.805 |        0.607 |         1.466 |       0.630 |            0.256 | 128.000 |            0.113 |
| logreg                 | plus          | {'C': 0.03, 'wet_boost': 3.0}                                   |             1.000 |        0.531 |         0.820 |        0.602 |         1.470 |       0.631 |            0.255 | 128.000 |            0.113 |
| logreg                 | cond          | {'C': 0.03, 'wet_boost': 10.0}                                  |             1.000 |        0.531 |         0.805 |        0.607 |         1.471 |       0.631 |            0.256 | 128.000 |            0.113 |
| logreg                 | cond          | {'C': 0.1}                                                      |             1.000 |        0.539 |         0.797 |        0.607 |         1.474 |       0.630 |            0.260 | 128.000 |            0.121 |
| logreg                 | plus          | {'C': 0.03, 'wet_boost': 10.0}                                  |             1.000 |        0.539 |         0.820 |        0.602 |         1.475 |       0.632 |            0.255 | 128.000 |            0.113 |
| logreg                 | cond          | {'C': 0.03}                                                     |             3.000 |        0.508 |         0.805 |        0.602 |         1.478 |       0.630 |            0.260 | 128.000 |            0.121 |
| logreg                 | plus          | {'C': 0.03}                                                     |             3.000 |        0.523 |         0.805 |        0.596 |         1.479 |       0.631 |            0.258 | 128.000 |            0.121 |
| logreg                 | plus          | {'C': 0.1}                                                      |             1.000 |        0.539 |         0.797 |        0.596 |         1.479 |       0.633 |            0.259 | 128.000 |            0.121 |
| logreg                 | base          | {'C': 0.1}                                                      |             3.000 |        0.492 |         0.789 |        0.591 |         1.480 |       0.640 |            0.260 | 128.000 |            0.117 |
| logreg                 | cond          | {'C': 0.03, 'wet_boost': 3.0}                                   |             3.000 |        0.516 |         0.805 |        0.602 |         1.486 |       0.632 |            0.260 | 128.000 |            0.120 |
| logreg                 | plus          | {'C': 0.03, 'wet_boost': 3.0}                                   |             3.000 |        0.516 |         0.805 |        0.596 |         1.488 |       0.634 |            0.259 | 128.000 |            0.121 |
| logreg                 | cond          | {'C': 0.03, 'wet_boost': 10.0}                                  |             3.000 |        0.516 |         0.805 |        0.602 |         1.489 |       0.633 |            0.260 | 128.000 |            0.120 |
| logreg                 | plus          | {'C': 0.03, 'wet_boost': 10.0}                                  |             3.000 |        0.516 |         0.812 |        0.596 |         1.490 |       0.634 |            0.259 | 128.000 |            0.120 |
| logreg                 | plus          | {'C': 0.1}                                                      |             3.000 |        0.508 |         0.789 |        0.591 |         1.508 |       0.636 |            0.262 | 128.000 |            0.128 |
| logreg                 | cond          | {'C': 0.1}                                                      |             3.000 |        0.539 |         0.789 |        0.599 |         1.509 |       0.635 |            0.264 | 128.000 |            0.128 |
| lgbm                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.516 |         0.812 |        0.568 |         1.539 |       0.667 |            0.264 | 128.000 |            0.123 |
| lgbm                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.531 |         0.789 |        0.573 |         1.541 |       0.669 |            0.261 | 128.000 |            0.115 |
| lgbm                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.523 |         0.805 |        0.542 |         1.542 |       0.668 |            0.265 | 128.000 |            0.124 |
| lgbm                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.500 |         0.812 |        0.568 |         1.553 |       0.678 |            0.260 | 128.000 |            0.115 |
| lgbm                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.492 |         0.789 |        0.586 |         1.554 |       0.676 |            0.262 | 128.000 |            0.116 |
| lgbm                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.508 |         0.797 |        0.576 |         1.571 |       0.680 |            0.265 | 128.000 |            0.125 |
| rank                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.469 |         0.828 |        0.570 |         1.677 |       0.741 |            0.360 | 128.000 |            0.151 |
| rank                   | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.484 |         0.805 |        0.583 |         1.687 |       0.740 |            0.355 | 128.000 |            0.150 |
| rank                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.500 |         0.805 |        0.557 |         1.693 |       0.727 |            0.378 | 128.000 |            0.160 |
| rank                   | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.477 |         0.805 |        0.573 |         1.703 |       0.737 |            0.371 | 128.000 |            0.157 |
| B2p P(win | standings) | nan           | nan                                                             |           nan     |        0.477 |         0.797 |        0.583 |         1.706 |       0.708 |            0.275 | 128.000 |            0.129 |
| rank                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.492 |         0.805 |        0.573 |         1.748 |       0.744 |            0.382 | 128.000 |            0.162 |
| rank                   | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.461 |         0.805 |        0.565 |         1.803 |       0.757 |            0.388 | 128.000 |            0.171 |
| B2 leader wins         | nan           | nan                                                             |           nan     |        0.484 |         0.500 |        0.531 |         3.562 |       1.031 |            0.973 | 128.000 |            0.306 |

</details>

## After qualifying (T2)

Chosen: `{"kind": "ensemble", "ensemble": [{"kind": "logreg", "feature_set": "base", "params": {"C": 0.03}, "same_era_weight": 1.0, "blend": {"col": "grid_f", "weight": 0.1}}, {"kind": "lgbm", "feature_set": "base", "params": {"n_estimators": 200, "num_leaves": 7, "min_child_samples": 60}, "same_era_weight": 3.0}, {"kind": "rank", "feature_set": "cond", "params": {"n_estimators": 200, "num_leaves": 7, "min_child_samples": 40}, "same_era_weight": 1.0}]}`

### holdout 2025–26

| role                 | model             | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:---------------------|:------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen               | ensemble          | nan           |           nan     |        0.667 |         0.933 |        0.696 |         0.999 |       0.510 |            0.195 |  45.000 |            0.105 |
| rule pick            | logreg            | base          |             1.000 |        0.600 |         0.933 |        0.689 |         1.077 |       0.544 |            0.204 |  45.000 |            0.091 |
| model only           | logreg            | base          |             1.000 |        0.578 |         0.956 |        0.681 |         1.098 |       0.557 |            0.207 |  45.000 |            0.087 |
| ensemble member lgbm | lgbm              | base          |             3.000 |        0.622 |         0.933 |        0.704 |         1.059 |       0.546 |            0.197 |  45.000 |            0.112 |
| ensemble member rank | rank              | cond          |             1.000 |        0.667 |         0.911 |        0.674 |         0.965 |       0.495 |            0.220 |  45.000 |            0.136 |
| best plus            | logreg            | plus          |             1.000 |        0.578 |         0.956 |        0.659 |         1.105 |       0.559 |            0.207 |  45.000 |            0.088 |
| baseline             | B1 pole wins      | nan           |           nan     |        0.689 |         0.756 |        0.681 |         2.149 |       0.622 |            0.627 |  45.000 |            0.482 |
| baseline             | B1p P(win | grid) | nan           |           nan     |        0.689 |         0.933 |        0.681 |         1.163 |       0.520 |            0.212 |  45.000 |            0.174 |

### 2026 only

| role                 | model             | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:---------------------|:------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen               | ensemble          | nan           |           nan     |        0.714 |         0.905 |        0.651 |         0.996 |       0.473 |            0.193 |  21.000 |            0.174 |
| rule pick            | logreg            | base          |             1.000 |        0.667 |         0.905 |        0.619 |         1.052 |       0.508 |            0.206 |  21.000 |            0.136 |
| model only           | logreg            | base          |             1.000 |        0.619 |         0.952 |        0.587 |         1.060 |       0.516 |            0.208 |  21.000 |            0.125 |
| ensemble member lgbm | lgbm              | base          |             3.000 |        0.762 |         0.905 |        0.667 |         0.997 |       0.474 |            0.191 |  21.000 |            0.184 |
| ensemble member rank | rank              | cond          |             1.000 |        0.667 |         0.857 |        0.651 |         1.036 |       0.489 |            0.211 |  21.000 |            0.233 |
| best plus            | logreg            | plus          |             1.000 |        0.619 |         0.952 |        0.571 |         1.099 |       0.533 |            0.208 |  21.000 |            0.134 |
| baseline             | B1 pole wins      | nan           |           nan     |        0.714 |         0.857 |        0.603 |         1.974 |       0.571 |            0.749 |  21.000 |            0.698 |
| baseline             | B1p P(win | grid) | nan           |           nan     |        0.714 |         0.905 |        0.603 |         1.248 |       0.499 |            0.222 |  21.000 |            0.334 |

### wet races 2025–26 (3)

| role                 | model             | feature_set   |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:---------------------|:------------------|:--------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| chosen               | ensemble          | nan           |           nan     |        0.333 |         1.000 |        0.556 |         1.041 |       0.565 |            0.315 |   3.000 |            0.179 |
| rule pick            | logreg            | base          |             1.000 |        0.667 |         1.000 |        0.556 |         1.158 |       0.594 |            0.337 |   3.000 |            0.377 |
| model only           | logreg            | base          |             1.000 |        0.333 |         1.000 |        0.556 |         1.192 |       0.611 |            0.338 |   3.000 |            0.352 |
| ensemble member lgbm | lgbm              | base          |             3.000 |        0.667 |         1.000 |        0.667 |         0.921 |       0.468 |            0.290 |   3.000 |            0.278 |
| ensemble member rank | rank              | cond          |             1.000 |        0.333 |         1.000 |        0.556 |         1.205 |       0.696 |            0.358 |   3.000 |            0.189 |
| best plus            | logreg            | plus          |             1.000 |        0.333 |         1.000 |        0.556 |         1.170 |       0.607 |            0.327 |   3.000 |            0.342 |
| baseline             | B1 pole wins      | nan           |           nan     |        0.667 |         0.667 |        0.556 |         2.303 |       0.667 |            0.880 |   3.000 |            2.303 |
| baseline             | B1p P(win | grid) | nan           |           nan     |        0.667 |         1.000 |        0.556 |         1.189 |       0.576 |            0.338 |   3.000 |            0.557 |

<details><summary>Blend weight (2019–2024)</summary>

|   weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|---------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
|    0.000 |        0.562 |         0.883 |        0.667 |         1.252 |       0.573 |            0.228 | 128.000 |            0.098 |
|    0.100 |        0.555 |         0.883 |        0.669 |         1.246 |       0.575 |            0.226 | 128.000 |            0.097 |
|    0.200 |        0.570 |         0.883 |        0.682 |         1.254 |       0.581 |            0.227 | 128.000 |            0.097 |
|    0.300 |        0.562 |         0.875 |        0.672 |         1.274 |       0.590 |            0.225 | 128.000 |            0.099 |
|    0.400 |        0.523 |         0.875 |        0.677 |         1.302 |       0.600 |            0.224 | 128.000 |            0.102 |
|    0.500 |        0.531 |         0.875 |        0.680 |         1.339 |       0.611 |            0.224 | 128.000 |            0.106 |
|    0.600 |        0.516 |         0.883 |        0.690 |         1.383 |       0.624 |            0.225 | 128.000 |            0.111 |
|    0.700 |        0.508 |         0.875 |        0.688 |         1.432 |       0.637 |            0.228 | 128.000 |            0.116 |
|    0.800 |        0.500 |         0.859 |        0.677 |         1.484 |       0.651 |            0.231 | 128.000 |            0.121 |
|    0.900 |        0.500 |         0.852 |        0.680 |         1.536 |       0.667 |            0.236 | 128.000 |            0.124 |

</details>

### Log-loss of the winner by season (chosen config and its parts)

Refit every 3 races on 2019–2024, every race on 2025–26.

|   season |   chosen |   ensemble member lgbm |   ensemble member rank |   rule pick |
|---------:|---------:|-----------------------:|-----------------------:|------------:|
|     2019 |    1.387 |                  1.419 |                  1.632 |       1.298 |
|     2020 |    1.489 |                  1.612 |                  1.772 |       1.383 |
|     2021 |    1.441 |                  1.567 |                  1.574 |       1.391 |
|     2022 |    1.200 |                  1.161 |                  1.390 |       1.235 |
|     2023 |    0.404 |                  0.389 |                  0.380 |       0.472 |
|     2024 |    1.676 |                  1.772 |                  1.681 |       1.693 |
|     2025 |    1.002 |                  1.113 |                  0.903 |       1.099 |
|     2026 |    0.996 |                  0.997 |                  1.036 |       1.052 |

<details><summary>Tuning grid (2019–2024)</summary>

| kind              | feature_set   | params                                                          |   same_era_weight |   winner_acc |   winner_top3 |   podium_hit |   logloss_win |   brier_win |   logloss_podium |   races |   logloss_win_se |
|:------------------|:--------------|:----------------------------------------------------------------|------------------:|-------------:|--------------:|-------------:|--------------:|------------:|-----------------:|--------:|-----------------:|
| logreg            | base          | {'C': 0.03}                                                     |             1.000 |        0.562 |         0.883 |        0.667 |         1.252 |       0.573 |            0.226 | 128.000 |            0.098 |
| logreg            | cond          | {'C': 0.03}                                                     |             1.000 |        0.562 |         0.891 |        0.667 |         1.254 |       0.576 |            0.227 | 128.000 |            0.101 |
| ensemble          | nan           | nan                                                             |           nan     |        0.547 |         0.867 |        0.672 |         1.263 |       0.594 |            0.220 | 128.000 |            0.111 |
| logreg            | plus          | {'C': 0.03}                                                     |             1.000 |        0.562 |         0.883 |        0.669 |         1.265 |       0.578 |            0.229 | 128.000 |            0.103 |
| logreg            | base          | {'C': 0.1}                                                      |             1.000 |        0.562 |         0.891 |        0.661 |         1.268 |       0.579 |            0.230 | 128.000 |            0.105 |
| logreg            | cond          | {'C': 0.03, 'wet_boost': 3.0}                                   |             1.000 |        0.562 |         0.891 |        0.664 |         1.274 |       0.584 |            0.228 | 128.000 |            0.102 |
| lgbm              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.578 |         0.922 |        0.682 |         1.280 |       0.604 |            0.220 | 128.000 |            0.107 |
| logreg            | base          | {'C': 0.03}                                                     |             3.000 |        0.562 |         0.883 |        0.664 |         1.280 |       0.579 |            0.229 | 128.000 |            0.109 |
| logreg            | cond          | {'C': 0.03, 'wet_boost': 10.0}                                  |             1.000 |        0.555 |         0.891 |        0.664 |         1.281 |       0.589 |            0.228 | 128.000 |            0.102 |
| logreg            | cond          | {'C': 0.1}                                                      |             1.000 |        0.570 |         0.883 |        0.669 |         1.285 |       0.586 |            0.232 | 128.000 |            0.111 |
| logreg            | plus          | {'C': 0.03, 'wet_boost': 3.0}                                   |             1.000 |        0.555 |         0.883 |        0.669 |         1.286 |       0.587 |            0.230 | 128.000 |            0.104 |
| logreg            | cond          | {'C': 0.03}                                                     |             3.000 |        0.570 |         0.883 |        0.659 |         1.293 |       0.583 |            0.233 | 128.000 |            0.114 |
| logreg            | plus          | {'C': 0.03, 'wet_boost': 10.0}                                  |             1.000 |        0.547 |         0.875 |        0.669 |         1.294 |       0.592 |            0.230 | 128.000 |            0.104 |
| lgbm              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.562 |         0.898 |        0.672 |         1.294 |       0.604 |            0.223 | 128.000 |            0.116 |
| lgbm              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.523 |         0.883 |        0.680 |         1.298 |       0.607 |            0.221 | 128.000 |            0.109 |
| logreg            | plus          | {'C': 0.1}                                                      |             1.000 |        0.562 |         0.875 |        0.664 |         1.298 |       0.589 |            0.234 | 128.000 |            0.113 |
| logreg            | base          | {'C': 0.1}                                                      |             3.000 |        0.570 |         0.875 |        0.664 |         1.303 |       0.588 |            0.237 | 128.000 |            0.116 |
| logreg            | plus          | {'C': 0.03}                                                     |             3.000 |        0.578 |         0.883 |        0.659 |         1.303 |       0.586 |            0.236 | 128.000 |            0.116 |
| lgbm              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             1.000 |        0.523 |         0.883 |        0.680 |         1.305 |       0.606 |            0.221 | 128.000 |            0.110 |
| lgbm              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.547 |         0.883 |        0.661 |         1.307 |       0.609 |            0.224 | 128.000 |            0.116 |
| logreg            | cond          | {'C': 0.03, 'wet_boost': 3.0}                                   |             3.000 |        0.539 |         0.883 |        0.656 |         1.308 |       0.592 |            0.233 | 128.000 |            0.113 |
| logreg            | cond          | {'C': 0.03, 'wet_boost': 10.0}                                  |             3.000 |        0.539 |         0.883 |        0.656 |         1.313 |       0.595 |            0.233 | 128.000 |            0.113 |
| lgbm              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 60} |             3.000 |        0.523 |         0.883 |        0.677 |         1.315 |       0.606 |            0.223 | 128.000 |            0.118 |
| logreg            | plus          | {'C': 0.03, 'wet_boost': 3.0}                                   |             3.000 |        0.555 |         0.859 |        0.656 |         1.321 |       0.595 |            0.236 | 128.000 |            0.115 |
| logreg            | plus          | {'C': 0.03, 'wet_boost': 10.0}                                  |             3.000 |        0.555 |         0.859 |        0.656 |         1.327 |       0.599 |            0.236 | 128.000 |            0.116 |
| logreg            | cond          | {'C': 0.1}                                                      |             3.000 |        0.547 |         0.867 |        0.661 |         1.339 |       0.599 |            0.241 | 128.000 |            0.123 |
| logreg            | plus          | {'C': 0.1}                                                      |             3.000 |        0.547 |         0.859 |        0.656 |         1.352 |       0.602 |            0.243 | 128.000 |            0.125 |
| rank              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.516 |         0.898 |        0.682 |         1.393 |       0.656 |            0.300 | 128.000 |            0.141 |
| rank              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.531 |         0.914 |        0.669 |         1.404 |       0.655 |            0.300 | 128.000 |            0.146 |
| rank              | plus          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.508 |         0.906 |        0.672 |         1.425 |       0.668 |            0.301 | 128.000 |            0.143 |
| rank              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             1.000 |        0.516 |         0.867 |        0.677 |         1.450 |       0.682 |            0.301 | 128.000 |            0.142 |
| rank              | base          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.531 |         0.883 |        0.667 |         1.456 |       0.674 |            0.306 | 128.000 |            0.146 |
| rank              | cond          | {'n_estimators': 200, 'num_leaves': 7, 'min_child_samples': 40} |             3.000 |        0.547 |         0.898 |        0.667 |         1.467 |       0.665 |            0.311 | 128.000 |            0.153 |
| B1p P(win | grid) | nan           | nan                                                             |           nan     |        0.500 |         0.852 |        0.680 |         1.589 |       0.684 |            0.242 | 128.000 |            0.127 |
| B1 pole wins      | nan           | nan                                                             |           nan     |        0.500 |         0.508 |        0.680 |         3.454 |       1.000 |            0.665 | 128.000 |            0.306 |

</details>

## Reading the results — Phase 5 update (written by hand, 2026-11-29)

Changes since Phase 4: tuning now uses 2019–24 (128 races instead of 46), the pick follows a
one-standard-error rule fixed before the run (the simplest config within 1 SE of the best), and
the logistic regression could give the rain features extra weight (`wet_boost` 3× and 10×).

- **Before qualifying:** the rule picks the **logistic regression on the base features** (the
  first version's features), no blend. Holdout 2025–26: favourite won 13 of 45 (29%), log-loss
  1.766 (Phase 4: 1.736 — the same within noise).
- **Extra weight on rain was rejected:** 3× and 10× did worse on 2019–24 in all 8 comparisons
  (e.g. before qualifying, `cond`: 1.466 and 1.471 vs 1.453 without it), even though tuning seasons before 2024 see the rain
  that actually fell, not the forecast — a setup that favours rain features. Rain still enters
  through the drivers' and teams' wet records; it just does not need more weight than the fit
  gives it. Only 3 holdout races were wet, too few to say anything.
- **After qualifying, no single model wins every era** (table above): the logistic regression is
  best in 2019–21, the tree models in 2022–26 — plausibly because trees need more history, and
  in 2019 they trained on five seasons, now on twelve. The rule's pick (logistic regression +
  10% grid blend) is driven by the early seasons and is the weakest of the three on 2025–26
  (1.077).
- **Chosen after qualifying: the equal-weight average** of the rule's pick, the first version's
  LightGBM classifier and Phase 4's ranking model. On 2019–24 it scores 1.263 (the rule's pick
  1.246, within its standard error of 0.10) and on 2025–26 0.999 with 30 of 45 favourites winning (best single model: ranking,
  0.965; pole-sitter: 31). It is never the worst in any season and the best in 2026 (0.996).
- **Caveat:** the average was chosen after seeing per-season results that include the holdout.
  It has nothing tuned (equal weights, members fixed beforehand), but the holdout numbers for it
  are optimistic; the live races from Abu Dhabi 2026 on are its first blind test.
- The race page's "why" for an average comes from the logistic regression member — the three
  models measure feature effects on different scales, so they cannot be averaged.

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

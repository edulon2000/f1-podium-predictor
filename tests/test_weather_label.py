import pandas as pd

from f1pred.weather import label_wet

WX = pd.DataFrame({"season": [2019, 2024, 2024, 2025, 2026],
                   "round": [1, 1, 2, 1, 1],
                   "actual_rain_mm": [0.7, 0.0, 2.0, None, None]})
OF1 = pd.DataFrame({"season": [2024, 2024], "round": [1, 2], "wet_tyre_share": [0.4, 0.0],
                    "rainfall_any": [True, True]})


def test_tyres_decide_when_known_otherwise_measured_rain():
    wet = label_wet(WX, OF1)
    # 2019: no tyre data -> 0.7 mm measured = wet. 2024 R1: 40% of laps on inters even with
    # 0 mm at the weather grid cell. 2024 R2: 2 mm measured but nobody left slicks = dry.
    assert list(wet[:3]) == [True, True, False]
    assert wet[3:].isna().all()  # nothing known


def test_label_does_not_depend_on_the_rain_sensor_or_on_of1_being_loaded():
    assert list(label_wet(WX, None)[:3]) == [True, False, True]
    assert list(label_wet(WX, OF1.drop(columns="wet_tyre_share"))[:3]) == [True, False, True]

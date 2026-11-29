"""Tests for the degradation model on synthetic laps with a known answer (no internet).
Run: uv run pytest -v"""

import numpy as np
import pandas as pd

from f1_race_strategy import model

TRUE_SLOPE = {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.03}
TRUE_FUEL = -0.05


def fake_season(n_races=12, n_drivers=10, n_laps=50, seed=0) -> pd.DataFrame:
    """Every driver: SOFT for laps 1-15, MEDIUM 16-32, HARD 33-50, plus noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for race in range(n_races):
        base = rng.uniform(75, 105)
        for drv in range(n_drivers):
            for lap in range(1, n_laps + 1):
                if lap <= 15:
                    comp, start = "SOFT", 1
                elif lap <= 32:
                    comp, start = "MEDIUM", 16
                else:
                    comp, start = "HARD", 33
                age = lap - start
                t = base + drv * 0.1 + TRUE_FUEL * lap + TRUE_SLOPE[comp] * age + rng.normal(0, 0.3)
                rows.append(dict(session_key=1000 + race, driver_number=drv, lap_number=lap,
                                 lap_duration=t, compound=comp, tyre_age=age,
                                 is_pit_in_lap=lap in (15, 32), is_pit_out_lap=lap in (16, 33),
                                 is_sc=False, track_temperature=35.0, rainfall=0,
                                 circuit=f"track{race}"))
    df = pd.DataFrame(rows)
    df.loc[df.sample(20, random_state=1).index, "lap_duration"] *= 1.3  # fake SC / incident laps
    return df


def test_clean_laps_removes_flagged_and_slow_laps():
    laps = fake_season(n_races=2)
    clean, steps = model.clean_laps(laps)
    assert not clean["is_pit_in_lap"].any() and not clean["is_pit_out_lap"].any()
    assert (clean["lap_number"] > 1).all()
    assert list(steps.values()) == sorted(steps.values(), reverse=True)  # each step only removes
    med = clean.groupby(["session_key", "driver_number"])["lap_duration"].transform("median")
    assert (clean["lap_duration"] < 1.2 * med).all()


def test_split_by_race_has_no_shared_races():
    df = model.add_target(model.clean_laps(fake_season())[0])
    train, test = model.split_by_race(df, n_test=3)
    assert set(train["session_key"]).isdisjoint(test["session_key"])
    assert test["session_key"].nunique() == 3


def test_linear_model_recovers_known_slopes():
    df = model.add_target(model.clean_laps(fake_season())[0])
    table = model.degradation_table(df, n_boot=20).set_index("effect")
    for c, slope in TRUE_SLOPE.items():
        assert abs(table.loc[c, "seconds_per_lap"] - slope) < 0.01
        assert table.loc[c, "ci_low"] <= table.loc[c, "seconds_per_lap"] <= table.loc[c, "ci_high"]
    assert abs(table.loc["fuel", "seconds_per_lap"] - TRUE_FUEL) < 0.01


def test_models_beat_baseline():
    df = model.add_target(model.clean_laps(fake_season())[0])
    mae = model.fit_models(*model.split_by_race(df, n_test=3))
    assert mae["Linear regression"] < mae["Baseline (training mean)"]

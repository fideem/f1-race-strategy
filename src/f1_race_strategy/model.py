"""Tyre degradation model for a whole season.

Run:     uv run python -m f1_race_strategy.model 2025
Input:   data/processed/laps_2025.parquet   (built by f1_race_strategy.season)
Output:  reports/results.json, reports/figures/*.png and the "Results" section of README.md

Pipeline:
1. clean_laps        - keep only "representative" racing laps
2. add_target        - lap time relative to the driver's median lap in that race
3. split_by_race     - last N races of the season = test set (no leakage between laps of one race)
4. fit_models        - baseline (mean) vs linear regression vs gradient boosting, MAE in seconds
5. degradation_table - seconds lost per lap of tyre age for each compound, with a bootstrap CI
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from f1_race_strategy.openf1 import DATA_DIR

ROOT = DATA_DIR.parent
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
SLOW_LAP_FACTOR = 1.07  # laps slower than 107% of the driver's median = SC/VSC, incidents, traffic
N_TEST_RACES = 6


# ---------------------------------------------------------------- 1. cleaning
def clean_laps(laps: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep laps that show "pure" tyre pace. Returns (clean laps, counts per step)."""
    steps = {"all laps": len(laps)}
    df = laps.copy()

    df = df[df["lap_duration"].notna()]
    steps["with lap time"] = len(df)

    df = df[df["compound"].isin(COMPOUNDS)]
    steps["dry compounds"] = len(df)

    # drop races with real wet running (any INTERMEDIATE/WET lap): wet track distorts dry-tyre laps too.
    # Not the "rainfall" column: season.py sets it to 1 for the whole race if it rained at any moment.
    wet = laps.loc[laps["compound"].isin(["INTERMEDIATE", "WET"]), "session_key"].unique()
    df = df[~df["session_key"].isin(wet)]
    steps["no races with wet running"] = len(df)

    flags = ["is_pit_in_lap", "is_pit_out_lap", "is_sc"]
    df = df[df["lap_number"] > 1]
    for flag in flags:
        df = df[~df[flag].fillna(False).astype(bool)]
    steps["no lap 1 / pit in / pit out / SC"] = len(df)

    median = df.groupby(["session_key", "driver_number"])["lap_duration"].transform("median")
    df = df[df["lap_duration"] <= SLOW_LAP_FACTOR * median]
    steps["no laps slower than 107% of driver median"] = len(df)

    return df.reset_index(drop=True), steps


# ---------------------------------------------------------------- 2. target
def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """delta = lap time minus the driver's median lap in the same race.

    Comparing a driver only with himself removes car, driver and track pace,
    so laps from Monaco (~75 s) and Spa (~105 s) end up on the same scale.
    """
    df = df.copy()
    median = df.groupby(["session_key", "driver_number"])["lap_duration"].transform("median")
    df["delta"] = df["lap_duration"] - median
    return df


# ---------------------------------------------------------------- 3. split
def split_by_race(df: pd.DataFrame, n_test: int = N_TEST_RACES) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last n_test races of the calendar go to the test set.

    session_key is NOT in date order (2025: Melbourne 9693, Yas Marina 9839, Miami 10033),
    so races are ordered by first appearance: build_season writes them in calendar order.
    """
    races = df["session_key"].unique()
    test_races = races[-n_test:]
    is_test = df["session_key"].isin(test_races)
    return df[~is_test], df[is_test]


# ---------------------------------------------------------------- 4. models
def linear_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features built so that each coefficient reads as a number in seconds.

    age_SOFT = tyre_age on SOFT laps, 0 otherwise (same for MEDIUM, HARD),
        so its coefficient = seconds lost per lap of tyre age on that compound.
    is_SOFT, is_MEDIUM (HARD is the reference) = pace offset of a fresh tyre.
    lap_number = fuel burn: the car gets lighter, so it gets faster every lap.
    """
    X = pd.DataFrame(index=df.index)
    X["lap_number"] = df["lap_number"]
    for c in COMPOUNDS:
        is_c = (df["compound"] == c).astype(float)
        X[f"age_{c}"] = df["tyre_age"] * is_c
        if c != "HARD":
            X[f"is_{c}"] = is_c
    return X


def gbm_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[["tyre_age", "lap_number"]].copy()
    X["compound"] = pd.Categorical(df["compound"], categories=COMPOUNDS).codes
    if "track_temperature" in df:
        X["track_temperature"] = df["track_temperature"]
    return X


def fit_linear(df: pd.DataFrame) -> LinearRegression:
    return LinearRegression().fit(linear_features(df), df["delta"])


def fit_models(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Mean absolute error (seconds) on unseen races for three models."""
    y_test = test["delta"]

    baseline = np.full(len(test), train["delta"].mean())
    linear = fit_linear(train)

    # no circuit feature: every test race is on a track the model has never seen
    X_train, X_test = gbm_features(train), gbm_features(test)
    gbm = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, categorical_features=["compound"], random_state=42
    ).fit(X_train, train["delta"])

    return {
        "Baseline (training mean)": mean_absolute_error(y_test, baseline),
        "Linear regression": mean_absolute_error(y_test, linear.predict(linear_features(test))),
        "Gradient boosting": mean_absolute_error(y_test, gbm.predict(X_test)),
    }


# ---------------------------------------------------------------- 5. interpretation
def _slopes(model: LinearRegression) -> dict:
    coef = dict(zip(model.feature_names_in_, model.coef_))
    out = {c: coef[f"age_{c}"] for c in COMPOUNDS}
    out["fuel"] = coef["lap_number"]
    return out


def degradation_table(df: pd.DataFrame, n_boot: int = 200, seed: int = 42) -> pd.DataFrame:
    """Seconds lost per lap of tyre age, per compound, with a 95% CI.

    The CI comes from a race-level bootstrap: draw races with replacement, refit,
    repeat. Races (not laps) are resampled because laps of one race are not independent.
    """
    point = _slopes(fit_linear(df))
    rng = np.random.default_rng(seed)
    races = df["session_key"].unique()
    by_race = {k: g for k, g in df.groupby("session_key")}
    boots = []
    for _ in range(n_boot):
        sample = pd.concat([by_race[k] for k in rng.choice(races, size=len(races))], ignore_index=True)
        boots.append(_slopes(fit_linear(sample)))
    boots = pd.DataFrame(boots)

    rows = []
    for name in COMPOUNDS + ["fuel"]:
        rows.append({
            "effect": name,
            "seconds_per_lap": point[name],
            "ci_low": boots[name].quantile(0.025),
            "ci_high": boots[name].quantile(0.975),
            "n_laps": int((df["compound"] == name).sum()) if name in COMPOUNDS else len(df),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots
# categorical slots 1-3 of the chart palette, always in this order
COLORS = {"SOFT": "#257de0", "MEDIUM": "#f47230", "HARD": "#00b894"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_degradation_curves(df: pd.DataFrame, table: pd.DataFrame, path: Path, min_laps: int = 100):
    """Mean fuel-corrected delta for every tyre age, one line per compound."""
    import matplotlib.pyplot as plt

    fuel = table.set_index("effect").loc["fuel", "seconds_per_lap"]
    d = df.assign(corrected=df["delta"] - fuel * df["lap_number"])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for c in COMPOUNDS:
        g = d[d["compound"] == c].groupby("tyre_age")["corrected"].agg(["mean", "size"])
        g = g[g["size"] >= min_laps]
        if g.empty:
            continue
        g["mean"] -= g["mean"].iloc[0]  # start every curve at 0 for its youngest tyre
        ax.plot(g.index, g["mean"], color=COLORS[c], linewidth=2, marker="o", markersize=3, label=c)
        slope = table.set_index("effect").loc[c, "seconds_per_lap"]
        ax.annotate(f"{c}  {slope:+.3f} s/lap", (g.index[-1], g["mean"].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
    _style(ax)
    ax.set_xlabel("Tyre age (laps)", color=TEXT_2)
    ax.set_ylabel("Lap time vs fresh tyre (s, fuel-corrected)", color=TEXT_2)
    ax.set_title("Lap time grows with tyre age – 2025 season", loc="left", color=TEXT, fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_slopes(table: pd.DataFrame, path: Path):
    """Seconds lost per lap for each compound, with the 95% bootstrap CI."""
    import matplotlib.pyplot as plt

    t = table.set_index("effect").loc[COMPOUNDS]
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=150)
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["seconds_per_lap"], height=0.5, color=[COLORS[c] for c in t.index])
    ax.errorbar(t["seconds_per_lap"], y, xerr=[t["seconds_per_lap"] - t["ci_low"], t["ci_high"] - t["seconds_per_lap"]],
                fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
    for yi, (c, row) in zip(y, t.iterrows()):
        ax.text(row["ci_high"], yi, f"  {row['seconds_per_lap']:.3f} s", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, t.index)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("Seconds lost per lap of tyre age (95% CI)", color=TEXT_2)
    ax.set_title("Degradation rate by compound", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_mae(mae: dict, path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 2.6), dpi=150)
    names = list(mae)[::-1]
    ax.barh(names, [mae[n] for n in names], height=0.5, color="#257de0")
    for i, n in enumerate(names):
        ax.text(mae[n], i, f"  {mae[n]:.3f} s", va="center", fontsize=9, color=TEXT)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"MAE on the last {N_TEST_RACES} races (s, lower is better)", color=TEXT_2)
    ax.set_title("Model error on unseen races", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- report
def results_markdown(steps: dict, mae: dict, table: pd.DataFrame, n_races: int) -> str:
    t = table.set_index("effect")
    soft, hard = t.loc["SOFT", "seconds_per_lap"], t.loc["HARD", "seconds_per_lap"]
    lines = [
        f"Clean data: **{steps[list(steps)[-1]]:,} of {steps['all laps']:,} laps** "
        f"({steps[list(steps)[-1]] / steps['all laps']:.0%}) from {n_races} races.",
        "",
        "| Cleaning step | Laps left |", "|---|---|",
        *[f"| {k} | {v:,} |" for k, v in steps.items()],
        "",
        "![Degradation curves](reports/figures/degradation_curves.png)",
        "",
        "| Effect | Seconds per lap | 95% CI (race bootstrap) |", "|---|---|---|",
        *[f"| {e} | {r.seconds_per_lap:+.3f} | {r.ci_low:+.3f} … {r.ci_high:+.3f} |" for e, r in t.iterrows()],
        "",
        "![Degradation rate](reports/figures/degradation_rate.png)",
        "",
        f"| Model | MAE on last {N_TEST_RACES} races (s) |", "|---|---|",
        *[f"| {k} | {v:.3f} |" for k, v in mae.items()],
        "",
        "![MAE](reports/figures/mae.png)",
        "",
        f"**Key finding:** a SOFT tyre loses about **{soft:.3f} s per lap** of age, "
        + (f"{soft / hard:.1f}× more than a HARD tyre ({hard:.3f} s/lap). " if hard > 0.005
           else f"while a HARD tyre loses {hard:.3f} s/lap. ")
        + f"Fuel burn changes lap time by {t.loc['fuel', 'seconds_per_lap']:+.3f} s every lap.",
    ]
    return "\n".join(lines)


def update_readme(markdown: str, readme: Path = ROOT / "README.md"):
    text = readme.read_text()
    block = f"<!-- results:start -->\n{markdown}\n<!-- results:end -->"
    new = re.sub(r"<!-- results:start -->.*?<!-- results:end -->", lambda _: block, text, flags=re.S)
    readme.write_text(new)


def run(year: int = 2025):
    laps = pd.read_parquet(DATA_DIR / "processed" / f"laps_{year}.parquet")
    clean, steps = clean_laps(laps)
    df = add_target(clean)
    train, test = split_by_race(df)
    mae = fit_models(train, test)
    table = degradation_table(df)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_degradation_curves(df, table, FIGURES_DIR / "degradation_curves.png")
    plot_slopes(table, FIGURES_DIR / "degradation_rate.png")
    plot_mae(mae, FIGURES_DIR / "mae.png")

    n_races = df["session_key"].nunique()
    results = {"cleaning": steps, "mae_seconds": mae, "degradation": table.to_dict("records"),
               "n_races": int(n_races), "n_test_races": N_TEST_RACES}
    (REPORTS_DIR / "results.json").write_text(json.dumps(results, indent=2))
    update_readme(results_markdown(steps, mae, table, n_races))

    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 2025)

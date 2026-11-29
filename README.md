# F1 Tyre Degradation – 2025 season

**Question:** how much lap time does a Formula 1 car lose with every lap on the same set of tyres,
and how does it differ between SOFT, MEDIUM and HARD compounds?

Every race of the 2025 season, every lap of every driver, from the public [OpenF1 API](https://openf1.org).

## Results

<!-- results:start -->
Clean data: **20,762 of 26,226 laps** (79%) from 21 races.

| Cleaning step | Laps left |
|---|---|
| all laps | 26,226 |
| with lap time | 26,212 |
| dry compounds | 24,905 |
| no races with wet running | 23,589 |
| no lap 1 / pit in / pit out / SC | 21,212 |
| no laps slower than 107% of driver median | 20,762 |

![Degradation curves](reports/figures/degradation_curves.png)

| Effect | Seconds per lap | 95% CI (race bootstrap) |
|---|---|---|
| SOFT | +0.051 | +0.035 … +0.072 |
| MEDIUM | +0.035 | +0.026 … +0.044 |
| HARD | +0.023 | +0.016 … +0.031 |
| fuel | -0.044 | -0.051 … -0.039 |

![Degradation rate](reports/figures/degradation_rate.png)

| Model | MAE on last 6 races (s) |
|---|---|
| Baseline (training mean) | 0.821 |
| Linear regression | 0.536 |
| Gradient boosting | 0.602 |

![MAE](reports/figures/mae.png)

**Key finding:** a SOFT tyre loses about **0.051 s per lap** of age, 2.2× more than a HARD tyre (0.023 s/lap). Fuel burn changes lap time by -0.044 s every lap.
<!-- results:end -->

## How it works

```mermaid
flowchart LR
  A[OpenF1 API] -->|fetch + cache| B[laps, stints, pit,<br>weather, race_control]
  B -->|build_lap_table| C[lap table<br>1 race]
  C -->|build_season| D[laps_2025.parquet<br>all races]
  D -->|clean, target| E[model.py]
  E --> F[figures, results.json,<br>this README]
```

1. **Data** (`season.py`): laps joined with tyre stints by lap range, so every lap knows its
   compound and **tyre age**. Pit-in laps come from the `pit` endpoint, Safety Car / VSC / red flag
   laps from `race_control`. One row = one lap of one driver.
2. **Cleaning** (`model.py`): dry compounds only, races with intermediate/wet running dropped; lap 1, pit-in, pit-out and SC laps
   removed; laps slower than 107% of the driver's median removed (leftover neutralisations, incidents, traffic).
3. **Target:** lap time minus the driver's median lap in that race. Comparing a driver with himself
   removes car, driver and track pace, so Monaco and Spa end up on one scale.
4. **Linear model** with features built to be read directly in seconds:
   `tyre_age × compound` (degradation per lap), compound (fresh-tyre pace offset) and `lap_number`
   (fuel burn: the car gets lighter and faster every lap; without it degradation is underestimated).
5. **Validation:** train/test split **by race** (last 6 races = test), so laps of one race never sit in both sets.
   Baseline = training mean. Gradient boosting (tyre age, lap number, compound, track temperature) as a non-linear check.
6. **Uncertainty:** 95% CI from a race-level bootstrap (resampling races, not laps, because laps of one race are correlated).

## Known data issues & limitations

- **Missing laps in OpenF1.** Miami 2025 has only ~33 of 57 laps per driver in the raw `laps` endpoint
  (stints are complete). I checked the data before and after the join to confirm the gap is in the source, not in my code.
- **Suspicious stints:** e.g. Monaco, driver 22 has a 71-lap tyre age although two stops were mandatory, probably a missing stint in OpenF1 `stints`. Kept in the data, worth checking like Miami.
- **Safety Car is approximated** by the lap of the race-control message; the 107% filter catches the rest.
- **No traffic / dirty-air data**, so a lap stuck behind another car looks like degradation.
- **Selection effect:** teams pit when tyres are already "gone", so very old tyres are rare and the slope is a season average, not a per-track value.
- **Relative target:** the model explains lap time relative to the driver's median in that race, which is only known after the race. It measures degradation; it is not a live lap-time forecast.
- Next steps: per-circuit degradation, a "will the driver pit in the next N laps" classifier, 1-stop vs 2-stop simulator.

## Run it

```bash
uv sync
uv run python -m f1_race_strategy.season 2025   # downloads & caches OpenF1 data (first run: a few minutes)
uv run python -m f1_race_strategy.model 2025    # model, figures, results.json, README results
uv run pytest
```

Notebooks: `01_first_look.ipynb` (one race, Norris vs Verstappen), `02_tyre_degradation.ipynb` (season walkthrough).

## How I built this (AI pair-programming)

I built this project with an AI pair-programmer (Claude). I chose the question and the data source,
wrote the lap-table join (`build_lap_table`: laps and stints, tyre age, pit-in and SC flags) myself and
debugged the data issues (OpenF1 rate limits, the Miami gap). For the modelling stage the AI wrote most
of the code in `model.py` while I reviewed it line by line, ran it on the real data, checked the numbers
against known F1 behaviour (fuel effect, softer compounds degrading faster) and decided what goes into the README.
Tests (`tests/`) use synthetic data with a known answer, so the model is checked independently of who wrote it.

## Related

[F1 Data Agent](https://github.com/fideem/f1-data-agent) – an LLM agent that answers questions about the same data with SQL.

# Predicting Cosmic Radiation With Machine Learning

**Alanna Kriselle Labian, WiCDS Machine Learning Committee Project, Fall 2026**

A supervised regression project that predicts cosmic radiation (Geiger counts per minute) on a real stratospheric balloon flight. It uses data from the College of the Canyons **CESARS** payload (Payload 9) flown on the **High Altitude Student Platform (HASP)** on September 2, 2026.

---

## Question & Hypothesis

- **Question:** Can basic atmospheric sensors redict cosmic radiation?
- **Background:** Radiation rises steeply with altitude and peaks in the stratosphere (the Regener-Pfotzer maximum, roughly 15–22 km in published flights).
- **Hypothesis:** Because the relationship isn't a straight line, a flexible non-linear model will clearly beat a linear regression baseline.

## Approach

| Stage | Notebook | What happens |
|---|---|---|
| 1. Synthetic test | `01_baseline_model.ipynb` | Simulate a balloon flight from simplified atmosphere equations (known radiation peak at 20.5 km), then check that the models can recover the pattern. Trained on ascent, tested on descent. |
| 2. Real flight data | `02_real_hasp_data.ipynb` | Parse the raw CESARS log, diagnose sensor failures, replace altitude with HASP platform GPS, remove re-sent packets, then train, tune and evaluate models. |

**Models:** Linear Regression (baseline), Polynomial Regression (linear regression on powers of altitude), Random Forest Regressor
**Metrics:** R², RMSE, MAE
**Tuning:** `max_depth` (Random Forest) and polynomial degree, chosen with 5-fold cross-validation

## Data Challenges (and Fixes)

A mid-flight system reset caused most of the data problems below. Each one was detected from the data itself.

| Problem | How it was detected | Fix |
|---|---|---|
| Altitude sensor froze at ~8.7 km while radiation kept rising | Plotted every packet over time; counted readings identical to the previous packet | Replaced with HASP platform GPS altitude (`pd.merge_asof`, nearest reading within 30 s) |
| Payload altitude read ~26 km at float; true altitude was ~37 km | Compared against GPS (they agreed within 233 m before the freeze) | Same GPS replacement |
| Pressure, temperature and humidity repeated their last value ~40% of the time | Automatic check: drop any sensor that repeats more than 30% of the time | Excluded; GPS altitude was the only reliable feature |
| 97 of 168 in-flight packets (58%) were exact re-sent copies | Geiger *and* pressure readings identical to the previous packet | Removed, leaving 71 real readings |
| No packets logged between ~14.5 and 37 km | Gaps visible in the altitude-over-time plot | Can't be fixed; reported as a limitation |

## Results

### Synthetic data (pipeline check)

| Model | RMSE (CPM) | R² |
|---|---|---|
| Linear Regression | 134 | 0.857 |
| Random Forest | 25 | 0.995 |

The Random Forest's error (25 CPM) nearly matches the 22 CPM of random noise added to the data, so it learned essentially the whole pattern.

### Real flight data (5-fold CV repeated 10 times, 71 packets)

| Model | R² (mean ± std) | RMSE (CPM) | MAE (CPM) |
|---|---|---|---|
| Linear Regression (baseline) | 0.677 ± 0.136 | 530 | 351 |
| Random Forest (default, depth 8) | 0.682 ± 0.309 | 477 | 236 |
| **Polynomial Regression (degree 5)** | **0.829 ± 0.116** | **371** | **195** |
| Random Forest (tuned, depth 3) | 0.768 ± 0.187 | 425 | 223 |

**Key findings**

- **Altitude alone explains ~83% of radiation variation** (best model: polynomial regression).
- **The hypothesis was partly supported:** flexible models beat the straight line, but the best model was a curved linear model, not the random forest. With one smooth input and little data, a smooth curve fits better than a tree's step-shaped predictions.
- **Tuning made the random forest more accurate and more stable** (R² 0.68 → 0.77; spread ±0.31 → ±0.19).
- **Errors are concentrated at float:** MAE ≈ 71 CPM during ascent vs. ≈ 691 CPM at 37 km, where counts vary widely at a nearly constant altitude.
- **Extrapolation risk:** in the 14.5–37 km gap with no data, the polynomial invents a peak of ~12,000 CPM (3× anything measured), while the random forest stays flat. The best score doesn't mean the best model everywhere.

## Limitations

- Only one usable feature (GPS altitude) and 71 independent packets.
- No data in the 14.5–37 km range, where the radiation peak is expected, so the peak can't be confirmed from this flight.
- Hyperparameters were tuned on the training split, so cross-validated scores may be slightly optimistic.

## Future Work

- Log continuously through 15–25 km on future flights, and use safer reset procedures.
- Add inputs that explain variation at float, such as solar activity.
- Combine physics-based atmospheric models with ML to cover altitudes without data.

## Repository Structure

```
├── README.md
├── notebooks/
│   ├── 01_baseline_model.ipynb     # synthetic data + baseline models
│   └── 02_real_hasp_data.ipynb     # real HASP data: cleaning, GPS merge, modeling, tuning
└── data/
    ├── pyld09_260902_132101.log    # CESARS payload flight log
    └── hasp_gps_20260903.csv       # HASP platform GPS log
```

Both data files are publicly available from the [HASP website](https://laspace.lsu.edu/hasp/) (2026 flight, Payload 9).

## How to Run

1. Open the notebooks in **Google Colab**.
2. Put the two data files in your Google Drive at `MyDrive/wicds-cosmic-radiation/data/` (the path the notebooks expect), or change the file paths in notebook 02.
3. Run `01_baseline_model.ipynb`, then `02_real_hasp_data.ipynb` (**Runtime → Run all**).

**Libraries:** `numpy`, `pandas`, `matplotlib`, `scikit-learn` (all preinstalled in Colab).

## Acknowledgments

- College of the Canyons CESARS team, for the payload and flight data
- The High Altitude Student Platform (HASP) program, for the flight and platform GPS data
- WiCDS ML Committee

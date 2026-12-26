# CPCB Air Quality: Machine Learning

The six machine-learning problems, their implementations, and the saved-results
dashboard are in [ml_models.ipynb](ml_models.ipynb). The EDA is in
[eda.ipynb](eda.ipynb).

## Run the notebook

From the project root, install the machine-learning dependencies:

```powershell
python -m pip install -r requirements-ml.txt
```

Open `ml_models.ipynb` and run cells in order. All `RUN_*` switches default to
`False`, so existing result files are displayed without retraining. Set a
workflow's switch to `True` to regenerate its results in the corresponding
output directory.

All six workflows use `data/combined_air_quality.parquet`. The pollutant
columns, including `PM2.5 (µg/m³)`, match the Parquet schema.

## Problems and evaluation

1. **PM2.5 concentration prediction:** median baseline, Linear Regression,
   Extra Trees, and Histogram Gradient Boosting. Uses a random observation
   holdout, 3-fold CV on a bounded training sample, residual diagnostics,
   actual-versus-predicted plot, and permutation feature importance.
   DuckDB sampling is random and not station-stratified; the sample may not
   represent each station equally.
2. **PM2.5 time-series forecasting:** 1-, 6-, and 24-hour horizons; compares a
   persistence baseline, Linear Regression, Random Forest, and XGBoost.
   Right-closed hourly bins are restored to a complete timeline. The split is
   chronological by target time, training labels do not cross the cutoff, and
   pipeline imputers fit on training rows only. Inputs use forecast-origin
   measurements, past PM2.5 lags/rolling values, and known target-time
   calendar features.
3. **AQI category classification:** Logistic Regression, Random Forest, and
   XGBoost evaluated with accuracy, macro precision/recall/F1, a classification
   report, and confusion matrix. The dataset has no official AQI column, so the
   notebook derives six categories from PM2.5 breakpoints. This is a PM2.5
   category proxy, not an official CPCB AQI; PM2.5 is excluded from predictors
   to prevent direct target leakage.
4. **Pollution anomaly detection:** seeded sample and Isolation Forest over
   PM2.5, PM10, NO2, SO2, and CO. Negative values are invalid for scoring;
   positive extremes are retained. The 2% contamination setting is an explicit
   assumption, not a verified anomaly rate. Station rates are sample-based and
   only plotted for stations with at least 50 sampled readings.
5. **City pollution clustering:** DuckDB city medians for PM2.5, PM10, NO2,
   SO2, and CO; K-Means K is selected by silhouette score. Standardized
   pollution scores rank cities only within this dataset; they are not AQI
   values and do not establish pollution causes.
6. **Cross-station generalization:** trains on some station IDs and evaluates
   on entirely held-out IDs. Station identity is excluded from the features.
   The outputs compare model performance overall and by city/station and list
   the weakest station predictions.

## Results folders

- `pollution_concentration_results/`: model metrics, cross-validation,
  predictions, diagnostics, permutation importance, and report.
- `forecasting_results/`: metrics, held-out forecasts, comparison plot,
  actual-versus-predicted and residual diagnostics, and report.
- `pollution_aqi_results/`: classification metrics, per-class report,
  confusion matrix, and report.
- `pollution_anomaly_results/`: flagged sample rows, station rates, cleaning
  statistics, plots, and report.
- `pollution_hotspot_results/`: city assignments, standardized features,
  cluster summaries, silhouette scores, hotspot ranking, plots, and report.
- `cross_station_results/`: held-out predictions, model/station/city metrics,
  poorest-station plot, and report.

Anomaly flags are candidates for review, not confirmed bad measurements.
Forecasts are station-specific unless the separate cross-station evaluation is
used. Model associations and clustering are descriptive, not causal findings.

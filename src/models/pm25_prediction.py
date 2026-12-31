from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


PM25 = "PM2.5 (µg/m³)"
RESULTS_DIR_NAME = "pm25_prediction_results"
DATA_2026_NAME = "cpcb-air-quality-2026.parquet"
NONNEGATIVE_MEASUREMENTS = [
    "PM10 (µg/m³)",
    "NO (µg/m³)",
    "NO2 (µg/m³)",
    "NOx (ppb)",
    "NH3 (µg/m³)",
    "SO2 (µg/m³)",
    "CO (mg/m³)",
    "Ozone (µg/m³)",
    "Benzene (µg/m³)",
    "Toluene (µg/m³)",
    "Xylene (µg/m³)",
    "O Xylene (µg/m³)",
    "Eth-Benzene (µg/m³)",
    "MP-Xylene (µg/m³)",
    "WS (m/s)",
    "RF (mm)",
    "TOT-RF (mm)",
    "SR (W/mt2)",
    "BP (mmHg)",
    "VWS (m/s)",
]


def find_project_root():
    candidates = [Path.cwd(), *Path.cwd().parents]
    return next(
        (
            path
            for path in candidates
            if (path / "data" / "raw" / DATA_2026_NAME).is_file()
        ),
        None,
    )


def load_pm25_data(sample_size=100_000, random_state=42, data_path=None):
    root = find_project_root()
    if root is None:
        raise FileNotFoundError(
            "Open this project from the AirQualityProject repository."
        )
    if data_path is None:
        data_path = root / "data" / "raw" / DATA_2026_NAME
    if not Path(data_path).is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    con = duckdb.connect()
    try:
        frame = con.execute(
            f"""
            SELECT *
            FROM read_parquet(?)
            WHERE "{PM25}" IS NOT NULL
              AND "{PM25}" >= 0
            USING SAMPLE {int(sample_size)} ROWS (reservoir, {int(random_state)})
            """,
            [str(data_path)],
        ).df()
    finally:
        con.close()
    return frame, root


def clean_pm25_data(frame):
    cleaned = frame.copy()
    cleaned["Timestamp"] = pd.to_datetime(
        cleaned["Timestamp"], errors="coerce", utc=True
    )
    cleaned = cleaned.loc[
        cleaned["Timestamp"].notna() & cleaned[PM25].ge(0)
    ].copy()
    cleaned = cleaned.drop_duplicates(
        subset=["Station ID", "Timestamp"], keep="first"
    )
    for column in cleaned.select_dtypes(include="number").columns:
        cleaned[column] = cleaned[column].replace([np.inf, -np.inf], np.nan)
    invalid_nonnegative = 0
    for column in NONNEGATIVE_MEASUREMENTS:
        if column in cleaned.columns:
            invalid = cleaned[column] < 0
            invalid_nonnegative += int(invalid.sum())
            cleaned.loc[invalid, column] = np.nan
    if "RH (%)" in cleaned.columns:
        invalid = ~cleaned["RH (%)"].between(0, 100) & cleaned["RH (%)"].notna()
        invalid_nonnegative += int(invalid.sum())
        cleaned.loc[invalid, "RH (%)"] = np.nan
    if "WD (deg)" in cleaned.columns:
        invalid = ~cleaned["WD (deg)"].between(0, 360) & cleaned["WD (deg)"].notna()
        invalid_nonnegative += int(invalid.sum())
        cleaned.loc[invalid, "WD (deg)"] = np.nan
    quality = pd.DataFrame(
        {
            "Check": [
                "Rows",
                "Duplicate station-timestamp rows",
                "Missing timestamps",
                "Negative PM2.5 rows",
                "Missing PM2.5 rows",
                "Physically invalid non-target measurements replaced with missing",
            ],
            "Count": [
                len(cleaned),
                int(frame.duplicated(["Station ID", "Timestamp"]).sum()),
                int(frame["Timestamp"].isna().sum()),
                int((frame[PM25] < 0).sum()),
                int(frame[PM25].isna().sum()),
                invalid_nonnegative,
            ],
        }
    )
    return cleaned, quality


def prepare_pm25_features(frame):
    result = frame.copy()
    timestamp = pd.to_datetime(result["Timestamp"], errors="coerce", utc=True)
    result["hour_sin"] = np.sin(2 * np.pi * timestamp.dt.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * timestamp.dt.hour / 24)
    result["dayofweek"] = timestamp.dt.dayofweek
    result["month"] = timestamp.dt.month

    numeric = result.select_dtypes(include="number")
    feature_columns = [
        column
        for column in numeric.columns
        if column != PM25 and "AQI" not in column.upper()
    ]
    X = numeric[feature_columns]
    y = result[PM25]
    return X, y, result, feature_columns


def pm25_eda(frame, results_dir=None):
    figures = {}
    if results_dir is not None:
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    values = frame[PM25].dropna()
    ax.hist(values.clip(upper=values.quantile(0.99)), bins=50, color="#3498DB")
    ax.set(title="PM2.5 distribution", xlabel="PM2.5 (µg/m³)", ylabel="Frequency")
    fig.tight_layout()
    if results_dir is not None:
        fig.savefig(results_dir / "pm25_distribution.png", dpi=180)
    figures["distribution"] = fig

    if "City" in frame.columns:
        city_mean = (
            frame.groupby("City", observed=True)[PM25]
            .mean()
            .dropna()
            .nlargest(15)
            .sort_values()
        )
        if not city_mean.empty:
            fig, ax = plt.subplots(figsize=(9, 6))
            ax.barh(city_mean.index, city_mean.values, color="#3498DB")
            ax.set(
                xlabel="Mean PM2.5 (µg/m³)",
                title="Top 15 Cities by Mean PM2.5",
            )
            fig.tight_layout()
            if results_dir is not None:
                fig.savefig(results_dir / "city_pm25_mean.png", dpi=180)
            figures["city"] = fig

    timestamps = pd.to_datetime(frame["Timestamp"], errors="coerce", utc=True)
    hourly = (
        pd.DataFrame({"hour": timestamps.dt.hour, "pm25": frame[PM25].to_numpy()})
        .groupby("hour")["pm25"]
        .median()
        .reindex(range(24))
    )
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hourly.index, hourly.values, marker="o", color="#E67E22")
    ax.set(
        xlabel="Hour of day",
        ylabel="Median PM2.5 (µg/m³)",
        title="Median PM2.5 by Hour",
        xticks=range(0, 24, 3),
    )
    fig.tight_layout()
    if results_dir is not None:
        fig.savefig(results_dir / "hourly_pm25_median.png", dpi=180)
    figures["hourly"] = fig

    numeric = frame.select_dtypes(include="number")
    correlations = numeric.corr(method="spearman")[PM25].drop(PM25).dropna()
    return correlations.sort_values(ascending=False), figures


def split_pm25_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )


def build_pm25_models(random_state=42):
    if XGBRegressor is None:
        raise ImportError(
            "xgboost is required for XGBoost Regression. "
            "Install it with `python -m pip install xgboost`."
        )
    return {
        "Linear Regression": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LinearRegression(),
        ),
        "Decision Tree": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            DecisionTreeRegressor(
                max_depth=12,
                min_samples_leaf=5,
                random_state=random_state,
            ),
        ),
        "XGBoost": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            XGBRegressor(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=1,
                verbosity=0,
            ),
        ),
    }


def evaluate_pm25_models(models, X_train, X_test, y_train, y_test):
    rows = []
    predictions = {}
    for name, model in models.items():
        predicted = model.predict(X_test)
        predictions[name] = predicted
        rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, predicted),
                "MSE": mean_squared_error(y_test, predicted),
                "RMSE": mean_squared_error(y_test, predicted) ** 0.5,
                "R2": r2_score(y_test, predicted),
            }
        )
    return pd.DataFrame(rows).sort_values("RMSE"), predictions


def fit_pm25_models(models, X_train, y_train):
    timings = {}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(X_train, y_train)
        timings[name] = time.perf_counter() - started
    return models, timings


def cross_validate_pm25_models(
    models, X, y, cv_splits=3, random_state=42, groups=None
):
    cv = (
        GroupKFold(n_splits=cv_splits)
        if groups is not None
        else KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    )
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "mae": "neg_mean_absolute_error",
                "mse": "neg_mean_squared_error",
                "rmse": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            groups=groups,
            n_jobs=1,
            error_score="raise",
        )
        rows.append(
            {
                "Model": name,
                "CV_MAE_mean": -scores["test_mae"].mean(),
                "CV_MAE_std": scores["test_mae"].std(),
                "CV_MSE_mean": -scores["test_mse"].mean(),
                "CV_RMSE_mean": -scores["test_rmse"].mean(),
                "CV_RMSE_std": scores["test_rmse"].std(),
                "CV_R2_mean": scores["test_r2"].mean(),
                "CV_R2_std": scores["test_r2"].std(),
            }
        )
    return pd.DataFrame(rows).sort_values("CV_RMSE_mean")


def tune_pm25_models(
    models, X_train, y_train, cv_splits=3, random_state=42, groups=None
):
    cv = (
        GroupKFold(n_splits=cv_splits)
        if groups is not None
        else KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    )
    tuned = {}
    summaries = []

    linear = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LinearRegression(),
    )
    started = time.perf_counter()
    linear.fit(X_train, y_train)
    tuned["Linear Regression"] = linear
    summaries.append(
        {
            "Model": "Linear Regression",
            "Search": "None",
            "Best parameters": "{}",
            "Best CV RMSE": np.nan,
            "Best CV RMSE std": np.nan,
            "Training_Time_Seconds": time.perf_counter() - started,
        }
    )

    started = time.perf_counter()
    decision = RandomizedSearchCV(
        make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            DecisionTreeRegressor(random_state=random_state),
        ),
        param_distributions={
            "decisiontreeregressor__max_depth": [6, 10, 14, 18, None],
            "decisiontreeregressor__min_samples_leaf": [2, 5, 10, 20],
        },
        n_iter=5,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=random_state,
        n_jobs=2,
    )
    decision.fit(X_train, y_train, groups=groups)
    tuned["Decision Tree"] = decision.best_estimator_
    summaries.append(
        {
            "Model": "Decision Tree",
            "Search": "RandomizedSearchCV",
            "Best parameters": str(decision.best_params_),
            "Best CV RMSE": -decision.best_score_,
            "Best CV RMSE std": decision.cv_results_["std_test_score"][
                decision.best_index_
            ],
            "Training_Time_Seconds": time.perf_counter() - started,
        }
    )

    if XGBRegressor is not None:
        started = time.perf_counter()
        xgb = RandomizedSearchCV(
            make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=random_state,
                    n_jobs=1,
                    verbosity=0,
                ),
            ),
            param_distributions={
                "xgbregressor__n_estimators": [100, 150, 250],
                "xgbregressor__max_depth": [3, 4, 6, 8],
                "xgbregressor__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "xgbregressor__subsample": [0.7, 0.85, 1.0],
                "xgbregressor__colsample_bytree": [0.7, 0.85, 1.0],
                "xgbregressor__min_child_weight": [1, 3, 5],
            },
            n_iter=4,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            random_state=random_state,
            n_jobs=2,
        )
        xgb.fit(X_train, y_train, groups=groups)
        tuned["XGBoost"] = xgb.best_estimator_
        summaries.append(
            {
                "Model": "XGBoost",
                "Search": "RandomizedSearchCV",
                "Best parameters": str(xgb.best_params_),
                "Best CV RMSE": -xgb.best_score_,
                "Best CV RMSE std": xgb.cv_results_["std_test_score"][
                    xgb.best_index_
                ],
                "Training_Time_Seconds": time.perf_counter() - started,
            }
        )

    return tuned, pd.DataFrame(summaries)


def run_pm25_prediction(
    sample_size=100_000,
    test_size=0.2,
    random_state=42,
    data_path=None,
):
    frame, root = load_pm25_data(sample_size, random_state, data_path)
    frame, quality = clean_pm25_data(frame)
    X, y, engineered, feature_columns = prepare_pm25_features(frame)
    X_train, X_test, y_train, y_test = split_pm25_data(
        X, y, test_size=test_size, random_state=random_state
    )

    base_models = build_pm25_models(random_state)
    train_groups = frame.loc[X_train.index, "Station ID"].fillna("Unknown").astype(str)
    tuned_models, tuning_report = tune_pm25_models(
        base_models,
        X_train,
        y_train,
        cv_splits=3,
        random_state=random_state,
        groups=train_groups,
    )
    cv_report = cross_validate_pm25_models(
        tuned_models,
        X_train,
        y_train,
        cv_splits=3,
        random_state=random_state,
        groups=train_groups,
    )
    metrics, predictions = evaluate_pm25_models(
        tuned_models, X_train, X_test, y_train, y_test
    )
    training_metrics = []
    for name, model in tuned_models.items():
        train_pred = model.predict(X_train)
        test_pred = predictions[name]
        training_metrics.append(
            {
                "Model": name,
                "Train_RMSE": mean_squared_error(y_train, train_pred) ** 0.5,
                "Train_R2": r2_score(y_train, train_pred),
                "Test_RMSE": mean_squared_error(y_test, test_pred) ** 0.5,
                "Test_R2": r2_score(y_test, test_pred),
                "Training_Time_Seconds": float(
                    tuning_report.set_index("Model")
                    .loc[name, "Training_Time_Seconds"]
                ),
            }
        )
    generalisation = pd.DataFrame(training_metrics)
    metrics = metrics.merge(
        cv_report[["Model", "CV_RMSE_mean", "CV_RMSE_std", "CV_R2_mean"]],
        on="Model",
        how="left",
    )
    metrics = metrics.merge(
        generalisation[
            [
                "Model",
                "Train_RMSE",
                "Train_R2",
                "Test_RMSE",
                "Test_R2",
                "Training_Time_Seconds",
            ]
        ],
        on="Model",
        how="left",
    )
    best_name = str(metrics.iloc[0]["Model"])
    best_predictions = predictions[best_name]

    results_dir = root / RESULTS_DIR_NAME
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(results_dir / "model_comparison.csv", index=False)
    cv_report.to_csv(results_dir / "cross_validation.csv", index=False)
    tuning_report.to_csv(results_dir / "hyperparameter_tuning.csv", index=False)
    generalisation.to_csv(results_dir / "training_testing_comparison.csv", index=False)
    quality.to_csv(results_dir / "data_quality_report.csv", index=False)

    importance_sample = min(2000, len(X_test))
    importance = permutation_importance(
        tuned_models[best_name],
        X_test.iloc[:importance_sample],
        y_test.iloc[:importance_sample],
        n_repeats=3,
        random_state=random_state,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": importance.importances_mean,
            "Importance_Std": importance.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)
    importance_frame.to_csv(
        results_dir / "feature_importance.csv", index=False
    )

    metadata_columns = [
        column
        for column in ["State", "City", "Station ID", "Timestamp"]
        if column in frame.columns
    ]
    metadata = frame.loc[X_test.index, metadata_columns].copy()
    prediction_frame = metadata.copy()
    prediction_frame["Actual_PM25"] = y_test.to_numpy()
    prediction_frame["Predicted_PM25"] = best_predictions
    prediction_frame["Residual"] = (
        prediction_frame["Actual_PM25"] - prediction_frame["Predicted_PM25"]
    )
    prediction_frame["Model"] = best_name
    prediction_frame.to_csv(results_dir / "best_model_predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(metrics["Model"], metrics["RMSE"], color="#3498DB")
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (µg/m³)")
    ax.set_title("PM2.5 prediction model comparison")
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_test, best_predictions, s=12, alpha=0.35)
    bounds = [
        min(float(y_test.min()), float(best_predictions.min())),
        max(float(y_test.max()), float(best_predictions.max())),
    ]
    ax.plot(bounds, bounds, "--", color="#C0392B")
    ax.set(
        xlabel="Actual PM2.5 (µg/m³)",
        ylabel="Predicted PM2.5 (µg/m³)",
        title=f"Actual vs predicted - {best_name}",
    )
    fig.tight_layout()
    fig.savefig(results_dir / "actual_vs_predicted.png", dpi=180)
    plt.close(fig)

    top_importance = importance_frame.head(20).sort_values("Importance_Mean")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(
        top_importance["Feature"],
        top_importance["Importance_Mean"],
        xerr=top_importance["Importance_Std"],
        color="#2E86C1",
    )
    ax.set(
        xlabel="Increase in RMSE when permuted",
        title=f"Permutation feature importance - {best_name}",
    )
    fig.tight_layout()
    fig.savefig(results_dir / "feature_importance.png", dpi=180)
    plt.close(fig)

    residuals = y_test.to_numpy() - best_predictions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(residuals, bins=50, color="#3498DB", edgecolor="white")
    axes[0].axvline(0, color="#C0392B", linestyle="--")
    axes[0].set(
        title="Residual distribution",
        xlabel="Actual - predicted (µg/m³)",
    )
    axes[1].scatter(best_predictions, residuals, s=12, alpha=0.35)
    axes[1].axhline(0, color="#C0392B", linestyle="--")
    axes[1].set(
        title="Residuals vs predicted",
        xlabel="Predicted PM2.5 (µg/m³)",
        ylabel="Residual (µg/m³)",
    )
    fig.tight_layout()
    fig.savefig(results_dir / "residual_diagnostics.png", dpi=180)
    plt.close(fig)

    report = [
        "# PM2.5 prediction using machine learning",
        "",
        "## Project overview",
        "This project predicts PM2.5 concentration using the CPCB Air Quality Dataset (2026).",
        "",
        "## Models",
        "1. Linear Regression",
        "2. Decision Tree Regression",
        "3. XGBoost Regression",
        "",
        "## Evaluation",
        f"- Source: `{Path(data_path).relative_to(root)}`",
        f"- Sample rows: {len(frame):,}",
        f"- Training/test rows: {len(X_train):,}/{len(X_test):,}",
        f"- Feature count: {X.shape[1]}",
        f"- Random state: {random_state}",
        f"- Best model by RMSE: `{best_name}`",
        "",
        "```text",
        metrics.to_string(index=False),
        "```",
    ]
    (results_dir / "pm25_prediction_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    return metrics

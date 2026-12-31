from datetime import datetime, time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.app.config import ANALYTIC_COLUMNS
from frontend.api_client import APIError, api_get, api_post


st.set_page_config(
    page_title="AirScope India | CPCB 2026",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(20, 35, 54, .92), rgba(15, 25, 39, .92));
        border: 1px solid rgba(148, 163, 184, .17);
        padding: 18px 20px; border-radius: 14px;
    }
    .hero {
        padding: 1.3rem 1.5rem; border-radius: 16px;
        background: linear-gradient(120deg, #10243a, #163d49);
        border: 1px solid rgba(148, 163, 184, .2); margin-bottom: 1rem;
    }
    .muted {color: #a7b3c2; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def get_json(path, params=None):
    return api_get(path, params=params)


def query_filters(state=None, city=None, start=None, end=None):
    return {
        "state": state,
        "city": city,
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
    }


def format_concentration(value):
    return f"{value:.1f} µg/m³" if value is not None else "No readings"


def page_header(title, description):
    st.markdown(
        f'<div class="hero"><h1 style="margin:0">{title}</h1>'
        f'<p class="muted" style="margin:.45rem 0 0">{description}</p></div>',
        unsafe_allow_html=True,
    )


def get_dashboard_filters():
    try:
        city_response = get_json("/api/analytics/cities", {"limit": 2000})
    except APIError as exc:
        st.error(str(exc))
        st.stop()
    city_rows = city_response.get("data", [])
    states = sorted({row["state"] for row in city_rows if row.get("state")})
    state_choice = st.sidebar.selectbox("State / UT", ["All states", *states])
    state = None if state_choice == "All states" else state_choice
    available_cities = sorted(
        {
            row["city"]
            for row in city_rows
            if row.get("city") and (state is None or row.get("state") == state)
        }
    )
    city_choice = st.sidebar.selectbox("City", ["All cities", *available_cities])
    city = None if city_choice == "All cities" else city_choice
    try:
        coverage = get_json("/api/dashboard/summary")
    except APIError as exc:
        st.error(str(exc))
        st.stop()
    date_range = None
    if coverage.get("first_observation") and coverage.get("last_observation"):
        first_day = pd.Timestamp(coverage["first_observation"]).date()
        last_day = pd.Timestamp(coverage["last_observation"]).date()
        st.sidebar.markdown("#### Observation dates")
        date_range = st.sidebar.date_input(
            "Date range",
            value=(first_day, last_day),
            min_value=first_day,
            max_value=last_day,
        )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
    else:
        start, end = None, None
    return state, city, start, end


def render_dashboard():
    page_header(
        "Indian Air Quality Dashboard",
        "CPCB 2026 observations · Filter, explore, and compare air-quality measurements.",
    )
    state, city, start, end = get_dashboard_filters()
    params = query_filters(state=state, city=city, start=start, end=end)
    with st.spinner("Querying CPCB Parquet data..."):
        summary = get_json("/api/dashboard/summary", params)
    cols = st.columns(4)
    cols[0].metric("Observations", f"{summary['observation_count']:,}")
    cols[1].metric("Stations", f"{summary['station_count']:,}")
    cols[2].metric("Cities", f"{summary['city_count']:,}")
    cols[3].metric(
        "Mean PM2.5",
        (
            f"{summary['pm25_mean']:.1f} µg/m³"
            if summary["pm25_mean"] is not None
            else "No readings"
        ),
    )
    st.caption(
        f"PM2.5 median: {format_concentration(summary['pm25_median'])} · "
        f"P90: {format_concentration(summary['pm25_p90'])} · "
        f"Missing: {summary['pm25_missing_percent']:.2f}% · "
        f"{summary['first_observation']} to {summary['last_observation']}"
    )

    c1, c2 = st.columns([1.45, 1])
    with c1:
        pollutant = st.selectbox("Trend measurement", ANALYTIC_COLUMNS, key="dash_pollutant")
        granularity = st.selectbox(
            "Time aggregation", ["day", "week", "month"], key="dash_granularity"
        )
        trend_params = {
            **params,
            "pollutant": pollutant,
            "granularity": granularity,
        }
        trends = get_json("/api/analytics/trends", trend_params)["data"]
        trend_frame = pd.DataFrame(trends)
        if not trend_frame.empty:
            fig = px.line(
                trend_frame,
                x="period",
                y="median",
                title=f"{pollutant} · median by {granularity}",
                markers=True,
            )
            fig.update_layout(xaxis_title="Observation period", yaxis_title=pollutant)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        city_rows = get_json(
            "/api/analytics/cities",
            {**query_filters(state=state, start=start, end=end), "limit": 25},
        )["data"]
        city_frame = pd.DataFrame(city_rows).dropna(subset=["pm25_median"])
        if not city_frame.empty:
            city_frame = city_frame.sort_values("pm25_median").tail(15)
            fig = px.bar(
                city_frame,
                x="pm25_median",
                y="city",
                color="state",
                orientation="h",
                title="Cities with highest median PM2.5",
                hover_data=["stations", "observations"],
            )
            fig.update_layout(xaxis_title="PM2.5 (µg/m³)", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

    st.info(
        "The verified 2026 Parquet schema contains no latitude/longitude columns; "
        "a map is not shown rather than inventing coordinates."
    )


def render_eda():
    page_header(
        "Exploratory Data Analysis",
        "Distributions, missingness, outlier screening, pollutant associations, and location/time patterns.",
    )
    state, city, start, end = get_dashboard_filters()
    params = query_filters(state=state, city=city, start=start, end=end)
    with st.spinner("Summarising measurements with DuckDB..."):
        result = get_json("/api/analytics/pollutants", params)
    frame = pd.DataFrame(result["metrics"])
    if frame.empty:
        st.warning("No measurements matched these filters.")
        return

    display_frame = frame[
        [
            "pollutant",
            "available",
            "missing_percent",
            "iqr_outlier_count",
            "mean",
            "median",
            "p05",
            "p95",
        ]
    ].copy()
    st.subheader("Measurement quality and distribution summary")
    st.caption(
        "Percentiles and IQR bounds are approximate quantiles computed over the full filtered dataset; "
        "outlier counts use those bounds."
    )
    st.dataframe(
        display_frame.style.format(
            {
                "missing_percent": "{:.2f}%",
                "iqr_outlier_count": "{:,.0f}",
                "mean": "{:.2f}",
                "median": "{:.2f}",
                "p05": "{:.2f}",
                "p95": "{:.2f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )
    left, right = st.columns(2)
    with left:
        missing_fig = px.bar(
            frame.sort_values("missing_percent", ascending=True),
            x="missing_percent",
            y="pollutant",
            orientation="h",
            title="Missing values by measurement",
            labels={"missing_percent": "Missing (%)", "pollutant": ""},
        )
        st.plotly_chart(missing_fig, use_container_width=True)
    with right:
        range_frame = frame.dropna(subset=["p05", "p25", "median", "p75", "p95"])
        range_fig = go.Figure()
        range_fig.add_trace(
            go.Scatter(
                x=range_frame["pollutant"],
                y=range_frame["p95"],
                mode="markers",
                name="P95",
            )
        )
        range_fig.add_trace(
            go.Scatter(
                x=range_frame["pollutant"],
                y=range_frame["median"],
                mode="markers",
                name="Median",
            )
        )
        range_fig.add_trace(
            go.Scatter(
                x=range_frame["pollutant"],
                y=range_frame["p05"],
                mode="markers",
                name="P05",
            )
        )
        range_fig.update_layout(
            title="Observed distribution percentiles",
            xaxis_title="Measurement",
            yaxis_title="Concentration / sensor reading",
        )
        st.plotly_chart(range_fig, use_container_width=True)

    st.subheader("PM2.5 correlation and screening")
    correlations = result.get("pm25_correlations", {})
    corr_frame = pd.DataFrame(
        [{"measurement": key, "pearson_corr": value}
         for key, value in correlations.items() if value is not None]
    ).sort_values("pearson_corr", ascending=False)
    st.caption(
        "Pearson correlation is calculated directly by DuckDB on the filtered observations. "
        "Correlation is association, not causation."
    )
    corr_fig = px.bar(
        corr_frame,
        x="pearson_corr",
        y="measurement",
        orientation="h",
        title="Pearson correlation with PM2.5",
        color="pearson_corr",
        color_continuous_scale="RdBu",
        range_color=[-1, 1],
    )
    st.plotly_chart(corr_fig, use_container_width=True)
    pm_row = frame.loc[frame["pollutant"] == "PM2.5 (µg/m³)"]
    if not pm_row.empty:
        row = pm_row.iloc[0]
        st.caption(
            "IQR screening bounds for PM2.5: "
            f"{row['iqr_lower']:.2f}–{row['iqr_upper']:.2f} µg/m³. "
            "These are review thresholds only; extreme observed values are retained."
        )

    st.subheader("City and time views")
    city_rows = get_json(
        "/api/analytics/cities",
        {**query_filters(state=state, start=start, end=end), "limit": 40},
    )["data"]
    city_frame = pd.DataFrame(city_rows)
    if not city_frame.empty:
        city_plot = px.bar(
            city_frame.sort_values("pm25_median"),
            x="pm25_median",
            y="city",
            color="state",
            orientation="h",
            title="City PM2.5 median comparison",
            hover_data=["observations", "stations"],
        )
        st.plotly_chart(city_plot, use_container_width=True)
    hourly = get_json(
        "/api/analytics/trends",
        {**params, "pollutant": "PM2.5 (µg/m³)", "granularity": "day"},
    )["data"]
    st.caption(
        "Use the Dashboard page to change trend granularity; this panel summarizes daily PM2.5."
    )
    if hourly:
        trend_fig = px.line(
            pd.DataFrame(hourly),
            x="period",
            y="median",
            title="Daily median PM2.5",
            labels={"period": "Date", "median": "Median PM2.5 (µg/m³)"},
        )
        st.plotly_chart(trend_fig, use_container_width=True)


def render_prediction():
    page_header(
        "PM2.5 Prediction",
        "Submit measured CPCB predictors to all three loaded models. No model is retrained for requests.",
    )
    try:
        comparison = get_json("/api/models/compare")
    except APIError as exc:
        st.error(str(exc))
        return
    schema = comparison["input_schema"]
    group_names = list(dict.fromkeys(item["category"] for item in schema))
    default_timestamp = pd.Timestamp(comparison["default_timestamp"])
    with st.form("pm25_prediction_form"):
        date_col, time_col = st.columns(2)
        chosen_date = date_col.date_input(
            "Measurement date (dataset timezone)",
            value=default_timestamp.date(),
        )
        chosen_time = time_col.time_input(
            "Measurement time (dataset timezone)",
            value=default_timestamp.time().replace(tzinfo=None),
        )
        values = {}
        for group in group_names:
            st.markdown(f"#### {group}")
            fields = [item for item in schema if item["category"] == group]
            columns = st.columns(3)
            for index, field in enumerate(fields):
                values[field["name"]] = columns[index % 3].number_input(
                    field["name"],
                    value=float(field["default"]),
                    step=0.1,
                    format="%.3f",
                    help=f"Unit: {field['unit']}",
                    key=f"predict_{field['name']}",
                )
        model_options = [
            "Recommended model",
            *[row["Model"] for row in comparison["comparison"]],
        ]
        selected_model = st.selectbox("Result focus", model_options)
        submit = st.form_submit_button("Predict PM2.5", type="primary")
    if submit:
        timestamp = datetime.combine(chosen_date, chosen_time).isoformat()
        try:
            result = api_post(
                "/api/predict",
                json={"timestamp": timestamp, "features": values},
            )
        except APIError as exc:
            st.error(str(exc))
            return
        prediction_rows = [
            {"Model": name, "Predicted PM2.5 (µg/m³)": value}
            for name, value in result["predictions"].items()
        ]
        result_frame = pd.DataFrame(prediction_rows)
        focus = (
            result["recommended_model"]
            if selected_model == "Recommended model"
            else selected_model
        )
        focus_value = result["predictions"][focus]
        st.success(
            f"{focus}: {focus_value:.2f} µg/m³ · "
            f"best cross-validation model: {result['recommended_model']}"
        )
        st.dataframe(result_frame, use_container_width=True, hide_index=True)
        fig = px.bar(
            result_frame,
            x="Model",
            y="Predicted PM2.5 (µg/m³)",
            color="Model",
            title="Model predictions for the same measurement input",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "These are model estimates from same-time sensor measurements, not future forecasts."
        )


def render_model_comparison():
    page_header(
        "Model Comparison",
        "Station-held-out evaluation, grouped cross-validation, prediction diagnostics, and permutation importance.",
    )
    try:
        response = get_json("/api/models/compare")
    except APIError as exc:
        st.error(str(exc))
        return

    st.caption(
        f"Source: {response['source_dataset']} · "
        f"Training rows: {response['train_rows']:,} · "
        f"Test rows: {response['test_rows']:,} · "
        f"Train/test stations: {response['train_stations']:,}/{response['test_stations']:,} · "
        f"Recommended by grouped CV: {response['best_model']}"
    )
    metrics = pd.DataFrame(response["comparison"])
    st.dataframe(
        metrics.style.format(precision=3, na_rep="—"),
        use_container_width=True,
        hide_index=True,
    )
    left, right = st.columns(2)
    with left:
        cv_plot = metrics.melt(
            id_vars="Model",
            value_vars=["RMSE", "CV_RMSE_mean"],
            var_name="Evaluation",
            value_name="RMSE (µg/m³)",
        )
        fig = px.bar(
            cv_plot,
            x="Model",
            y="RMSE (µg/m³)",
            color="Evaluation",
            barmode="group",
            title="Held-out and grouped cross-validation RMSE",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        if {"Train_RMSE", "RMSE"}.issubset(metrics.columns):
            performance = metrics.melt(
                id_vars="Model",
                value_vars=["Train_RMSE", "RMSE"],
                var_name="Split",
                value_name="RMSE (µg/m³)",
            )
            performance["Split"] = performance["Split"].replace(
                {"Train_RMSE": "Training", "RMSE": "Held-out test"}
            )
            fig = px.bar(
                performance,
                x="Model",
                y="RMSE (µg/m³)",
                color="Split",
                barmode="group",
                title="Training versus held-out RMSE",
            )
            st.plotly_chart(fig, use_container_width=True)

    predictions = pd.DataFrame(response["predictions"])
    if not predictions.empty:
        model = st.selectbox(
            "Diagnostic model",
            sorted(predictions["Model"].unique()),
            key="diagnostic_model",
        )
        selected = predictions.loc[predictions["Model"] == model]
        left, right = st.columns(2)
        with left:
            fig = px.scatter(
                selected,
                x="Actual_PM25",
                y="Predicted_PM25",
                title=f"Actual versus predicted · {model}",
                labels={
                    "Actual_PM25": "Actual PM2.5 (µg/m³)",
                    "Predicted_PM25": "Predicted PM2.5 (µg/m³)",
                },
                opacity=0.55,
            )
            extent = [
                min(selected["Actual_PM25"].min(), selected["Predicted_PM25"].min()),
                max(selected["Actual_PM25"].max(), selected["Predicted_PM25"].max()),
            ]
            fig.add_shape(
                type="line",
                x0=extent[0],
                y0=extent[0],
                x1=extent[1],
                y1=extent[1],
                line={"dash": "dash", "color": "#e57373"},
            )
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.scatter(
                selected,
                x="Predicted_PM25",
                y="Residual",
                title=f"Residuals versus prediction · {model}",
                labels={
                    "Predicted_PM25": "Predicted PM2.5 (µg/m³)",
                    "Residual": "Actual − predicted (µg/m³)",
                },
                opacity=0.55,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="#e57373")
            st.plotly_chart(fig, use_container_width=True)

    importance = pd.DataFrame(response["feature_importance"])
    if not importance.empty:
        fig = px.bar(
            importance.sort_values("Importance_Mean"),
            x="Importance_Mean",
            y="Feature",
            orientation="h",
            error_x="Importance_Std",
            title="Permutation feature importance on held-out stations",
            labels={
                "Importance_Mean": "Increase in RMSE when shuffled",
                "Feature": "",
            },
        )
        st.plotly_chart(fig, use_container_width=True)


def main():
    st.sidebar.markdown("## 🌫️ AirScope India")
    st.sidebar.caption("CPCB 2026 · Air quality analytics")
    page = st.sidebar.radio(
        "Navigate",
        ["Dashboard", "Exploratory analysis", "PM2.5 prediction", "Model comparison"],
    )
    try:
        health = get_json("/api/health")
    except APIError as exc:
        st.error(str(exc))
        st.info("Start the API with `python -m uvicorn backend.app.main:app --reload`.")
        st.stop()
    st.sidebar.caption(
        "API connected" if health["dataset_available"] else "Dataset unavailable"
    )
    if not health["dataset_available"]:
        st.error("Backend cannot find the CPCB 2026 Parquet dataset.")
        st.stop()

    if page == "Dashboard":
        render_dashboard()
    elif page == "Exploratory analysis":
        render_eda()
    elif page == "PM2.5 prediction":
        render_prediction()
    else:
        render_model_comparison()

    with st.sidebar.expander("About this project"):
        st.caption(
            "Data remains on the backend. The verified source schema has no "
            "latitude/longitude fields, so no map is fabricated."
        )


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

warnings = __import__("warnings")

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", None)
sns.set_theme(style="whitegrid")


def run_eda(data_path=None, city="Mumbai"):
    candidates = [Path.cwd(), *Path.cwd().parents]
    root = next(
        (
            path
            for path in candidates
            if (path / "data" / "processed" / "combined_air_quality.parquet").is_file()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError("Open this project from the AirQualityProject repository.")
    if data_path is None:
        data_path = root / "data" / "raw" / "cpcb-air-quality-2026.parquet"
    df = pd.read_parquet(data_path, engine="pyarrow")
    import duckdb
    import warnings
    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pyarrow.parquet as pq

    from scipy import stats
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    warnings.filterwarnings('ignore')

    pd.set_option('display.max_columns', None)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.width', None)

    sns.set_theme(style="whitegrid")

    print("All libraries imported successfully.")




    df.head()

    df.columns,len(df.columns)

    df['State'].unique(),len(df['State'].unique())


    # Separate column types
    num_cols = df.select_dtypes(include="number").columns.tolist()

    text_cols = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    date_cols = df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns.tolist()

    # Pollutant columns
    particles = ["PM2.5 (µg/m³)", "PM10 (µg/m³)"]

    gases = [
        "NO2 (µg/m³)",
        "SO2 (µg/m³)",
        "CO (mg/m³)",
        "Ozone (µg/m³)",
        "NH3 (µg/m³)"
    ]

    main_pollutants = particles + gases

    print("Text columns:", len(text_cols))
    print("Date columns:", len(date_cols))
    print("Numeric columns:", len(num_cols))
    print("Main pollutants available:",
          len([c for c in main_pollutants if c in df.columns]))

    # Basic statistics
    display(df[num_cols].describe().T.round(2))

    # Create a unique station-level dataset
    stations = (
        df[["State", "City", "Station ID"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Calculate cities and monitoring stations per state
    state_summary = (
        stations.groupby("State")
        .agg(
            Cities=("City", "nunique"),
            Stations=("Station ID", "nunique")
        )
    )

    # Calculate total records per state
    state_rows = df.groupby("State").size().rename("Rows")

    # Combine both summaries
    state_summary = (
        state_summary
        .join(state_rows)
        .sort_values("Cities", ascending=False)
    )

    display(state_summary)

    BLUE = "#3498DB"
    ORANGE = "#E67E22"
    AQUA = "#1ABC9C"

    fig, axes = plt.subplots(1, 2, figsize=(16, 12))

    for ax, col, color in zip(
        axes,
        ["Cities", "Stations"],
        [BLUE, ORANGE]
    ):
        s = state_summary[col].sort_values()

        bars = ax.barh(
            s.index,
            s.values,
            color=color,
            height=0.7
        )

        ax.bar_label(
            bars,
            padding=3,
            fontsize=9,
            color="#666666"
        )

        ax.set_title(f"{col} per State / UT", fontsize=13)
        ax.set_xlabel(f"Number of {col}")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)

    plt.suptitle(
        "Geographical Distribution of CPCB Monitoring Network",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.show()

    # Display cities monitored in each state

    for state, group in stations.groupby("State", sort=True):

        cities = sorted(group["City"].dropna().unique())

        print("=" * 70)
        print(f"STATE: {state}")
        print(f"TOTAL CITIES: {len(cities)}")
        print("-" * 70)

        for i, city in enumerate(cities, 1):
            print(f"{i}. {city}")

        print()

    # Can change it to any state
    STATE = "Uttar Pradesh"
    (stations[stations["State"] == STATE].groupby("City")["Station ID"].nunique()
     .sort_values(ascending=False).rename("Stations").to_frame())

    top = stations.groupby("City")["Station ID"].nunique().nlargest(15).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(top.index, top.values, color=BLUE, height=0.7)
    ax.bar_label(bars, padding=3, color="#666666")
    ax.set_title("15 cities with the most monitoring stations")
    ax.set_xticks([]); ax.spines[["bottom", "left"]].set_visible(False)
    plt.show()

    # Calculate missing values
    missing_count = df[num_cols].isna().sum()
    missing_percentage = df[num_cols].isna().mean() * 100
    available_count = df[num_cols].notna().sum()

    # Create summary table
    missing_summary = pd.DataFrame({
        "Missing Values": missing_count,
        "Missing Percentage (%)": missing_percentage.round(2),
        "Available Values": available_count
    }).sort_values("Missing Percentage (%)", ascending=False)

    display(missing_summary)

    # Overall missing data
    total_cells = df[num_cols].size
    total_missing = df[num_cols].isna().sum().sum()
    total_available = total_cells - total_missing

    print("=" * 55)
    print("OVERALL MISSING DATA SUMMARY")
    print("=" * 55)
    print(f"Total numerical cells: {total_cells:,}")
    print(f"Missing cells:         {total_missing:,}")
    print(f"Available cells:       {total_available:,}")
    print(f"Missing percentage:    {total_missing / total_cells * 100:.2f}%")
    print(f"Available percentage:  {total_available / total_cells * 100:.2f}%")

    # Visualisation
    missing = missing_percentage.sort_values()

    fig, ax = plt.subplots(figsize=(10, 9))

    bars = ax.barh(missing.index, missing.values, color=BLUE, height=0.7)

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9,
        color="#666666"
    )

    ax.set_title("Missing Values per Numerical Column", fontsize=14)
    ax.set_xlabel("Missing Data (%)")
    ax.set_xlim(0, 105)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.show()

    # Random sample for distribution analysis
    sample = df.sample(
        n=min(200_000, len(df)),
        random_state=42
    )

    # Keep only available pollutant columns
    available_pollutants = [
        col for col in main_pollutants
        if col in sample.columns
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))

    for ax, col in zip(axes.flat, available_pollutants):

        v = sample[col].dropna()

        # Remove infinite values
        v = v[np.isfinite(v)]

        if len(v) == 0:
            ax.set_title(f"{col} (No valid data)")
            continue

        # Exclude the top 1% for clearer visualisation
        cutoff = v.quantile(0.99)
        filtered = v[v <= cutoff]

        # Histogram
        ax.hist(
            filtered,
            bins=40,
            color=BLUE,
            edgecolor="white",
            alpha=0.85
        )

        # Median line
        ax.axvline(
            v.median(),
            color=ORANGE,
            linewidth=2,
            label=f"Median: {v.median():.2f}"
        )

        ax.set_title(col, fontsize=11)
        ax.set_xlabel("Concentration")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    # Hide unused plots
    for ax in axes.flat[len(available_pollutants):]:
        ax.axis("off")

    fig.suptitle(
        "Distribution of Air Pollutants\n"
        "(Orange line = Median, top 1% excluded from histogram)",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.show()

    # Month labels
    MONTHS = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    # Check available particle columns
    available_particles = [
        col for col in particles if col in df.columns
    ]

    # Calculate monthly median
    monthly = (
        df.groupby(df["Timestamp"].dt.month)[available_particles]
        .median()
        .reindex(range(1, 13))
    )

    # Plot
    fig, ax = plt.subplots(figsize=(11, 5))

    for col, color in zip(
        available_particles,
        [BLUE, ORANGE]
    ):
        ax.plot(
            monthly.index,
            monthly[col],
            color=color,
            linewidth=2,
            marker="o",
            markersize=6,
            label=col
        )

    ax.set_xticks(range(1, 13), MONTHS)
    ax.set_ylim(bottom=0)

    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)

    ax.set_title(
        "Median Particle Pollution by Month (All Stations)",
        fontsize=13,
        fontweight="bold"
    )

    ax.set_ylabel("Concentration (µg/m³)")
    ax.set_xlabel("Month")

    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()

    # Pollutants to analyse
    hourly_pollutants = [
        "PM2.5 (µg/m³)",
        "NO2 (µg/m³)",
        "Ozone (µg/m³)"
    ]

    # Keep only available columns
    available_pollutants = [
        col for col in hourly_pollutants
        if col in df.columns
    ]

    # Calculate hourly average pollution
    hourly = (
        df.groupby(df["Timestamp"].dt.hour)[available_pollutants]
        .mean()
        .reindex(range(24))
    )

    # Plot
    fig, ax = plt.subplots(figsize=(12, 5))

    for col, color in zip(
        available_pollutants,
        [BLUE, ORANGE, AQUA]
    ):
        ax.plot(
            hourly.index,
            hourly[col],
            color=color,
            linewidth=2,
            marker="o",
            markersize=4,
            label=col
        )

    # Formatting
    ax.set_xticks(
        range(0, 24, 3),
        [f"{h:02d}:00" for h in range(0, 24, 3)]
    )

    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.2)

    ax.legend(frameon=False, ncol=3, loc="best")

    ax.set_title(
        "Average Air Pollution by Hour of Day",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Average Concentration (µg/m³)")

    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.show()

    slots = df["Timestamp"].nunique()
    coverage = (df.groupby("Station ID")["Timestamp"].nunique() / slots) * 100
    good_ids = coverage[coverage >= 75].index
    pm = (df[df["Station ID"].isin(good_ids)].groupby("Station ID", observed=True)["PM2.5 (µg/m³)"]
          .agg(["mean", "count"]))
    pm = pm[pm["count"] >= 0.5 * slots]               # PM2.5 itself must also be there half the time
    pm.index = pm.index.astype(str)
    station_pm = stations.set_index("Station ID").join(pm["mean"].rename("PM2.5"), how="inner")

    def rank(by):
        return station_pm.groupby(by)["PM2.5"].agg(["mean", "size"]).sort_values("mean")

    fig, axes = plt.subplots(1, 2, figsize=(15, 9))
    for ax, by, title in [(axes[0], "State", "Average PM2.5 by state / UT"), (axes[1], "City", "20 cities with the highest average PM2.5")]:
        r = rank(by).tail(20) if by == "City" else rank(by)
        bars = ax.barh([f"{n} ({s})" for n, s in zip(r.index, r["size"])], r["mean"], color=BLUE, height=0.7)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9, color="#666666")
        ax.set_title(title); ax.set_xticks([]); ax.spines[["bottom", "left"]].set_visible(False)
        ax.set_xlabel("µg/m³ (number of stations in brackets)")
    plt.tight_layout()
    plt.show()

    good_data = df[df["Station ID"].isin(good_ids)]
    heat = (good_data.groupby(["State", good_data["Timestamp"].dt.month], observed=True)["PM2.5 (µg/m³)"]
            .median().unstack())
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
    heat.columns = [MONTHS[i-1] for i in heat.columns]

    fig, ax = plt.subplots(figsize=(11, 10))
    sns.heatmap(heat, cmap=sns.light_palette("#0e3d7e", as_cmap=True), annot=True, fmt=".0f", annot_kws={"size": 9},
                linewidths=2, linecolor="white", cbar_kws={"label": "Median PM2.5 (µg/m³)"}, ax=ax)
    ax.set_title("Median PM2.5 by state and month"); ax.set_ylabel("")
    plt.show()  

    corr_cols = main_pollutants + ["AT (°C)", "RH (%)", "WS (m/s)", "SR (W/mt2)"]
    corr = sample[corr_cols].corr(method="spearman")   # Spearman copes better with skewed data
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, cmap=sns.diverging_palette(250, 15, s=80, l=50, center="light", as_cmap=True),
                vmin=-1, vmax=1, annot=True, fmt=".2f", linewidths=2, linecolor="white", ax=ax)
    ax.set_title("Correlation between pollutants and weather")
    plt.show()

    CITY = city

    city = df[df["City"] == CITY]
    daily = city.groupby(city["Timestamp"].dt.floor("D"))["PM2.5 (µg/m³)"].mean()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily.index, daily.values, color=BLUE, lw=1.5)
    ax.axhline(60, color="#666666", ls="--", lw=1)
    ax.set_ylim(0); ax.set_ylabel("µg/m³"); ax.set_title(f"Daily average PM2.5 in {CITY}")
    plt.show()
    print(f"{CITY}: {city['Station ID'].nunique()} stations | {(daily > 60).sum()} of {daily.notna().sum()} days above 60 µg/m³")

    # Register dataframe with DuckDB
    duckdb.register("air_quality", df)

    # Total number of records
    total_records = len(df)

    # Check duplicate station-timestamp combinations
    duplicate_query = """
    SELECT
        COUNT(*) AS total_records,
        COUNT(DISTINCT ("Station ID", "Timestamp")) AS unique_observations,
        COUNT(*) - COUNT(DISTINCT ("Station ID", "Timestamp"))
            AS duplicate_observations
    FROM air_quality
    """

    duplicate_results = duckdb.query(duplicate_query).df()

    display(duplicate_results)

    # Calculate percentage
    duplicate_count = duplicate_results.loc[0, "duplicate_observations"]

    duplicate_percentage = (
        duplicate_count / total_records
    ) * 100

    print(f"Total Records: {total_records:,}")
    print(f"Duplicate Observations: {duplicate_count:,}")
    print(f"Duplicate Percentage: {duplicate_percentage:.4f}%")

    # Metadata columns
    metadata_cols = [
        "Station ID",
        "State",
        "City",
        "Station Name"
    ]

    metadata_results = []

    for col in metadata_cols:

        missing = df[col].isna().sum()

        blank = (
            df[col].astype("string").str.strip().eq("").sum()
        )

        metadata_results.append({
            "Column": col,
            "Missing Values": missing,
            "Blank Values": blank,
            "Missing Percentage (%)": round(
                (missing + blank) / len(df) * 100, 2
            )
        })

    metadata_summary = pd.DataFrame(metadata_results)

    display(metadata_summary)

    # Define columns where negative values are suspicious
    non_negative_cols = [
        "PM2.5 (µg/m³)",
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
        "SR (W/mt2)"
    ]

    # Keep only columns available in dataset
    non_negative_cols = [
        col for col in non_negative_cols
        if col in df.columns
    ]

    # Count negative values
    negative_summary = pd.DataFrame({
        "Negative Values": (df[non_negative_cols] < 0).sum(),
        "Negative Percentage (%)": (
            (df[non_negative_cols] < 0).mean() * 100
        ).round(4)
    })

    display(
        negative_summary.sort_values(
            "Negative Values",
            ascending=False
        )
    )

    # Define physically valid ranges
    valid_ranges = {
        "RH (%)": (0, 100),
        "WD (deg)": (0, 360),
        "WS (m/s)": (0, float("inf")),
        "RF (mm)": (0, float("inf")),
        "TOT-RF (mm)": (0, float("inf")),
        "SR (W/mt2)": (0, float("inf")),
        "BP (mmHg)": (0, float("inf"))
    }

    range_results = []

    for col, (lower, upper) in valid_ranges.items():

        if col not in df.columns:
            continue

        invalid = (
            (df[col] < lower) |
            (df[col] > upper)
        ).sum()

        range_results.append({
            "Column": col,
            "Invalid Values": invalid,
            "Invalid Percentage (%)": round(
                invalid / df[col].notna().sum() * 100, 4
            )
        })

    range_summary = pd.DataFrame(range_results)

    display(range_summary)

    if "AT (°C)" in df.columns:

        unusual_temp = df[
            (df["AT (°C)"] < -50) |
            (df["AT (°C)"] > 60)
        ]

        print("Unusual temperature observations:",
              len(unusual_temp))

        display(
            unusual_temp[
                ["State", "City", "Station ID",
                 "Timestamp", "AT (°C)"]
            ].head(20)
        )   

    # Timestamp validation

    print("Timestamp datatype:",
          df["Timestamp"].dtype)

    print("Missing timestamps:",
          df["Timestamp"].isna().sum())

    print("Earliest timestamp:",
          df["Timestamp"].min())

    print("Latest timestamp:",
          df["Timestamp"].max())

    print("Unique timestamps:",
          df["Timestamp"].nunique())

    # Overall date coverage
    print(
        "Total days covered:",
        df["Timestamp"].dt.date.nunique()
    )

    station_time = (
        df.groupby("Station ID")
        .agg(
            First_Observation=("Timestamp", "min"),
            Last_Observation=("Timestamp", "max"),
            Total_Observations=("Timestamp", "count"),
            Unique_Timestamps=("Timestamp", "nunique")
        )
        .reset_index()
    )

    station_time["Days_Covered"] = (
        station_time["Last_Observation"] -
        station_time["First_Observation"]
    ).dt.total_seconds() / 86400

    display(
        station_time.sort_values(
            "Total_Observations",
            ascending=False
        ).head(20)
    )   

    # Station consistency check

    station_consistency = (
        df.groupby("Station ID")
        .agg(
            States=("State", "nunique"),
            Cities=("City", "nunique"),
            Station_Names=("Station Name", "nunique")
        )
        .reset_index()
    )

    # Identify inconsistent station IDs
    inconsistent_stations = station_consistency[
        (station_consistency["States"] > 1) |
        (station_consistency["Cities"] > 1) |
        (station_consistency["Station_Names"] > 1)
    ]

    print("Total unique stations:",
          len(station_consistency))

    print("Potentially inconsistent stations:",
          len(inconsistent_stations))

    display(inconsistent_stations.head(30))
    return df

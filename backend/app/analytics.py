from datetime import date, datetime, time, timedelta, timezone

import duckdb
import pandas as pd

from backend.app.config import ANALYTIC_COLUMNS
from backend.app.serializers import json_records, json_value


class AnalyticsService:
    def __init__(self, data_path):
        self.data_path = str(data_path)

    def _query(self, sql, parameters=None):
        connection = duckdb.connect()
        try:
            return connection.execute(sql, [self.data_path, *(parameters or [])]).fetchdf()
        finally:
            connection.close()

    @staticmethod
    def _filters(state=None, city=None, start_date=None, end_date=None):
        conditions = []
        parameters = []
        if state:
            conditions.append('"State" = ?')
            parameters.append(state)
        if city:
            conditions.append('"City" = ?')
            parameters.append(city)
        if start_date:
            conditions.append('"Timestamp" >= ?')
            parameters.append(datetime.combine(start_date, time.min, timezone.utc))
        if end_date:
            conditions.append('"Timestamp" < ?')
            parameters.append(
                datetime.combine(end_date + timedelta(days=1), time.min, timezone.utc)
            )
        where = f" WHERE {' AND '.join(conditions)}" if conditions else ""
        return where, parameters

    def summary(self, state=None, city=None, start_date=None, end_date=None):
        where, parameters = self._filters(state, city, start_date, end_date)
        query = f"""
            SELECT
                count(*) AS observation_count,
                count(DISTINCT "Station ID") AS station_count,
                count(DISTINCT "City") AS city_count,
                min("Timestamp") AS first_observation,
                max("Timestamp") AS last_observation,
                avg("PM2.5 (µg/m³)") AS pm25_mean,
                median("PM2.5 (µg/m³)") AS pm25_median,
                quantile_cont("PM2.5 (µg/m³)", 0.90) AS pm25_p90,
                count(*) FILTER (WHERE "PM2.5 (µg/m³)" IS NULL)
                    AS pm25_missing_count
            FROM read_parquet(?){where}
        """
        row = self._query(query, parameters).iloc[0].to_dict()
        count = int(row["observation_count"] or 0)
        missing = int(row.pop("pm25_missing_count") or 0)
        for key in ("observation_count", "station_count", "city_count"):
            row[key] = int(row[key] or 0)
        row["pm25_missing_percent"] = 100 * missing / count if count else 0.0
        row["first_observation"] = (
            row["first_observation"].isoformat()
            if row["first_observation"] is not None
            else None
        )
        row["last_observation"] = (
            row["last_observation"].isoformat()
            if row["last_observation"] is not None
            else None
        )
        return json_value(row)

    def trends(
        self,
        pollutant,
        granularity="day",
        state=None,
        city=None,
        start_date=None,
        end_date=None,
    ):
        if pollutant not in ANALYTIC_COLUMNS:
            raise ValueError(f"Unsupported pollutant or measurement: {pollutant}")
        date_parts = {"day": "day", "week": "week", "month": "month"}
        if granularity not in date_parts:
            raise ValueError("granularity must be day, week, or month")
        where, parameters = self._filters(state, city, start_date, end_date)
        query = f"""
            SELECT
                date_trunc('{date_parts[granularity]}', "Timestamp") AS period,
                avg("{pollutant}") AS mean,
                median("{pollutant}") AS median,
                count("{pollutant}") AS readings
            FROM read_parquet(?){where}
            GROUP BY period
            ORDER BY period
        """
        frame = self._query(query, parameters)
        frame["period"] = frame["period"].astype(str)
        return json_records(frame)

    def cities(self, state=None, start_date=None, end_date=None, limit=100):
        where, parameters = self._filters(state, None, start_date, end_date)
        query = f"""
            SELECT
                "State" AS state,
                "City" AS city,
                count(*) AS observations,
                count(DISTINCT "Station ID") AS stations,
                avg("PM2.5 (µg/m³)") AS pm25_mean,
                median("PM2.5 (µg/m³)") AS pm25_median,
                quantile_cont("PM2.5 (µg/m³)", 0.90) AS pm25_p90
            FROM read_parquet(?){where}
            GROUP BY "State", "City"
            ORDER BY pm25_median DESC NULLS LAST
            LIMIT {int(limit)}
        """
        return json_records(self._query(query, parameters))

    def pollutants(self, state=None, city=None, start_date=None, end_date=None):
        where, parameters = self._filters(state, city, start_date, end_date)
        aggregates = ["count(*) AS observations"]
        bounds = []
        outlier_counts = []
        correlations = []
        for index, column in enumerate(ANALYTIC_COLUMNS):
            name = f'"{column}"'
            aggregates.extend(
                [
                    f"count({name}) AS available_{index}",
                    f"avg({name}) AS mean_{index}",
                    f"approx_quantile({name}, 0.50) AS median_{index}",
                    f"approx_quantile({name}, 0.05) AS p05_{index}",
                    f"approx_quantile({name}, 0.25) AS p25_{index}",
                    f"approx_quantile({name}, 0.75) AS p75_{index}",
                    f"approx_quantile({name}, 0.95) AS p95_{index}",
                    f"min({name}) AS minimum_{index}",
                    f"max({name}) AS maximum_{index}",
                ]
            )
            bounds.extend(
                [
                    f"approx_quantile({name}, 0.25) AS q25_{index}",
                    f"approx_quantile({name}, 0.75) AS q75_{index}",
                ]
            )
            outlier_counts.append(
                f"""
                count(*) FILTER (
                    WHERE ({name} < q.q25_{index} - 1.5 * (q.q75_{index} - q.q25_{index}))
                       OR ({name} > q.q75_{index} + 1.5 * (q.q75_{index} - q.q25_{index}))
                ) AS outliers_{index}
                """
            )
            if column != "PM2.5 (µg/m³)":
                correlations.append(
                    f'corr({name}, "PM2.5 (µg/m³)") AS correlation_{index}'
                )

        aggregate_query = (
            f"SELECT {', '.join(aggregates + correlations)} "
            f"FROM read_parquet(?) {where}"
        )
        aggregate = self._query(aggregate_query, parameters).iloc[0]

        bounds_query = (
            f"SELECT {', '.join(bounds)} FROM read_parquet(?) {where}"
        )
        bound_parameters = [*parameters, self.data_path, *parameters]
        outlier_query = f"""
            WITH q AS ({bounds_query})
            SELECT {', '.join(outlier_counts)}
            FROM read_parquet(?) CROSS JOIN q {where}
        """
        outlier_values = self._query(
            outlier_query,
            bound_parameters,
        ).iloc[0]

        metric_rows = []
        correlation_values = {}
        for index, column in enumerate(ANALYTIC_COLUMNS):
            available = int(aggregate[f"available_{index}"] or 0)
            observations = int(aggregate["observations"] or 0)
            p25 = aggregate[f"p25_{index}"]
            p75 = aggregate[f"p75_{index}"]
            iqr = (p75 - p25) if p25 is not None and p75 is not None else None
            metric_rows.append(
                {
                    "pollutant": column,
                    "observations": observations,
                    "available": available,
                    "missing": observations - available,
                    "missing_percent": (
                        100 * (observations - available) / observations
                        if observations
                        else 0.0
                    ),
                    "mean": aggregate[f"mean_{index}"],
                    "median": aggregate[f"median_{index}"],
                    "p05": aggregate[f"p05_{index}"],
                    "p25": p25,
                    "p75": p75,
                    "p95": aggregate[f"p95_{index}"],
                    "minimum": aggregate[f"minimum_{index}"],
                    "maximum": aggregate[f"maximum_{index}"],
                    "iqr_lower": p25 - 1.5 * iqr if iqr is not None else None,
                    "iqr_upper": p75 + 1.5 * iqr if iqr is not None else None,
                    "iqr_outlier_count": (
                        int(outlier_values[f"outliers_{index}"])
                        if pd.notna(outlier_values[f"outliers_{index}"])
                        else 0
                    ),
                }
            )
            if column != "PM2.5 (µg/m³)":
                correlation_values[column] = aggregate[f"correlation_{index}"]

        frame = pd.DataFrame(metric_rows)
        return {
            "metrics": json_records(frame),
            "pm25_correlations": json_value(correlation_values),
        }

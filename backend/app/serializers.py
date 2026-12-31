from datetime import date, datetime
from math import isfinite

import numpy as np
import pandas as pd


def json_records(frame):
    rows = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
    return [json_value(row) for row in rows]


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not isfinite(value):
        return None
    return value

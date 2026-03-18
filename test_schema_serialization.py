import json

import pandas as pd

from app import get_data_schema


def test_get_data_schema_serializes_datetime_samples():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-01-01 00:00:00", "2024-01-02 12:30:00"]),
            "views": [100, 250],
        }
    )

    schema = get_data_schema(df)

    assert schema["timestamp"]["type"] == "datetime"
    assert schema["timestamp"]["sample_values"][0] == "2024-01-01 00:00:00"
    json.dumps(schema)

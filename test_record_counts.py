import pandas as pd

from modules import data_engine


def test_apply_grouping_supports_synthetic_record_count_metric():
    df = pd.DataFrame({"status": ["Open", "Open", "Closed", "Open"]})
    instruction = {
        "group_by": "status",
        "metrics": [{"column": "Record Count", "aggregation": "count"}],
        "sort": {"by": "Record Count", "order": "desc"},
    }

    processed = data_engine.process_query(df, instruction)

    assert list(processed.columns) == ["status", "Record Count"]
    assert processed.iloc[0]["status"] == "Open"
    assert processed.iloc[0]["Record Count"] == 3

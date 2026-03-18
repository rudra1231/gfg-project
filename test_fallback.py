from modules import fallback_engine, query_validator


def test_fallback_engine_builds_grouped_charts_from_actual_schema():
    schema = {
        "__column_hints__": {
            "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": ["salary"],
            "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": ["department"],
            "ALL_EXACT_COLUMN_NAMES": ["department", "salary"],
        },
        "department": {"type": "string/categorical"},
        "salary": {"type": "numeric"},
    }

    result = fallback_engine.build_fallback_result("Show total salary by department", schema)
    validated = query_validator.validate_multi_chart_result(result, schema)

    assert validated["charts"]
    assert validated["charts"][0]["x_axis"] == "department"
    assert validated["charts"][0]["y_axis"] == "salary"
    assert validated["charts"][0]["group_by"] == "department"


def test_fallback_engine_builds_time_series_from_datetime_schema():
    schema = {
        "__column_hints__": {
            "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": ["revenue"],
            "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": ["segment"],
            "ALL_EXACT_COLUMN_NAMES": ["order_date", "revenue", "segment"],
        },
        "order_date": {"type": "datetime"},
        "revenue": {"type": "numeric"},
        "segment": {"type": "string/categorical"},
    }

    result = fallback_engine.build_fallback_result("Show revenue trend over time", schema)
    validated = query_validator.validate_multi_chart_result(result, schema)

    assert validated["charts"]
    assert validated["charts"][0]["chart_type"] == "line"
    assert validated["charts"][0]["x_axis"] == "month"
    assert validated["charts"][0]["group_by"] == "month"
    assert validated["charts"][0]["y_axis"] == "revenue"


def test_fallback_engine_counts_single_categorical_column():
    schema = {
        "__column_hints__": {
            "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": [],
            "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": ["status"],
            "ALL_EXACT_COLUMN_NAMES": ["status"],
        },
        "status": {"type": "string/categorical"},
    }

    result = fallback_engine.build_fallback_result("Show count by status", schema)
    validated = query_validator.validate_multi_chart_result(result, schema)

    assert validated["charts"]
    assert validated["charts"][0]["x_axis"] == "status"
    assert validated["charts"][0]["y_axis"] == "Record Count"
    assert validated["charts"][0]["metrics"][0]["column"] == "Record Count"
    assert validated["charts"][0]["metrics"][0]["aggregation"] == "count"

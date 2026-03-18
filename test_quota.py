from modules import query_validator


def test_query_validator_normalizes_safe_axis_defaults():
    schema = {
        "region": {"type": "string/categorical"},
        "claim_amount": {"type": "numeric"},
    }
    result = {
        "charts": [
            {
                "chart_type": "bar",
                "x_axis": None,
                "y_axis": None,
                "title": "Claims by Region",
                "filters": [],
                "metrics": [{"column": "claim_amount", "aggregation": "sum"}],
                "group_by": "region",
                "sort": {"by": "claim_amount", "order": "desc"},
                "limit": None,
            }
        ],
        "follow_up_suggestions": [],
        "error": None,
    }

    validated = query_validator.validate_multi_chart_result(result, schema)
    chart = validated["charts"][0]

    assert chart["x_axis"] == "region"
    assert chart["y_axis"] == "claim_amount"
    assert not validated["errors"]


def test_query_validator_rejects_unknown_columns():
    schema = {
        "region": {"type": "string/categorical"},
        "claim_amount": {"type": "numeric"},
    }
    result = {
        "charts": [
            {
                "chart_type": "bar",
                "x_axis": "unknown_region",
                "y_axis": "claim_amount",
                "title": "Invalid Chart",
                "filters": [],
                "metrics": [{"column": "claim_amount", "aggregation": "sum"}],
                "group_by": "unknown_region",
                "sort": {"by": "claim_amount", "order": "desc"},
                "limit": None,
            }
        ],
        "follow_up_suggestions": [],
        "error": None,
    }

    validated = query_validator.validate_multi_chart_result(result, schema)

    assert not validated["charts"]
    assert validated["errors"]

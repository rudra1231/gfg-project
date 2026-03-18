import pandas as pd

from modules import chart_engine, data_engine, insight_engine


def test_backend_pipeline_smoke():
    df = data_engine.load_data("data/insurance_claims.csv")

    instruction = {
        "chart_type": "bar",
        "x_axis": "policy_type",
        "y_axis": "claim_amount",
        "title": "Total Claim Amount by Policy Type",
        "filters": [{"column": "claim_status", "operator": "==", "value": "Approved"}],
        "metrics": [{"column": "claim_amount", "aggregation": "sum"}],
        "group_by": "policy_type",
        "sort": {"by": "claim_amount", "order": "desc"},
    }

    processed_df = data_engine.process_query(df.copy(), instruction)

    assert not processed_df.empty
    assert list(processed_df.columns) == ["policy_type", "claim_amount"]
    assert processed_df.iloc[0]["claim_amount"] >= processed_df.iloc[-1]["claim_amount"]

    fig = chart_engine.render_chart("bar", processed_df, instruction)
    assert len(fig.data) > 0

    summary = insight_engine.generate_summary_insights(processed_df)
    assert summary["total_records"] == len(processed_df)
    assert "numeric_summary" in summary


def test_temporal_grouping_preserves_year():
    df = data_engine.load_data("data/insurance_claims.csv")

    instruction = {
        "chart_type": "line",
        "x_axis": "month",
        "y_axis": "claim_amount",
        "title": "Claim Amount by Month",
        "metrics": [{"column": "claim_amount", "aggregation": "sum"}],
        "group_by": "month",
        "sort": {"by": "month", "order": "asc"},
    }

    processed_df = data_engine.process_query(df.copy(), instruction)
    month_values = processed_df["month"].tolist()

    assert "2023-01" in month_values
    assert "2024-01" in month_values
    assert "2025-01" in month_values

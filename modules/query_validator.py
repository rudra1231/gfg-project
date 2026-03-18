"""
Query Validator Module.

Validates and sanitizes user queries before processing.
Ensures queries are safe and properly formatted.
"""

import copy
import re
from typing import Any, Dict, List

import config
from utils.constants import (
    RECORD_COUNT_COLUMN,
    VALID_AGGREGATIONS,
    VALID_CHART_TYPES,
    VALID_FILTER_OPERATORS,
    VALID_TEMPORAL_GROUPINGS,
)


def _schema_columns(schema: dict) -> List[str]:
    """Return concrete dataset columns, excluding internal hint keys."""
    return [key for key in schema.keys() if not str(key).startswith("__")]


def _is_valid_column_ref(column: str, schema_columns: List[str]) -> bool:
    if not column:
        return False
    return (
        column in schema_columns
        or column in VALID_TEMPORAL_GROUPINGS
        or column == RECORD_COUNT_COLUMN
    )


def _schema_type(schema: dict, column: str) -> str:
    return str(schema.get(column, {}).get("type", "")).lower()


def validate_query(query: str) -> bool:
    """
    Validate user query format and content.
    
    Args:
        query: User input query
        
    Returns:
        True if valid, False otherwise
    """
    cleaned = sanitize_query(query)
    if not cleaned:
        return False
    if len(cleaned) < 3 or len(cleaned) > config.MAX_QUERY_LENGTH:
        return False
    return bool(re.search(r"[A-Za-z0-9]", cleaned))


def sanitize_query(query: str) -> str:
    """
    Sanitize user query by removing potentially harmful content.
    
    Args:
        query: Raw user query
        
    Returns:
        Sanitized query string
    """
    if not isinstance(query, str):
        return ""

    sanitized = query.replace("\x00", " ")
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    return sanitized[: config.MAX_QUERY_LENGTH]


def extract_entities(query: str, schema: dict) -> dict:
    """
    Extract relevant entities from query based on data schema.
    
    Args:
        query: User query
        schema: Data schema
        
    Returns:
        Dictionary of extracted entities
    """
    cleaned_query = sanitize_query(query).lower()
    schema_columns = _schema_columns(schema)

    matched_columns = [col for col in schema_columns if col.lower() in cleaned_query]
    matched_values = {}

    for col in schema_columns:
        sample_values = schema.get(col, {}).get("sample_values", [])
        hits = [
            sample
            for sample in sample_values
            if isinstance(sample, str) and sample.lower() in cleaned_query
        ]
        if hits:
            matched_values[col] = hits

    return {
        "columns": matched_columns,
        "sample_values": matched_values,
    }


def normalize_chart_intent(chart: Dict[str, Any]) -> Dict[str, Any]:
    """
    Fill only safe defaults that can be derived from the model output itself.
    """
    normalized = copy.deepcopy(chart or {})
    normalized["chart_type"] = str(normalized.get("chart_type", "")).strip().lower()
    normalized["filters"] = normalized.get("filters") or []
    normalized["metrics"] = normalized.get("metrics") or []
    normalized["sort"] = normalized.get("sort") or {}
    normalized["title"] = str(normalized.get("title") or "Untitled Chart").strip()

    group_by = normalized.get("group_by")
    metrics = normalized["metrics"]

    if not normalized.get("x_axis") and group_by:
        normalized["x_axis"] = group_by

    if normalized["chart_type"] == "histogram":
        if not normalized.get("x_axis") and metrics:
            normalized["x_axis"] = metrics[0].get("column")
        normalized.setdefault("y_axis", None)
    elif not normalized.get("y_axis") and metrics:
        normalized["y_axis"] = metrics[0].get("column")

    follow_ups = normalized.get("follow_up_suggestions")
    if isinstance(follow_ups, list):
        normalized["follow_up_suggestions"] = [
            str(item).strip() for item in follow_ups if str(item).strip()
        ]

    return normalized


def validate_chart_intent(chart: Dict[str, Any], schema: dict) -> List[str]:
    """
    Validate a single chart intent against the available schema.
    """
    errors: List[str] = []
    schema_columns = _schema_columns(schema)
    normalized = normalize_chart_intent(chart)

    chart_type = normalized.get("chart_type")
    x_axis = normalized.get("x_axis")
    y_axis = normalized.get("y_axis")
    group_by = normalized.get("group_by")

    if chart_type not in VALID_CHART_TYPES:
        errors.append(f"Unsupported chart type '{chart_type}'.")

    if group_by and not _is_valid_column_ref(group_by, schema_columns):
        errors.append(f"Grouping column '{group_by}' is not present in the dataset.")

    if chart_type == "histogram":
        if not _is_valid_column_ref(x_axis, schema_columns):
            errors.append(f"Histogram x-axis '{x_axis}' is not present in the dataset.")
    else:
        if not _is_valid_column_ref(x_axis, schema_columns):
            errors.append(f"x-axis column '{x_axis}' is not present in the dataset.")
        if not _is_valid_column_ref(y_axis, schema_columns):
            errors.append(f"y-axis column '{y_axis}' is not present in the dataset.")

    for metric in normalized.get("metrics", []):
        metric_col = metric.get("column")
        aggregation = str(metric.get("aggregation", "")).lower()

        if metric_col == RECORD_COUNT_COLUMN:
            if aggregation != "count":
                errors.append(
                    f"Aggregation '{aggregation}' is unsupported for metric '{metric_col}'."
                )
            continue

        if metric_col not in schema_columns:
            errors.append(f"Metric column '{metric_col}' is not present in the dataset.")
            continue

        if aggregation not in VALID_AGGREGATIONS:
            errors.append(
                f"Aggregation '{aggregation}' is unsupported for metric '{metric_col}'."
            )
            continue

        if aggregation not in {"count"}:
            metric_type = _schema_type(schema, metric_col)
            if metric_type != "numeric":
                errors.append(
                    f"Aggregation '{aggregation}' requires a numeric metric column, got '{metric_col}'."
                )

    for filter_obj in normalized.get("filters", []):
        filter_col = filter_obj.get("column")
        operator = filter_obj.get("operator")

        if filter_col not in schema_columns:
            errors.append(f"Filter column '{filter_col}' is not present in the dataset.")
        if operator not in VALID_FILTER_OPERATORS:
            errors.append(
                f"Filter operator '{operator}' is unsupported for column '{filter_col}'."
            )

    sort_config = normalized.get("sort", {})
    sort_by = sort_config.get("by")
    sort_order = str(sort_config.get("order", "")).lower()
    valid_sort_columns = {
        x_axis,
        y_axis,
        group_by,
        *[metric.get("column") for metric in normalized.get("metrics", [])],
    }

    if sort_by and sort_by not in valid_sort_columns and sort_by not in schema_columns:
        errors.append(f"Sort column '{sort_by}' is not valid for this chart.")
    if sort_order and sort_order not in {"asc", "desc"}:
        errors.append(f"Sort order '{sort_order}' must be 'asc' or 'desc'.")

    limit = normalized.get("limit")
    if limit is not None:
        if not isinstance(limit, int) or limit <= 0:
            errors.append("Chart limit must be a positive integer.")

    return errors


def validate_multi_chart_result(result: Dict[str, Any], schema: dict) -> Dict[str, Any]:
    """
    Validate and normalize the full LLM response.
    """
    if not isinstance(result, dict):
        raise ValueError("The LLM response must be a JSON object.")

    charts = result.get("charts") or []
    follow_ups = result.get("follow_up_suggestions") or []
    existing_error = result.get("error")

    valid_charts: List[Dict[str, Any]] = []
    errors: List[str] = []

    for index, chart in enumerate(charts, start=1):
        normalized = normalize_chart_intent(chart)
        chart_errors = validate_chart_intent(normalized, schema)
        if chart_errors:
            joined = " ".join(chart_errors)
            errors.append(f"Chart {index}: {joined}")
            continue
        valid_charts.append(normalized)

    sanitized_follow_ups = [str(item).strip() for item in follow_ups if str(item).strip()]

    return {
        "charts": valid_charts,
        "follow_up_suggestions": sanitized_follow_ups,
        "error": existing_error,
        "errors": errors,
    }

"""
Schema-aware fallback chart planning.

Builds a small set of valid chart intents directly from the dataset schema when
the LLM returns unusable instructions or generic error text.
"""

import re
from typing import Any, Dict, List, Optional

from utils.constants import RECORD_COUNT_COLUMN


def _schema_columns(schema: dict) -> List[str]:
    return [key for key in schema.keys() if not str(key).startswith("__")]


def _schema_type(schema: dict, column: str) -> str:
    return str(schema.get(column, {}).get("type", "")).lower()


def _hinted_columns(schema: dict, hint_key: str) -> List[str]:
    schema_columns = set(_schema_columns(schema))
    hints = schema.get("__column_hints__", {})
    hinted = hints.get(hint_key) or []
    return [col for col in hinted if col in schema_columns]


def _numeric_columns(schema: dict) -> List[str]:
    hinted = _hinted_columns(schema, "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS")
    if hinted:
        return hinted
    return [col for col in _schema_columns(schema) if _schema_type(schema, col) == "numeric"]


def _categorical_columns(schema: dict) -> List[str]:
    hinted = _hinted_columns(schema, "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY")
    if hinted:
        return hinted
    return [
        col
        for col in _schema_columns(schema)
        if _schema_type(schema, col) not in {"numeric", "datetime"}
    ]


def _datetime_columns(schema: dict) -> List[str]:
    columns = []
    for col in _schema_columns(schema):
        if _schema_type(schema, col) == "datetime":
            columns.append(col)
            continue
        lowered = re.sub(r"([a-z])([A-Z])", r"\1_\2", col).lower()
        parts = [part for part in re.split(r"[^a-z0-9]+", lowered) if part]
        if any(part in {"date", "time", "timestamp", "datetime"} for part in parts) or lowered.endswith(
            ("date", "time", "timestamp", "datetime")
        ):
            columns.append(col)
    return columns


def _column_score(column: str, query_lower: str) -> int:
    parts = re.findall(r"[a-z0-9]+", column.lower())
    score = 0

    if column.lower() in query_lower:
        score += 10

    for part in parts:
        if len(part) < 3:
            continue
        if re.search(rf"\b{re.escape(part)}\b", query_lower):
            score += 4
        elif part in query_lower:
            score += 2

    return score


def _prioritize(columns: List[str], query_lower: str) -> List[str]:
    scored = []
    for index, column in enumerate(columns):
        scored.append((-_column_score(column, query_lower), index, column))
    return [column for _, _, column in sorted(scored)]


def _choose_aggregation(query_lower: str, has_numeric_metric: bool) -> str:
    if "average" in query_lower or "avg" in query_lower or "mean" in query_lower:
        return "avg"
    if "count" in query_lower or "how many" in query_lower or "number of" in query_lower:
        return "count"
    if "maximum" in query_lower or "highest" in query_lower or re.search(r"\bmax\b", query_lower):
        return "max" if has_numeric_metric else "count"
    if "minimum" in query_lower or "lowest" in query_lower or re.search(r"\bmin\b", query_lower):
        return "min" if has_numeric_metric else "count"
    return "sum" if has_numeric_metric else "count"


def _choose_temporal_grouping(query_lower: str) -> str:
    if "quarter" in query_lower or "quarterly" in query_lower:
        return "quarter"
    if "year" in query_lower or "yearly" in query_lower or "annual" in query_lower:
        return "year"
    if "day" in query_lower or "daily" in query_lower:
        return "day"
    return "month"


def _extract_top_n(query_lower: str) -> Optional[int]:
    match = re.search(r"\btop\s+(\d+)\b", query_lower)
    if match:
        return int(match.group(1))
    return None


def _readable(label: str) -> str:
    return str(label).replace("_", " ").strip().title()


def _first_other_column(schema: dict, excluded: Optional[set] = None) -> Optional[str]:
    excluded = excluded or set()
    for col in _schema_columns(schema):
        if col not in excluded:
            return col
    return None


def _count_metric_column(schema: dict, group_by: Optional[str] = None) -> Optional[str]:
    excluded = {group_by} if group_by else set()
    preferred = _numeric_columns(schema) + _datetime_columns(schema) + _categorical_columns(schema)
    for col in preferred:
        if col not in excluded:
            return col
    return _first_other_column(schema, excluded) or RECORD_COUNT_COLUMN


def _grouped_chart(
    chart_type: str,
    x_axis: str,
    y_axis: str,
    metric_column: str,
    aggregation: str,
    group_by: str,
    title: str,
    sort_by: str,
    sort_order: str,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "chart_type": chart_type,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "title": title,
        "filters": [],
        "metrics": [{"column": metric_column, "aggregation": aggregation}],
        "group_by": group_by,
        "sort": {"by": sort_by, "order": sort_order},
        "limit": limit,
    }


def build_fallback_result(query: str, schema: dict) -> Dict[str, Any]:
    """
    Build valid charts directly from the schema when the model output cannot be used.
    """
    query_lower = str(query or "").lower()
    schema_columns = _schema_columns(schema)
    numeric_columns = _prioritize(_numeric_columns(schema), query_lower)
    categorical_columns = _prioritize(_categorical_columns(schema), query_lower)
    datetime_columns = _prioritize(_datetime_columns(schema), query_lower)

    metric_col = numeric_columns[0] if numeric_columns else None
    category_col = categorical_columns[0] if categorical_columns else None
    datetime_col = datetime_columns[0] if datetime_columns else None

    wants_distribution = any(word in query_lower for word in ["distribution", "histogram", "spread"])
    wants_trend = any(
        phrase in query_lower
        for phrase in [
            "trend",
            "over time",
            "time series",
            "timeline",
            "monthly",
            "quarterly",
            "yearly",
            "daily",
        ]
    )
    wants_scatter = any(word in query_lower for word in ["scatter", "correlation", "relationship"])
    limit = _extract_top_n(query_lower)

    charts: List[Dict[str, Any]] = []
    follow_ups: List[str] = []

    if wants_scatter and len(numeric_columns) >= 2:
        x_metric = numeric_columns[0]
        y_metric = numeric_columns[1]
        charts.append(
            {
                "chart_type": "scatter",
                "x_axis": x_metric,
                "y_axis": y_metric,
                "title": f"{_readable(y_metric)} vs {_readable(x_metric)}",
                "filters": [],
                "metrics": [],
                "group_by": None,
                "sort": {},
                "limit": limit,
            }
        )
        follow_ups.append(f"Show the distribution of {_readable(x_metric)}")

    elif wants_distribution and metric_col:
        charts.append(
            {
                "chart_type": "histogram",
                "x_axis": metric_col,
                "y_axis": None,
                "title": f"Distribution of {_readable(metric_col)}",
                "filters": [],
                "metrics": [],
                "group_by": None,
                "sort": {},
                "limit": limit,
            }
        )
        if category_col:
            charts.append(
                _grouped_chart(
                    chart_type="bar",
                    x_axis=category_col,
                    y_axis=metric_col,
                    metric_column=metric_col,
                    aggregation="avg",
                    group_by=category_col,
                    title=f"Average {_readable(metric_col)} by {_readable(category_col)}",
                    sort_by=metric_col,
                    sort_order="desc",
                    limit=limit,
                )
            )
        follow_ups.append(f"Show top 10 {_readable(category_col or metric_col)}")

    elif wants_trend and datetime_col and metric_col:
        time_group = _choose_temporal_grouping(query_lower)
        charts.append(
            _grouped_chart(
                chart_type="line",
                x_axis=time_group,
                y_axis=metric_col,
                metric_column=metric_col,
                aggregation="sum",
                group_by=time_group,
                title=f"{_readable(metric_col)} Trend by {_readable(time_group)}",
                sort_by=time_group,
                sort_order="asc",
                limit=limit,
            )
        )
        charts.append(
            _grouped_chart(
                chart_type="bar",
                x_axis=time_group,
                y_axis=metric_col,
                metric_column=metric_col,
                aggregation="sum",
                group_by=time_group,
                title=f"{_readable(metric_col)} by {_readable(time_group)}",
                sort_by=time_group,
                sort_order="asc",
                limit=limit,
            )
        )
        follow_ups.extend(
            [
                f"Show {_readable(metric_col)} by {_readable(category_col)}"
                if category_col
                else f"Show the distribution of {_readable(metric_col)}",
                f"Show {_readable(metric_col)} by year",
            ]
        )

    elif category_col and (metric_col or schema_columns):
        aggregation = _choose_aggregation(query_lower, bool(metric_col))
        if aggregation == "count":
            y_axis = RECORD_COUNT_COLUMN
            metric_for_grouping = RECORD_COUNT_COLUMN
        else:
            y_axis = metric_col
            metric_for_grouping = metric_col

        if not y_axis or not metric_for_grouping:
            return {
                "charts": [],
                "follow_up_suggestions": [],
                "error": "The dataset does not contain a usable metric for this question.",
            }

        metric_label = "Count" if aggregation == "count" else _readable(metric_for_grouping)
        charts.append(
            _grouped_chart(
                chart_type="bar",
                x_axis=category_col,
                y_axis=y_axis,
                metric_column=metric_for_grouping,
                aggregation=aggregation,
                group_by=category_col,
                title=f"{metric_label} by {_readable(category_col)}",
                sort_by=y_axis,
                sort_order="desc",
                limit=limit,
            )
        )
        charts.append(
            _grouped_chart(
                chart_type="pie",
                x_axis=category_col,
                y_axis=y_axis,
                metric_column=metric_for_grouping,
                aggregation=aggregation,
                group_by=category_col,
                title=f"{metric_label} Share by {_readable(category_col)}",
                sort_by=y_axis,
                sort_order="desc",
                limit=limit,
            )
        )
        if metric_col and datetime_col:
            follow_ups.append(f"Show the trend of {_readable(metric_col)} over time")
        follow_ups.append(f"Show top 10 {_readable(category_col)}")

    elif metric_col:
        charts.append(
            {
                "chart_type": "histogram",
                "x_axis": metric_col,
                "y_axis": None,
                "title": f"Distribution of {_readable(metric_col)}",
                "filters": [],
                "metrics": [],
                "group_by": None,
                "sort": {},
                "limit": limit,
            }
        )
        if datetime_col:
            charts.append(
                _grouped_chart(
                    chart_type="line",
                    x_axis="month",
                    y_axis=metric_col,
                    metric_column=metric_col,
                    aggregation="sum",
                    group_by="month",
                    title=f"{_readable(metric_col)} Trend by Month",
                    sort_by="month",
                    sort_order="asc",
                    limit=limit,
                )
            )
        follow_ups.append(f"Show {_readable(metric_col)} by {_readable(category_col)}" if category_col else f"Show the trend of {_readable(metric_col)}")

    elif category_col:
        charts.append(
            _grouped_chart(
                chart_type="bar",
                x_axis=category_col,
                y_axis=RECORD_COUNT_COLUMN,
                metric_column=RECORD_COUNT_COLUMN,
                aggregation="count",
                group_by=category_col,
                title=f"Count by {_readable(category_col)}",
                sort_by=RECORD_COUNT_COLUMN,
                sort_order="desc",
                limit=limit,
            )
        )
        follow_ups.append(f"Show top 10 {_readable(category_col)}")

    if not charts:
        return {
            "charts": [],
            "follow_up_suggestions": [],
            "error": "The dataset schema does not include enough compatible columns to generate a chart.",
        }

    if len(charts) > 2:
        charts = charts[:2]

    clean_follow_ups = []
    for suggestion in follow_ups:
        suggestion = str(suggestion).strip()
        if suggestion and suggestion not in clean_follow_ups:
            clean_follow_ups.append(suggestion)

    return {
        "charts": charts,
        "follow_up_suggestions": clean_follow_ups[:3],
        "error": None,
    }

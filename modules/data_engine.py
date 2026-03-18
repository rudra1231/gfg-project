"""
Data Engine Module.

Handles data loading, processing, and transformation based on chart intents.
"""

import html
import io
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.constants import RECORD_COUNT_COLUMN

TEMPORAL_GROUPINGS = {"year", "quarter", "month", "day"}
TEMPORAL_NAME_HINTS = {"date", "time", "timestamp", "datetime"}


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize obvious datetime columns so schema detection is reliable."""
    prepared = df.copy()

    for col in prepared.columns:
        if not _looks_temporal_name(col):
            continue

        parsed = pd.to_datetime(prepared[col], errors="coerce")
        if parsed.notna().sum() >= max(1, int(len(prepared) * 0.6)):
            prepared[col] = parsed

    return prepared


def _extract_embedded_csv_text(raw_bytes: bytes) -> Optional[str]:
    """
    Extract CSV text from mislabeled web archives or HTML wrappers.

    Some downloaded "CSV" files are actually webarchive/plist or HTML documents
    with the CSV body embedded inside a <pre> block.
    """
    lowered = raw_bytes.lower()
    if b"<pre" not in lowered and b"bplist00" not in raw_bytes[:32]:
        return None

    text = raw_bytes.decode("latin1", errors="ignore")
    match = re.search(r"<pre[^>]*>(.*?)</pre>", text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return None

    csv_text = html.unescape(match.group(1)).strip()
    first_line = csv_text.splitlines()[0] if csv_text else ""
    if "," not in first_line:
        return None

    return csv_text


def _looks_temporal_name(column_name: Any) -> bool:
    """Identify genuine temporal column names without matching unrelated words."""
    if not isinstance(column_name, str):
        return False

    normalized = re.sub(r"([a-z])([A-Z])", r"\1_\2", column_name).lower()
    parts = [part for part in re.split(r"[^a-z0-9]+", normalized) if part]
    if any(part in TEMPORAL_NAME_HINTS for part in parts):
        return True

    return normalized.endswith(("date", "time", "timestamp", "datetime"))


def read_csv_source(source: Any) -> pd.DataFrame:
    """Read CSV data from a path or file-like object with robust fallbacks."""
    if hasattr(source, "read"):
        raw_bytes = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
    else:
        with open(source, "rb") as csv_file:
            raw_bytes = csv_file.read()

    embedded_csv = _extract_embedded_csv_text(raw_bytes)
    if embedded_csv is not None:
        return pd.read_csv(io.StringIO(embedded_csv))

    read_errors = []
    for encoding in ("utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if (
                len(df.columns) == 1
                and isinstance(df.columns[0], str)
                and ("bplist00" in df.columns[0] or "<html>" in df.columns[0].lower())
            ):
                embedded_csv = _extract_embedded_csv_text(raw_bytes)
                if embedded_csv is not None:
                    return pd.read_csv(io.StringIO(embedded_csv))
            return df
        except Exception as exc:
            read_errors.append(f"{encoding}: {exc}")

    joined = " | ".join(read_errors)
    raise ValueError(f"Unable to parse the uploaded CSV file. Read attempts failed: {joined}")


def load_data(data_path: str) -> pd.DataFrame:
    """Read the CSV dataset and normalize the dataframe."""
    try:
        return prepare_dataframe(read_csv_source(data_path))
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at: {data_path}")


def _find_datetime_column(df: pd.DataFrame) -> Optional[str]:
    """Return the first datetime-capable column in the dataframe."""
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    for col in df.columns:
        if not _looks_temporal_name(col):
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() >= max(1, int(len(df) * 0.6)):
            df[col] = parsed
            return col

    return None


def _build_temporal_grouping(df: pd.DataFrame, group_by: str) -> pd.DataFrame:
    """
    Create a derived temporal grouping column that preserves the year.

    Examples:
    - month -> 2024-01
    - quarter -> 2024-Q1
    """
    date_col = _find_datetime_column(df)
    if not date_col:
        raise ValueError(
            f"Grouping column '{group_by}' is not present and no datetime column was found."
        )

    df = df.copy()
    date_series = pd.to_datetime(df[date_col], errors="coerce")
    if date_series.isna().all():
        raise ValueError(f"Could not parse datetime values from '{date_col}'.")

    order_col = "__time_group_sort__"
    normalized_group = group_by.lower()

    if normalized_group == "year":
        periods = date_series.dt.to_period("Y")
        df[group_by] = periods.astype(str)
        df[order_col] = periods.dt.start_time
    elif normalized_group == "quarter":
        periods = date_series.dt.to_period("Q")
        df[group_by] = periods.apply(
            lambda period: None if pd.isna(period) else f"{period.year}-Q{period.quarter}"
        )
        df[order_col] = periods.dt.start_time
    elif normalized_group == "month":
        periods = date_series.dt.to_period("M")
        df[group_by] = periods.astype(str)
        df[order_col] = periods.dt.start_time
    else:
        df[group_by] = date_series.dt.strftime("%Y-%m-%d")
        df[order_col] = date_series.dt.floor("D")

    return df


def _coerce_filter_value(series: pd.Series, value: Any) -> Any:
    """Convert filter values to the column dtype when possible."""
    if pd.api.types.is_datetime64_any_dtype(series):
        if isinstance(value, (list, tuple, set)):
            return [pd.to_datetime(item, errors="raise") for item in value]
        return pd.to_datetime(value, errors="raise")
    return value


def apply_filters(df: pd.DataFrame, filters: List[Dict[str, Any]]) -> pd.DataFrame:
    """Apply validated filters to the dataframe."""
    if not filters:
        return df

    filtered = df.copy()
    for filter_obj in filters:
        col = filter_obj.get("column")
        op = filter_obj.get("operator")
        val = filter_obj.get("value")

        if col not in filtered.columns:
            raise ValueError(f"Column '{col}' not found in the dataset for filtering.")

        try:
            val = _coerce_filter_value(filtered[col], val)
        except Exception as exc:
            raise ValueError(
                f"Filter value '{filter_obj.get('value')}' is not valid for column '{col}'."
            ) from exc

        if op == "==":
            filtered = filtered[filtered[col] == val]
        elif op == "!=":
            filtered = filtered[filtered[col] != val]
        elif op == ">":
            filtered = filtered[filtered[col] > val]
        elif op == "<":
            filtered = filtered[filtered[col] < val]
        elif op == ">=":
            filtered = filtered[filtered[col] >= val]
        elif op == "<=":
            filtered = filtered[filtered[col] <= val]
        elif op == "in":
            if not isinstance(val, (list, tuple, set)):
                val = [val]
            filtered = filtered[filtered[col].isin(val)]
        else:
            raise ValueError(f"Unsupported operator '{op}' applied on column '{col}'.")

    return filtered


def apply_grouping(df: pd.DataFrame, metrics: List[Dict[str, Any]], group_by: str) -> pd.DataFrame:
    """Group data and aggregate metric columns."""
    if not group_by or not metrics:
        return df

    grouped_df = df.copy()
    if group_by not in grouped_df.columns:
        if group_by.lower() in TEMPORAL_GROUPINGS:
            grouped_df = _build_temporal_grouping(grouped_df, group_by)
        else:
            raise ValueError(f"Grouping column '{group_by}' not found in the dataset.")

    aggregation_map = {
        "sum": "sum",
        "avg": "mean",
        "mean": "mean",
        "count": "count",
        "max": "max",
        "min": "min",
    }

    agg_dict = {}
    count_row_metrics = set()
    for metric in metrics:
        metric_col = metric.get("column")
        agg_func = str(metric.get("aggregation", "sum")).lower()

        if metric_col == RECORD_COUNT_COLUMN:
            if agg_func != "count":
                raise ValueError(
                    f"Aggregation '{agg_func}' is unsupported for column '{metric_col}'."
                )
            count_row_metrics.add(metric_col)
            continue

        if not metric_col or metric_col not in grouped_df.columns:
            raise ValueError(f"Metric column '{metric_col}' not found in the dataset.")
        if agg_func not in aggregation_map:
            raise ValueError(f"Unsupported aggregation '{agg_func}' for column '{metric_col}'.")
        if agg_func != "count" and not pd.api.types.is_numeric_dtype(grouped_df[metric_col]):
            raise ValueError(
                f"Aggregation '{agg_func}' requires a numeric column, got '{metric_col}'."
            )

        agg_dict[metric_col] = aggregation_map[agg_func]

    group_keys = [group_by]
    if "__time_group_sort__" in grouped_df.columns:
        group_keys.append("__time_group_sort__")

    grouped = grouped_df.groupby(group_keys, as_index=False)
    if agg_dict:
        grouped_df = grouped.agg(agg_dict)
    else:
        grouped_df = grouped.size()

    for metric_col in count_row_metrics:
        counts = grouped.size().rename(columns={"size": metric_col})
        if agg_dict:
            grouped_df = grouped_df.merge(counts, on=group_keys, how="left")
        else:
            grouped_df = counts

    if "__time_group_sort__" in grouped_df.columns:
        grouped_df = (
            grouped_df.sort_values("__time_group_sort__")
            .drop(columns="__time_group_sort__")
            .reset_index(drop=True)
        )

    return grouped_df


def apply_sort(df: pd.DataFrame, sort_config: Dict[str, str]) -> pd.DataFrame:
    """Sort the dataframe according to the chart intent."""
    if not sort_config:
        return df

    by_col = sort_config.get("by")
    order = str(sort_config.get("order", "asc")).lower()

    if by_col:
        if by_col not in df.columns:
            raise ValueError(f"Sort column '{by_col}' not found in the dataset.")
        ascending = order == "asc"
        df = df.sort_values(by=by_col, ascending=ascending)

    return df


def apply_limit(df: pd.DataFrame, limit: Optional[int]) -> pd.DataFrame:
    """Limit the dataframe to the top N rows."""
    if limit is not None:
        return df.head(limit)
    return df


def process_query(df: pd.DataFrame, instruction: Dict[str, Any]) -> pd.DataFrame:
    """Apply filters, grouping, sorting, and limit to produce chart-ready data."""
    processed = prepare_dataframe(df)

    filters = instruction.get("filters", [])
    processed = apply_filters(processed, filters)

    group_by = instruction.get("group_by")
    metrics = instruction.get("metrics", [])
    if group_by and metrics:
        processed = apply_grouping(processed, metrics, group_by)

    sort_config = instruction.get("sort", {})
    processed = apply_sort(processed, sort_config)

    limit = instruction.get("limit")
    processed = apply_limit(processed, limit)

    return processed

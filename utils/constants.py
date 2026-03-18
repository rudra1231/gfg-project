"""
Constants for the Conversational BI Dashboard.

Contains application-wide constants and enumerations.
"""

# Chart Types
CHART_TYPE_BAR = "bar"
CHART_TYPE_LINE = "line"
CHART_TYPE_PIE = "pie"
CHART_TYPE_SCATTER = "scatter"
CHART_TYPE_HISTOGRAM = "histogram"

VALID_CHART_TYPES = [
    CHART_TYPE_BAR,
    CHART_TYPE_LINE,
    CHART_TYPE_PIE,
    CHART_TYPE_SCATTER,
    CHART_TYPE_HISTOGRAM,
]

# Aggregation Functions
AGG_SUM = "sum"
AGG_AVG = "avg"
AGG_MEAN = "mean"
AGG_COUNT = "count"
AGG_MIN = "min"
AGG_MAX = "max"

VALID_AGGREGATIONS = [
    AGG_SUM,
    AGG_AVG,
    AGG_MEAN,
    AGG_COUNT,
    AGG_MIN,
    AGG_MAX,
]

VALID_FILTER_OPERATORS = ["==", "!=", ">", "<", ">=", "<=", "in"]

VALID_TEMPORAL_GROUPINGS = ["year", "quarter", "month", "day"]
RECORD_COUNT_COLUMN = "Record Count"

# UI Constants
PAGE_TITLE = "Conversational BI Dashboard"
PAGE_ICON = "📊"
LAYOUT = "wide"
SIDEBAR_TITLE = "Settings"

# Error Messages
ERROR_INVALID_QUERY = "Please enter a valid query."
ERROR_NO_DATA = "No data available for the selected criteria."
ERROR_INVALID_CHART = "Unable to create chart from the given parameters."
ERROR_LLM_FAILURE = "Failed to process your query. Please try again."

# Success Messages
SUCCESS_QUERY_PROCESSED = "Query processed successfully!"
SUCCESS_CHART_CREATED = "Chart created successfully!"

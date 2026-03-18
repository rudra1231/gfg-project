"""
Utility Helper Functions.

Provides helper functions for data processing and formatting.
"""

import pandas as pd
from typing import Any


def format_currency(value: float) -> str:
    """
    Format a numeric value as currency.
    """
    try:
        if pd.isna(value):
            return "$0.00"
        return f"${value:,.2f}"
    except (ValueError, TypeError):
        return str(value)


def format_percentage(value: float) -> str:
    """
    Format a numeric value as percentage.
    """
    try:
        if pd.isna(value):
            return "0%"
        # If value is > 1 it's likely already 0-100 scale, else 0-1 scale
        if value <= 1.0 and value >= -1.0:
            return f"{value * 100:.1f}%"
        return f"{value:.1f}%"
    except (ValueError, TypeError):
        return str(value)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean DataFrame column names for display.
    """
    if df.empty:
        return df
    
    # Create a copy to prevent SettingWithCopyWarning
    df_clean = df.copy()
    
    # Replace underscores with spaces and title case
    new_cols = []
    for col in df_clean.columns:
        if isinstance(col, str):
            clean_name = col.replace('_', ' ').title()
            new_cols.append(clean_name)
        else:
            new_cols.append(col)
            
    df_clean.columns = new_cols
    return df_clean


def convert_to_serializable(obj: Any) -> Any:
    """
    Convert objects to JSON-serializable format.
    """
    if pd.isna(obj):
        return None
    if isinstance(obj, (int, float, str, bool)):
        return obj
    return str(obj)


def truncate_text(text: str, max_length: int = 50) -> str:
    """
    Truncate text to specified length.
    """
    if not isinstance(text, str):
        text = str(text)
        
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + '...'

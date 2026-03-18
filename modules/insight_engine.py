"""
Insight Engine Module.

Generates business insights from data analysis.
Provides natural language explanations of data trends.
"""

import pandas as pd
import numpy as np


def generate_trend_insights(df: pd.DataFrame, col: str) -> str:
    """
    Generate insights about data trends.
    
    Args:
        df: Input DataFrame (should be sorted by time/sequence beforehand)
        col: Column to analyze
        
    Returns:
        Natural language trend insight
    """
    if df.empty or col not in df.columns:
        return "Insufficient data to determine a trend."
        
    values = df[col].dropna().values
    
    if len(values) < 2:
        return f"Not enough data points to compute a trend for {col}."
        
    first_val = values[0]
    last_val = values[-1]
    
    if first_val == 0:
        return f"The metric '{col}' ended at {last_val:,.2f}."
        
    pct_change = ((last_val - first_val) / abs(first_val)) * 100
    
    direction = "increased" if pct_change > 0 else "decreased" if pct_change < 0 else "remained stable"
    
    insight = f"Over the selected period, {col} {direction}"
    if direction != "remained stable":
        insight += f" by {abs(pct_change):.1f}% (from {first_val:,.2f} to {last_val:,.2f})."
    else:
        insight += "."
        
    return insight


def generate_comparison_insights(df: pd.DataFrame, col1: str, col2: str) -> str:
    """
    Generate comparison insights between two columns (e.g., categorical vs numerical).
    
    Args:
        df: Input DataFrame
        col1: First column (typically category)
        col2: Second column (typically metric)
        
    Returns:
        Natural language comparison insight
    """
    if df.empty or col1 not in df.columns or col2 not in df.columns:
        return "Insufficient data to perform comparison."
        
    # Assuming col2 is numeric, find the max and min based on col1
    try:
        grouped = df.groupby(col1)[col2].sum().reset_index()
        if grouped.empty:
            return "No valid groups found for comparison."
            
        max_row = grouped.loc[grouped[col2].idxmax()]
        min_row = grouped.loc[grouped[col2].idxmin()]
        
        insight = (
            f"Comparing '{col2}' across '{col1}': "
            f"The highest value is '{max_row[col1]}' at {max_row[col2]:,.2f}, "
            f"while the lowest is '{min_row[col1]}' at {min_row[col2]:,.2f}."
        )
        return insight
    except Exception as e:
        return f"Could not compute distinct comparison. (Error: {str(e)})"


def generate_summary_insights(df: pd.DataFrame) -> dict:
    """
    Generate overall summary insights for the dataset.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary of key insights
    """
    if df.empty:
        return {"error": "Dataset is empty."}
        
    insights = {
        "total_records": len(df),
        "columns": list(df.columns),
    }
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        insights["numeric_summary"] = {}
        for col in numeric_cols:
            insights["numeric_summary"][col] = {
                "sum": float(df[col].sum()),
                "mean": float(df[col].mean()),
                "max": float(df[col].max()),
                "min": float(df[col].min())
            }
            
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        insights["categorical_summary"] = {}
        for col in categorical_cols:
            top_v = str(df[col].mode()[0]) if not df[col].empty and not pd.isna(df[col].mode().iloc[0]) else "N/A"
            if len(top_v) > 40:
                top_v = top_v[:37] + "..."
                
            insights["categorical_summary"][col] = {
                "unique_values": int(df[col].nunique()),
                "top_value": top_v
            }
            
    return insights


def format_insights_for_display(insights: dict) -> str:
    """
    Format insights for display in the UI.
    
    Args:
        insights: Dictionary of insights
        
    Returns:
        Formatted markdown string for display
    """
    if "error" in insights:
        return f"**Error:** {insights['error']}"
        
    markdown = []
    markdown.append(f"**Total Records Analyzed:** {insights.get('total_records', 0)}")
    
    num_summary = insights.get("numeric_summary", {})
    if num_summary:
        markdown.append("\n**Key Numeric Metrics:**")
        for col, stats in num_summary.items():
            markdown.append(f"- **{col}**: Total = {stats.get('sum', 0):,.2f}, Average = {stats.get('mean', 0):,.2f}")
            
    cat_summary = insights.get("categorical_summary", {})
    if cat_summary:
        markdown.append("\n**Key Categories:**")
        for col, stats in cat_summary.items():
            markdown.append(f"- **{col}**: Most common is '{stats.get('top_value')}' out of {stats.get('unique_values')} distinct values.")
            
    return "\n".join(markdown)

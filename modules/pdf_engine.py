"""
PDF Export Module.

Generates a professional PDF report from the dashboard's
current charts and AI insights using fpdf2.
"""

import io
import base64
from datetime import datetime
from typing import List, Optional

import pandas as pd

try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except ImportError:
    FPDF_AVAILABLE = False

try:
    import plotly.io as pio
    KALEIDO_AVAILABLE = True
except ImportError:
    KALEIDO_AVAILABLE = False


class DashboardPDF(FPDF):
    """Custom PDF class with header and footer."""

    def __init__(self, title="AI Business Intelligence Report"):
        super().__init__()
        self.report_title = title

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(80, 80, 80)
        self.cell(0, 8, self.report_title, align="L")
        self.set_font("Helvetica", "", 8)
        self.cell(0, 8, datetime.now().strftime("%Y-%m-%d %H:%M"), align="R", new_x="LMARGIN", new_y="NEXT")
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def _fig_to_png_bytes(fig) -> Optional[bytes]:
    """Convert a Plotly figure to PNG bytes using kaleido."""
    try:
        import plotly.io as pio
        # Set white background for export
        fig_copy = fig
        fig_copy.update_layout(
            paper_bgcolor='white',
            plot_bgcolor='#f8f9fa',
            font_color='#111',
        )
        return pio.to_image(fig_copy, format="png", width=900, height=400, scale=1.5)
    except Exception:
        return None


def generate_pdf_report(
    query_history: List[str],
    pinned_charts: List[dict],
    figures: List,
    ai_insight: Optional[str],
    dataset_name: str,
    df_shape: tuple
) -> bytes:
    """
    Generate a PDF dashboard report.
    
    Args:
        query_history: List of queries asked
        pinned_charts: List of pinned chart dicts [{title, intent, query}]
        figures: List of Plotly figure objects matching pinned_charts
        ai_insight: AI-generated insight text
        dataset_name: Name of the active dataset
        df_shape: (rows, cols) of the dataset
        
    Returns:
        PDF as bytes
    """
    if not FPDF_AVAILABLE:
        raise RuntimeError("fpdf2 package is required. Run: pip install fpdf2")

    pdf = DashboardPDF(title="AI Business Intelligence Report")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ---- COVER SECTION ----
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(60, 60, 200)
    pdf.cell(0, 12, "AI Business Intelligence", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 12, "Dashboard Report", new_x="LMARGIN", new_y="NEXT")
    
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Dataset: {dataset_name}  |  {df_shape[0]:,} rows × {df_shape[1]} columns", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%B %d, %Y at %I:%M %p')}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)

    # ---- AI INSIGHT ----
    if ai_insight:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(60, 80, 180)
        pdf.cell(0, 7, "AI Insight Summary", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        pdf.multi_cell(0, 5, ai_insight)
        pdf.ln(4)

    # ---- PINNED CHARTS ----
    if pinned_charts and figures:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 8, "Pinned Dashboard Charts", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        
        for i, (pin, fig) in enumerate(zip(pinned_charts, figures)):
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(60, 60, 180)
            pdf.cell(0, 7, f"{i+1}. {pin.get('title', 'Chart')}", new_x="LMARGIN", new_y="NEXT")
            
            if pin.get('query'):
                pdf.set_font("Helvetica", "I", 8)
                pdf.set_text_color(100, 100, 100)
                pdf.cell(0, 5, f'Query: "{pin["query"]}"', new_x="LMARGIN", new_y="NEXT")
            
            if fig is not None:
                img_bytes = _fig_to_png_bytes(fig)
                if img_bytes:
                    img_stream = io.BytesIO(img_bytes)
                    img_name = f"chart_{i}.png"
                    # Check vertical space remaining
                    if pdf.get_y() + 75 > pdf.h - 20:
                        pdf.add_page()
                    pdf.image(img_stream, x=10, w=185, h=75)
                else:
                    pdf.set_font("Helvetica", "I", 8)
                    pdf.set_text_color(160, 60, 60)
                    pdf.cell(0, 5, "[Chart image could not be rendered]", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(4)
    
    # ---- QUERY HISTORY ----
    if query_history:
        if pdf.get_y() + 30 > pdf.h - 20:
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(40, 40, 40)
        pdf.cell(0, 8, "Query History", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(70, 70, 70)
        for j, q in enumerate(query_history, 1):
            pdf.cell(0, 5, f"{j}. {q}", new_x="LMARGIN", new_y="NEXT")

    # Return as bytes
    return bytes(pdf.output())

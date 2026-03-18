"""
Conversational BI Dashboard - Main Application.

AI-powered dashboard that converts natural language queries
into interactive multi-chart dashboards.
"""

import os
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from modules import chart_engine
from modules import data_engine
from modules import fallback_engine
from modules import insight_engine
from modules import llm_engine
from modules import pdf_engine
from modules import query_validator
from utils import helpers


st.set_page_config(
    page_title="Spectra Analytics - AI Dashboard",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css():
    """Load and inject custom CSS from the assets folder."""
    css_path = os.path.join(config.BASE_DIR, "assets", "style.css")
    try:
        with open(css_path, "r", encoding="utf-8") as css_file:
            css = css_file.read()
            st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning("Custom CSS file not found. Using default Streamlit theme.")


inject_custom_css()


@st.cache_data(show_spinner=False)
def get_base_data(uploaded_file=None) -> pd.DataFrame:
    """Load the base dataset or an uploaded custom dataset."""
    if uploaded_file is not None:
        try:
            return data_engine.prepare_dataframe(data_engine.read_csv_source(uploaded_file))
        except Exception as exc:
            st.sidebar.error(f"Error reading uploaded file: {str(exc)}")

    try:
        return data_engine.load_data(config.DATA_PATH)
    except FileNotFoundError:
        st.error(f"Fallback dataset not found at: {config.DATA_PATH}. Please upload a CSV.")
        return pd.DataFrame()


def get_data_schema(df: pd.DataFrame) -> dict:
    """Extract schema from dataframe for the LLM."""
    if df.empty:
        return {}

    schema = {}
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique_vals = df[col].dropna().unique()

        col_type = "string/categorical"
        if "int" in dtype or "float" in dtype:
            col_type = "numeric"
        elif "datetime" in dtype:
            col_type = "datetime"

        sample = [helpers.convert_to_serializable(item) for item in list(unique_vals[:5])]

        schema[col] = {
            "type": col_type,
            "sample_values": sample,
        }

    return schema


def init_llm():
    """Initialize the LLM engine."""
    provider = config.LLM_PROVIDER or "groq"
    if provider == "nvidia":
        api_key = config.NVIDIA_API_KEY or os.getenv("NVIDIA_API_KEY", "")
        model_name = config.NVIDIA_MODEL_NAME or os.getenv("NVIDIA_MODEL_NAME", "")
        base_url = config.NVIDIA_API_BASE_URL or os.getenv("NVIDIA_API_BASE_URL", "")
    else:
        api_key = config.GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")
        model_name = config.GROQ_MODEL_NAME or os.getenv("GROQ_MODEL_NAME", "")
        base_url = None

    if not api_key:
        st.warning(f"{provider.title()} API key not found. Please set the matching key in your .env file.")
        return False

    try:
        llm_engine.initialize_llm(
            api_key=api_key,
            provider=provider,
            model_name=model_name,
            base_url=base_url,
        )
        return True
    except Exception as exc:
        st.error(f"Failed to initialize {provider.title()} LLM: {str(exc)}")
        return False


def _render_filter_chips(chart_intent: dict):
    """Render active filter conditions as inline tags above the chart."""
    filters = chart_intent.get("filters", [])
    if not filters:
        return

    chips_html = ""
    op_labels = {"==": "=", "!=": "!=", ">": ">", "<": "<", ">=": ">=", "<=": "<=", "in": "in"}
    for filter_obj in filters:
        col = filter_obj.get("column", "")
        op = op_labels.get(filter_obj.get("operator", ""), filter_obj.get("operator", ""))
        val = filter_obj.get("value", "")
        chips_html += (
            '<span style="display:inline-block;background:rgba(0,242,254,0.15);'
            "border:1px solid rgba(0,242,254,0.4);border-radius:20px;padding:2px 10px;"
            'font-size:0.75rem;color:#00f2fe;margin:2px 4px 6px 0;">'
            f"{col} {op} {val}</span>"
        )

    st.markdown(f"<div>{chips_html}</div>", unsafe_allow_html=True)


def render_dashboard_panel(chart_intent: dict, base_df: pd.DataFrame, panel_idx: int):
    """Render a single chart panel with title and chart."""
    try:
        processed_df = data_engine.process_query(base_df.copy(), chart_intent)
        if processed_df.empty:
            st.warning(f"No data matched the filters for: **{chart_intent.get('title', 'Chart')}**")
            return

        chart_type = chart_intent.get("chart_type", "bar")
        fig = chart_engine.render_chart(chart_type=chart_type, df=processed_df, params=chart_intent)
        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"chart_{panel_idx}_{id(chart_intent)}",
            config={
                "displayModeBar": True,
                "displaylogo": False,
                "toImageButtonOptions": {"format": "png", "filename": f"chart_{panel_idx}"},
            },
        )
    except ValueError as exc:
        err_msg = str(exc)
        if "not found in the dataset" in err_msg:
            bad_col = err_msg.split("'")[1] if "'" in err_msg else ""
            available = list(base_df.columns)
            close = [col for col in available if bad_col.lower()[:4] in col.lower()] if bad_col else []
            suggestion = f" Did you mean: `{'`, `'.join(close[:3])}`?" if close else ""
            st.error(f"Warning: {err_msg}{suggestion}")
        else:
            st.error(f"Warning: {err_msg}")
    except Exception as exc:
        st.error(f"Rendering error: {str(exc)}")


def _init_session_state():
    """Initialize session state keys used throughout the app."""
    defaults = {
        "query": "",
        "query_input": "",
        "dashboard_panels": [],
        "follow_ups": [],
        "query_history": [],
        "last_query": None,
        "ai_insight": None,
        "active_dataset": "default",
        "pinned_charts": [],
        "live_figures": [],
        "run_requested": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main():
    """Main application entry point."""
    st.title("✨ Spectra Analytics")
    st.markdown("Ask questions in natural language to generate instant data insights.")
    st.divider()

    llm_ready = init_llm()
    _init_session_state()

    def set_query(query_text, auto_run=False):
        sanitized = query_validator.sanitize_query(query_text)
        st.session_state.query = sanitized
        st.session_state.query_input = sanitized
        if auto_run:
            st.session_state.run_requested = True

    def clear_query():
        st.session_state.query = ""
        st.session_state.query_input = ""
        st.session_state.dashboard_panels = []
        st.session_state.follow_ups = []
        st.session_state.last_query = None
        st.session_state.ai_insight = None
        st.session_state.run_requested = False

    with st.sidebar:
        st.header("📂 Data Source")
        uploaded_file = st.file_uploader("Upload your own dataset (CSV)", type=["csv"])
        base_df = get_base_data(uploaded_file)
        schema = get_data_schema(base_df)

        if base_df.empty:
            st.stop()

        if uploaded_file:
            current_dataset = uploaded_file.name
            st.success(f"Loaded: {uploaded_file.name} ({len(base_df):,} rows)")
        else:
            current_dataset = "default"
            st.caption(f"Using default dataset ({len(base_df):,} rows)")

        if current_dataset != st.session_state.active_dataset:
            st.session_state.active_dataset = current_dataset
            st.session_state.query = ""
            st.session_state.query_input = ""
            st.session_state.dashboard_panels = []
            st.session_state.follow_ups = []
            st.session_state.last_query = None
            st.session_state.ai_insight = None
            st.session_state.query_history = []
            st.session_state.pinned_charts = []
            st.session_state.run_requested = False

        st.divider()
        st.header("🎛️ Query")

        st.text_input(
            "Ask a business question",
            placeholder="e.g., Show me total claims by policy type",
            key="query_input",
        )
        st.session_state.query = st.session_state.query_input

        use_memory = st.toggle(
            "🧠 Conversational Memory",
            value=True,
            help="Pass your previous chart context for follow-up refinements.",
        )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("▶ Analyze", type="primary", use_container_width=True):
                st.session_state.run_requested = True
        with col_b:
            if st.button("🗑 Clear", use_container_width=True, on_click=clear_query):
                st.rerun()

        st.divider()
        with st.expander("🎛️ What-If Scenarios"):
            st.markdown("Simulate changes to your data for forecasting.")
            numeric_cols = base_df.select_dtypes(include=["number"]).columns.tolist()
            sim_cols = [
                col
                for col in numeric_cols
                if "id" not in col.lower() and "year" not in col.lower() and "zip" not in col.lower()
            ]
            sim_adjustments = {}
            if sim_cols:
                for col in sim_cols[:2]:
                    sim_adjustments[col] = st.slider(
                        f"Adjust {col.replace('_', ' ').title()}",
                        min_value=-50,
                        max_value=50,
                        value=0,
                        step=5,
                        format="%d%%",
                    )
            else:
                st.caption("No valid numeric columns found for simulation.")

        if any(val != 0 for val in sim_adjustments.values()):
            base_df = base_df.copy()
            for col, pct in sim_adjustments.items():
                if pct != 0:
                    base_df[col] = base_df[col] * (1.0 + (pct / 100.0))

        st.divider()
        pinned_count = len(st.session_state.pinned_charts)
        if pinned_count > 0:
            st.caption(f"📌 {pinned_count} chart{'s' if pinned_count > 1 else ''} pinned to dashboard")

        st.divider()
        st.subheader("💡 Example Queries")
        examples = [
            "Total claims by policy type",
            "Trend of claim amounts over time",
            "Compare claims by status",
            "Top 5 incidents by claim amount",
            "Average claim amount by incident type",
        ]
        for example in examples:
            st.button(example, on_click=set_query, args=(example, True), use_container_width=True)

        st.divider()
        with st.expander("🕒 Query History"):
            if not st.session_state.query_history:
                st.caption("No queries yet.")
            else:
                for past_query in reversed(st.session_state.query_history[-10:]):
                    st.button(
                        past_query,
                        on_click=set_query,
                        args=(past_query, True),
                        use_container_width=True,
                        key=f"hist_{past_query[:30]}",
                    )

        st.divider()
        st.caption("powered by Llama 3 on Groq")

    tab_dash = st.tabs(["Dashboard 📊"])[0]

    with tab_dash:
        display_df = base_df
        st.subheader("📊 Key Performance Indicators")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", f"{len(display_df):,}")
        numeric_cols = display_df.select_dtypes(include=["number"]).columns.tolist()
        with col2:
            if "claim_amount" in numeric_cols:
                st.metric("Total Claim Amount", f"${display_df['claim_amount'].sum():,.0f}")
            elif numeric_cols:
                st.metric(f"Total {numeric_cols[0]}", f"{display_df[numeric_cols[0]].sum():,.0f}")
            else:
                st.metric("Columns", f"{len(display_df.columns)}")
        with col3:
            if "claim_amount" in numeric_cols:
                st.metric("Avg Claim Size", f"${display_df['claim_amount'].mean():,.0f}")
            elif len(numeric_cols) > 1:
                st.metric(f"Avg {numeric_cols[1]}", f"{display_df[numeric_cols[1]].mean():,.0f}")
            else:
                st.metric("Data Points", f"{display_df.size:,}")
        with col4:
            categorical_cols = display_df.select_dtypes(exclude=["number"]).columns.tolist()
            if categorical_cols:
                primary_cat = categorical_cols[0]
                if primary_cat == "claim_id" and len(categorical_cols) > 1:
                    primary_cat = categorical_cols[1]
                st.metric(
                    f"Unique {primary_cat.replace('_', ' ').title()}",
                    f"{display_df[primary_cat].nunique():,}",
                )
            else:
                st.metric("Shape", f"{display_df.shape[0]}x{display_df.shape[1]}")

        st.divider()

        trigger_query = st.session_state.run_requested
        if trigger_query:
            st.session_state.run_requested = False

        if trigger_query:
            sanitized_query = query_validator.sanitize_query(st.session_state.query)
            st.session_state.query = sanitized_query

            if not sanitized_query:
                st.warning("Please enter a business question before analyzing.")
            elif not query_validator.validate_query(sanitized_query):
                st.warning("Please enter a more specific business question.")
            elif not llm_ready:
                st.warning("LLM is not ready. Please check your configured API provider and key.")
            else:
                with st.spinner(f"🔍 Analyzing: *{sanitized_query}*..."):
                    try:
                        previous_query = None
                        previous_charts = None
                        if use_memory and st.session_state.last_query and st.session_state.dashboard_panels:
                            previous_query = st.session_state.last_query
                            previous_charts = st.session_state.dashboard_panels

                        numeric_columns = base_df.select_dtypes(include=["number"]).columns.tolist()
                        categorical_columns = base_df.select_dtypes(exclude=["number"]).columns.tolist()
                        enriched_schema = {
                            "__column_hints__": {
                                "NUMERIC_COLUMNS_ONLY_USE_THESE_AS_METRICS": numeric_columns,
                                "CATEGORICAL_COLUMNS_USE_THESE_FOR_GROUP_BY": categorical_columns,
                                "ALL_EXACT_COLUMN_NAMES": list(base_df.columns),
                            },
                            **schema,
                        }

                        result = llm_engine.generate_multi_chart_instructions(
                            query=sanitized_query,
                            schema=enriched_schema,
                            previous_query=previous_query,
                            previous_charts=previous_charts,
                        )
                        validated_result = query_validator.validate_multi_chart_result(result, enriched_schema)

                        active_result = None
                        info_message = None
                        warning_message = None

                        if result.get("error") or not validated_result.get("charts"):
                            fallback_result = fallback_engine.build_fallback_result(
                                query=sanitized_query,
                                schema=enriched_schema,
                            )
                            fallback_validated = query_validator.validate_multi_chart_result(
                                fallback_result, enriched_schema
                            )

                            if fallback_validated.get("charts"):
                                active_result = fallback_validated
                                info_message = (
                                    "Used a schema-aware fallback because the AI response did not match this dataset."
                                )
                            elif fallback_result.get("error"):
                                warning_message = f"Warning: {fallback_result['error']}"
                            elif result.get("error"):
                                warning_message = f"Warning: {result['error']}"
                            else:
                                detail = " ".join(validated_result.get("errors", []))
                                if detail:
                                    warning_message = f"Warning: {detail}"
                                else:
                                    warning_message = (
                                        "The AI could not generate a valid chart for this query. Try rephrasing."
                                    )
                        else:
                            active_result = validated_result
                            if validated_result.get("errors"):
                                info_message = (
                                    "Skipped invalid AI-generated chart instructions that did not match the dataset schema."
                                )

                        if warning_message:
                            st.warning(warning_message)
                        elif active_result:
                            if info_message:
                                st.info(info_message)

                            st.session_state.dashboard_panels = active_result["charts"]
                            st.session_state.follow_ups = active_result.get("follow_up_suggestions", [])
                            st.session_state.last_query = sanitized_query

                            if sanitized_query not in st.session_state.query_history:
                                st.session_state.query_history.append(sanitized_query)

                            try:
                                first_processed = data_engine.process_query(
                                    base_df.copy(), active_result["charts"][0]
                                )
                                summary = insight_engine.generate_summary_insights(first_processed)
                                st.session_state.ai_insight = llm_engine.generate_insights(
                                    summary, active_result["charts"][0]
                                )
                            except Exception:
                                st.session_state.ai_insight = None
                    except Exception as exc:
                        fallback_result = fallback_engine.build_fallback_result(
                            query=sanitized_query,
                            schema=enriched_schema,
                        )
                        fallback_validated = query_validator.validate_multi_chart_result(
                            fallback_result, enriched_schema
                        )

                        if fallback_validated.get("charts"):
                            st.info(
                                "Used a schema-aware fallback because AI query processing failed."
                            )
                            st.session_state.dashboard_panels = fallback_validated["charts"]
                            st.session_state.follow_ups = fallback_validated.get("follow_up_suggestions", [])
                            st.session_state.last_query = sanitized_query

                            if sanitized_query not in st.session_state.query_history:
                                st.session_state.query_history.append(sanitized_query)

                            try:
                                first_processed = data_engine.process_query(
                                    base_df.copy(), fallback_validated["charts"][0]
                                )
                                summary = insight_engine.generate_summary_insights(first_processed)
                                st.session_state.ai_insight = llm_engine.generate_insights(
                                    summary, fallback_validated["charts"][0]
                                )
                            except Exception:
                                st.session_state.ai_insight = None
                        else:
                            st.error(f"Warning: Error processing query: {str(exc)}")

        if st.session_state.dashboard_panels:
            if st.session_state.ai_insight:
                st.info(f"💡 **AI Insight:** {st.session_state.ai_insight}")

            panels = st.session_state.dashboard_panels
            num_charts = len(panels)

            if num_charts == 1:
                with st.container(border=True):
                    title = panels[0].get("title", "Chart")
                    h_col, p_col = st.columns([5, 1])
                    with h_col:
                        st.markdown(f"#### {title}")
                    with p_col:
                        pin_key = f"pin_0_{title[:20]}"
                        already_pinned = any(item["title"] == title for item in st.session_state.pinned_charts)
                        if already_pinned:
                            if st.button("📌 Pinned", key=pin_key, use_container_width=True):
                                st.session_state.pinned_charts = [
                                    item for item in st.session_state.pinned_charts if item["title"] != title
                                ]
                                st.rerun()
                        else:
                            if st.button("📌 Pin", key=pin_key, use_container_width=True):
                                st.session_state.pinned_charts.append(
                                    {"title": title, "intent": panels[0], "query": st.session_state.last_query}
                                )
                                st.rerun()
                    _render_filter_chips(panels[0])
                    render_dashboard_panel(panels[0], base_df, 0)
            else:
                for index in range(0, num_charts, 2):
                    col_left, col_right = st.columns(2)
                    with col_left:
                        with st.container(border=True):
                            title_left = panels[index].get("title", "Chart")
                            h_col, p_col = st.columns([5, 1])
                            with h_col:
                                st.markdown(f"#### {title_left}")
                            with p_col:
                                pin_key_left = f"pin_{index}_{title_left[:20]}"
                                already_pinned_left = any(
                                    item["title"] == title_left for item in st.session_state.pinned_charts
                                )
                                if already_pinned_left:
                                    if st.button("📌", key=pin_key_left, use_container_width=True, help="Click to unpin"):
                                        st.session_state.pinned_charts = [
                                            item
                                            for item in st.session_state.pinned_charts
                                            if item["title"] != title_left
                                        ]
                                        st.rerun()
                                else:
                                    if st.button("📌", key=pin_key_left, use_container_width=True, help="Pin to dashboard"):
                                        st.session_state.pinned_charts.append(
                                            {"title": title_left, "intent": panels[index], "query": st.session_state.last_query}
                                        )
                                        st.rerun()
                            _render_filter_chips(panels[index])
                            render_dashboard_panel(panels[index], base_df, index)

                    if index + 1 < num_charts:
                        with col_right:
                            with st.container(border=True):
                                title_right = panels[index + 1].get("title", "Chart")
                                h_col, p_col = st.columns([5, 1])
                                with h_col:
                                    st.markdown(f"#### {title_right}")
                                with p_col:
                                    pin_key_right = f"pin_{index+1}_{title_right[:20]}"
                                    already_pinned_right = any(
                                        item["title"] == title_right for item in st.session_state.pinned_charts
                                    )
                                    if already_pinned_right:
                                        if st.button(
                                            "📌",
                                            key=pin_key_right,
                                            use_container_width=True,
                                            help="Click to unpin",
                                        ):
                                            st.session_state.pinned_charts = [
                                                item
                                                for item in st.session_state.pinned_charts
                                                if item["title"] != title_right
                                            ]
                                            st.rerun()
                                    else:
                                        if st.button(
                                            "📌",
                                            key=pin_key_right,
                                            use_container_width=True,
                                            help="Pin to dashboard",
                                        ):
                                            st.session_state.pinned_charts.append(
                                                {
                                                    "title": title_right,
                                                    "intent": panels[index + 1],
                                                    "query": st.session_state.last_query,
                                                }
                                            )
                                            st.rerun()
                                _render_filter_chips(panels[index + 1])
                                render_dashboard_panel(panels[index + 1], base_df, index + 1)

            with st.expander("🔍 View AI-Generated Instructions (JSON)"):
                st.json({"charts": panels})

            if st.session_state.follow_ups:
                st.divider()
                st.markdown("**💬 You might also ask:**")
                follow_up_cols = st.columns(min(len(st.session_state.follow_ups), 3))
                for idx, suggestion in enumerate(st.session_state.follow_ups[:3]):
                    with follow_up_cols[idx]:
                        st.button(
                            suggestion,
                            on_click=set_query,
                            args=(suggestion, True),
                            use_container_width=True,
                            key=f"followup_{idx}",
                        )

            st.divider()

            col_title, col_export = st.columns([3, 1])
            with col_title:
                st.subheader("📋 Dataset Preview")
            with col_export:
                csv_data = base_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download CSV",
                    data=csv_data,
                    file_name="dashboard_data.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            st.dataframe(base_df.head(100), use_container_width=True, hide_index=True)
        else:
            st.markdown(
                """
                <div style="text-align:center; padding: 4rem 2rem; opacity: 0.5;">
                    <h2>📊 Your Dashboard Appears Here</h2>
                    <p>Type a business question in the sidebar and hit <strong>Analyze</strong> to generate your charts.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if st.session_state.pinned_charts:
            st.divider()
            pin_header_col, export_pdf_col, pin_clear_col = st.columns([3, 1, 1])
            with pin_header_col:
                st.subheader("📌 Pinned Dashboard")
            with pin_clear_col:
                if st.button("🗑 Clear Pins", use_container_width=True):
                    st.session_state.pinned_charts = []
                    st.rerun()
            with export_pdf_col:
                if st.button("📄 Export PDF", use_container_width=True, type="primary"):
                    with st.spinner("Generating PDF Report..."):
                        try:
                            export_figs = []
                            for pin in st.session_state.pinned_charts:
                                processed = data_engine.process_query(base_df.copy(), pin["intent"])
                                chart_type = pin["intent"].get("chart_type", "bar")
                                export_figs.append(chart_engine.render_chart(chart_type, processed, pin["intent"]))

                            pdf_bytes = pdf_engine.generate_pdf_report(
                                query_history=st.session_state.query_history,
                                pinned_charts=st.session_state.pinned_charts,
                                figures=export_figs,
                                ai_insight=st.session_state.ai_insight,
                                dataset_name=st.session_state.active_dataset,
                                df_shape=base_df.shape,
                            )
                            st.download_button(
                                label="⬇️ Download PDF Now",
                                data=pdf_bytes,
                                file_name=f"dashboard_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                                mime="application/pdf",
                                use_container_width=True,
                                type="primary",
                            )
                        except Exception as exc:
                            st.error(f"Error generating PDF: {str(exc)}")

            pinned = st.session_state.pinned_charts
            for row_start in range(0, len(pinned), 2):
                pcol_left, pcol_right = st.columns(2)
                with pcol_left:
                    pin = pinned[row_start]
                    with st.container(border=True):
                        st.caption(f"🔍 *{pin['query']}*")
                        st.markdown(f"**{pin['title']}**")
                        render_dashboard_panel(pin["intent"], base_df, f"pinned_{row_start}")
                if row_start + 1 < len(pinned):
                    with pcol_right:
                        pin2 = pinned[row_start + 1]
                        with st.container(border=True):
                            st.caption(f"🔍 *{pin2['query']}*")
                            st.markdown(f"**{pin2['title']}**")
                            render_dashboard_panel(pin2["intent"], base_df, f"pinned_{row_start+1}")

if __name__ == "__main__":
    main()

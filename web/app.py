"""
Main entry point and page router for the ClimateAction search engine.

Registers the landing page, query results page, textual analysis page,
and searching history page via st.navigation() while keeping Streamlit's
default page menu hidden.

Usage (from project root):
    streamlit run web/app.py
"""
import streamlit as st

PAGE_TITLE = "ClimateAction"


def init_shared_state():
    """Initialize session state keys shared across pages."""
    defaults = {
        "base_query": "",
        "search_query": "",
        "extra_words": [],
        "search_results": [],
        "top_words": [],
        "applied_filter_words": [],
        "applied_date_from": None,
        "applied_date_to": None,
        "applied_sort": "relevance",
        "last_executed_input": "",
        "needs_initial_search": False,
        "current_page": 1,
        "filter_minimized": False,
        "date_error": "",
        "search_error": "",
        # Textual Analysis / Voyant Cirrus state
        "analysis_triggered": False,
        "voyant_corpus_id": "",
        "voyant_input_url": "",
        "voyant_base_url": "",
        "voyant_error": "",
        "analyzed_doc_count": 0,
        "analyzed_desc_count": 0,
        "analyzed_corpus_text": "",
        # Searching History state
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def build_navigation():
    """Register application pages and return the hidden navigation router."""
    landing_page = st.Page(
        "landing.py",
        title="ClimateAction",
        default=True,
    )
    results_page = st.Page(
        "query_results.py",
        title="ClimateAction | Query Results",
    )
    analysis_page = st.Page(
        "textual_analysis.py",
        title="ClimateAction | Textual Analysis",
    )
    history_page = st.Page(
        "searching_history.py",
        title="ClimateAction | Searching History",
    )
    return st.navigation(
        [landing_page, results_page, analysis_page, history_page],
        position="hidden",
    )


def main():
    st.set_page_config(
        page_title=PAGE_TITLE,
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    init_shared_state()
    router = build_navigation()
    router.run()


if __name__ == "__main__":
    main()

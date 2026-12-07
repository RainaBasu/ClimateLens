"""
Main entry point and page router for the ClimateAction search engine
with the Modified RM3 Relevance Feedback Model.

Registers the landing page, query results page, textual analysis page,
and searching history page via st.navigation() while keeping Streamlit's
default page menu hidden.

Usage (from project root):
    streamlit run web/app.py
"""
import streamlit as st

PAGE_TITLE = "ClimateAction"

DEFAULT_RM3_WEIGHTS = {
    "w_query": 0.45,
    "w_prf": 0.15,
    "w_click": 0.25,
    "w_exp": 0.15,
    "w_llm": 0.15,
}


def init_shared_state():
    """Initialize session state keys shared across all ClimateAction pages."""
    defaults = {
        "base_query": "",
        "search_query": "",
        "query_words_only": "",
        "applied_suggested_words": [],
        "extra_words": [],
        "search_results": [],
        "stage1_results": [],
        "top_words": [],
        "pinned_filter_words": [],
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
        # Modified RM3 Relevance Feedback state
        "retrieval_model": "Modified RM3",      # "Modified RM3" or "Baseline BM25"
        "auto_prf_initial": False,              # Round 0 runs pure BM25 unless enabled
        "filter_word_mode": "RM3 Soft Boost",   # "RM3 Soft Boost" or "Hard AND Filter"
        "rm3_round": 0,
        "rm3_info": None,
        "rm3_weights": dict(DEFAULT_RM3_WEIGHTS),
        "rm3_prf_docs": 15,
        "rm3_expansion_terms": 20,
        "rm3_excluded_stems": [],
        "marked_relevant_docs": {},
        "session_history_ids_for_query": [],
        # Suggested Words Bar state
        "suggested_query_words": [],
        "suggested_bar_notice": "",
        # Textual Analysis / Voyant Cirrus & LLM state
        "analysis_triggered": False,
        "voyant_corpus_id": "",
        "voyant_input_url": "",
        "voyant_base_url": "",
        "voyant_error": "",
        "analyzed_doc_count": 0,
        "analyzed_desc_count": 0,
        "analyzed_corpus_text": "",
        "llm_triggered": False,
        "llm_summary": "",
        "llm_suggested_words": [],
        "llm_selected_words": [],
        "llm_error": "",
        "llm_submit_warning": "",
        "llm_analyzed_doc_count": 0,
        "llm_analyzed_desc_count": 0,
        "llm_clicked_used": 0,
        "llm_prf_used": 0,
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

"""
Searching History page for the ClimateAction search engine.

Displays all recorded searches chronologically (Search #1, Search #2, ...)
including retrieval model (Baseline BM25 vs Modified RM3), RM3 round, active
channel weights, top RM3 expansion terms, query words, LLM suggested words,
filter words (and mode), date range, and clicked website numbers ([1.] [3.] ...),
with plain-text (.txt) export.

Run via the main router:
    streamlit run web/app.py
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from history_tracker import (
    clear_search_history,
    format_history_as_txt,
    sync_history_click_counts,
)

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent

DATE_INPUT_KEYS = [
    "date_from_year",
    "date_from_month",
    "date_from_day",
    "date_to_year",
    "date_to_month",
    "date_to_day",
]


def resolve_asset(filename: str) -> Path:
    """Locate an image asset in web/ first, falling back to the project root."""
    web_path = WEB_DIR / filename
    return web_path if web_path.exists() else PROJECT_ROOT / filename


def get_image_base64(filepath: Path) -> str:
    """Read an image file and encode it as a Base64 string for CSS."""
    if not filepath.exists():
        return ""
    with open(filepath, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


def reset_analysis_state():
    """Clear cached Voyant and LLM analysis outputs."""
    st.session_state["analysis_triggered"] = False
    st.session_state["voyant_corpus_id"] = ""
    st.session_state["voyant_input_url"] = ""
    st.session_state["voyant_base_url"] = ""
    st.session_state["voyant_error"] = ""
    st.session_state["analyzed_doc_count"] = 0
    st.session_state["analyzed_desc_count"] = 0
    st.session_state["analyzed_corpus_text"] = ""

    st.session_state["llm_triggered"] = False
    st.session_state["llm_summary"] = ""
    st.session_state["llm_suggested_words"] = []
    st.session_state["llm_selected_words"] = []
    st.session_state["llm_error"] = ""
    st.session_state["llm_submit_warning"] = ""
    st.session_state["llm_analyzed_doc_count"] = 0
    st.session_state["llm_analyzed_desc_count"] = 0
    st.session_state["llm_clicked_used"] = 0
    st.session_state["llm_prf_used"] = 0
    st.session_state.pop("llm_suggested_pills", None)


def init_page_state():
    """Ensure shared session state keys exist."""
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
        "date_error": "",
        "search_error": "",
        "rm3_round": 0,
        "rm3_info": None,
        "rm3_excluded_stems": [],
        "marked_relevant_docs": {},
        "session_history_ids_for_query": [],
        "suggested_query_words": [],
        "suggested_bar_notice": "",
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "history_search_input" not in st.session_state:
        st.session_state["history_search_input"] = st.session_state["base_query"]


def clear_all_search_state():
    """Clear active query/results before returning to landing (preserves search_history)."""
    st.session_state["base_query"] = ""
    st.session_state["search_query"] = ""
    st.session_state["query_words_only"] = ""
    st.session_state["applied_suggested_words"] = []
    st.session_state["extra_words"] = []
    st.session_state["search_results"] = []
    st.session_state["stage1_results"] = []
    st.session_state["top_words"] = []
    st.session_state["pinned_filter_words"] = []
    st.session_state["applied_filter_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["last_executed_input"] = ""
    st.session_state["needs_initial_search"] = False
    st.session_state["current_page"] = 1
    st.session_state["date_error"] = ""
    st.session_state["search_error"] = ""
    st.session_state["active_history_id"] = None
    st.session_state["rm3_round"] = 0
    st.session_state["rm3_info"] = None
    st.session_state["rm3_excluded_stems"] = []
    st.session_state["marked_relevant_docs"] = {}
    st.session_state["session_history_ids_for_query"] = []
    st.session_state["suggested_query_words"] = []
    st.session_state["suggested_bar_notice"] = ""
    st.session_state.pop("suggested_bar_pills", None)
    reset_analysis_state()

    for wkey in (
        "landing_search_input",
        "results_search_input",
        "analysis_search_input",
        "history_search_input",
    ):
        st.session_state.pop(wkey, None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if key.startswith("filter_word_cb_") or key.startswith("rel_doc_cb_"):
            st.session_state.pop(key, None)


def handle_search_input(current_input: str):
    """If the user submits a new query from this page's search bar, run it on Query Results."""
    cleaned = " ".join(current_input.strip().split())
    previous = " ".join(st.session_state.get("base_query", "").strip().split())

    if cleaned == previous:
        return

    st.session_state["search_query"] = cleaned
    st.session_state["base_query"] = cleaned
    st.session_state["query_words_only"] = cleaned
    st.session_state["applied_suggested_words"] = []
    st.session_state["extra_words"] = []
    st.session_state["search_results"] = []
    st.session_state["stage1_results"] = []
    st.session_state["top_words"] = []
    st.session_state["pinned_filter_words"] = []
    st.session_state["applied_filter_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["last_executed_input"] = ""
    st.session_state["needs_initial_search"] = bool(cleaned)
    st.session_state["current_page"] = 1
    st.session_state["date_error"] = ""
    st.session_state["search_error"] = ""
    st.session_state["rm3_round"] = 0
    st.session_state["rm3_info"] = None
    st.session_state["rm3_excluded_stems"] = []
    st.session_state["marked_relevant_docs"] = {}
    st.session_state["session_history_ids_for_query"] = []
    st.session_state["suggested_query_words"] = []
    st.session_state.pop("suggested_bar_pills", None)
    reset_analysis_state()

    st.session_state.pop("results_search_input", None)
    st.session_state.pop("analysis_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if key.startswith("filter_word_cb_") or key.startswith("rel_doc_cb_"):
            st.session_state.pop(key, None)

    if cleaned:
        st.switch_page("query_results.py")


def apply_custom_styles():
    """Inject CSS matching ClimateAction pages for navbar, banner, left buttons, and history cards."""
    bg_base64 = get_image_base64(resolve_asset("tree_background.jpg"))
    arrow_base64 = get_image_base64(resolve_asset("arrow.png"))

    custom_css = f"""
    <style>
        [data-testid="stAppViewContainer"] {{ background-color: #ffffff; }}
        [data-testid="stHeader"] {{ background: transparent; }}
        .block-container {{
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }}

        .nav-divider {{
            text-align: center;
            font-size: 1.75rem;
            font-weight: 300;
            color: #222222;
            line-height: 2.6rem;
            user-select: none;
        }}

        .st-key-nav_back button {{
            background: url("data:image/png;base64,{arrow_base64}") no-repeat center center !important;
            background-size: contain !important;
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: transparent !important;
            height: 44px;
            transition: transform 0.12s ease;
        }}

        .st-key-nav_back button:hover {{ transform: scale(1.06); }}

        .st-key-nav_results button,
        .st-key-nav_analysis button,
        .st-key-nav_history button {{
            background-color: transparent !important;
            color: #111111 !important;
            border: none !important;
            font-size: 1.15rem;
            font-weight: 500;
            height: 44px;
            box-shadow: none !important;
        }}

        .st-key-nav_history button {{
            font-weight: 700 !important;
            text-decoration: underline;
            text-underline-offset: 6px;
        }}

        .st-key-nav_results button:hover,
        .st-key-nav_analysis button:hover,
        .st-key-nav_history button:hover {{
            background-color: #f3f4f6 !important;
        }}

        div[data-testid="stVerticalBlock"]:has(#search-banner-anchor):not(:has(#nav-bar-anchor)) {{
            background: linear-gradient(rgba(0, 0, 0, 0.25), rgba(0, 0, 0, 0.25)),
                        url("data:image/jpeg;base64,{bg_base64}") no-repeat center center;
            background-size: cover;
            padding: 1.25rem 2.5rem;
            margin-top: 0.5rem;
            margin-bottom: 1.25rem;
            border-radius: 4px;
        }}

        div[data-testid="stVerticalBlock"]:has(#search-banner-anchor):not(:has(#nav-bar-anchor)) div[data-testid="stHorizontalBlock"] {{
            align-items: center;
        }}

        .banner-brand-title {{
            font-family: 'Helvetica Neue', Arial, sans-serif;
            font-size: 2.6rem;
            font-weight: 800;
            font-style: italic;
            color: #4ade80 !important;
            text-shadow: 2px 3px 10px rgba(0, 0, 0, 0.75);
            margin: 0;
            height: 2.75rem;
            line-height: 2.75rem;
            transform: translateY(-0.5rem);
            white-space: nowrap;
            user-select: none;
        }}

        div[data-testid="stVerticalBlock"]:has(#search-banner-anchor):not(:has(#nav-bar-anchor)) [data-testid="stTextInput"] input {{
            background-color: #ffffff;
            color: #222222;
            border-radius: 999px;
            padding: 0.7rem 1.25rem;
            border: none;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
            font-size: 1rem;
        }}

        .st-key-btn_clear_history button {{
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px;
            font-size: 1.05rem;
            font-weight: 800;
            letter-spacing: 0.8px;
            height: 50px;
            box-shadow: 0 3px 8px rgba(0, 0, 0, 0.18);
        }}

        .st-key-btn_clear_history button:hover {{ background-color: #155820 !important; }}

        .history-meta-box {{
            margin-top: 0.85rem;
            margin-bottom: 0.85rem;
            padding-top: 0.75rem;
            padding-bottom: 0.75rem;
            border-top: 1px solid #e5e7eb;
            border-bottom: 1px solid #e5e7eb;
            font-size: 0.86rem;
            color: #374151;
            line-height: 1.6;
        }}

        .history-meta-label {{ font-weight: 700; color: #111827; }}

        .history-header-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.85rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid #e5e7eb;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}

        .history-title {{ font-size: 1.15rem; font-weight: 700; color: #1f2937; }}

        .history-count-badge {{
            font-size: 0.86rem;
            font-weight: 600;
            color: #15803d;
            background-color: #dcfce7;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
        }}

        .history-scroll-container {{
            height: 540px;
            overflow-y: auto;
            padding-right: 0.6rem;
        }}

        .history-card {{
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-left: 4px solid #1b6e28;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.75rem;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .history-card-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}

        .history-card-index {{ font-size: 0.94rem; font-weight: 700; color: #111827; }}

        .history-model-rm3 {{
            display: inline-block;
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.08rem 0.5rem;
            border-radius: 999px;
            margin-left: 0.45rem;
        }}

        .history-model-bm25 {{
            display: inline-block;
            background-color: #f3f4f6;
            color: #374151;
            border: 1px solid #d1d5db;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.08rem 0.5rem;
            border-radius: 999px;
            margin-left: 0.45rem;
        }}

        .history-card-time {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            color: #4b5563;
        }}

        .history-card-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.35rem 1rem;
            font-size: 0.89rem;
            color: #374151;
        }}

        .history-full-row {{ grid-column: 1 / -1; }}

        .history-suggested-row,
        .history-clicks-row,
        .history-rm3-row {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.3rem;
        }}

        .history-suggested-pill {{
            display: inline-block;
            background-color: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
            font-weight: 600;
            padding: 0.04rem 0.48rem;
            border-radius: 999px;
            font-size: 0.8rem;
        }}

        .history-rm3-pill {{
            display: inline-block;
            background-color: #f3f4f6;
            color: #1f2937;
            border: 1px solid #d1d5db;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.78rem;
            padding: 0.04rem 0.42rem;
            border-radius: 6px;
        }}

        .history-field-label {{ font-weight: 700; color: #111827; }}

        .history-clicks-pill {{
            display: inline-block;
            background-color: #dbeafe;
            color: #1d4ed8;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            padding: 0.06rem 0.45rem;
            border-radius: 6px;
            font-size: 0.82rem;
        }}

        .history-no-clicks {{ color: #6b7280; font-style: italic; }}

        .history-placeholder {{
            height: 480px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            background-color: #f9fafb;
            border: 2px dashed #d1d5db;
            border-radius: 10px;
            padding: 2rem;
            color: #4b5563;
        }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def render_top_navbar():
    """Render the shared top navigation bar."""
    st.markdown('<span id="nav-bar-anchor"></span>', unsafe_allow_html=True)

    col_back, div1, col_res, div2, col_ana, div3, col_his = st.columns(
        [0.9, 0.2, 2.2, 0.2, 2.2, 0.2, 2.4]
    )

    with col_back:
        if st.button(" ", key="nav_back", use_container_width=True, help="Back to Landing Page"):
            clear_all_search_state()
            st.switch_page("landing.py")

    with div1:
        st.markdown('<div class="nav-divider">|</div>', unsafe_allow_html=True)

    with col_res:
        if st.button("Query Results", key="nav_results", use_container_width=True):
            st.session_state["results_search_input"] = st.session_state.get("base_query", "")
            st.switch_page("query_results.py")

    with div2:
        st.markdown('<div class="nav-divider">|</div>', unsafe_allow_html=True)

    with col_ana:
        if st.button("Textual Analysis", key="nav_analysis", use_container_width=True):
            st.session_state.pop("analysis_search_input", None)
            st.switch_page("textual_analysis.py")

    with div3:
        st.markdown('<div class="nav-divider">|</div>', unsafe_allow_html=True)

    with col_his:
        if st.button("Searching History", key="nav_history", use_container_width=True):
            st.toast("Current view: Searching History")


def render_search_banner() -> str:
    """Render the ClimateAction brand title and search input over the tree banner."""
    with st.container():
        st.markdown('<span id="search-banner-anchor"></span>', unsafe_allow_html=True)
        col_title, col_search = st.columns([1.6, 3.4])
        with col_title:
            st.markdown('<div class="banner-brand-title">ClimateAction</div>', unsafe_allow_html=True)
        with col_search:
            search_input = st.text_input(
                label="Search",
                placeholder="🔍 Search climate change topics...",
                label_visibility="collapsed",
                key="history_search_input",
            )
    return search_input


def render_left_panel(history_entries: list[dict]):
    """Render the left control panel containing CLEAR, summary stats, and Download."""
    total_records = len(history_entries)
    rm3_records = sum(1 for e in history_entries if e.get("retrieval_model") == "Modified RM3")
    txt_content = format_history_as_txt(history_entries) if history_entries else ""

    with st.container(border=True):
        if st.button("CLEAR", key="btn_clear_history", use_container_width=True):
            clear_search_history()
            st.rerun()

        st.markdown(
            f'<div class="history-meta-box">'
            f'<div><span class="history-meta-label">Total Searches:</span> {total_records}</div>'
            f'<div><span class="history-meta-label">Modified RM3 Runs:</span> {rm3_records}</div>'
            f'<div><span class="history-meta-label">Baseline BM25 Runs:</span> {total_records - rm3_records}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.download_button(
            label="Download (.txt)",
            data=txt_content.encode("utf-8"),
            file_name="searching_history.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not bool(history_entries),
        )


def build_suggested_words_html(suggested_words: list[str]) -> str:
    if not suggested_words:
        return '<span class="history-no-clicks">None</span>'
    return "".join(
        f'<span class="history-suggested-pill">{html.escape(str(word))}</span>'
        for word in suggested_words
    )


def build_clicked_websites_html(clicked_websites: list[int]) -> str:
    if not clicked_websites:
        return '<span class="history-no-clicks">None</span>'
    return "".join(
        f'<span class="history-clicks-pill">[{int(rank)}.]</span>'
        for rank in clicked_websites
    )


def build_rm3_terms_html(rm3_terms: list[dict]) -> str:
    if not rm3_terms:
        return '<span class="history-no-clicks">N/A</span>'
    return "".join(
        f'<span class="history-rm3-pill">{html.escape(str(t["display"]))}:{float(t["weight"]):.3f}</span>'
        for t in rm3_terms[:10]
    )


def build_history_cards_html(history_entries: list[dict]) -> str:
    """Build compact HTML cards for Search #1, #2, #3, ... including RM3 metadata."""
    cards_html = []
    for record_num, entry in enumerate(history_entries, start=1):
        timestamp = html.escape(str(entry.get("timestamp") or "-"))
        query_words = html.escape(str(entry.get("query_words") or "-"))
        suggested_html = build_suggested_words_html(entry.get("suggested_words") or [])
        filter_list = entry.get("filter_words") or []
        filter_mode = html.escape(str(entry.get("filter_mode") or "RM3 Soft Boost"))
        filter_words = html.escape(", ".join(filter_list)) if filter_list else "None"
        date_range = html.escape(str(entry.get("date_range") or "All dates"))
        total_results = int(entry.get("total_results", 0))
        clicks_html = build_clicked_websites_html(entry.get("clicked_websites") or [])

        model_name = str(entry.get("retrieval_model") or "Baseline BM25")
        rm3_round = int(entry.get("rm3_round", 0))
        badge_cls = "history-model-rm3" if model_name == "Modified RM3" else "history-model-bm25"
        model_badge = f'<span class="{badge_cls}">{html.escape(model_name)} · Round {rm3_round}</span>'

        weights = entry.get("active_weights") or {}
        if weights:
            weights_str = html.escape(
                ", ".join(f"{k}={v:.2f}" for k, v in weights.items() if float(v) > 0)
            )
            rm3_row = (
                f'<div class="history-full-row"><span class="history-field-label">RM3 Weights:</span> {weights_str}</div>'
                f'<div class="history-full-row history-rm3-row">'
                f'<span class="history-field-label">Top RM3 Terms:</span> {build_rm3_terms_html(entry.get("rm3_terms") or [])}'
                f"</div>"
            )
        else:
            rm3_row = ""

        cards_html.append(
            f'<div class="history-card">'
            f'<div class="history-card-top">'
            f'<span><span class="history-card-index">Search #{record_num}</span>{model_badge}</span>'
            f'<span class="history-card-time">{timestamp}</span>'
            f"</div>"
            f'<div class="history-card-grid">'
            f'<div class="history-full-row"><span class="history-field-label">Query Words:</span> {query_words}</div>'
            f'<div class="history-suggested-row"><span class="history-field-label">LLM Suggested Words:</span> {suggested_html}</div>'
            f'<div><span class="history-field-label">Filter Words ({filter_mode}):</span> {filter_words}</div>'
            f'<div><span class="history-field-label">Date Range:</span> {date_range}</div>'
            f'<div><span class="history-field-label">Total Query Results:</span> {total_results}</div>'
            f"{rm3_row}"
            f'<div class="history-full-row history-clicks-row">'
            f'<span class="history-field-label">Website Clicks:</span> {clicks_html}'
            f"</div>"
            f"</div>"
            f"</div>"
        )
    return f'<div class="history-scroll-container">{"".join(cards_html)}</div>'


def render_history_list(history_entries: list[dict]):
    """Render the central scrollable Searching History panel displaying all searches."""
    with st.container(border=True):
        st.markdown(
            f'<div class="history-header-bar">'
            f'<span class="history-title">Searching History</span>'
            f'<span class="history-count-badge">{len(history_entries)} record(s)</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        if not history_entries:
            st.markdown(
                '<div class="history-scroll-container">'
                '<div class="history-placeholder">'
                "<h3>No Searching History Yet</h3>"
                "<p>Perform a search or apply Modified RM3 relevance feedback on <strong>Query Results</strong>. "
                "Every round (Baseline BM25 and Modified RM3), expansion weights, and clicked websites "
                "will be logged here until you click <strong>CLEAR</strong>.</p>"
                "</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            return

        st.markdown(build_history_cards_html(history_entries), unsafe_allow_html=True)


def main():
    init_page_state()
    apply_custom_styles()

    history_entries = sync_history_click_counts()

    render_top_navbar()

    current_search_input = render_search_banner()
    handle_search_input(current_search_input)

    col_left, col_main = st.columns([1.4, 4.6])
    with col_left:
        render_left_panel(history_entries)

    with col_main:
        render_history_list(history_entries)


main()

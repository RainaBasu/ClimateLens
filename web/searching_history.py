"""
Searching History page for the ClimateAction search engine.

Layout:
- Top Navbar: Back | Query Results | Textual Analysis | Searching History
- Search Banner: ClimateAction title + Search Box over tree_background.jpg
- Two-column workspace:
    * Left Panel: CLEAR button, search summary, and Download (.txt) button
    * Main Area: Scrollable list displaying all recorded searches in chronological
      order (Search #1, Search #2, Search #3, ...) with each search's clicked
      website numbers ([1.] [3.] [6.] ...) until CLEAR is clicked

Run via the main router:
    streamlit run web/app.py
"""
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

TOP_WORDS_COUNT = 10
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
    """Clear cached Voyant analysis output."""
    st.session_state["analysis_triggered"] = False
    st.session_state["voyant_corpus_id"] = ""
    st.session_state["voyant_input_url"] = ""
    st.session_state["voyant_base_url"] = ""
    st.session_state["voyant_error"] = ""
    st.session_state["analyzed_doc_count"] = 0
    st.session_state["analyzed_desc_count"] = 0
    st.session_state["analyzed_corpus_text"] = ""


def init_page_state():
    """Ensure shared session state keys exist."""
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
        "date_error": "",
        "search_error": "",
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "history_search_input" not in st.session_state:
        st.session_state["history_search_input"] = st.session_state["search_query"]


def clear_all_search_state():
    """Clear active query/results before returning to landing (preserves search_history)."""
    st.session_state["base_query"] = ""
    st.session_state["search_query"] = ""
    st.session_state["extra_words"] = []
    st.session_state["search_results"] = []
    st.session_state["top_words"] = []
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
    reset_analysis_state()

    st.session_state.pop("landing_search_input", None)
    st.session_state.pop("results_search_input", None)
    st.session_state.pop("analysis_search_input", None)
    st.session_state.pop("history_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for idx in range(TOP_WORDS_COUNT):
        st.session_state.pop(f"filter_word_cb_{idx}", None)


def handle_search_input(current_input: str):
    """If the user submits a new query from this page's search bar, run it on Query Results."""
    cleaned = " ".join(current_input.strip().split())
    previous = " ".join(st.session_state.get("search_query", "").strip().split())

    if cleaned == previous:
        return

    st.session_state["search_query"] = cleaned
    st.session_state["base_query"] = cleaned
    st.session_state["extra_words"] = []
    st.session_state["search_results"] = []
    st.session_state["top_words"] = []
    st.session_state["applied_filter_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["last_executed_input"] = ""
    st.session_state["needs_initial_search"] = bool(cleaned)
    st.session_state["current_page"] = 1
    st.session_state["date_error"] = ""
    st.session_state["search_error"] = ""
    reset_analysis_state()

    st.session_state.pop("results_search_input", None)
    st.session_state.pop("analysis_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for idx in range(TOP_WORDS_COUNT):
        st.session_state.pop(f"filter_word_cb_{idx}", None)

    if cleaned:
        st.switch_page("query_results.py")


def apply_custom_styles():
    """Inject CSS matching textual_analysis.py for navbar, banner, left buttons, and history area."""
    bg_base64 = get_image_base64(resolve_asset("tree_background.jpg"))
    arrow_base64 = get_image_base64(resolve_asset("arrow.png"))

    custom_css = f"""
    <style>
        /* Page background & container spacing */
        [data-testid="stAppViewContainer"] {{
            background-color: #ffffff;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }}

        /* Top navigation bar */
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

        .st-key-nav_back button:hover {{
            transform: scale(1.06);
            background-color: transparent !important;
            border: none !important;
        }}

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

        /* Tree-background search banner */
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

        /* Left panel: CLEAR button styled like ANALYZE in Textual Analysis */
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
            transition: background-color 0.15s ease, transform 0.12s ease;
        }}

        .st-key-btn_clear_history button:hover {{
            background-color: #155820 !important;
            transform: translateY(-1px);
        }}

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

        .history-meta-label {{
            font-weight: 700;
            color: #111827;
        }}

        /* Main Area: Header + Scrollable Searching History list */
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

        .history-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: #1f2937;
        }}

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

        .history-scroll-container::-webkit-scrollbar {{
            width: 8px;
        }}

        .history-scroll-container::-webkit-scrollbar-track {{
            background: #f3f4f6;
            border-radius: 6px;
        }}

        .history-scroll-container::-webkit-scrollbar-thumb {{
            background: #9ca3af;
            border-radius: 6px;
        }}

        .history-scroll-container::-webkit-scrollbar-thumb:hover {{
            background: #6b7280;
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

        .history-card-index {{
            font-size: 0.94rem;
            font-weight: 700;
            color: #111827;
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
            font-size: 0.9rem;
            color: #374151;
        }}

        .history-clicks-row {{
            grid-column: 1 / -1;
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.15rem;
        }}

        .history-field-label {{
            font-weight: 700;
            color: #111827;
        }}

        .history-clicks-pill {{
            display: inline-block;
            background-color: #dbeafe;
            color: #1d4ed8;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            padding: 0.08rem 0.45rem;
            border-radius: 6px;
            font-size: 0.84rem;
        }}

        .history-no-clicks {{
            color: #6b7280;
            font-style: italic;
        }}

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

        .history-placeholder h3 {{
            color: #111827;
            margin-bottom: 0.5rem;
            font-size: 1.35rem;
        }}

        .history-placeholder p {{
            max-width: 520px;
            margin: 0.35rem 0;
            font-size: 0.96rem;
            line-height: 1.5;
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
            st.session_state["results_search_input"] = st.session_state.get("search_query", "")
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
    """Render the left control panel containing the CLEAR and Download buttons."""
    total_records = len(history_entries)
    txt_content = format_history_as_txt(history_entries) if history_entries else ""

    with st.container(border=True):
        if st.button("CLEAR", key="btn_clear_history", use_container_width=True):
            clear_search_history()
            st.rerun()

        st.markdown(
            f'<div class="history-meta-box">'
            f'<div><span class="history-meta-label">Total Searches:</span> {total_records}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.download_button(
            label="Download",
            data=txt_content.encode("utf-8"),
            file_name="searching_history.txt",
            mime="text/plain",
            use_container_width=True,
            disabled=not bool(history_entries),
        )


def build_clicked_websites_html(clicked_websites: list[int]) -> str:
    """Render clicked website ranks as inline badges: [1.] [3.] [6.] ..."""
    if not clicked_websites:
        return '<span class="history-no-clicks">None</span>'
    return "".join(
        f'<span class="history-clicks-pill">[{int(rank)}.]</span>'
        for rank in clicked_websites
    )


def build_history_cards_html(history_entries: list[dict]) -> str:
    """Build compact HTML (no blank lines or indentation) for Search #1, #2, #3, ..."""
    cards_html = []
    for record_num, entry in enumerate(history_entries, start=1):
        timestamp = html.escape(str(entry.get("timestamp") or "-"))
        query_words = html.escape(str(entry.get("query_words") or "-"))
        filter_list = entry.get("filter_words") or []
        filter_words = html.escape(", ".join(filter_list)) if filter_list else "None"
        date_range = html.escape(str(entry.get("date_range") or "All dates"))
        total_results = int(entry.get("total_results", 0))
        clicked_websites = entry.get("clicked_websites") or []
        clicks_html = build_clicked_websites_html(clicked_websites)

        cards_html.append(
            f'<div class="history-card">'
            f'<div class="history-card-top">'
            f'<span class="history-card-index">Search #{record_num}</span>'
            f'<span class="history-card-time">{timestamp}</span>'
            f'</div>'
            f'<div class="history-card-grid">'
            f'<div><span class="history-field-label">Query Words:</span> {query_words}</div>'
            f'<div><span class="history-field-label">Filter Words:</span> {filter_words}</div>'
            f'<div><span class="history-field-label">Date Range:</span> {date_range}</div>'
            f'<div><span class="history-field-label">Total Query Results:</span> {total_results}</div>'
            f'<div class="history-clicks-row">'
            f'<span class="history-field-label">Website Clicks:</span> {clicks_html}'
            f'</div>'
            f'</div>'
            f'</div>'
        )
    return f'<div class="history-scroll-container">{"".join(cards_html)}</div>'


def render_history_list(history_entries: list[dict]):
    """Render the central scrollable Searching History panel displaying all searches."""
    with st.container(border=True):
        st.markdown(
            f'<div class="history-header-bar">'
            f'<span class="history-title">Searching History</span>'
            f'<span class="history-count-badge">{len(history_entries)} record(s)</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not history_entries:
            st.markdown(
                '<div class="history-scroll-container">'
                '<div class="history-placeholder">'
                '<h3>No Searching History Yet</h3>'
                '<p>Perform a search or apply filters on the <strong>Query Results</strong> page. '
                'Every search (Search #1, Search #2, ...) and all query websites clicked ([1.] [3.] [6.] ...) '
                'will be recorded here until you click <strong>CLEAR</strong>.</p>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            return

        st.markdown(
            build_history_cards_html(history_entries),
            unsafe_allow_html=True,
        )


def main():
    init_page_state()
    apply_custom_styles()

    # Sync the latest clicked website numbers every time the user opens this page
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

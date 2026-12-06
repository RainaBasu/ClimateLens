"""
Query results page for the ClimateAction search engine.

Links directly to scripts/search_bm25_filter.py without modifying it:
- Executes BM25 retrieval (up to 200 results: 20/page x up to 10 pages)
- Supports appending additional filter terms in the search bar (--words)
- Displays top-10 frequent words with checkboxes (--filterwords)
- Supports FROM / TO date filtering with date sorting (--from, --to, --sort date)
- Combines word checkboxes and date filters under a single APPLY button
- Formats results to match print_results() in search_bm25_filter.py
- Records search queries and result link clicks for Searching History
- Back arrow returns to landing.py and clears active search state

Run via the main router:
    streamlit run web/app.py
"""
import base64
import calendar
import datetime
import html
import math
import sys
from pathlib import Path
import streamlit as st

from history_tracker import get_click_tracker, record_search_history

# Setup Paths & Import BM25 Search Module without modifying scripts/
WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from search_bm25_filter import get_top_words, preprocess_text, search

# Pagination & Filter Constants
RESULTS_PER_PAGE = 20
MAX_PAGES = 10
MAX_RESULTS = RESULTS_PER_PAGE * MAX_PAGES  # 200 results max
TOP_WORDS_COUNT = 10

DATE_INPUT_KEYS = [
    "date_from_year",
    "date_from_month",
    "date_from_day",
    "date_to_year",
    "date_to_month",
    "date_to_day",
]

# Use st.fragment if available so pagination switches without re-running the whole page
fragment_decorator = getattr(st, "fragment", lambda fn: fn)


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


def init_page_state():
    """Ensure required UI and search state variables exist."""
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
        "filter_minimized": False,
        "current_page": 1,
        "date_error": "",
        "search_error": "",
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "results_search_input" not in st.session_state:
        st.session_state["results_search_input"] = st.session_state["search_query"]


def reset_analysis_state():
    """Clear cached Voyant analysis output whenever query results change."""
    st.session_state["analysis_triggered"] = False
    st.session_state["voyant_corpus_id"] = ""
    st.session_state["voyant_input_url"] = ""
    st.session_state["voyant_base_url"] = ""
    st.session_state["voyant_error"] = ""
    st.session_state["analyzed_doc_count"] = 0
    st.session_state["analyzed_desc_count"] = 0
    st.session_state["analyzed_corpus_text"] = ""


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


def reset_word_checkboxes():
    """Uncheck all top-10 frequent word checkboxes."""
    st.session_state["applied_filter_words"] = []
    for idx in range(TOP_WORDS_COUNT):
        st.session_state[f"filter_word_cb_{idx}"] = False


def parse_search_input(raw_input: str, base_query: str) -> tuple[str, list[str], bool]:
    """Separate the base query from any appended filter terms (--words)."""
    cleaned = " ".join(raw_input.strip().split())
    base_clean = " ".join(base_query.strip().split())

    if not cleaned:
        return "", [], True

    if base_clean:
        if cleaned.lower() == base_clean.lower():
            return base_clean, [], False
        if cleaned.lower().startswith(base_clean.lower() + " "):
            suffix = cleaned[len(base_clean):].strip()
            return base_clean, suffix.split(), False

    return cleaned, [], True


def parse_date_fields(
    year_str: str,
    month_str: str,
    day_str: str,
    bound: str,
) -> tuple[str | None, str | None]:
    """Parse YYYY / MM / DD inputs into a validated 'YYYY-MM-DD' string."""
    y_raw = year_str.strip()
    m_raw = month_str.strip()
    d_raw = day_str.strip()

    if not y_raw and not m_raw and not d_raw:
        return None, None

    label = "FROM" if bound == "from" else "TO"
    if not y_raw:
        return None, f"{label} date requires a 4-digit year (YYYY)."

    if not (y_raw.isdigit() and len(y_raw) == 4):
        return None, f"{label} year must be a 4-digit number (YYYY)."

    year = int(y_raw)

    if m_raw:
        if not m_raw.isdigit():
            return None, f"{label} month must be numeric (MM)."
        month = int(m_raw)
    else:
        month = 1 if bound == "from" else 12

    if not (1 <= month <= 12):
        return None, f"{label} month must be between 01 and 12."

    if d_raw:
        if not d_raw.isdigit():
            return None, f"{label} day must be numeric (DD)."
        day = int(d_raw)
    else:
        day = 1 if bound == "from" else calendar.monthrange(year, month)[1]

    try:
        parsed = datetime.date(year, month, day)
    except ValueError:
        return None, f"{label} date ({year:04d}-{month:02d}-{day:02d}) is not a valid calendar date."

    return parsed.isoformat(), None


def execute_bm25_search(
    base_query: str,
    extra_words: list[str],
    checked_words: list[str],
    date_from: str | None,
    date_to: str | None,
    refresh_top_words: bool = False,
):
    """Run search_bm25_filter.search(), update session state, and record history."""
    if not base_query.strip():
        st.session_state["search_results"] = []
        st.session_state["top_words"] = []
        st.session_state["active_history_id"] = None
        reset_analysis_state()
        return

    combined_filter_words = list(dict.fromkeys(extra_words + checked_words))
    sort_mode = "date" if (date_from or date_to) else "relevance"

    try:
        results = search(
            base_query,
            k=MAX_RESULTS,
            date_from=date_from,
            date_to=date_to,
            sort=sort_mode,
            filter_words=combined_filter_words,
        )
        st.session_state["search_error"] = ""
    except Exception as exc:
        st.session_state["search_results"] = []
        st.session_state["active_history_id"] = None
        reset_analysis_state()
        st.session_state["search_error"] = (
            f"Could not execute BM25 search (ensure OpenSearch is running on localhost:9200): {exc}"
        )
        if refresh_top_words:
            st.session_state["top_words"] = []
        st.session_state["current_page"] = 1
        return

    st.session_state["search_results"] = results
    reset_analysis_state()
    st.session_state["applied_filter_words"] = list(checked_words)
    st.session_state["applied_date_from"] = date_from
    st.session_state["applied_date_to"] = date_to
    st.session_state["applied_sort"] = sort_mode
    st.session_state["current_page"] = 1

    # Record search in Searching History and register result links for click tracking
    record_search_history(
        base_query=base_query,
        filter_words=combined_filter_words,
        date_from=date_from,
        date_to=date_to,
        results=results,
    )

    if refresh_top_words:
        st.session_state["top_words"] = get_top_words(base_query, results, n=TOP_WORDS_COUNT)
        reset_word_checkboxes()


def handle_search_bar_updates(current_input: str):
    """Execute initial search from landing.py or incremental --words search."""
    cleaned_input = " ".join(current_input.strip().split())

    if st.session_state["needs_initial_search"]:
        st.session_state["needs_initial_search"] = False
        base_query = st.session_state["base_query"] or cleaned_input
        st.session_state["base_query"] = base_query
        st.session_state["search_query"] = base_query
        st.session_state["extra_words"] = []
        st.session_state["last_executed_input"] = base_query
        execute_bm25_search(
            base_query=base_query,
            extra_words=[],
            checked_words=[],
            date_from=None,
            date_to=None,
            refresh_top_words=True,
        )
        return

    if cleaned_input == st.session_state["last_executed_input"]:
        return

    if not cleaned_input:
        st.session_state["base_query"] = ""
        st.session_state["search_query"] = ""
        st.session_state["extra_words"] = []
        st.session_state["last_executed_input"] = ""
        st.session_state["search_results"] = []
        st.session_state["top_words"] = []
        st.session_state["active_history_id"] = None
        reset_analysis_state()
        reset_word_checkboxes()
        return

    resolved_base, extra_words, is_new_base = parse_search_input(
        cleaned_input,
        st.session_state["base_query"],
    )
    st.session_state["base_query"] = resolved_base
    st.session_state["search_query"] = cleaned_input
    st.session_state["extra_words"] = extra_words
    st.session_state["last_executed_input"] = cleaned_input
    st.session_state["date_error"] = ""

    if is_new_base:
        date_from = None
        date_to = None
        for key in DATE_INPUT_KEYS:
            st.session_state[key] = ""
    else:
        date_from = st.session_state["applied_date_from"]
        date_to = st.session_state["applied_date_to"]

    execute_bm25_search(
        base_query=resolved_base,
        extra_words=extra_words,
        checked_words=[],
        date_from=date_from,
        date_to=date_to,
        refresh_top_words=True,
    )


def apply_custom_styles():
    """Inject CSS for the navbar, tree search banner, filter box, results, and pagination."""
    bg_base64 = get_image_base64(resolve_asset("tree_background.jpg"))
    arrow_base64 = get_image_base64(resolve_asset("arrow.png"))

    page_btn_selectors = ",\n        ".join(
        [".st-key-page_prev button"]
        + [f".st-key-page_{p} button" for p in range(1, MAX_PAGES + 1)]
        + [".st-key-page_next button"]
    )

    custom_css = f"""
    <style>
        /* 1. Clean white page background and compact top padding */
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

        /* 2. Top navigation bar buttons and vertical dividers */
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

        /* Highlight active tab */
        .st-key-nav_results button {{
            font-weight: 700 !important;
            text-decoration: underline;
            text-underline-offset: 6px;
        }}

        .st-key-nav_results button:hover,
        .st-key-nav_analysis button:hover,
        .st-key-nav_history button:hover {{
            background-color: #f3f4f6 !important;
        }}

        /* 3. Search bar banner with ClimateAction title and tree background */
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

        /* 4. Left filter panel styling (checkboxes + date filter + APPLY button) */
        .filter-header {{
            font-size: 1.15rem;
            font-weight: 800;
            color: #6b7280;
            letter-spacing: 0.5px;
            margin-bottom: 0.6rem;
        }}

        .filter-date-label {{
            font-size: 0.95rem;
            font-weight: 600;
            color: #4b5563;
            margin-top: 0.45rem;
            margin-bottom: 0.2rem;
        }}

        div[data-testid="stVerticalBlock"]:has(#filter-panel-anchor):not(:has(#search-banner-anchor)) [data-testid="stTextInput"] input {{
            background-color: #ffffff;
            color: #222222;
            border: 1px solid #d1d5db;
            border-radius: 6px;
            padding: 0.3rem 0.25rem;
            font-size: 0.8rem;
            text-align: center;
            box-shadow: none;
        }}

        .st-key-btn_filter_apply button {{
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 6px;
            font-weight: 700;
            letter-spacing: 0.5px;
            padding: 0.25rem 0.6rem;
        }}

        .st-key-btn_filter_apply button:hover {{
            background-color: #155820 !important;
        }}

        .st-key-btn_filter_collapse button,
        .st-key-btn_filter_expand button {{
            background-color: #ffffff !important;
            color: #111111 !important;
            border: 1px solid #d1d5db !important;
            border-radius: 6px;
            font-weight: 700;
            padding: 0.25rem 0.5rem;
        }}

        /* 5. Main results list styled after print_results() */
        .results-wrapper {{
            min-height: 420px;
        }}

        .results-summary-header {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.88rem;
            color: #374151;
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            padding: 0.6rem 0.85rem;
            margin-bottom: 1rem;
            word-break: break-word;
        }}

        .result-item {{
            padding: 0.7rem 0.25rem;
            border-bottom: 1px solid #e5e7eb;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }}

        .result-title-line {{
            font-size: 1.02rem;
            font-weight: 600;
            color: #111827;
            line-height: 1.4;
        }}

        .result-title-line a {{
            color: #111827;
            text-decoration: none;
        }}

        .result-title-line a:hover {{
            color: #1d4ed8;
            text-decoration: underline;
        }}

        .result-score {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.88rem;
            color: #15803d;
            font-weight: 700;
        }}

        .result-meta-line {{
            font-size: 0.88rem;
            color: #4b5563;
            margin-left: 1.65rem;
            margin-top: 0.2rem;
        }}

        .result-url-line {{
            font-size: 0.84rem;
            margin-left: 1.65rem;
            margin-top: 0.15rem;
            word-break: break-all;
        }}

        .result-url-line a {{
            color: #1d4ed8;
            text-decoration: none;
        }}

        .result-url-line a:hover {{
            text-decoration: underline;
        }}

        .no-results-msg {{
            font-size: 1rem;
            color: #6b7280;
            padding: 1.5rem 0.5rem;
        }}

        /* 6. Bottom pagination styling (supports up to 10 pages) */
        {page_btn_selectors} {{
            background-color: transparent !important;
            color: #111111 !important;
            border: none !important;
            font-size: 1.08rem;
            box-shadow: none !important;
            padding: 0.25rem 0.35rem;
            white-space: nowrap;
        }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def render_top_navbar():
    """Part (1): Render the top row of page navigation control buttons."""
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
            st.toast("Current view: Query Results")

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
            st.session_state.pop("history_search_input", None)
            st.switch_page("searching_history.py")


def render_search_banner() -> str:
    """Part (2): Render the ClimateAction title and search bar over the tree background."""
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
                key="results_search_input",
            )
    return search_input


def restore_date_inputs_from_applied():
    """Restore FROM/TO date inputs from applied filters after page navigation."""
    from_parts = (st.session_state.get("applied_date_from") or "").split("-")
    to_parts = (st.session_state.get("applied_date_to") or "").split("-")
    defaults = {
        "date_from_year": from_parts[0] if len(from_parts) == 3 else "",
        "date_from_month": from_parts[1] if len(from_parts) == 3 else "",
        "date_from_day": from_parts[2] if len(from_parts) == 3 else "",
        "date_to_year": to_parts[0] if len(to_parts) == 3 else "",
        "date_to_month": to_parts[1] if len(to_parts) == 3 else "",
        "date_to_day": to_parts[2] if len(to_parts) == 3 else "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_filter_panel():
    """Part (4): Collapsible left filter box with top-10 word checkboxes, date inputs, and APPLY."""
    if st.session_state["filter_minimized"]:
        if st.button(">>", key="btn_filter_expand", help="Expand filter panel"):
            st.session_state["filter_minimized"] = False
            st.rerun()
        return

    with st.container(border=True):
        st.markdown('<span id="filter-panel-anchor"></span>', unsafe_allow_html=True)
        st.markdown('<div class="filter-header">FILTER BY</div>', unsafe_allow_html=True)

        top_words = st.session_state.get("top_words", [])
        applied_words_set = set(st.session_state.get("applied_filter_words", []))
        if top_words:
            for idx, item in enumerate(top_words[:TOP_WORDS_COUNT]):
                cb_key = f"filter_word_cb_{idx}"
                if cb_key not in st.session_state:
                    st.session_state[cb_key] = item["word"] in applied_words_set
                st.checkbox(f"{item['word']} ({item['count']})", key=cb_key)
        else:
            st.caption("No frequent words available.")

        st.divider()

        restore_date_inputs_from_applied()
        st.markdown('<div class="filter-date-label">FROM</div>', unsafe_allow_html=True)
        col_fy, col_fm, col_fd = st.columns(3, gap="small")
        with col_fy:
            st.text_input("From Year", placeholder="YYYY", key="date_from_year", label_visibility="collapsed")
        with col_fm:
            st.text_input("From Month", placeholder="MM", key="date_from_month", label_visibility="collapsed")
        with col_fd:
            st.text_input("From Day", placeholder="DD", key="date_from_day", label_visibility="collapsed")

        st.markdown('<div class="filter-date-label">TO</div>', unsafe_allow_html=True)
        col_ty, col_tm, col_td = st.columns(3, gap="small")
        with col_ty:
            st.text_input("To Year", placeholder="YYYY", key="date_to_year", label_visibility="collapsed")
        with col_tm:
            st.text_input("To Month", placeholder="MM", key="date_to_month", label_visibility="collapsed")
        with col_td:
            st.text_input("To Day", placeholder="DD", key="date_to_day", label_visibility="collapsed")

        if st.session_state.get("date_error"):
            st.warning(st.session_state["date_error"])

        st.divider()

        col_apply, col_min = st.columns([2.2, 1.0], gap="small")
        with col_apply:
            if st.button("APPLY", key="btn_filter_apply", use_container_width=True):
                if not st.session_state.get("base_query", "").strip():
                    st.session_state["date_error"] = "Enter a search query first."
                    st.rerun()

                ticked_words = [
                    item["word"]
                    for idx, item in enumerate(top_words[:TOP_WORDS_COUNT])
                    if st.session_state.get(f"filter_word_cb_{idx}", False)
                ]

                date_from, err_from = parse_date_fields(
                    st.session_state.get("date_from_year", ""),
                    st.session_state.get("date_from_month", ""),
                    st.session_state.get("date_from_day", ""),
                    bound="from",
                )
                date_to, err_to = parse_date_fields(
                    st.session_state.get("date_to_year", ""),
                    st.session_state.get("date_to_month", ""),
                    st.session_state.get("date_to_day", ""),
                    bound="to",
                )

                if err_from or err_to:
                    st.session_state["date_error"] = err_from or err_to
                    st.rerun()

                if date_from and date_to and date_from > date_to:
                    st.session_state["date_error"] = "FROM date must be earlier than or equal to TO date."
                    st.rerun()

                st.session_state["date_error"] = ""
                execute_bm25_search(
                    base_query=st.session_state["base_query"],
                    extra_words=st.session_state.get("extra_words", []),
                    checked_words=ticked_words,
                    date_from=date_from,
                    date_to=date_to,
                    refresh_top_words=False,
                )
                st.rerun()

        with col_min:
            if st.button("<<", key="btn_filter_collapse", use_container_width=True, help="Minimize filter panel"):
                st.session_state["filter_minimized"] = True
                st.rerun()


def format_results_html(
    page_results: list[dict],
    start_idx: int,
    history_id: int | None,
) -> str:
    """Format results with click-tracked links matching print_results()."""
    tracker = get_click_tracker()
    blocks = []
    for offset, r in enumerate(page_results):
        result_idx = start_idx + offset + 1
        score = f"{r['score']:.3f}" if r.get("score") is not None else "-"
        rank = r.get("rank", result_idx)
        title = html.escape(str(r.get("title") or ""))
        topic = html.escape(str(r.get("topic") or ""))
        source = html.escape(str(r.get("source") or ""))
        date_str = html.escape(str(r.get("date") or "")[:10])
        raw_url = str(r.get("url") or "").strip()
        safe_display_url = html.escape(raw_url, quote=True)

        if raw_url.startswith(("http://", "https://")):
            tracked_href = html.escape(
                tracker.get_tracked_url(history_id, result_idx, raw_url),
                quote=True,
            )
            title_html = f'<a href="{tracked_href}" target="_blank" rel="noopener noreferrer">{title}</a>'
            url_html = f'<a href="{tracked_href}" target="_blank" rel="noopener noreferrer">{safe_display_url}</a>'
        else:
            title_html = title
            url_html = safe_display_url

        blocks.append(
            f"""
            <div class="result-item">
                <div class="result-title-line">{rank}. <span class="result-score">[{score}]</span> {title_html}</div>
                <div class="result-meta-line">{topic} | {source} | {date_str}</div>
                <div class="result-url-line">{url_html}</div>
            </div>
            """
        )
    return "".join(blocks)


@fragment_decorator
def render_results_and_pagination():
    """Parts (3) & (5): Render ranked results (20/page) and dynamic bottom pagination (<=10 pages)."""
    if st.session_state.get("search_error"):
        st.error(st.session_state["search_error"])

    base_query = st.session_state.get("base_query", "")
    results = st.session_state.get("search_results", [])
    extra_words = st.session_state.get("extra_words", [])
    checked_words = st.session_state.get("applied_filter_words", [])
    active_filters = list(dict.fromkeys(extra_words + checked_words))
    date_from = st.session_state.get("applied_date_from")
    date_to = st.session_state.get("applied_date_to")
    history_id = st.session_state.get("active_history_id")

    total_results = len(results)
    total_pages = min(MAX_PAGES, math.ceil(total_results / RESULTS_PER_PAGE)) if total_results > 0 else 0

    if total_pages == 0:
        st.session_state["current_page"] = 1
    elif st.session_state["current_page"] > total_pages:
        st.session_state["current_page"] = total_pages
    elif st.session_state["current_page"] < 1:
        st.session_state["current_page"] = 1

    current_page = st.session_state["current_page"]

    st.markdown(
        f"""
        <style>
            .st-key-page_{current_page} button {{
                font-weight: 800 !important;
                text-decoration: underline;
                text-underline-offset: 4px;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=False):
        if base_query:
            processed = preprocess_text(base_query)
            summary_parts = [
                f'Query: "{html.escape(base_query)}" &rarr; processed: "{html.escape(processed)}"'
            ]
            if active_filters:
                summary_parts.append(f"filters: {html.escape(str(active_filters))}")
            if date_from or date_to:
                from_label = date_from or "earliest"
                to_label = date_to or "latest"
                summary_parts.append(f"date: {html.escape(from_label)} to {html.escape(to_label)} (sorted by date)")

            if total_results > 0:
                start_idx = (current_page - 1) * RESULTS_PER_PAGE
                end_idx = min(start_idx + RESULTS_PER_PAGE, total_results)
                summary_parts.append(f"showing {start_idx + 1}-{end_idx} of {total_results}")
                page_results = results[start_idx:end_idx]
                results_body_html = format_results_html(page_results, start_idx, history_id)
            else:
                results_body_html = '<div class="no-results-msg">No results.</div>'

            header_html = "  |  ".join(summary_parts)
            st.markdown(
                f"""
                <div class="results-wrapper">
                    <div class="results-summary-header">{header_html}</div>
                    {results_body_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="results-wrapper"><div class="no-results-msg">Enter a query above to view results.</div></div>',
                unsafe_allow_html=True,
            )

    if total_pages > 0:
        spacer = max(0.5, (MAX_PAGES - total_pages) * 0.45 + 0.5)
        col_widths = [spacer, 0.7] + [0.55] * total_pages + [0.7, spacer]
        cols = st.columns(col_widths)

        with cols[1]:
            if st.button("<<", key="page_prev", use_container_width=True):
                if st.session_state["current_page"] > 1:
                    st.session_state["current_page"] -= 1
                    st.rerun(scope="fragment")

        for page_num in range(1, total_pages + 1):
            with cols[1 + page_num]:
                if st.button(str(page_num), key=f"page_{page_num}", use_container_width=True):
                    st.session_state["current_page"] = page_num
                    st.rerun(scope="fragment")

        with cols[2 + total_pages]:
            if st.button(">>", key="page_next", use_container_width=True):
                if st.session_state["current_page"] < total_pages:
                    st.session_state["current_page"] += 1
                    st.rerun(scope="fragment")


def main():
    init_page_state()
    apply_custom_styles()

    render_top_navbar()

    current_search_input = render_search_banner()
    handle_search_bar_updates(current_search_input)

    if st.session_state["filter_minimized"]:
        col_left, col_main = st.columns([0.45, 5.55])
    else:
        col_left, col_main = st.columns([1.55, 4.45])

    with col_left:
        render_filter_panel()

    with col_main:
        render_results_and_pagination()


main()
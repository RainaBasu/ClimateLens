"""
Query results page for the ClimateAction search engine with the
Modified RM3 Relevance Feedback Model.

Features:
- Two-stage retrieval: Baseline Okapi BM25 (Round 0) & Modified RM3 (Round 1+)
- Keeps the search bar anchored to the user's original query Q_0
- Suggested Words Bar receiving LLM-suggested query words from textual_analysis.py
  with CLEAR and APPLY buttons; refreshes FILTER BY suggestions while keeping
  already-checked filter words pinned and active
- Collapsible Active RM3 Expansion & Advanced Weights panel with term source
  badges (Query, Click, Filter, LLM, PRF), quick term removal (x), model toggle
  (Modified RM3 vs Baseline BM25), and sort toggle (Relevance vs Newest First)
- Combines implicit link clicks (ClickTracker) and optional per-result "Relevant"
  checkboxes into F_click (deduplicated by doc_id) across rounds
- Left FILTER BY panel supporting RM3 Soft Boost (beta * P(w | theta_exp)) or
  Hard AND Filter mode, plus FROM / TO hard date filters
- Pagination (20 results/page, up to 10 pages / 200 results)

Run via the main router:
    streamlit run web/app.py
"""
from __future__ import annotations

import base64
import calendar
import datetime
import html
import math
import sys
from pathlib import Path

import streamlit as st

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from history_tracker import (
    collect_active_feedback_docs,
    get_click_tracker,
    record_search_history,
    sync_history_click_counts,
)
from search_bm25_filter import (
    DEFAULT_RM3_CONFIG,
    get_top_words,
    preprocess_text,
    search,
    search_rm3,
)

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
    """Ensure required UI, search, and Modified RM3 state variables exist."""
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
        "filter_minimized": False,
        "current_page": 1,
        "date_error": "",
        "search_error": "",
        # Modified RM3 state
        "retrieval_model": "Modified RM3",
        "auto_prf_initial": False,
        "filter_word_mode": "RM3 Soft Boost",
        "rm3_round": 0,
        "rm3_info": None,
        "rm3_weights": {
            "w_query": float(DEFAULT_RM3_CONFIG["w_query"]),
            "w_prf": float(DEFAULT_RM3_CONFIG["w_prf"]),
            "w_click": float(DEFAULT_RM3_CONFIG["w_click"]),
            "w_exp": float(DEFAULT_RM3_CONFIG["w_exp"]),
            "w_llm": float(DEFAULT_RM3_CONFIG["w_llm"]),
        },
        "rm3_prf_docs": int(DEFAULT_RM3_CONFIG["prf_docs"]),
        "rm3_expansion_terms": int(DEFAULT_RM3_CONFIG["expansion_terms"]),
        "rm3_excluded_stems": [],
        "marked_relevant_docs": {},
        "session_history_ids_for_query": [],
        # Suggested Words & History
        "suggested_query_words": [],
        "suggested_bar_notice": "",
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "results_search_input" not in st.session_state:
        st.session_state["results_search_input"] = st.session_state["base_query"]


def reset_analysis_state():
    """Clear cached Voyant and LLM analysis outputs whenever query results change."""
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


def clear_dynamic_checkbox_keys():
    """Remove per-word filter checkboxes and per-doc relevance checkboxes."""
    for key in list(st.session_state.keys()):
        if key.startswith("filter_word_cb_") or key.startswith("rel_doc_cb_"):
            st.session_state.pop(key, None)


def reset_query_feedback_state():
    """Reset per-query RM3 feedback signals when starting a new base query."""
    st.session_state["applied_suggested_words"] = []
    st.session_state["extra_words"] = []
    st.session_state["pinned_filter_words"] = []
    st.session_state["applied_filter_words"] = []
    st.session_state["rm3_round"] = 0
    st.session_state["rm3_info"] = None
    st.session_state["rm3_excluded_stems"] = []
    st.session_state["marked_relevant_docs"] = {}
    st.session_state["session_history_ids_for_query"] = []
    st.session_state["suggested_query_words"] = []
    st.session_state["suggested_bar_notice"] = ""
    st.session_state.pop("suggested_bar_pills", None)
    clear_dynamic_checkbox_keys()


def clear_all_search_state():
    """Clear active query/results before returning to landing (preserves search_history)."""
    st.session_state["base_query"] = ""
    st.session_state["search_query"] = ""
    st.session_state["query_words_only"] = ""
    st.session_state["search_results"] = []
    st.session_state["stage1_results"] = []
    st.session_state["top_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["last_executed_input"] = ""
    st.session_state["needs_initial_search"] = False
    st.session_state["current_page"] = 1
    st.session_state["date_error"] = ""
    st.session_state["search_error"] = ""
    st.session_state["active_history_id"] = None
    reset_query_feedback_state()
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


def get_active_rm3_config() -> dict:
    """Assemble the live RM3 configuration dict from session state."""
    weights = st.session_state.get("rm3_weights", {})
    return {
        **DEFAULT_RM3_CONFIG,
        "w_query": float(weights.get("w_query", DEFAULT_RM3_CONFIG["w_query"])),
        "w_prf": float(weights.get("w_prf", DEFAULT_RM3_CONFIG["w_prf"])),
        "w_click": float(weights.get("w_click", DEFAULT_RM3_CONFIG["w_click"])),
        "w_exp": float(weights.get("w_exp", DEFAULT_RM3_CONFIG["w_exp"])),
        "w_llm": float(weights.get("w_llm", DEFAULT_RM3_CONFIG["w_llm"])),
        "prf_docs": int(st.session_state.get("rm3_prf_docs", DEFAULT_RM3_CONFIG["prf_docs"])),
        "expansion_terms": int(
            st.session_state.get("rm3_expansion_terms", DEFAULT_RM3_CONFIG["expansion_terms"])
        ),
    }


def get_current_feedback_docs() -> list[dict]:
    """Return deduplicated clicked + explicitly marked-relevant docs for the active query."""
    sync_history_click_counts()
    return collect_active_feedback_docs(
        history_ids=st.session_state.get("session_history_ids_for_query", []),
        marked_relevant_docs=st.session_state.get("marked_relevant_docs", {}),
    )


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


def execute_retrieval(
    base_query: str,
    checked_words: list[str] | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    sort_mode: str | None = None,
    suggested_words: list[str] | None = None,
    trigger_rm3: bool = False,
    refresh_top_words: bool = False,
    increment_round: bool = False,
):
    """
    Unified retrieval dispatcher supporting Baseline BM25 (Round 0) and
    Two-Stage Modified RM3 Relevance Feedback (Round 1+).
    """
    cleaned_query = " ".join((base_query or "").strip().split())
    if not cleaned_query:
        st.session_state["search_results"] = []
        st.session_state["stage1_results"] = []
        st.session_state["top_words"] = []
        st.session_state["active_history_id"] = None
        st.session_state["rm3_info"] = None
        reset_analysis_state()
        return

    resolved_checked = (
        list(checked_words)
        if checked_words is not None
        else list(st.session_state.get("applied_filter_words", []))
    )
    resolved_suggested = (
        list(suggested_words)
        if suggested_words is not None
        else list(st.session_state.get("applied_suggested_words", []))
    )
    resolved_sort = sort_mode or st.session_state.get("applied_sort", "relevance")
    filter_mode = st.session_state.get("filter_word_mode", "RM3 Soft Boost")
    model_choice = st.session_state.get("retrieval_model", "Modified RM3")

    # Separate hard AND filters from soft RM3 filter terms
    if filter_mode == "Hard AND Filter":
        hard_filter_words = list(dict.fromkeys(resolved_checked))
        exp_filter_words = []
    else:
        hard_filter_words = []
        exp_filter_words = list(dict.fromkeys(resolved_checked))

    feedback_docs = get_current_feedback_docs()
    has_feedback_signal = bool(feedback_docs or exp_filter_words or resolved_suggested)
    auto_prf = bool(st.session_state.get("auto_prf_initial", False))

    run_rm3 = (
        model_choice == "Modified RM3"
        and (trigger_rm3 or has_feedback_signal or auto_prf)
    )

    try:
        if run_rm3:
            # Reuse Stage-1 candidates if present for same query; otherwise search_rm3 fetches them
            stage1_candidates = st.session_state.get("search_results") or st.session_state.get(
                "stage1_results"
            )
            if not stage1_candidates:
                stage1_candidates = search(
                    cleaned_query,
                    k=MAX_RESULTS,
                    date_from=date_from,
                    date_to=date_to,
                    sort="relevance",
                    filter_words=hard_filter_words,
                )
                st.session_state["stage1_results"] = stage1_candidates

            results, rm3_info = search_rm3(
                base_query=cleaned_query,
                k=MAX_RESULTS,
                candidate_results=stage1_candidates,
                clicked_docs=feedback_docs,
                exp_filter_words=exp_filter_words,
                hard_filter_words=hard_filter_words,
                llm_words=resolved_suggested,
                excluded_stems=st.session_state.get("rm3_excluded_stems", []),
                rm3_config=get_active_rm3_config(),
                date_from=date_from,
                date_to=date_to,
                sort=resolved_sort,
                use_prf=True,
            )
            model_used = "Modified RM3"
            if increment_round:
                st.session_state["rm3_round"] = int(st.session_state.get("rm3_round", 0)) + 1
            elif st.session_state.get("rm3_round", 0) == 0:
                st.session_state["rm3_round"] = 1
        else:
            # Pure Baseline BM25 execution
            baseline_filters = list(dict.fromkeys(resolved_checked))
            results = search(
                cleaned_query,
                k=MAX_RESULTS,
                date_from=date_from,
                date_to=date_to,
                sort=resolved_sort,
                filter_words=baseline_filters,
            )
            st.session_state["stage1_results"] = results
            rm3_info = None
            model_used = "Baseline BM25"
            if not trigger_rm3:
                st.session_state["rm3_round"] = 0

        st.session_state["search_error"] = ""
    except Exception as exc:
        st.session_state["search_results"] = []
        st.session_state["active_history_id"] = None
        st.session_state["rm3_info"] = None
        reset_analysis_state()
        st.session_state["search_error"] = (
            f"Could not execute search (ensure OpenSearch is running on localhost:9200): {exc}"
        )
        if refresh_top_words:
            st.session_state["top_words"] = []
        st.session_state["current_page"] = 1
        return

    st.session_state["search_results"] = results
    st.session_state["rm3_info"] = rm3_info
    reset_analysis_state()
    st.session_state["base_query"] = cleaned_query
    st.session_state["search_query"] = cleaned_query
    st.session_state["query_words_only"] = cleaned_query
    st.session_state["applied_suggested_words"] = resolved_suggested
    st.session_state["applied_filter_words"] = list(resolved_checked)
    st.session_state["pinned_filter_words"] = list(resolved_checked)
    st.session_state["applied_date_from"] = date_from
    st.session_state["applied_date_to"] = date_to
    st.session_state["applied_sort"] = resolved_sort
    st.session_state["current_page"] = 1

    feedback_doc_ids = [
        str(d.get("doc_id")) for d in feedback_docs if d.get("doc_id")
    ]
    history_id = record_search_history(
        base_query=cleaned_query,
        suggested_words=resolved_suggested,
        filter_words=resolved_checked,
        date_from=date_from,
        date_to=date_to,
        results=results,
        retrieval_model=model_used,
        rm3_round=int(st.session_state.get("rm3_round", 0)),
        rm3_info=rm3_info,
        filter_mode=filter_mode,
        feedback_doc_ids=feedback_doc_ids,
    )

    session_hids = list(st.session_state.get("session_history_ids_for_query", []))
    if history_id not in session_hids:
        session_hids.append(history_id)
    st.session_state["session_history_ids_for_query"] = session_hids

    if refresh_top_words:
        # Exclude already-pinned filter terms & applied LLM words so new suggestions are fresh
        exclude_for_panel = list(resolved_checked) + list(resolved_suggested)
        st.session_state["top_words"] = get_top_words(
            cleaned_query,
            results,
            n=TOP_WORDS_COUNT,
            exclude_words=exclude_for_panel,
        )


def handle_search_bar_updates(current_input: str):
    """Execute initial search from landing.py or handle a new query entered in the search bar."""
    cleaned_input = " ".join(current_input.strip().split())

    if st.session_state["needs_initial_search"]:
        st.session_state["needs_initial_search"] = False
        base_query = st.session_state["base_query"] or cleaned_input
        st.session_state["base_query"] = base_query
        st.session_state["search_query"] = base_query
        st.session_state["query_words_only"] = base_query
        st.session_state["last_executed_input"] = base_query
        execute_retrieval(
            base_query=base_query,
            checked_words=[],
            date_from=None,
            date_to=None,
            sort_mode="relevance",
            suggested_words=[],
            trigger_rm3=bool(st.session_state.get("auto_prf_initial", False)),
            refresh_top_words=True,
            increment_round=False,
        )
        return

    if cleaned_input == st.session_state["last_executed_input"]:
        return

    if not cleaned_input:
        st.session_state["base_query"] = ""
        st.session_state["search_query"] = ""
        st.session_state["query_words_only"] = ""
        st.session_state["last_executed_input"] = ""
        st.session_state["search_results"] = []
        st.session_state["stage1_results"] = []
        st.session_state["top_words"] = []
        st.session_state["active_history_id"] = None
        reset_query_feedback_state()
        reset_analysis_state()
        return

    # New query submitted -> clear prior query feedback & date filters
    st.session_state["base_query"] = cleaned_input
    st.session_state["search_query"] = cleaned_input
    st.session_state["query_words_only"] = cleaned_input
    st.session_state["last_executed_input"] = cleaned_input
    st.session_state["date_error"] = ""
    st.session_state["stage1_results"] = []
    reset_query_feedback_state()

    for key in DATE_INPUT_KEYS:
        st.session_state[key] = ""

    execute_retrieval(
        base_query=cleaned_input,
        checked_words=[],
        date_from=None,
        date_to=None,
        sort_mode="relevance",
        suggested_words=[],
        trigger_rm3=bool(st.session_state.get("auto_prf_initial", False)),
        refresh_top_words=True,
        increment_round=False,
    )


def on_clear_suggested_words():
    """Callback for CLEAR button in the Suggested Words Bar."""
    st.session_state["suggested_query_words"] = []
    st.session_state["applied_suggested_words"] = []
    st.session_state["suggested_bar_notice"] = ""
    st.session_state.pop("suggested_bar_pills", None)
    if st.session_state.get("base_query", "").strip():
        execute_retrieval(
            base_query=st.session_state["base_query"],
            checked_words=st.session_state.get("applied_filter_words", []),
            date_from=st.session_state.get("applied_date_from"),
            date_to=st.session_state.get("applied_date_to"),
            sort_mode=st.session_state.get("applied_sort", "relevance"),
            suggested_words=[],
            trigger_rm3=bool(
                st.session_state.get("applied_filter_words")
                or get_current_feedback_docs()
                or st.session_state.get("auto_prf_initial")
            ),
            refresh_top_words=True,
            increment_round=False,
        )


def on_apply_suggested_words():
    """
    Apply selected LLM suggested word chips into Modified RM3 theta_L without
    modifying the original search bar query or clearing active date/filter state.
    Refreshes FILTER BY top words while keeping already-checked filter terms pinned.
    """
    suggested_words = list(st.session_state.get("suggested_query_words", []))
    if hasattr(st, "pills") and "suggested_bar_pills" in st.session_state:
        active_words = list(st.session_state.get("suggested_bar_pills") or [])
    else:
        active_words = suggested_words

    if not active_words:
        st.session_state["suggested_bar_notice"] = (
            "Select at least one suggested word chip to apply."
        )
        return

    base_query = st.session_state.get("base_query", "").strip()
    if not base_query:
        st.session_state["suggested_bar_notice"] = "Enter a base search query first."
        return

    # Accumulate selected LLM words while preserving ranked order
    prev_suggested = list(st.session_state.get("applied_suggested_words", []))
    seen_lower: set[str] = set()
    merged_suggested: list[str] = []
    for word in active_words + prev_suggested:
        lw = word.strip().lower()
        if lw and lw not in seen_lower:
            seen_lower.add(lw)
            merged_suggested.append(word.strip())

    st.session_state["suggested_bar_notice"] = ""
    st.session_state["retrieval_model"] = "Modified RM3"
    # Keep search bar anchored strictly to original base_query
    st.session_state["results_search_input"] = base_query
    st.session_state["last_executed_input"] = base_query

    execute_retrieval(
        base_query=base_query,
        checked_words=st.session_state.get("applied_filter_words", []),
        date_from=st.session_state.get("applied_date_from"),
        date_to=st.session_state.get("applied_date_to"),
        sort_mode=st.session_state.get("applied_sort", "relevance"),
        suggested_words=merged_suggested,
        trigger_rm3=True,
        refresh_top_words=True,
        increment_round=True,
    )


def apply_custom_styles():
    """Inject CSS for navbar, tree search banner, suggested bar, RM3 bar, filter box, and results."""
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

        /* 2. Top navigation bar */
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

        /* 3. Search bar banner */
        div[data-testid="stVerticalBlock"]:has(#search-banner-anchor):not(:has(#nav-bar-anchor)) {{
            background: linear-gradient(rgba(0, 0, 0, 0.25), rgba(0, 0, 0, 0.25)),
                        url("data:image/jpeg;base64,{bg_base64}") no-repeat center center;
            background-size: cover;
            padding: 1.25rem 2.5rem;
            margin-top: 0.5rem;
            margin-bottom: 0.75rem;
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

        /* 3b. Suggested Words Bar */
        div[data-testid="stVerticalBlock"]:has(#suggested-bar-anchor):not(:has(#search-banner-anchor)) {{
            background-color: #f9fafb;
            border-radius: 8px;
            margin-bottom: 0.65rem;
        }}

        div[data-testid="stVerticalBlock"]:has(#suggested-bar-anchor):not(:has(#search-banner-anchor)) div[data-testid="stHorizontalBlock"] {{
            align-items: center;
        }}

        .st-key-btn_suggested_clear button,
        .st-key-btn_rm3_reset button {{
            background-color: #ffffff !important;
            color: #374151 !important;
            border: 1px solid #d1d5db !important;
            border-radius: 6px;
            font-weight: 700;
            letter-spacing: 0.3px;
            padding: 0.25rem 0.5rem;
        }}

        .st-key-btn_suggested_apply button,
        .st-key-btn_rm3_rerank button,
        .st-key-btn_rm3_apply_cfg button {{
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 6px;
            font-weight: 700;
            letter-spacing: 0.3px;
            padding: 0.25rem 0.65rem;
        }}

        .st-key-btn_suggested_apply button:hover,
        .st-key-btn_rm3_rerank button:hover,
        .st-key-btn_rm3_apply_cfg button:hover {{
            background-color: #155820 !important;
        }}

        .suggested-bar-placeholder {{
            color: #6b7280;
            font-size: 0.9rem;
            padding: 0.25rem 0.25rem;
        }}

        /* Green pill theme for st.pills */
        button[data-testid="stBaseButton-pills"],
        button[kind="pills"] {{
            border-radius: 999px !important;
            border: 1px solid #cbd5e1 !important;
            background-color: #ffffff !important;
            color: #374151 !important;
            font-weight: 500 !important;
            padding: 0.2rem 0.78rem !important;
        }}

        button[data-testid="stBaseButton-pillsActive"],
        button[kind="pillsActive"] {{
            border-radius: 999px !important;
            border: 1px solid #1b6e28 !important;
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            padding: 0.2rem 0.78rem !important;
        }}

        /* 3c. RM3 Expansion Badges */
        .rm3-status-badge {{
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            margin-right: 0.35rem;
        }}
        .rm3-badge-active {{ background-color: #dcfce7; color: #15803d; border: 1px solid #86efac; }}
        .rm3-badge-bm25 {{ background-color: #f3f4f6; color: #374151; border: 1px solid #d1d5db; }}

        .src-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.05rem 0.38rem;
            border-radius: 4px;
            margin-left: 0.2rem;
        }}
        .src-Query {{ background-color: #dbeafe; color: #1e40af; }}
        .src-Click {{ background-color: #fef3c7; color: #92400e; }}
        .src-Filter {{ background-color: #f3e8ff; color: #6b21a8; }}
        .src-LLM {{ background-color: #dcfce7; color: #166534; }}
        .src-PRF {{ background-color: #f3f4f6; color: #4b5563; }}

        .rm3-term-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.25rem 0.45rem;
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            margin-bottom: 0.25rem;
            font-size: 0.85rem;
        }}

        .rm3-weight-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-weight: 700;
            color: #15803d;
        }}

        /* 4. Left filter panel */
        .filter-header {{
            font-size: 1.15rem;
            font-weight: 800;
            color: #6b7280;
            letter-spacing: 0.5px;
            margin-bottom: 0.45rem;
        }}

        .filter-sublabel {{
            font-size: 0.82rem;
            font-weight: 700;
            color: #15803d;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-top: 0.35rem;
            margin-bottom: 0.2rem;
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

        /* 5. Main results list */
        .results-summary-header {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.85rem;
            color: #374151;
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            padding: 0.55rem 0.85rem;
            margin-bottom: 0.8rem;
            word-break: break-word;
        }}

        .result-item-card {{
            padding: 0.5rem 0.2rem 0.65rem 0.2rem;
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

        .clicked-pill {{
            display: inline-block;
            background-color: #fef3c7;
            color: #92400e;
            border: 1px solid #fde68a;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.04rem 0.42rem;
            border-radius: 999px;
            margin-left: 0.4rem;
            vertical-align: middle;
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

        /* 6. Bottom pagination */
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
    """Render the top row of page navigation control buttons."""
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
    """Render the ClimateAction title and original-query search bar over the tree background."""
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


def render_suggested_words_bar():
    """Render the Suggested Words Bar under the search banner with CLEAR and APPLY."""
    suggested_words = list(st.session_state.get("suggested_query_words", []))
    applied_llm = list(st.session_state.get("applied_suggested_words", []))

    with st.container(border=True):
        st.markdown('<span id="suggested-bar-anchor"></span>', unsafe_allow_html=True)
        col_clear, col_apply, col_chips = st.columns([0.75, 0.75, 4.5], gap="small")

        with col_clear:
            st.button(
                "CLEAR",
                key="btn_suggested_clear",
                use_container_width=True,
                disabled=not (suggested_words or applied_llm),
                on_click=on_clear_suggested_words,
                help="Clear LLM suggested words from RM3 feedback",
            )

        with col_apply:
            st.button(
                "APPLY",
                key="btn_suggested_apply",
                use_container_width=True,
                disabled=not suggested_words,
                on_click=on_apply_suggested_words,
                help="Interpolate selected LLM terms into Modified RM3 and re-rank",
            )

        with col_chips:
            if suggested_words:
                if hasattr(st, "pills"):
                    if "suggested_bar_pills" not in st.session_state:
                        st.session_state["suggested_bar_pills"] = list(suggested_words)
                    else:
                        valid = set(suggested_words)
                        st.session_state["suggested_bar_pills"] = [
                            w for w in st.session_state["suggested_bar_pills"] if w in valid
                        ]
                    st.pills(
                        label="Suggested Words",
                        options=suggested_words,
                        selection_mode="multi",
                        label_visibility="collapsed",
                        key="suggested_bar_pills",
                    )
                else:
                    chips_html = "".join(
                        f'<span class="rm3-status-badge rm3-badge-active">{html.escape(w)}</span>'
                        for w in suggested_words
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)
            elif applied_llm:
                chips_html = "".join(
                    f'<span class="rm3-status-badge rm3-badge-active">{html.escape(w)}</span>'
                    for w in applied_llm
                )
                st.markdown(
                    f'<div class="suggested-bar-placeholder"><strong>Active LLM RM3 terms:</strong> {chips_html}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="suggested-bar-placeholder">'
                    "LLM Suggested Words Bar &mdash; submit chips from <strong>Textual Analysis</strong> to feed Modified RM3."
                    "</div>",
                    unsafe_allow_html=True,
                )

        if st.session_state.get("suggested_bar_notice"):
            st.warning(st.session_state["suggested_bar_notice"])


def render_rm3_control_and_expansion_bar():
    """Render live feedback re-rank button, model/sort toggles, and collapsible RM3 expansion panel."""
    base_query = st.session_state.get("base_query", "").strip()
    if not base_query:
        return

    feedback_docs = get_current_feedback_docs()
    n_clicks = len(feedback_docs)
    n_llm = len(st.session_state.get("applied_suggested_words", []))
    n_filter = len(st.session_state.get("applied_filter_words", []))
    rm3_round = int(st.session_state.get("rm3_round", 0))
    rm3_info = st.session_state.get("rm3_info")

    signal_parts = []
    if n_clicks:
        signal_parts.append(f"{n_clicks} doc{'s' if n_clicks != 1 else ''}")
    if n_llm:
        signal_parts.append(f"{n_llm} LLM")
    if n_filter and st.session_state.get("filter_word_mode") == "RM3 Soft Boost":
        signal_parts.append(f"{n_filter} filter")
    signal_suffix = f" ({' · '.join(signal_parts)})" if signal_parts else " (PRF)"

    with st.container(border=True):
        col_rerank, col_model, col_sort, col_reset = st.columns([2.35, 1.55, 1.35, 0.75], gap="small")

        with col_rerank:
            if st.button(
                f"RE-RANK WITH FEEDBACK{signal_suffix}",
                key="btn_rm3_rerank",
                use_container_width=True,
                help="Sync clicked/relevant articles, filter words, and LLM terms into Modified RM3",
            ):
                st.session_state["retrieval_model"] = "Modified RM3"
                execute_retrieval(
                    base_query=base_query,
                    checked_words=st.session_state.get("applied_filter_words", []),
                    date_from=st.session_state.get("applied_date_from"),
                    date_to=st.session_state.get("applied_date_to"),
                    sort_mode=st.session_state.get("applied_sort", "relevance"),
                    suggested_words=st.session_state.get("applied_suggested_words", []),
                    trigger_rm3=True,
                    refresh_top_words=True,
                    increment_round=True,
                )
                st.rerun()

        with col_model:
            model_options = ["Modified RM3", "Baseline BM25"]
            current_model = st.session_state.get("retrieval_model", "Modified RM3")
            selected_model = st.selectbox(
                "Retrieval Model",
                options=model_options,
                index=model_options.index(current_model) if current_model in model_options else 0,
                label_visibility="collapsed",
                key="select_retrieval_model",
            )
            if selected_model != current_model:
                st.session_state["retrieval_model"] = selected_model
                execute_retrieval(
                    base_query=base_query,
                    checked_words=st.session_state.get("applied_filter_words", []),
                    date_from=st.session_state.get("applied_date_from"),
                    date_to=st.session_state.get("applied_date_to"),
                    sort_mode=st.session_state.get("applied_sort", "relevance"),
                    suggested_words=st.session_state.get("applied_suggested_words", []),
                    trigger_rm3=(selected_model == "Modified RM3"),
                    refresh_top_words=False,
                    increment_round=False,
                )
                st.rerun()

        with col_sort:
            sort_labels = {"relevance": "Sort: Relevance", "date": "Sort: Newest First"}
            sort_keys = list(sort_labels.keys())
            current_sort = st.session_state.get("applied_sort", "relevance")
            selected_sort = st.selectbox(
                "Sort Order",
                options=sort_keys,
                format_func=lambda k: sort_labels[k],
                index=sort_keys.index(current_sort) if current_sort in sort_keys else 0,
                label_visibility="collapsed",
                key="select_sort_mode",
            )
            if selected_sort != current_sort:
                st.session_state["applied_sort"] = selected_sort
                execute_retrieval(
                    base_query=base_query,
                    checked_words=st.session_state.get("applied_filter_words", []),
                    date_from=st.session_state.get("applied_date_from"),
                    date_to=st.session_state.get("applied_date_to"),
                    sort_mode=selected_sort,
                    suggested_words=st.session_state.get("applied_suggested_words", []),
                    trigger_rm3=(rm3_info is not None),
                    refresh_top_words=False,
                    increment_round=False,
                )
                st.rerun()

        with col_reset:
            if st.button(
                "RESET",
                key="btn_rm3_reset",
                use_container_width=True,
                help="Reset RM3 feedback back to Round 0 Baseline BM25 for this query",
            ):
                reset_query_feedback_state()
                execute_retrieval(
                    base_query=base_query,
                    checked_words=[],
                    date_from=st.session_state.get("applied_date_from"),
                    date_to=st.session_state.get("applied_date_to"),
                    sort_mode=st.session_state.get("applied_sort", "relevance"),
                    suggested_words=[],
                    trigger_rm3=False,
                    refresh_top_words=True,
                    increment_round=False,
                )
                st.rerun()

        # Collapsible Active RM3 Expansion & Advanced Weights inspector
        expander_label = (
            f"Active RM3 Expansion & Weights — Round {rm3_round} (Modified RM3)"
            if rm3_info
            else "Active RM3 Expansion & Weights — Round 0 (Baseline BM25)"
        )
        with st.expander(expander_label, expanded=False):
            if rm3_info:
                aw = rm3_info.get("active_weights", {})
                weight_badges = " &nbsp; ".join(
                    f"<strong>{label}:</strong> <code>{aw.get(key, 0.0):.2f}</code>"
                    for key, label in [
                        ("query", "λ_Q (Query)"),
                        ("prf", f"λ_PRF (Top-{rm3_info.get('prf_count', 0)})"),
                        ("click", f"λ_Click ({rm3_info.get('click_count', 0)} docs)"),
                        ("exp", f"λ_Filter ({rm3_info.get('exp_count', 0)} terms)"),
                        ("llm", f"λ_LLM ({rm3_info.get('llm_count', 0)} terms)"),
                    ]
                    if aw.get(key, 0.0) > 0
                )
                st.markdown(
                    f'<div style="font-size:0.88rem; margin-bottom:0.6rem;">'
                    f'<span class="rm3-status-badge rm3-badge-active">Modified RM3 · Round {rm3_round}</span> '
                    f"{weight_badges}</div>",
                    unsafe_allow_html=True,
                )

                terms_detail = rm3_info.get("terms_detail", [])
                if terms_detail:
                    st.caption(
                        "Normalized expansion terms (top-m) sent to OpenSearch BM25 bool.should boosts. "
                        "Click × to drop a noisy expansion term and re-rank:"
                    )
                    cols_per_row = 3
                    for row_start in range(0, len(terms_detail), cols_per_row):
                        row_items = terms_detail[row_start : row_start + cols_per_row]
                        cols = st.columns(cols_per_row, gap="small")
                        for col, item in zip(cols, row_items):
                            with col:
                                src_html = "".join(
                                    f'<span class="src-tag src-{html.escape(s)}">{html.escape(s)}</span>'
                                    for s in item.get("sources", [])
                                )
                                c_txt, c_rm = st.columns([4.4, 0.9], gap="small")
                                with c_txt:
                                    st.markdown(
                                        f'<div class="rm3-term-row">'
                                        f'<span><strong>{html.escape(item["display"])}</strong>{src_html}</span>'
                                        f'<span class="rm3-weight-mono">{item["weight"]:.3f}</span>'
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )
                                with c_rm:
                                    if not item.get("is_query"):
                                        if st.button(
                                            "×",
                                            key=f"drop_rm3_term_{item['stem']}",
                                            help=f"Exclude '{item['display']}' from RM3 expansion",
                                        ):
                                            excl = list(st.session_state.get("rm3_excluded_stems", []))
                                            if item["stem"] not in excl:
                                                excl.append(item["stem"])
                                            st.session_state["rm3_excluded_stems"] = excl
                                            execute_retrieval(
                                                base_query=base_query,
                                                checked_words=st.session_state.get("applied_filter_words", []),
                                                date_from=st.session_state.get("applied_date_from"),
                                                date_to=st.session_state.get("applied_date_to"),
                                                sort_mode=st.session_state.get("applied_sort", "relevance"),
                                                suggested_words=st.session_state.get("applied_suggested_words", []),
                                                trigger_rm3=True,
                                                refresh_top_words=False,
                                                increment_round=False,
                                            )
                                            st.rerun()

                excluded_stems = st.session_state.get("rm3_excluded_stems", [])
                if excluded_stems:
                    if st.button(
                        f"Restore {len(excluded_stems)} excluded term(s)",
                        key="btn_restore_excluded_terms",
                    ):
                        st.session_state["rm3_excluded_stems"] = []
                        execute_retrieval(
                            base_query=base_query,
                            checked_words=st.session_state.get("applied_filter_words", []),
                            date_from=st.session_state.get("applied_date_from"),
                            date_to=st.session_state.get("applied_date_to"),
                            sort_mode=st.session_state.get("applied_sort", "relevance"),
                            suggested_words=st.session_state.get("applied_suggested_words", []),
                            trigger_rm3=True,
                            refresh_top_words=False,
                            increment_round=False,
                        )
                        st.rerun()
            else:
                st.caption(
                    "Currently showing Round 0 Baseline BM25 results. Click links, mark relevant results, "
                    "check FILTER BY words, apply LLM suggestions, or click RE-RANK WITH FEEDBACK to activate Modified RM3."
                )

            st.divider()
            st.markdown("**Advanced RM3 Weights & Parameters** *(proportionally re-normalized over active channels)*")
            weights = st.session_state["rm3_weights"]
            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                new_wq = st.slider("λ_Q Query", 0.05, 0.90, float(weights["w_query"]), 0.05, key="sl_wq")
            with c2:
                new_wprf = st.slider("λ_PRF Top-M", 0.00, 0.60, float(weights["w_prf"]), 0.05, key="sl_wprf")
            with c3:
                new_wclk = st.slider("λ_Click Docs", 0.00, 0.60, float(weights["w_click"]), 0.05, key="sl_wclk")
            with c4:
                new_wexp = st.slider("λ_Filter Soft", 0.00, 0.50, float(weights["w_exp"]), 0.05, key="sl_wexp")
            with c5:
                new_wllm = st.slider("λ_LLM Terms", 0.00, 0.50, float(weights["w_llm"]), 0.05, key="sl_wllm")

            p1, p2, p3, p4 = st.columns([1.4, 1.4, 1.8, 1.2])
            with p1:
                new_prf_m = st.number_input(
                    "PRF Docs (M)", min_value=3, max_value=50, value=int(st.session_state["rm3_prf_docs"]), step=1
                )
            with p2:
                new_exp_m = st.number_input(
                    "Max Terms (m)", min_value=5, max_value=40, value=int(st.session_state["rm3_expansion_terms"]), step=1
                )
            with p3:
                new_auto_prf = st.checkbox(
                    "Auto-PRF on initial search",
                    value=bool(st.session_state.get("auto_prf_initial", False)),
                )
            with p4:
                if st.button("Apply Weights", key="btn_rm3_apply_cfg", use_container_width=True):
                    st.session_state["rm3_weights"] = {
                        "w_query": float(new_wq),
                        "w_prf": float(new_wprf),
                        "w_click": float(new_wclk),
                        "w_exp": float(new_wexp),
                        "w_llm": float(new_wllm),
                    }
                    st.session_state["rm3_prf_docs"] = int(new_prf_m)
                    st.session_state["rm3_expansion_terms"] = int(new_exp_m)
                    st.session_state["auto_prf_initial"] = bool(new_auto_prf)
                    st.session_state["retrieval_model"] = "Modified RM3"
                    execute_retrieval(
                        base_query=base_query,
                        checked_words=st.session_state.get("applied_filter_words", []),
                        date_from=st.session_state.get("applied_date_from"),
                        date_to=st.session_state.get("applied_date_to"),
                        sort_mode=st.session_state.get("applied_sort", "relevance"),
                        suggested_words=st.session_state.get("applied_suggested_words", []),
                        trigger_rm3=True,
                        refresh_top_words=False,
                        increment_round=False,
                    )
                    st.rerun()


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
    """Collapsible left filter box with pinned + refreshed words, mode toggle, dates, and APPLY."""
    if st.session_state["filter_minimized"]:
        if st.button(">>", key="btn_filter_expand", help="Expand filter panel"):
            st.session_state["filter_minimized"] = False
            st.rerun()
        return

    with st.container(border=True):
        st.markdown('<span id="filter-panel-anchor"></span>', unsafe_allow_html=True)
        st.markdown('<div class="filter-header">FILTER BY</div>', unsafe_allow_html=True)

        mode_options = ["RM3 Soft Boost", "Hard AND Filter"]
        current_mode = st.session_state.get("filter_word_mode", "RM3 Soft Boost")
        selected_mode = st.radio(
            "Word Filter Mode",
            options=mode_options,
            index=mode_options.index(current_mode) if current_mode in mode_options else 0,
            key="radio_filter_word_mode",
            help="Soft Boost feeds checked terms into Modified RM3 (theta_exp); Hard AND excludes docs missing them.",
        )
        st.session_state["filter_word_mode"] = selected_mode

        pinned_words = list(st.session_state.get("pinned_filter_words", []))
        top_words = list(st.session_state.get("top_words", []))
        applied_set = set(st.session_state.get("applied_filter_words", []))

        # Keep pinned checked words at the top, followed by refreshed non-duplicate suggestions
        displayed_words: list[tuple[str, str]] = []
        seen_words: set[str] = set()

        if pinned_words:
            st.markdown('<div class="filter-sublabel">Pinned Active Terms</div>', unsafe_allow_html=True)
            for word in pinned_words:
                lw = word.lower()
                if lw in seen_words:
                    continue
                seen_words.add(lw)
                cb_key = f"filter_word_cb_{lw}"
                if cb_key not in st.session_state:
                    st.session_state[cb_key] = True
                st.checkbox(f"{word} (pinned)", key=cb_key)
                displayed_words.append((word, cb_key))

        fresh_items = [
            item for item in top_words[:TOP_WORDS_COUNT] if item["word"].lower() not in seen_words
        ]
        if fresh_items:
            if pinned_words:
                st.markdown('<div class="filter-sublabel">Suggested From Results</div>', unsafe_allow_html=True)
            for item in fresh_items:
                word = item["word"]
                lw = word.lower()
                seen_words.add(lw)
                cb_key = f"filter_word_cb_{lw}"
                if cb_key not in st.session_state:
                    st.session_state[cb_key] = word in applied_set
                st.checkbox(f"{word} ({item['count']})", key=cb_key)
                displayed_words.append((word, cb_key))
        elif not pinned_words:
            st.caption("No frequent words available.")

        st.divider()

        restore_date_inputs_from_applied()
        st.markdown('<div class="filter-date-label">FROM (Hard Filter)</div>', unsafe_allow_html=True)
        col_fy, col_fm, col_fd = st.columns(3, gap="small")
        with col_fy:
            st.text_input("From Year", placeholder="YYYY", key="date_from_year", label_visibility="collapsed")
        with col_fm:
            st.text_input("From Month", placeholder="MM", key="date_from_month", label_visibility="collapsed")
        with col_fd:
            st.text_input("From Day", placeholder="DD", key="date_from_day", label_visibility="collapsed")

        st.markdown('<div class="filter-date-label">TO (Hard Filter)</div>', unsafe_allow_html=True)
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
                    word for word, cb_key in displayed_words if st.session_state.get(cb_key, False)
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
                use_rm3 = (
                    st.session_state.get("retrieval_model", "Modified RM3") == "Modified RM3"
                    and (
                        (selected_mode == "RM3 Soft Boost" and bool(ticked_words))
                        or bool(st.session_state.get("applied_suggested_words"))
                        or bool(get_current_feedback_docs())
                        or bool(st.session_state.get("auto_prf_initial"))
                    )
                )
                execute_retrieval(
                    base_query=st.session_state["base_query"],
                    checked_words=ticked_words,
                    date_from=date_from,
                    date_to=date_to,
                    sort_mode=st.session_state.get("applied_sort", "relevance"),
                    suggested_words=st.session_state.get("applied_suggested_words", []),
                    trigger_rm3=use_rm3,
                    refresh_top_words=False,
                    increment_round=use_rm3,
                )
                st.rerun()

        with col_min:
            if st.button("<<", key="btn_filter_collapse", use_container_width=True, help="Minimize filter panel"):
                st.session_state["filter_minimized"] = True
                st.rerun()


def render_results_and_pagination():
    """Render ranked results (20/page) with click tracking, Mark Relevant toggle, and pagination."""
    if st.session_state.get("search_error"):
        st.error(st.session_state["search_error"])

    base_query = st.session_state.get("base_query", "")
    results = st.session_state.get("search_results", [])
    checked_words = st.session_state.get("applied_filter_words", [])
    applied_llm = st.session_state.get("applied_suggested_words", [])
    filter_mode = st.session_state.get("filter_word_mode", "RM3 Soft Boost")
    date_from = st.session_state.get("applied_date_from")
    date_to = st.session_state.get("applied_date_to")
    sort_mode = st.session_state.get("applied_sort", "relevance")
    history_id = st.session_state.get("active_history_id")
    rm3_info = st.session_state.get("rm3_info")
    rm3_round = int(st.session_state.get("rm3_round", 0))

    tracker = get_click_tracker()
    clicked_docs = tracker.get_clicked_docs_for_ids(
        st.session_state.get("session_history_ids_for_query", [])
    )
    clicked_id_set = {str(d.get("doc_id")) for d in clicked_docs if d.get("doc_id")}
    marked_map: dict[str, dict] = st.session_state.get("marked_relevant_docs", {})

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

    if not base_query:
        st.markdown(
            '<div class="no-results-msg">Enter a query above to view results.</div>',
            unsafe_allow_html=True,
        )
        return

    processed = preprocess_text(base_query)
    model_tag = f"Modified RM3 (Round {rm3_round})" if rm3_info else "Baseline BM25 (Round 0)"
    summary_parts = [
        f'Query: "{html.escape(base_query)}" &rarr; "{html.escape(processed)}"',
        f"Model: <strong>{html.escape(model_tag)}</strong>",
    ]
    if checked_words:
        summary_parts.append(
            f"Filters ({html.escape(filter_mode)}): {html.escape(', '.join(checked_words))}"
        )
    if applied_llm:
        summary_parts.append(f"LLM: {html.escape(', '.join(applied_llm))}")
    if date_from or date_to:
        sort_lbl = "newest first" if sort_mode == "date" else "relevance"
        summary_parts.append(
            f"Date: {html.escape(date_from or 'earliest')} to {html.escape(date_to or 'latest')} ({sort_lbl})"
        )

    if total_results > 0:
        start_idx = (current_page - 1) * RESULTS_PER_PAGE
        end_idx = min(start_idx + RESULTS_PER_PAGE, total_results)
        summary_parts.append(f"Showing {start_idx + 1}-{end_idx} of {total_results}")
        page_results = results[start_idx:end_idx]
    else:
        start_idx = 0
        page_results = []

    st.markdown(
        f'<div class="results-summary-header">{"  |  ".join(summary_parts)}</div>',
        unsafe_allow_html=True,
    )

    if not page_results:
        st.markdown('<div class="no-results-msg">No results.</div>', unsafe_allow_html=True)
        return

    for offset, r in enumerate(page_results):
        result_idx = start_idx + offset + 1
        doc_id = str(r.get("doc_id") or r.get("url") or f"res_{result_idx}")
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

        clicked_badge = (
            '<span class="clicked-pill">Clicked</span>' if doc_id in clicked_id_set else ""
        )

        col_info, col_rel = st.columns([5.3, 0.9], gap="small")
        with col_info:
            st.markdown(
                f"""
                <div class="result-item-card">
                    <div class="result-title-line">{rank}. <span class="result-score">[{score}]</span> {title_html}{clicked_badge}</div>
                    <div class="result-meta-line">{topic} | {source} | {date_str}</div>
                    <div class="result-url-line">{url_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_rel:
            is_marked = doc_id in marked_map
            rel_key = f"rel_doc_cb_{doc_id}"
            checked_now = st.checkbox(
                "Relevant",
                value=is_marked,
                key=rel_key,
                help="Mark this article as relevant for Modified RM3 feedback",
            )
            if checked_now and not is_marked:
                marked_map[doc_id] = {
                    "doc_id": doc_id,
                    "rank": result_idx,
                    "score": r.get("score"),
                    "title": r.get("title", ""),
                    "desc": r.get("desc"),
                    "processed_text": r.get("processed_text"),
                    "topic": r.get("topic", ""),
                    "source": r.get("source", ""),
                    "date": r.get("date", ""),
                    "url": raw_url,
                }
                st.session_state["marked_relevant_docs"] = marked_map
                st.rerun()
            elif not checked_now and is_marked:
                marked_map.pop(doc_id, None)
                st.session_state["marked_relevant_docs"] = marked_map
                st.rerun()

    if total_pages > 0:
        spacer = max(0.5, (MAX_PAGES - total_pages) * 0.45 + 0.5)
        col_widths = [spacer, 0.7] + [0.55] * total_pages + [0.7, spacer]
        cols = st.columns(col_widths)

        with cols[1]:
            if st.button("<<", key="page_prev", use_container_width=True):
                if st.session_state["current_page"] > 1:
                    st.session_state["current_page"] -= 1
                    st.rerun()

        for page_num in range(1, total_pages + 1):
            with cols[1 + page_num]:
                if st.button(str(page_num), key=f"page_{page_num}", use_container_width=True):
                    st.session_state["current_page"] = page_num
                    st.rerun()

        with cols[2 + total_pages]:
            if st.button(">>", key="page_next", use_container_width=True):
                if st.session_state["current_page"] < total_pages:
                    st.session_state["current_page"] += 1
                    st.rerun()


def main():
    init_page_state()
    apply_custom_styles()

    render_top_navbar()

    current_search_input = render_search_banner()
    handle_search_bar_updates(current_search_input)

    render_suggested_words_bar()
    render_rm3_control_and_expansion_bar()

    if st.session_state["filter_minimized"]:
        col_left, col_main = st.columns([0.45, 5.55])
    else:
        col_left, col_main = st.columns([1.55, 4.45])

    with col_left:
        render_filter_panel()

    with col_main:
        render_results_and_pagination()


main()

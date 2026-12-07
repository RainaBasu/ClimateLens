"""
Textual Analysis page for the ClimateAction search engine.

Layout:
- Top Navbar: Back | Query Results | Textual Analysis | Searching History
- Search Banner: ClimateAction title + Search Box over tree_background.jpg
- Two-column workspace:
    * Left Panel: ANALYZE trigger button + active query/RM3/filter state summary
    * Main Area:
        1. Voyant Tools Cirrus Word Cloud generated from all "desc" fields
        2. Independent LLM Summarization block using relevance-focused RM3 context
           (up to 5 clicked/marked-relevant docs + top 10 ranked PRF docs)
        3. Selectable Suggested Query Words chips/pills + SUBMIT button sending
           selected ranked terms to Query Results' Modified RM3 loop

Run via the main router:
    streamlit run web/app.py
"""
from __future__ import annotations

import base64
import html
import sys
from pathlib import Path
from urllib.parse import urlencode

import requests
import streamlit as st
import streamlit.components.v1 as components

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(WEB_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from history_tracker import (
    collect_active_feedback_docs,
    record_search_history,
    sync_history_click_counts,
)
from llm import summarize_and_suggest_words
from search_bm25_filter import get_top_words, search

VOYANT_HOSTS = [
    "https://beta.voyant-tools.org",
    "https://voyant-tools.org",
]
DEFAULT_VOYANT_BASE_URL = VOYANT_HOSTS[0]

MAX_RESULTS = 200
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
    """Clear cached Voyant and LLM summarization outputs."""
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
    """Ensure shared and page-specific session state keys exist."""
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
        "retrieval_model": "Modified RM3",
        "filter_word_mode": "RM3 Soft Boost",
        "rm3_round": 0,
        "rm3_info": None,
        "rm3_excluded_stems": [],
        "marked_relevant_docs": {},
        "session_history_ids_for_query": [],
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
        "suggested_query_words": [],
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "analysis_search_input" not in st.session_state:
        st.session_state["analysis_search_input"] = st.session_state["base_query"]


def clear_all_search_state():
    """Reset active query/results before returning to landing (preserves search_history)."""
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


def sync_search_input(current_input: str):
    """Sync base_query when the user edits the search box on this page."""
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
    st.session_state["active_history_id"] = None
    st.session_state["rm3_round"] = 0
    st.session_state["rm3_info"] = None
    st.session_state["rm3_excluded_stems"] = []
    st.session_state["marked_relevant_docs"] = {}
    st.session_state["session_history_ids_for_query"] = []
    st.session_state["suggested_query_words"] = []
    st.session_state.pop("suggested_bar_pills", None)
    reset_analysis_state()

    st.session_state.pop("results_search_input", None)
    st.session_state.pop("history_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for key in list(st.session_state.keys()):
        if key.startswith("filter_word_cb_") or key.startswith("rel_doc_cb_"):
            st.session_state.pop(key, None)


def ensure_current_results_loaded() -> str:
    """Execute Stage-1 BM25 search if the user edited the query directly on this page."""
    if not st.session_state.get("needs_initial_search"):
        return ""

    base_query = st.session_state.get("base_query", "").strip()
    st.session_state["needs_initial_search"] = False
    if not base_query:
        st.session_state["search_results"] = []
        st.session_state["stage1_results"] = []
        st.session_state["top_words"] = []
        return ""

    try:
        results = search(base_query, k=MAX_RESULTS, sort="relevance")
    except Exception as exc:
        err = (
            "Could not execute BM25 search "
            f"(ensure OpenSearch is running on localhost:9200): {exc}"
        )
        st.session_state["search_results"] = []
        st.session_state["search_error"] = err
        return err

    st.session_state["search_results"] = results
    st.session_state["stage1_results"] = results
    st.session_state["top_words"] = get_top_words(base_query, results, n=TOP_WORDS_COUNT)
    st.session_state["last_executed_input"] = base_query
    st.session_state["applied_filter_words"] = []
    st.session_state["pinned_filter_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["current_page"] = 1
    st.session_state["search_error"] = ""

    hid = record_search_history(
        base_query=base_query,
        filter_words=[],
        date_from=None,
        date_to=None,
        results=results,
        retrieval_model="Baseline BM25",
        rm3_round=0,
    )
    st.session_state["session_history_ids_for_query"] = [hid]
    return ""


def extract_result_descriptions(results: list[dict]) -> list[str]:
    """Extract all non-empty 'desc' strings from the current query results."""
    descriptions: list[str] = []
    for item in results:
        desc = item.get("desc")
        if isinstance(desc, str):
            cleaned = desc.strip()
            if cleaned:
                descriptions.append(cleaned)
    return descriptions


def collect_tokenized_corpus_text() -> tuple[str, int, int, str]:
    """Build the shared 'desc' corpus text for Voyant Cirrus and fallback LLM use."""
    search_err = ensure_current_results_loaded()
    if search_err:
        return "", 0, 0, search_err

    results = st.session_state.get("search_results", [])
    if not results:
        return (
            "",
            0,
            0,
            "No query results available to analyze. Run a search on the Query Results page first.",
        )

    descriptions = extract_result_descriptions(results)
    if not descriptions:
        return (
            "",
            len(results),
            0,
            f"Found {len(results)} result(s), but none contain a non-empty 'desc' field.",
        )

    corpus_text = "\n\n".join(descriptions)
    return corpus_text, len(results), len(descriptions), ""


def _extract_corpus_id(payload: object) -> str:
    """Extract a Voyant corpus ID from Trombone JSON responses."""
    if not isinstance(payload, dict):
        return ""

    corpus = payload.get("corpus")
    if isinstance(corpus, dict):
        meta = corpus.get("metadata")
        if isinstance(meta, dict) and meta.get("id"):
            return str(meta["id"]).strip()
        if corpus.get("id"):
            return str(corpus["id"]).strip()
    elif isinstance(corpus, str) and corpus.strip():
        return corpus.strip()

    creator = payload.get("stepEnabledCorpusCreator")
    if isinstance(creator, dict) and creator.get("storedId"):
        return str(creator["storedId"]).strip()

    corpus_meta = payload.get("corpusMetadata")
    if isinstance(corpus_meta, dict) and corpus_meta.get("id"):
        return str(corpus_meta["id"]).strip()

    for key in ("storedId", "id"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    return ""


def upload_corpus_to_voyant(corpus_text: str) -> tuple[str, str, str]:
    """Upload the combined 'desc' .txt corpus to Voyant Tools' Trombone API."""
    corpus_bytes = corpus_text.encode("utf-8")
    headers = {
        "User-Agent": "ClimateAction-Streamlit/1.0",
        "Accept": "application/json, text/plain, */*",
    }
    errors: list[str] = []

    for base_url in VOYANT_HOSTS:
        trombone_url = f"{base_url}/trombone"

        attempts = [
            (
                "multipart upload",
                {
                    "data": {"tool": "corpus.CorpusMetadata", "inputFormat": "TEXT"},
                    "files": {
                        "upload": (
                            "query_results_desc.txt",
                            corpus_bytes,
                            "text/plain; charset=utf-8",
                        )
                    },
                },
            ),
            (
                "form input (CorpusMetadata)",
                {
                    "data": {
                        "tool": "corpus.CorpusMetadata",
                        "input": corpus_text,
                        "inputFormat": "TEXT",
                    }
                },
            ),
            (
                "form input (CorpusCreator)",
                {
                    "data": {
                        "tool": "corpus.CorpusCreator",
                        "input": corpus_text,
                        "inputFormat": "TEXT",
                    }
                },
            ),
        ]

        for label, req_kwargs in attempts:
            try:
                resp = requests.post(
                    trombone_url,
                    headers=headers,
                    timeout=30,
                    **req_kwargs,
                )
                resp.raise_for_status()
                payload = resp.json()
                corpus_id = _extract_corpus_id(payload)
                if corpus_id:
                    return corpus_id, base_url, ""
                errors.append(f"{base_url} ({label}): missing corpus ID in response.")
            except Exception as exc:
                errors.append(f"{base_url} ({label}): {exc}")

    return "", DEFAULT_VOYANT_BASE_URL, " | ".join(errors[-2:])


def prepare_txt_corpus_for_voyant() -> tuple[str, str, str]:
    """Collect all 'desc' fields from current query_results and upload to Voyant."""
    corpus_text, doc_count, desc_count, err = collect_tokenized_corpus_text()
    if err:
        return "", DEFAULT_VOYANT_BASE_URL, err

    st.session_state["analyzed_doc_count"] = doc_count
    st.session_state["analyzed_desc_count"] = desc_count
    st.session_state["analyzed_corpus_text"] = corpus_text

    return upload_corpus_to_voyant(corpus_text)


def run_llm_summarization():
    """
    Run relevance-focused LLM summarization and ranked query-word suggestion:
    prioritizes up to 5 clicked/marked-relevant documents + top 10 ranked PRF docs.
    """
    corpus_text, doc_count, desc_count, err = collect_tokenized_corpus_text()
    if err:
        st.session_state["llm_error"] = err
        st.session_state["llm_triggered"] = False
        return

    sync_history_click_counts()
    feedback_docs = collect_active_feedback_docs(
        history_ids=st.session_state.get("session_history_ids_for_query", []),
        marked_relevant_docs=st.session_state.get("marked_relevant_docs", {}),
    )
    results = st.session_state.get("search_results", [])
    base_query = st.session_state.get("base_query", "")

    try:
        result = summarize_and_suggest_words(
            document_text=corpus_text,
            base_query=base_query,
            search_results=results,
            clicked_docs=feedback_docs,
            max_clicked=5,
            max_prf=10,
            max_words=12,
        )
    except Exception as exc:
        st.session_state["llm_error"] = (
            f"Could not run LLM summarization (ensure Ollama is running and "
            f"'gemma3:4b-it-qat' is pulled): {exc}"
        )
        st.session_state["llm_triggered"] = False
        return

    st.session_state["llm_summary"] = str(result.get("summary") or "").strip()
    st.session_state["llm_suggested_words"] = list(result.get("suggested_words") or [])
    st.session_state["llm_selected_words"] = []
    st.session_state["llm_error"] = ""
    st.session_state["llm_submit_warning"] = ""
    st.session_state["llm_analyzed_doc_count"] = doc_count
    st.session_state["llm_analyzed_desc_count"] = desc_count
    st.session_state["llm_clicked_used"] = int(result.get("clicked_used", 0))
    st.session_state["llm_prf_used"] = int(result.get("prf_used", 0))
    st.session_state["llm_triggered"] = True
    st.session_state.pop("llm_suggested_pills", None)


def build_voyant_cirrus_url(
    corpus_id: str = "",
    input_url: str = "",
    base_url: str = DEFAULT_VOYANT_BASE_URL,
) -> str:
    """Build the Voyant Tools Cirrus URL for the uploaded corpus."""
    host = (base_url or DEFAULT_VOYANT_BASE_URL).rstrip("/")
    if corpus_id:
        return f"{host}/tool/Cirrus/?{urlencode({'corpus': corpus_id})}"
    if input_url:
        return f"{host}/tool/Cirrus/?{urlencode({'input': input_url})}"
    return f"{host}/?view=Cirrus"


def apply_custom_styles():
    """Inject CSS matching query_results.py for navbar, banner, Cirrus, summary, and pills."""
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

        .st-key-nav_analysis button {{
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

        .st-key-btn_run_analysis button,
        .st-key-btn_run_summarize button,
        .st-key-btn_submit_suggested button {{
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px;
            font-weight: 800;
            letter-spacing: 0.7px;
            box-shadow: 0 3px 8px rgba(0, 0, 0, 0.16);
            transition: background-color 0.15s ease, transform 0.12s ease;
        }}

        .st-key-btn_run_analysis button {{ font-size: 1.05rem; height: 50px; }}
        .st-key-btn_run_summarize button,
        .st-key-btn_submit_suggested button {{ font-size: 0.95rem; height: 40px; }}

        .st-key-btn_run_analysis button:hover,
        .st-key-btn_run_summarize button:hover,
        .st-key-btn_submit_suggested button:hover {{
            background-color: #155820 !important;
            transform: translateY(-1px);
        }}

        .corpus-meta-box {{
            margin-top: 0.85rem;
            padding-top: 0.75rem;
            border-top: 1px solid #e5e7eb;
            font-size: 0.86rem;
            color: #374151;
            line-height: 1.55;
            word-break: break-word;
        }}

        .corpus-meta-label {{ font-weight: 700; color: #111827; }}

        .cirrus-header-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.75rem;
        }}

        .cirrus-title {{ font-size: 1.15rem; font-weight: 700; color: #1f2937; }}
        .cirrus-ext-link {{ font-size: 0.9rem; font-weight: 600; color: #1d4ed8 !important; text-decoration: none; }}
        .cirrus-ext-link:hover {{ text-decoration: underline; }}

        .cirrus-placeholder {{
            min-height: 420px;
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

        .cirrus-placeholder h3 {{ color: #111827; margin-bottom: 0.5rem; font-size: 1.35rem; }}
        .cirrus-placeholder p {{ max-width: 520px; margin: 0.35rem 0; font-size: 0.96rem; line-height: 1.5; }}

        .section-title {{ font-size: 1.12rem; font-weight: 700; color: #1f2937; line-height: 40px; margin: 0; }}

        .summary-content-box {{
            background-color: #f9fafb;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem 1.15rem;
            color: #1f2937;
            font-size: 0.98rem;
            line-height: 1.65;
            margin-top: 0.35rem;
        }}

        .summary-placeholder {{
            background-color: #f9fafb;
            border: 2px dashed #d1d5db;
            border-radius: 8px;
            padding: 1.35rem 1.25rem;
            text-align: center;
            color: #4b5563;
            font-size: 0.95rem;
            margin-top: 0.35rem;
        }}

        .suggested-hint {{ font-size: 0.88rem; color: #4b5563; margin-bottom: 0.5rem; }}

        button[data-testid="stBaseButton-pills"],
        button[kind="pills"] {{
            border-radius: 999px !important;
            border: 1px solid #cbd5e1 !important;
            background-color: #f8fafc !important;
            color: #1f2937 !important;
            font-weight: 500 !important;
            padding: 0.25rem 0.85rem !important;
        }}

        button[data-testid="stBaseButton-pills"]:hover,
        button[kind="pills"]:hover {{
            border-color: #1b6e28 !important;
            color: #1b6e28 !important;
        }}

        button[data-testid="stBaseButton-pillsActive"],
        button[kind="pillsActive"] {{
            border-radius: 999px !important;
            border: 1px solid #1b6e28 !important;
            background-color: #1b6e28 !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            padding: 0.25rem 0.85rem !important;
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
            st.toast("Current view: Textual Analysis")

    with div3:
        st.markdown('<div class="nav-divider">|</div>', unsafe_allow_html=True)

    with col_his:
        if st.button("Searching History", key="nav_history", use_container_width=True):
            st.session_state.pop("history_search_input", None)
            st.switch_page("searching_history.py")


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
                key="analysis_search_input",
            )
    return search_input


def render_left_panel():
    """Render the left control panel containing ANALYZE and active query/RM3 state summary."""
    results = st.session_state.get("search_results", [])
    descriptions = extract_result_descriptions(results)
    sync_history_click_counts()
    feedback_docs = collect_active_feedback_docs(
        history_ids=st.session_state.get("session_history_ids_for_query", []),
        marked_relevant_docs=st.session_state.get("marked_relevant_docs", {}),
    )

    with st.container(border=True):
        if st.button("ANALYZE", key="btn_run_analysis", use_container_width=True):
            with st.spinner("Importing query descriptions into Voyant Tools..."):
                corpus_id, base_url, error_msg = prepare_txt_corpus_for_voyant()

            st.session_state["voyant_corpus_id"] = corpus_id
            st.session_state["voyant_base_url"] = base_url
            st.session_state["voyant_error"] = error_msg
            st.session_state["analysis_triggered"] = bool(corpus_id)
            st.rerun()

        query_display = st.session_state.get("base_query", "").strip()
        rm3_info = st.session_state.get("rm3_info")
        rm3_round = int(st.session_state.get("rm3_round", 0))
        model_label = f"Modified RM3 (Round {rm3_round})" if rm3_info else "Baseline BM25 (Round 0)"
        applied_filters = list(st.session_state.get("applied_filter_words", []))
        applied_llm = list(st.session_state.get("applied_suggested_words", []))
        date_from = st.session_state.get("applied_date_from")
        date_to = st.session_state.get("applied_date_to")

        lines = [
            f'<div><span class="corpus-meta-label">Query:</span> {html.escape(query_display) if query_display else "(none)"}</div>',
            f'<div><span class="corpus-meta-label">Model:</span> {html.escape(model_label)}</div>',
            f'<div><span class="corpus-meta-label">Clicked / Relevant:</span> {len(feedback_docs)} doc(s)</div>',
        ]
        if applied_llm:
            lines.append(
                f'<div><span class="corpus-meta-label">Active LLM terms:</span> {html.escape(", ".join(applied_llm))}</div>'
            )
        if applied_filters:
            lines.append(
                f'<div><span class="corpus-meta-label">Filter words:</span> {html.escape(", ".join(applied_filters))}</div>'
            )
        if date_from or date_to:
            lines.append(
                f'<div><span class="corpus-meta-label">Date range:</span> {html.escape(date_from or "...")} to {html.escape(date_to or "...")}</div>'
            )

        if st.session_state.get("needs_initial_search"):
            lines.append(
                '<div><span class="corpus-meta-label">Status:</span> Click ANALYZE or SUMMARIZE to fetch results</div>'
            )
        else:
            lines.append(
                f'<div><span class="corpus-meta-label">Results:</span> {len(results)} '
                f'({len(descriptions)} with <code>desc</code>)</div>'
            )

        st.markdown(f'<div class="corpus-meta-box">{"".join(lines)}</div>', unsafe_allow_html=True)

        corpus_text = st.session_state.get("analyzed_corpus_text") or "\n\n".join(descriptions)
        if corpus_text:
            st.download_button(
                label="Download .txt Corpus",
                data=corpus_text.encode("utf-8"),
                file_name="query_results_desc.txt",
                mime="text/plain",
                use_container_width=True,
            )


def render_cirrus_wordcloud():
    """Render the central Voyant Tools Cirrus word cloud panel."""
    corpus_id = st.session_state.get("voyant_corpus_id", "")
    input_url = st.session_state.get("voyant_input_url", "")
    base_url = st.session_state.get("voyant_base_url") or DEFAULT_VOYANT_BASE_URL
    voyant_error = st.session_state.get("voyant_error", "")

    cirrus_url = build_voyant_cirrus_url(
        corpus_id=corpus_id,
        input_url=input_url,
        base_url=base_url,
    )
    safe_url = html.escape(cirrus_url, quote=True)

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="cirrus-header-bar">
                <span class="cirrus-title">Word Cloud (Voyant Cirrus)</span>
                <a class="cirrus-ext-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">
                    Open in Voyant Cirrus &nearr;
                </a>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if voyant_error:
            st.error(voyant_error)

        if st.session_state.get("analysis_triggered") and (corpus_id or input_url):
            doc_count = st.session_state.get("analyzed_doc_count", 0)
            desc_count = st.session_state.get("analyzed_desc_count", 0)
            st.caption(
                f"Showing Voyant Cirrus word cloud for {desc_count} description(s) "
                f"imported from {doc_count} current query result(s)."
            )
            components.iframe(cirrus_url, height=520, scrolling=True)
        else:
            results = st.session_state.get("search_results", [])
            desc_count = len(extract_result_descriptions(results))
            if results:
                status_line = (
                    f"Ready to import <strong>{desc_count}</strong> description(s) from "
                    f"<strong>{len(results)}</strong> current query result(s)."
                )
            elif st.session_state.get("base_query", "").strip():
                status_line = (
                    "Click <strong>ANALYZE</strong> to run the query and import all result descriptions."
                )
            else:
                status_line = (
                    "Run a search on the <strong>Query Results</strong> page (with or without filters), "
                    "then return here and click <strong>ANALYZE</strong>."
                )

            st.markdown(
                f"""
                <div class="cirrus-placeholder">
                    <h3>Voyant Cirrus Word Cloud</h3>
                    <p>
                        Click <strong>ANALYZE</strong> on the left to import all <code>desc</code> fields
                        from the current query results into Voyant Tools.
                    </p>
                    <p>{status_line}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_selectable_word_chips(suggested_words: list[str]) -> list[str]:
    """Render ranked LLM suggested query words as selectable/unselectable pill chips."""
    if hasattr(st, "pills"):
        selected = st.pills(
            label="Suggested Query Words",
            options=suggested_words,
            selection_mode="multi",
            label_visibility="collapsed",
            key="llm_suggested_pills",
        )
        selected_list = list(selected) if selected else []
        st.session_state["llm_selected_words"] = selected_list
        return selected_list

    selected_set = set(st.session_state.get("llm_selected_words", []))
    per_row = 5
    for row_start in range(0, len(suggested_words), per_row):
        row_words = suggested_words[row_start : row_start + per_row]
        cols = st.columns(len(row_words))
        for offset, word in enumerate(row_words):
            is_selected = word in selected_set
            label = f"✓ {word}" if is_selected else word
            with cols[offset]:
                if st.button(
                    label,
                    key=f"llm_chip_{row_start + offset}",
                    use_container_width=True,
                ):
                    if is_selected:
                        selected_set.remove(word)
                    else:
                        selected_set.add(word)
                    st.session_state["llm_selected_words"] = [
                        w for w in suggested_words if w in selected_set
                    ]
                    st.rerun()

    return [w for w in suggested_words if w in selected_set]


def render_summarization_and_suggestions():
    """Render relevance-focused LLM Summarization and ranked Suggested Query Words."""
    with st.container(border=True):
        col_title, col_btn = st.columns([3.6, 1.4])
        with col_title:
            st.markdown('<div class="section-title">Text Summarization & RM3 Query Expansion (LLM)</div>', unsafe_allow_html=True)
        with col_btn:
            if st.button("SUMMARIZE", key="btn_run_summarize", use_container_width=True):
                with st.spinner("Prioritizing clicked & top-ranked results and generating ranked expansion words..."):
                    run_llm_summarization()
                st.rerun()

        if st.session_state.get("llm_error"):
            st.error(st.session_state["llm_error"])

        if st.session_state.get("llm_triggered") and st.session_state.get("llm_summary"):
            doc_count = st.session_state.get("llm_analyzed_doc_count", 0)
            clicked_used = st.session_state.get("llm_clicked_used", 0)
            prf_used = st.session_state.get("llm_prf_used", 0)
            st.caption(
                f"Relevance-focused context: {clicked_used} clicked/relevant doc(s) + "
                f"{prf_used} top-ranked PRF doc(s) (from {doc_count} current results)."
            )
            safe_summary = html.escape(st.session_state["llm_summary"])
            st.markdown(
                f'<div class="summary-content-box">{safe_summary}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="summary-placeholder">
                    Click <strong>SUMMARIZE</strong> to generate a concise summary and ranked query expansion
                    terms prioritizing up to <strong>5 clicked/relevant</strong> documents plus the
                    <strong>top 10 ranked</strong> results (works independently of the Word Cloud).
                </div>
                """,
                unsafe_allow_html=True,
            )

    suggested_words = st.session_state.get("llm_suggested_words", [])
    if st.session_state.get("llm_triggered") and suggested_words:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">Suggested Query Words (Ordered Most &rarr; Least Relevant)</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="suggested-hint">'
                "Select chips below to feed into Modified RM3's rank-decayed LLM distribution "
                "<code>P(w | θ_L)</code>, then click <strong>SUBMIT</strong>."
                "</div>",
                unsafe_allow_html=True,
            )

            selected_words = render_selectable_word_chips(suggested_words)

            if st.session_state.get("llm_submit_warning"):
                st.warning(st.session_state["llm_submit_warning"])

            col_info, col_submit = st.columns([3.6, 1.4])
            with col_info:
                if selected_words:
                    st.caption(f"Selected ({len(selected_words)}): {', '.join(selected_words)}")
                else:
                    st.caption("No suggested words selected yet.")
            with col_submit:
                if st.button("SUBMIT", key="btn_submit_suggested", use_container_width=True):
                    if not selected_words:
                        st.session_state["llm_submit_warning"] = (
                            "Please select at least one suggested query word before submitting."
                        )
                        st.rerun()

                    # Preserve LLM relevance ordering when sending to Query Results
                    ordered_selected = [w for w in suggested_words if w in selected_words]
                    st.session_state["llm_submit_warning"] = ""
                    st.session_state["suggested_query_words"] = ordered_selected
                    st.session_state["suggested_bar_pills"] = list(ordered_selected)
                    st.session_state["results_search_input"] = st.session_state.get(
                        "base_query", ""
                    )
                    st.switch_page("query_results.py")


def main():
    init_page_state()
    apply_custom_styles()

    render_top_navbar()

    current_search_input = render_search_banner()
    sync_search_input(current_search_input)

    col_left, col_main = st.columns([1.4, 4.6])
    with col_left:
        render_left_panel()

    with col_main:
        render_cirrus_wordcloud()
        render_summarization_and_suggestions()


main()

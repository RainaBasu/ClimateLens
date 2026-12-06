"""
Textual Analysis page for the ClimateAction search engine.

Layout:
- Top Navbar: Back | Query Results | Textual Analysis | Searching History
- Search Banner: ClimateAction title + Search Box over tree_background.jpg
- Two-column workspace:
    * Left Panel: ANALYZE trigger button + active query/filter state summary
    * Main Area: Voyant Tools Cirrus Word Cloud generated from all "desc" fields
      of the current query_results state (before or after applying the filter box)

Run via the main router:
    streamlit run web/app.py
"""
import base64
import html
import sys
from pathlib import Path
from urllib.parse import urlencode

import requests
import streamlit as st
import streamlit.components.v1 as components

from history_tracker import record_search_history

# Setup paths & import BM25 Search Module (used if user edits query directly on this page)
WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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
    """Ensure shared and page-specific session state keys exist."""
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
        "analysis_triggered": False,
        "voyant_corpus_id": "",
        "voyant_input_url": "",
        "voyant_base_url": "",
        "voyant_error": "",
        "analyzed_doc_count": 0,
        "analyzed_desc_count": 0,
        "analyzed_corpus_text": "",
        "search_history": [],
        "active_history_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "analysis_search_input" not in st.session_state:
        st.session_state["analysis_search_input"] = st.session_state["search_query"]


def clear_all_search_state():
    """Reset active query/results before returning to landing (preserves search_history)."""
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


def sync_search_input(current_input: str):
    """Sync search_query when the user edits the search box on this page."""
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
    st.session_state["active_history_id"] = None
    reset_analysis_state()

    st.session_state.pop("results_search_input", None)
    st.session_state.pop("history_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for idx in range(TOP_WORDS_COUNT):
        st.session_state.pop(f"filter_word_cb_{idx}", None)


def ensure_current_results_loaded() -> str:
    """Execute BM25 search if the user edited the query directly on this page."""
    if not st.session_state.get("needs_initial_search"):
        return ""

    base_query = st.session_state.get("base_query", "").strip()
    st.session_state["needs_initial_search"] = False
    if not base_query:
        st.session_state["search_results"] = []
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
    st.session_state["top_words"] = get_top_words(base_query, results, n=TOP_WORDS_COUNT)
    st.session_state["last_executed_input"] = base_query
    st.session_state["applied_filter_words"] = []
    st.session_state["applied_date_from"] = None
    st.session_state["applied_date_to"] = None
    st.session_state["applied_sort"] = "relevance"
    st.session_state["current_page"] = 1
    st.session_state["search_error"] = ""

    record_search_history(
        base_query=base_query,
        filter_words=[],
        date_from=None,
        date_to=None,
        results=results,
    )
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
    search_err = ensure_current_results_loaded()
    if search_err:
        return "", DEFAULT_VOYANT_BASE_URL, search_err

    results = st.session_state.get("search_results", [])
    if not results:
        return (
            "",
            DEFAULT_VOYANT_BASE_URL,
            "No query results available to analyze. Run a search on the Query Results page first.",
        )

    descriptions = extract_result_descriptions(results)
    if not descriptions:
        return (
            "",
            DEFAULT_VOYANT_BASE_URL,
            f"Found {len(results)} result(s), but none contain a non-empty 'desc' field.",
        )

    corpus_text = "\n\n".join(descriptions)
    st.session_state["analyzed_doc_count"] = len(results)
    st.session_state["analyzed_desc_count"] = len(descriptions)
    st.session_state["analyzed_corpus_text"] = corpus_text

    return upload_corpus_to_voyant(corpus_text)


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
    """Inject CSS matching query_results.py for navbar, banner, left panel, and Cirrus box."""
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

        /* Left panel: ANALYZE button & query state summary */
        .st-key-btn_run_analysis button {{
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

        .st-key-btn_run_analysis button:hover {{
            background-color: #155820 !important;
            transform: translateY(-1px);
        }}

        .corpus-meta-box {{
            margin-top: 0.85rem;
            padding-top: 0.75rem;
            border-top: 1px solid #e5e7eb;
            font-size: 0.86rem;
            color: #374151;
            line-height: 1.5;
            word-break: break-word;
        }}

        .corpus-meta-label {{
            font-weight: 700;
            color: #111827;
        }}

        /* Main Area: Voyant Cirrus Word Cloud container */
        .cirrus-header-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.75rem;
        }}

        .cirrus-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: #1f2937;
        }}

        .cirrus-ext-link {{
            font-size: 0.9rem;
            font-weight: 600;
            color: #1d4ed8 !important;
            text-decoration: none;
        }}

        .cirrus-ext-link:hover {{
            text-decoration: underline;
        }}

        .cirrus-placeholder {{
            min-height: 480px;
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

        .cirrus-placeholder h3 {{
            color: #111827;
            margin-bottom: 0.5rem;
            font-size: 1.35rem;
        }}

        .cirrus-placeholder p {{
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
    """Render the left control panel containing the ANALYZE button and query state summary."""
    results = st.session_state.get("search_results", [])
    descriptions = extract_result_descriptions(results)

    with st.container(border=True):
        if st.button("ANALYZE", key="btn_run_analysis", use_container_width=True):
            with st.spinner("Importing query descriptions into Voyant Tools..."):
                corpus_id, base_url, error_msg = prepare_txt_corpus_for_voyant()

            st.session_state["voyant_corpus_id"] = corpus_id
            st.session_state["voyant_base_url"] = base_url
            st.session_state["voyant_error"] = error_msg
            st.session_state["analysis_triggered"] = bool(corpus_id)
            st.rerun()

        query_display = st.session_state.get("search_query", "").strip()
        combined_filters = list(
            dict.fromkeys(
                st.session_state.get("extra_words", [])
                + st.session_state.get("applied_filter_words", [])
            )
        )
        date_from = st.session_state.get("applied_date_from")
        date_to = st.session_state.get("applied_date_to")

        lines = []
        if query_display:
            lines.append(
                f'<div><span class="corpus-meta-label">Query:</span> {html.escape(query_display)}</div>'
            )
        else:
            lines.append('<div><span class="corpus-meta-label">Query:</span> (none)</div>')

        if combined_filters:
            lines.append(
                f'<div><span class="corpus-meta-label">Filter words:</span> '
                f'{html.escape(", ".join(combined_filters))}</div>'
            )

        if date_from or date_to:
            date_range = f"{date_from or '...'} to {date_to or '...'}"
            lines.append(
                f'<div><span class="corpus-meta-label">Date range:</span> {html.escape(date_range)}</div>'
            )

        if st.session_state.get("needs_initial_search"):
            lines.append(
                '<div><span class="corpus-meta-label">Status:</span> Click ANALYZE to fetch &amp; import</div>'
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
            components.iframe(cirrus_url, height=540, scrolling=True)
        else:
            results = st.session_state.get("search_results", [])
            desc_count = len(extract_result_descriptions(results))
            if results:
                status_line = (
                    f"Ready to import <strong>{desc_count}</strong> description(s) from "
                    f"<strong>{len(results)}</strong> current query result(s)."
                )
            elif st.session_state.get("search_query", "").strip():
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


main()

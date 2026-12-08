"""
Landing page for the ClimateAction search engine.

Displays a full-screen tree background, the brand title, a central search bar,
and a semi-transparent card containing six category buttons.

Run via the main router:
    streamlit run web/app.py
"""
import base64
from pathlib import Path
import streamlit as st

WEB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_DIR.parent

TOPIC_BUTTON_ROWS = [
    [
        ("Climate Policy", "btn_policy"),
        ("Extreme Weather", "btn_weather"),
        ("Carbon Emissions", "btn_carbon"),
    ],
    [
        ("Transportation", "btn_transport"),
        ("Agriculture", "btn_agri"),
        ("Renewable Energy", "btn_energy"),
    ],
]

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


def apply_custom_styles():
    """Inject CSS for the background image, title, search bar, and button box."""
    bg_base64 = get_image_base64(resolve_asset("tree_background.jpg"))

    custom_css = f"""
    <style>
        /* 1. Full-screen tree background and centered page width */
        [data-testid="stAppViewContainer"] {{
            background: linear-gradient(rgba(0, 0, 0, 0.25), rgba(0, 0, 0, 0.25)),
                        url("data:image/jpeg;base64,{bg_base64}") no-repeat center center fixed;
            background-size: cover;
        }}

        [data-testid="stHeader"] {{
            background: transparent;
        }}

        .block-container {{
            max-width: 730px;
            padding-top: 3rem;
            padding-bottom: 2rem;
        }}

        /* 2. Title styling */
        .brand-title {{
            font-family: 'Helvetica Neue', Arial, sans-serif;
            font-size: 6rem;
            font-weight: 800;
            font-style: italic;
            color: #4ade80 !important;
            text-align: center;
            text-shadow: 2px 3px 10px rgba(0, 0, 0, 0.75);
            margin-top: 1.5rem;
            margin-bottom: 1.5rem;
        }}

        /* 3. Rounded white search bar */
        [data-testid="stTextInput"] input {{
            background-color: #ffffff;
            color: #222222;
            border-radius: 999px;
            padding: 0.75rem 1.25rem;
            border: none;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.35);
            font-size: 1rem;
        }}

        /* 4. Semi-transparent box ONLY around the button container */
        div[data-testid="stVerticalBlock"]:has(#button-panel-anchor):not(:has([data-testid="stTextInput"])) {{
            background: rgba(255, 255, 255, 0.22);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-radius: 20px;
            border: 1px solid rgba(255, 255, 255, 0.35);
            padding: 1.75rem 1.5rem;
            margin-top: 1.25rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            color: #ffffff;
        }}

        /* 5. Shared button layout */
        div[data-testid="stHorizontalBlock"] button {{
            width: 100%;
            height: 68px;
            border-radius: 12px;
            border: none !important;
            color: #ffffff !important;
            font-size: 1.05rem;
            font-weight: 600;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.3);
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }}

        div[data-testid="stHorizontalBlock"] button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 14px rgba(0, 0, 0, 0.45);
            border: none !important;
        }}

        /* 6. Individual colors targeted by button key */
        .st-key-btn_policy button {{ background-color: #145b7a !important; }}
        .st-key-btn_weather button {{ background-color: #962b8e !important; }}
        .st-key-btn_carbon button {{ background-color: #e06724 !important; }}
        .st-key-btn_transport button {{ background-color: #f4b000 !important; }}
        .st-key-btn_agri button {{ background-color: #1b6e28 !important; }}
        .st-key-btn_energy button {{ background-color: #0c8ed1 !important; }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def navigate_to_results(query: str):
    """Store initial query, reset prior RM3/filter/analysis state, and switch to query_results.py."""
    cleaned_query = " ".join(query.strip().split())
    st.session_state["base_query"] = cleaned_query
    st.session_state["search_query"] = cleaned_query
    st.session_state["query_words_only"] = cleaned_query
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
    st.session_state["needs_initial_search"] = True
    st.session_state["current_page"] = 1
    st.session_state["date_error"] = ""
    st.session_state["search_error"] = ""
    st.session_state["active_history_id"] = None

    # Reset per-query Modified RM3 feedback state (preserve search_history & user preferences)
    st.session_state["rm3_round"] = 0
    st.session_state["rm3_info"] = None
    st.session_state["rm3_excluded_stems"] = []
    st.session_state["marked_relevant_docs"] = {}
    st.session_state["session_history_ids_for_query"] = []
    st.session_state["suggested_query_words"] = []
    st.session_state["suggested_bar_notice"] = ""

    # Reset Textual Analysis / LLM state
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

    # Reset stale widget states across pages
    for wkey in (
        "results_search_input",
        "analysis_search_input",
        "history_search_input",
        "suggested_bar_pills",
        "llm_suggested_pills",
    ):
        st.session_state.pop(wkey, None)

    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)

    for key in list(st.session_state.keys()):
        if key.startswith("filter_word_cb_") or key.startswith("rel_doc_cb_"):
            st.session_state.pop(key, None)

    st.switch_page("query_results.py")


def render_button_grid():
    """Render the six category buttons inside a frosted container."""
    with st.container():
        st.markdown('<span id="button-panel-anchor"></span>', unsafe_allow_html=True)

        for row in TOPIC_BUTTON_ROWS:
            cols = st.columns(len(row))
            for col, (label, btn_key) in zip(cols, row):
                with col:
                    if st.button(label, key=btn_key, use_container_width=True):
                        navigate_to_results(query=label)


def main():
    apply_custom_styles()

    st.markdown('<h1 class="brand-title">ClimateAction</h1>', unsafe_allow_html=True)

    search_query = st.text_input(
        label="Search",
        placeholder="🔍 Search climate change topics...",
        label_visibility="collapsed",
        key="landing_search_input",
    )

    if search_query.strip():
        navigate_to_results(query=search_query)

    render_button_grid()


main()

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

# Setup Path & Constants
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

        /* 2. Title styling (no box behind it) */
        .brand-title {{
            font-family: 'Helvetica Neue', Arial, sans-serif;
            font-size: 6rem;
            font-weight: 800;
            font-style: italic;
            color: #4ade80 !important; /* Climate green */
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
        /* For Row 1 (3 buttons) */
        .st-key-btn_policy button {{
            background-color: #145b7a !important;  /* Climate Policy */
        }}
        .st-key-btn_weather button {{
            background-color: #962b8e !important;  /* Extreme Weather */
        }}
        .st-key-btn_carbon button {{
            background-color: #e06724 !important;  /* Carbon Emissions */
        }}

        /* For Row 2 (3 buttons) */
        .st-key-btn_transport button {{
            background-color: #f4b000 !important;  /* Transportation */
        }}
        .st-key-btn_agri button {{
            background-color: #1b6e28 !important;  /* Agriculture */
        }}
        .st-key-btn_energy button {{
            background-color: #0c8ed1 !important;  /* Renewable Energy */
        }}
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


def navigate_to_results(query: str):
    """Store initial query, reset prior filters, and switch to query_results.py (preserves search_history)."""
    cleaned_query = " ".join(query.strip().split())
    st.session_state["base_query"] = cleaned_query
    st.session_state["search_query"] = cleaned_query
    st.session_state["extra_words"] = []
    st.session_state["search_results"] = []
    st.session_state["top_words"] = []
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
    st.session_state["analysis_triggered"] = False
    st.session_state["voyant_corpus_id"] = ""
    st.session_state["voyant_input_url"] = ""
    st.session_state["voyant_base_url"] = ""
    st.session_state["voyant_error"] = ""
    st.session_state["analyzed_doc_count"] = 0
    st.session_state["analyzed_desc_count"] = 0
    st.session_state["analyzed_corpus_text"] = ""

    # Reset stale widget states across pages (search_history is preserved)
    st.session_state.pop("results_search_input", None)
    st.session_state.pop("analysis_search_input", None)
    st.session_state.pop("history_search_input", None)
    for key in DATE_INPUT_KEYS:
        st.session_state.pop(key, None)
    for idx in range(10):
        st.session_state.pop(f"filter_word_cb_{idx}", None)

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
                        # Use Case (2): button text becomes the query
                        navigate_to_results(query=label)


def main():
    apply_custom_styles()

    # Top title (directly over the tree background)
    st.markdown('<h1 class="brand-title">ClimateAction</h1>', unsafe_allow_html=True)

    # Middle search bar (directly over the tree background)
    search_query = st.text_input(
        label="Search",
        placeholder="🔍 Search climate change topics...",
        label_visibility="collapsed",
        key="landing_search_input",
    )

    # Use Case (1): pressing Enter submits query and switches to results page
    if search_query.strip():
        navigate_to_results(query=search_query)

    # Bottom semi-transparent box with 6 colored buttons
    render_button_grid()


# Executed directly when loaded by Streamlit's st.navigation router
main()

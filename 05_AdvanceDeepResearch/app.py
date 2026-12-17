import streamlit as st
from pipeline import run_research_pipeline


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Report Gathering Agent",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@500;600;700&display=swap');


/* ---------------- GLOBAL ---------------- */

.stApp {
    background: #F5F2EA;
    color: #292C25;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}


/* ---------------- HERO SECTION ---------------- */

.hero {
    background: #EAE5D9;
    padding: 36px;
    border: 1px solid #DDD6C7;
    border-radius: 14px;
    margin-bottom: 30px;
}

.hero h1 {
    font-family: 'Playfair Display', serif;
    color: #292C25;
    font-size: 38px;
    font-weight: 600;
    letter-spacing: -1px;
    margin-bottom: 10px;
}

.hero p {
    color: #77766B;
    font-size: 15px;
    line-height: 1.8;
}


/* ---------------- SECTION HEADINGS ---------------- */

h1, h2, h3 {
    color: #292C25 !important;
}

h2, h3 {
    font-family: 'Playfair Display', serif;
}


/* ---------------- AGENT CARDS ---------------- */

.agent-card {
    background: #FFFFFF;
    border: 1px solid #E2DED3;
    padding: 20px;
    border-radius: 12px;
    min-height: 130px;
    transition: all 0.2s ease;
}

.agent-card:hover {
    border-color: #8B987F;
    transform: translateY(-2px);
}

.agent-card h4 {
    color: #405A42;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 8px;
}

.agent-card p {
    color: #77766B;
    font-size: 13px;
    line-height: 1.6;
}


/* ---------------- INPUT ---------------- */

[data-testid="stTextInput"] input {
    background: #FFFFFF;
    color: #292C25;
    border: 1px solid #D8D3C7;
    border-radius: 9px;
    min-height: 45px;
}

[data-testid="stTextInput"] input:focus {
    border-color: #657B60;
    box-shadow: 0 0 0 1px #657B60;
}


/* ---------------- BUTTONS ---------------- */

div.stButton > button,
div.stFormSubmitButton > button,
[data-testid="stDownloadButton"] button {

    background: #304B39;
    color: #FFFFFF;
    border: 1px solid #304B39;
    border-radius: 9px;
    min-height: 46px;
    font-weight: 600;
    transition: all 0.2s ease;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover,
[data-testid="stDownloadButton"] button:hover {

    background: #405D47;
    border-color: #405D47;
    color: #FFFFFF;
}


/* ---------------- TABS ---------------- */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    border-bottom: 1px solid #DDD8CC;
}

.stTabs [data-baseweb="tab"] {
    color: #77766B;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    color: #304B39 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background: #405A42;
}


/* ---------------- EXPANDERS ---------------- */

[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #E2DED3;
    border-radius: 10px;
}


/* ---------------- METRICS ---------------- */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2DED3;
    padding: 16px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    color: #304B39;
}


/* ---------------- TEXT AREA ---------------- */

[data-testid="stTextArea"] textarea {
    background: #FFFFFF;
    color: #292C25;
    border: 1px solid #D8D3C7;
    border-radius: 9px;
}


/* ---------------- REPORT ---------------- */

.report-container {
    background: #FFFFFF;
    border: 1px solid #E2DED3;
    border-radius: 12px;
    padding: 28px;
    line-height: 1.8;
}


/* ---------------- DIVIDERS ---------------- */

hr {
    border-color: #DED9CD;
}


/* ---------------- FOOTER ---------------- */

.footer {
    color: #8B897E;
    text-align: center;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="hero">
<h1>📚 Report Gathering Agent</h1>
<p>Your personal AI-powered research workspace. Discover information, explore reliable resources, and generate comprehensive research reports with the help of five specialized AI agents.</p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# AGENT PIPELINE
# =====================================================

st.markdown("### Meet Your Research Team")

st.caption(
    "Five specialized agents working together to turn your topic into a research report."
)

agents = [
    (
        "🧠 Planner Agent",
        "Breaks down your topic into meaningful research questions."
    ),
    (
        "🔎 Search Agent",
        "Finds recent, reliable and detailed information."
    ),
    (
        "📖 Reader Agent",
        "Reads and extracts useful information from web resources."
    ),
    (
        "✍️ Writer Agent",
        "Combines research findings into a structured report."
    ),
    (
        "✅ Reviewer Agent",
        "Reviews the generated report and provides feedback."
    )
]

columns = st.columns(5)

for col, (name, description) in zip(columns, agents):

    with col:

        st.markdown(
            f'<div class="agent-card"><h4>{name}</h4><p>{description}</p></div>'
            , unsafe_allow_html=True
        )


st.divider()


# =====================================================
# RESEARCH INPUT
# =====================================================

st.markdown("### What would you like to research?")

st.caption(
    "Enter a topic below. Your research team will take care of the rest."
)

with st.form("research_form"):

    topic = st.text_input(
        "Research Topic",
        placeholder="e.g. Impact of Generative AI on Software Development"
    )

    submitted = st.form_submit_button(
        "🚀 Begin Research",
        use_container_width=True
    )


# =====================================================
# RUN RESEARCH PIPELINE
# =====================================================

if submitted:

    if not topic.strip():

        st.warning("Please enter a research topic before continuing.")

    else:

        try:

            with st.spinner(
                "Your research team is working on your topic. Please wait..."
            ):

                result = run_research_pipeline(topic.strip())

            st.session_state["research_result"] = result
            st.session_state["research_topic"] = topic.strip()

            st.success(
                "Your research report has been generated successfully!"
            )

        except Exception as error:

            st.error(f"Something went wrong: {error}")


# =====================================================
# DISPLAY RESEARCH RESULTS
# =====================================================

if "research_result" in st.session_state:

    result = st.session_state["research_result"]

    research_topic = st.session_state["research_topic"]

    st.divider()

    st.markdown("## Your Research Results")

    st.caption(f"Research Topic: {research_topic}")


    # -------------------------------------------------
    # RESEARCH STATISTICS
    # -------------------------------------------------

    questions = result.get("questions", [])

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            label="Research Questions",
            value=len(questions)
        )

    with col2:

        st.metric(
            label="Search Results",
            value="Available" if result.get("search_result") else "Unavailable"
        )

    with col3:

        st.metric(
            label="Final Report",
            value="Generated" if result.get("report") else "Unavailable"
        )


    st.write("")


    # -------------------------------------------------
    # RESULT TABS
    # -------------------------------------------------

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📋 Research Plan",
        "🔎 Search Results",
        "📖 Scraped Content",
        "📄 Final Report",
        "✅ Reviewer Feedback"
    ])


    # -------------------------------------------------
    # TAB 1: PLANNER AGENT
    # -------------------------------------------------

    with tab1:

        st.markdown("### Research Questions")

        st.caption(
            "The Planner Agent divided your topic into these questions."
        )

        for index, question in enumerate(questions, start=1):

            with st.container(border=True):

                st.markdown(f"**{index}. {question}**")


    # -------------------------------------------------
    # TAB 2: SEARCH AGENT
    # -------------------------------------------------

    with tab2:

        st.markdown("### Search Agent Findings")

        st.caption(
            "Information collected by the Search Agent."
        )

        search_result = str(
            result.get("search_result", "No search results available.")
        )

        st.text_area(
            "Collected Information",
            value=search_result,
            height=450
        )

        st.download_button(
            label="⬇️ Download Search Results",
            data=search_result,
            file_name="search_results.txt",
            mime="text/plain"
        )


    # -------------------------------------------------
    # TAB 3: READER AGENT
    # -------------------------------------------------

    with tab3:

        st.markdown("### Extracted Research Content")

        st.caption(
            "Detailed content extracted from relevant web resources."
        )

        scraped_content = str(
            result.get("scraped_content", "No scraped content available.")
        )

        st.markdown(scraped_content)


    # -------------------------------------------------
    # TAB 4: WRITER AGENT
    # -------------------------------------------------

    with tab4:

        st.markdown("### Your Research Report")

        st.caption(
            "Your collected research has been transformed into a structured report."
        )

        report = str(
            result.get("report", "No report generated.")
        )

        with st.container(border=True):

            st.markdown(report)

        st.write("")

        st.download_button(
            label="⬇️ Download Research Report",
            data=report,
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True
        )


    # -------------------------------------------------
    # TAB 5: REVIEWER AGENT
    # -------------------------------------------------

    with tab5:

        st.markdown("### Reviewer Feedback")

        st.caption(
            "Feedback and suggestions from the Reviewer Agent."
        )

        feedback = str(
            result.get("feedback", "No reviewer feedback available.")
        )

        with st.container(border=True):

            st.markdown(feedback)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.markdown("""
<div class="footer">
Report Gathering Agent · Powered by Multi-Agent AI<br>
Research smarter. Discover more. Write better.
</div>
""", unsafe_allow_html=True)
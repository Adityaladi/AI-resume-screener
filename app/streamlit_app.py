"""
app/streamlit_app.py
---------------------
Streamlit frontend for the AI Resume Screener.
Communicates with the Flask API running on localhost:5000.

Run locally:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st
import requests

# ─── Config ───────────────────────────────────────────────────────────────────
API_BASE_URL = "http://localhost:5000"

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="📄",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─── Styles ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp { background-color: #f8f9fa; }
    .badge-green {
        display: inline-block;
        background-color: #d4edda;
        color: #155724;
        border-radius: 12px;
        padding: 3px 10px;
        margin: 3px 3px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-red {
        display: inline-block;
        background-color: #f8d7da;
        color: #721c24;
        border-radius: 12px;
        padding: 3px 10px;
        margin: 3px 3px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .score-box {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        text-align: center;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("📄 AI Resume Screener")
st.markdown(
    "Upload your **PDF resume** to classify your job domain or match it against a job description."
)
st.divider()


# ─── Helper functions ─────────────────────────────────────────────────────────

def check_api_health() -> bool:
    """Return True if the Flask API is reachable and models are loaded."""
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=3)
        data = resp.json()
        return resp.status_code == 200 and data.get("model") == "loaded"
    except Exception:
        return False


def call_predict(pdf_bytes: bytes, filename: str) -> dict:
    """Call POST /predict with the uploaded PDF."""
    resp = requests.post(
        f"{API_BASE_URL}/predict",
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def call_match(pdf_bytes: bytes, filename: str, job_description: str) -> dict:
    """Call POST /match with the uploaded PDF and job description text."""
    resp = requests.post(
        f"{API_BASE_URL}/match",
        data={"job_description": job_description},
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def render_keyword_badges(keywords: list, style: str = "green") -> None:
    """Render a list of keywords as coloured badge pills."""
    if not keywords:
        st.info("No keywords found.")
        return
    badge_html = "".join(
        f'<span class="badge-{style}">{kw}</span>' for kw in keywords
    )
    st.markdown(badge_html, unsafe_allow_html=True)


# ─── API health warning ───────────────────────────────────────────────────────
with st.spinner("Checking API connection..."):
    api_ok = check_api_health()

if not api_ok:
    st.warning(
        "⚠️ Flask API is not running or models are not loaded.\n\n"
        "Start the API first:\n```\npython app/app.py\n```\n\n"
        "Then train the models:\n```\npython notebooks/model_training.py\n```"
    )


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔍 Analyze Resume", "🎯 Match with Job"])


# ── Tab 1: Analyze Resume ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Step 1 — Upload your resume")
    pdf_file_1 = st.file_uploader(
        "Upload PDF Resume",
        type=["pdf"],
        key="pdf_predict",
        help="Only PDF files are accepted.",
    )

    if pdf_file_1 is not None:
        st.success(f"✅ File uploaded: **{pdf_file_1.name}** ({pdf_file_1.size / 1024:.1f} KB)")

    predict_btn = st.button("🚀 Predict My Role", key="btn_predict", use_container_width=True)

    if predict_btn:
        if pdf_file_1 is None:
            st.error("Please upload a resume PDF first.")
        elif not api_ok:
            st.error("Flask API is not available. Please start it and try again.")
        else:
            with st.spinner("Analyzing resume..."):
                try:
                    result = call_predict(pdf_file_1.read(), pdf_file_1.name)
                    role       = result.get("predicted_role", "Unknown")
                    confidence = result.get("confidence", "N/A")

                    st.success(f"### 🎯 Predicted Job Role: **{role}**")

                    # Confidence meter
                    conf_value = float(confidence.replace("%", "")) / 100
                    st.metric(label="Model Confidence", value=confidence)
                    st.progress(conf_value)

                except requests.exceptions.RequestException as e:
                    st.error(f"API error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")


# ── Tab 2: Match with Job Description ─────────────────────────────────────────
with tab2:
    st.subheader("Step 1 — Upload your resume")
    pdf_file_2 = st.file_uploader(
        "Upload PDF Resume",
        type=["pdf"],
        key="pdf_match",
        help="Only PDF files are accepted.",
    )

    if pdf_file_2 is not None:
        st.success(f"✅ File uploaded: **{pdf_file_2.name}** ({pdf_file_2.size / 1024:.1f} KB)")

    st.subheader("Step 2 — Paste the job description")
    job_desc = st.text_area(
        "Job Description",
        height=220,
        placeholder="Paste the full job description here...",
        key="jd_text",
    )

    match_btn = st.button("📊 Check My Match", key="btn_match", use_container_width=True)

    if match_btn:
        if pdf_file_2 is None:
            st.error("Please upload a resume PDF first.")
        elif not job_desc.strip():
            st.error("Please paste a job description.")
        elif not api_ok:
            st.error("Flask API is not available. Please start it and try again.")
        else:
            with st.spinner("Calculating match score..."):
                try:
                    result = call_match(pdf_file_2.read(), pdf_file_2.name, job_desc)

                    score_str         = result.get("score", "0%")
                    matching_keywords = result.get("matching_keywords", [])
                    missing_keywords  = result.get("missing_keywords", [])

                    score_value = float(score_str.replace("%", "")) / 100

                    # Score display
                    st.markdown(
                        f"""
                        <div class="score-box">
                            <h2 style="margin:0; color:#2d6a4f;">Match Score</h2>
                            <h1 style="margin:0; font-size:3rem; color:#1b4332;">{score_str}</h1>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.progress(min(score_value, 1.0))

                    # Keyword analysis
                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown("#### ✅ Matching Keywords")
                        render_keyword_badges(matching_keywords, style="green")

                    with col2:
                        st.markdown("#### ❌ Missing Keywords")
                        render_keyword_badges(missing_keywords, style="red")

                    # Recommendations
                    if missing_keywords:
                        st.info(
                            f"💡 **Tip:** Add these {len(missing_keywords)} keywords to your resume "
                            "to improve your match score: "
                            + ", ".join(f"**{kw}**" for kw in missing_keywords[:5])
                            + ("..." if len(missing_keywords) > 5 else ".")
                        )

                except requests.exceptions.RequestException as e:
                    st.error(f"API error: {e}")
                except Exception as e:
                    st.error(f"Unexpected error: {e}")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("AI Resume Screener — Built with scikit-learn, Flask, and Streamlit")

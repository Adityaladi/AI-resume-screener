"""
app/streamlit_app.py
---------------------
Streamlit frontend for the AI Resume Screener.

Modes:
  - Standalone (default): calls screener.py directly — no Flask needed.
                           Works on Hugging Face Spaces out of the box.
  - API mode:             set USE_API = True to call the Flask backend instead.

Run locally (standalone):
    streamlit run app/streamlit_app.py

Run locally (API mode — requires Flask running on port 5000):
    USE_API=true streamlit run app/streamlit_app.py
"""

import io
import os
import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# ─── Standalone mode setup ────────────────────────────────────────────────────
# Add project root so we can import utils directly without Flask
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Toggle: False = standalone (no Flask needed), True = call Flask API
USE_API = os.environ.get("USE_API", "false").lower() == "true"
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:5000")

PREDICT_TEXTAREA_HEIGHT = 15 * 10
MATCH_TEXTAREA_HEIGHT = 13 * 10
JOB_DESCRIPTION_HEIGHT = 22 * 10
BATCH_JOB_DESCRIPTION_HEIGHT = 2 * 10**2

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🎯",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #f8f7f4;
    }

    .main-header {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
    }
    .main-header h1 {
        color: #1a1a2e;
        font-weight: 700;
        font-size: 2.4rem;
        letter-spacing: -0.5px;
        margin-bottom: 0.4rem;
    }
    .main-header p {
        color: #6b7280;
        font-size: 1.05rem;
    }

    .stButton>button {
        background-color: #1a1a2e !important;
        color: #f8f7f4 !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 0.65rem 1.5rem !important;
        font-weight: 600 !important;
        font-family: 'DM Sans', sans-serif !important;
        letter-spacing: 0.2px !important;
        transition: all 0.2s ease !important;
    }
    .stButton>button:hover {
        background-color: #16213e !important;
        box-shadow: 0 4px 16px rgba(26, 26, 46, 0.25) !important;
        transform: translateY(-1px) !important;
    }

    .badge-green {
        display: inline-block;
        background-color: #dcfce7;
        color: #166534;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #bbf7d0;
        font-family: 'DM Mono', monospace;
    }
    .badge-red {
        display: inline-block;
        background-color: #fee2e2;
        color: #991b1b;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid #fecaca;
        font-family: 'DM Mono', monospace;
    }
    .badge-neutral {
        display: inline-block;
        background-color: #f3f4f6;
        color: #4b5563;
        border-radius: 20px;
        padding: 4px 14px;
        margin: 3px 3px;
        font-size: 0.82rem;
        font-weight: 500;
    }

    .score-box {
        background: #ffffff;
        border-radius: 20px;
        padding: 28px 24px;
        box-shadow: 0 2px 24px rgba(0,0,0,0.07);
        text-align: center;
        margin-bottom: 1.5rem;
        border: 1px solid #e5e7eb;
    }
    .score-label {
        color: #6b7280;
        font-size: 0.9rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }
    .score-value {
        font-size: 3.2rem;
        font-weight: 700;
        color: #1a1a2e;
        letter-spacing: -1px;
        line-height: 1.1;
    }

    .role-box {
        background: #1a1a2e;
        color: #f8f7f4;
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        margin: 1rem 0;
    }
    .role-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #a5b4fc;
        margin-bottom: 6px;
    }
    .role-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #ffffff;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 6px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 22px;
        font-weight: 600;
    }

    .mode-badge {
        display: inline-block;
        background: #e0e7ff;
        color: #3730a3;
        border-radius: 8px;
        padding: 2px 10px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 AI Resume Screener")
    st.markdown(
        "An intelligent tool that classifies resumes into job categories, "
        "scores matches against job descriptions, and identifies skill gaps."
    )
    st.divider()

    mode_label = "API Mode" if USE_API else "Standalone"
    st.markdown(f"**Mode:** <span class='mode-badge'>{mode_label}</span>", unsafe_allow_html=True)
    st.caption("Set USE_API=true env var to switch to Flask API mode.")

    st.divider()
    st.markdown("### 🔗 Links")
    # ⚠️ Replace these with your actual links before deploying
    st.markdown("- [GitHub](https://github.com/YOUR_USERNAME/ai-resume-screener)")
    st.markdown("- [LinkedIn](https://linkedin.com/in/YOUR_LINKEDIN)")
    st.divider()
    st.markdown(
        """
        **Built with:**
        - 🧠 scikit-learn + Logistic Regression
        - 🤗 sentence-transformers
        - 🌐 Flask (optional)
        - 🎈 Streamlit
        """
    )

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="main-header">
        <h1>🎯 AI Resume Screener</h1>
        <p>Upload a <strong>PDF resume</strong> or paste text to classify your job domain
        or match against a job description</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.divider()


# ─── Helper: get text from uploaded PDF or pasted text ───────────────────────

def get_resume_text(pdf_file, text_input: str) -> str | None:
    """Return resume text from PDF upload or text area, whichever is provided."""
    if pdf_file is not None:
        from utils.parser import extract_text
        text = extract_text(pdf_file.read())
        if not text.strip():
            st.error("⚠️ Could not extract text from PDF. Is it a scanned image?")
            return None
        return text
    if text_input and text_input.strip():
        return text_input.strip()
    return None


# ─── Helper: render keyword badges ───────────────────────────────────────────

def render_keyword_badges(keywords: list, style: str = "green") -> None:
    if not keywords:
        st.markdown('<span class="badge-neutral">None found</span>', unsafe_allow_html=True)
        return
    badge_html = "".join(
        f'<span class="badge-{style}">{kw}</span>' for kw in keywords
    )
    st.markdown(badge_html, unsafe_allow_html=True)


# ─── Helper: score colour ─────────────────────────────────────────────────────

def score_color(score: float) -> str:
    if score >= 80:
        return "#16a34a"
    if score >= 60:
        return "#d97706"
    return "#dc2626"


# ─── API helpers (used only when USE_API=True) ────────────────────────────────

def api_predict(pdf_bytes: bytes, filename: str) -> dict:
    import requests
    resp = requests.post(
        f"{API_BASE_URL}/predict",
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def api_match(pdf_bytes: bytes, filename: str, job_description: str) -> dict:
    import requests
    resp = requests.post(
        f"{API_BASE_URL}/match",
        data={"job_description": job_description},
        files={"file": (filename, pdf_bytes, "application/pdf")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def api_batch(zip_file: bytes, job_description: str) -> dict:
    import requests
    resp = requests.post(
        f"{API_BASE_URL}/batch",
        data={"job_description": job_description},
        files={"zip_file": ("resumes.zip", zip_file, "application/zip")},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


# ─── Standalone helpers (used when USE_API=False) ─────────────────────────────

def standalone_predict(resume_text: str) -> dict:
    from utils.screener import predict_role
    return predict_role(resume_text)


def standalone_match(resume_text: str, job_description: str) -> dict:
    from utils.screener import match_score
    return match_score(resume_text, job_description)


# ─── API health check (only relevant in API mode) ────────────────────────────

if USE_API:
    import requests as _req
    try:
        resp = _req.get(f"{API_BASE_URL}/health", timeout=3)
        data = resp.json()
        api_ok = resp.status_code == 200 and data.get("model") == "loaded"
    except Exception:
        api_ok = False

    if not api_ok:
        st.warning(
            "⚠️ Flask API is not running or models are not loaded.\n\n"
            "Start the API first:\n```\npython app/app.py\n```\n\n"
            "Then train the models:\n```\npython notebooks/model_training.py\n```"
        )
else:
    api_ok = True  # Standalone mode is always "ok"


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Analyze Resume", "🎯 Match with Job", "📦 Batch Screening"])


# ── Tab 1: Analyze Resume ─────────────────────────────────────────────────────
with tab1:
    st.subheader("Step 1 — Upload your resume")

    col_upload, col_or = st.columns([3, 1])
    with col_upload:
        pdf_file_1 = st.file_uploader(
            "Upload PDF Resume",
            type=["pdf"],
            key="pdf_predict",
            help="Only PDF files are accepted.",
        )
    with col_or:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**— or —**")

    resume_text_1 = st.text_area(
        "Paste resume text instead",
        height=PREDICT_TEXTAREA_HEIGHT,
        placeholder="Paste your resume text here if you don't have a PDF...",
        key="text_predict",
    )

    if pdf_file_1 is not None:
        st.success(f"✅ Uploaded: **{pdf_file_1.name}** ({pdf_file_1.size / 1024:.1f} KB)")

    predict_btn = st.button("🚀 Predict My Role", key="btn_predict", use_container_width=True)

    if predict_btn:
        if not api_ok:
            st.error("Flask API is not available. Please start it and try again.")
        else:
            resume_text = get_resume_text(pdf_file_1, resume_text_1)
            if not resume_text:
                st.error("Please upload a PDF or paste your resume text.")
            else:
                with st.spinner("Analyzing resume..."):
                    try:
                        if USE_API:
                            result = api_predict(pdf_file_1.read(), pdf_file_1.name)
                        else:
                            result = standalone_predict(resume_text)

                        role       = result.get("predicted_role", "Unknown")
                        confidence = result.get("confidence", "N/A")
                        top_3      = result.get("top_3", [])

                        # Role display
                        st.markdown(
                            f"""
                            <div class="role-box">
                                <div class="role-label">Predicted Job Role</div>
                                <div class="role-value">{role}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # Confidence meter
                        conf_value = float(confidence.replace("%", "")) / 100
                        st.metric(label="Model Confidence", value=confidence)
                        st.progress(conf_value)

                        # Warning if low confidence
                        if result.get("warning"):
                            st.warning(f"⚠️ {result['warning']}")

                        # Top 3 predictions
                        if top_3:
                            st.markdown("#### 📊 Top 3 Predictions")
                            for i, pred in enumerate(top_3):
                                col1, col2 = st.columns([3, 1])
                                with col1:
                                    v = float(pred["confidence"].replace("%", "")) / 100
                                    st.progress(v, text=pred["role"])
                                with col2:
                                    st.markdown(f"**{pred['confidence']}**")

                    except Exception as e:
                        st.error(f"Error: {e}")


# ── Tab 2: Match with Job Description ─────────────────────────────────────────
with tab2:
    st.subheader("Step 1 — Upload your resume")

    pdf_file_2 = st.file_uploader(
        "Upload PDF Resume",
        type=["pdf"],
        key="pdf_match",
        help="Only PDF files are accepted.",
    )
    resume_text_2 = st.text_area(
        "Or paste resume text",
        height=MATCH_TEXTAREA_HEIGHT,
        placeholder="Paste your resume text here...",
        key="text_match",
    )

    if pdf_file_2 is not None:
        st.success(f"✅ Uploaded: **{pdf_file_2.name}** ({pdf_file_2.size / 1024:.1f} KB)")

    st.subheader("Step 2 — Paste the job description")
    job_desc = st.text_area(
        "Job Description",
        height=JOB_DESCRIPTION_HEIGHT,
        placeholder="Paste the full job description here...",
        key="jd_text",
    )

    match_btn = st.button("📊 Check My Match", key="btn_match", use_container_width=True)

    if match_btn:
        if not api_ok:
            st.error("Flask API is not available. Please start it and try again.")
        elif not job_desc.strip():
            st.error("Please paste a job description.")
        else:
            resume_text = get_resume_text(pdf_file_2, resume_text_2)
            if not resume_text:
                st.error("Please upload a PDF or paste your resume text.")
            else:
                with st.spinner("Calculating match score..."):
                    try:
                        if USE_API:
                            result = api_match(pdf_file_2.read(), pdf_file_2.name, job_desc)
                        else:
                            result = standalone_match(resume_text, job_desc)

                        score_str         = result.get("score", "0%")
                        matching_keywords = result.get("matching_keywords", [])
                        missing_keywords  = result.get("missing_keywords", [])
                        recommendation    = result.get("recommendation", "")
                        score_value       = float(score_str.replace("%", ""))
                        color             = score_color(score_value)

                        # Score display
                        st.markdown(
                            f"""
                            <div class="score-box">
                                <div class="score-label">Match Score</div>
                                <div class="score-value" style="color:{color};">{score_str}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.progress(min(score_value / 100, 1.0))

                        # Recommendation
                        if score_value >= 80:
                            st.success(f"🟢 {recommendation}")
                        elif score_value >= 60:
                            st.warning(f"🟡 {recommendation}")
                        else:
                            st.error(f"🔴 {recommendation}")

                        # Keyword analysis
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"#### ✅ Matching Keywords ({len(matching_keywords)})")
                            render_keyword_badges(matching_keywords, style="green")
                        with col2:
                            st.markdown(f"#### ❌ Missing Keywords ({len(missing_keywords)})")
                            render_keyword_badges(missing_keywords, style="red")

                        # Tip
                        if missing_keywords:
                            st.info(
                                f"💡 **Tip:** Add these keywords to strengthen your application: "
                                + ", ".join(f"**{kw}**" for kw in missing_keywords[:5])
                                + ("..." if len(missing_keywords) > 5 else ".")
                            )

                    except Exception as e:
                        st.error(f"Error: {e}")


# ── Tab 3: Batch Screening ────────────────────────────────────────────────────
with tab3:
    st.subheader("Step 1 — Upload a ZIP file of resumes")
    st.markdown("Upload a ZIP file containing multiple PDF resumes to screen against a job description.")

    zip_file = st.file_uploader(
        "Upload ZIP of Resumes",
        type=["zip"],
        key="zip_batch",
        help="ZIP file containing PDF resumes only.",
    )

    if zip_file is not None:
        st.success(f"✅ Uploaded: **{zip_file.name}** ({zip_file.size / 1024:.1f} KB)")

    st.subheader("Step 2 — Paste the job description")
    batch_job_desc = st.text_area(
        "Job Description",
        height=BATCH_JOB_DESCRIPTION_HEIGHT,
        placeholder="Paste the full job description here...",
        key="batch_jd_text",
    )

    batch_btn = st.button("📊 Screen All Resumes", key="btn_batch", use_container_width=True)

    if batch_btn:
        if zip_file is None:
            st.error("Please upload a ZIP file of resumes first.")
        elif not batch_job_desc.strip():
            st.error("Please paste a job description.")
        elif not api_ok:
            st.error("Flask API is not available. Please start it and try again.")
        else:
            if not USE_API:
                # Standalone batch mode — process ZIPs directly
                import zipfile as _zipfile
                from utils.parser import extract_text
                from utils.screener import match_score as _match_score, predict_role as _predict_role

                results = []
                with st.spinner("Processing resumes..."):
                    try:
                        with _zipfile.ZipFile(io.BytesIO(zip_file.read())) as zf:
                            pdf_names = [n for n in zf.namelist() if n.lower().endswith(".pdf")]
                            progress  = st.progress(0)
                            for i, name in enumerate(pdf_names):
                                try:
                                    file_bytes = zf.read(name)
                                    text       = extract_text(file_bytes)
                                    if not text.strip():
                                        raise ValueError("No text extracted")
                                    pred  = _predict_role(text)
                                    match = _match_score(text, batch_job_desc)
                                    results.append({
                                        "filename":       name,
                                        "predicted_role": pred.get("predicted_role", "Unknown"),
                                        "match_score":    float(match["score"].replace("%", "")),
                                        "status":         "Success",
                                        "error":          None,
                                    })
                                except Exception as e:
                                    results.append({
                                        "filename":       name,
                                        "predicted_role": None,
                                        "match_score":    None,
                                        "status":         "Failed",
                                        "error":          str(e),
                                    })
                                progress.progress((i + 1) / len(pdf_names))
                    except _zipfile.BadZipFile:
                        st.error("Invalid ZIP file.")
                        results = []

                sorted_results = sorted(
                    results,
                    key=lambda r: r.get("match_score") or -1,
                    reverse=True,
                )
            else:
                with st.spinner("Processing batch of resumes..."):
                    try:
                        data           = api_batch(zip_file.read(), batch_job_desc)
                        sorted_results = data.get("sorted_by_score", [])
                    except Exception as e:
                        st.error(f"API error: {e}")
                        sorted_results = []

            if sorted_results:
                st.success(f"✅ Processed **{len(sorted_results)}** resumes")

                display_data = [
                    {
                        "Rank":           i + 1,
                        "Filename":       r.get("filename", "Unknown"),
                        "Predicted Role": r.get("predicted_role") or "N/A",
                        "Match Score":    f"{r['match_score']:.1f}%" if r.get("match_score") is not None else "N/A",
                        "Status":         r.get("status", "Unknown"),
                    }
                    for i, r in enumerate(sorted_results)
                ]

                df = pd.DataFrame(display_data)
                st.markdown("### 📊 Ranked Results")
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Rank":           st.column_config.NumberColumn("Rank", width="small"),
                        "Filename":       st.column_config.TextColumn("Resume", width="large"),
                        "Predicted Role": st.column_config.TextColumn("Role", width="medium"),
                        "Match Score":    st.column_config.TextColumn("Score", width="small"),
                        "Status":         st.column_config.TextColumn("Status", width="small"),
                    },
                )

                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name="batch_screening_results.csv",
                    mime="text/csv",
                    key="download_csv",
                )

                top = sorted_results[0]
                if top.get("match_score"):
                    st.info(
                        f"🏆 **Top Match:** {top.get('filename', 'Unknown')} "
                        f"with {top['match_score']:.1f}% match"
                    )
            elif sorted_results is not None:
                st.warning("No valid PDF resumes found in the ZIP file.")


# ─── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.caption("AI Resume Screener — Built with scikit-learn, sentence-transformers, Flask & Streamlit")

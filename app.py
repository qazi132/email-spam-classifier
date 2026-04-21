

import streamlit as st
import time
import math
from classifier import get_classifier

# Page config 
st.set_page_config(
    page_title="SpamShield — Email Classifier",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Custom CSS 
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    /* ── root ── */
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }
    .stApp {
        background: #0a0e1a;
        color: #e2e8f0;
    }

    /* ── header band ── */
    .header-band {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f2744 50%, #162032 100%);
        border: 1px solid #2d4a6e;
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }
    .header-band::before {
        content: "";
        position: absolute;
        top: -40px; right: -40px;
        width: 180px; height: 180px;
        background: radial-gradient(circle, rgba(56,189,248,0.12) 0%, transparent 70%);
        border-radius: 50%;
    }
    .header-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #f0f9ff;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        color: #7dd3fc;
        font-size: 0.95rem;
        margin-top: 0.3rem;
        font-weight: 400;
    }

    /* ── textarea ── */
    .stTextArea textarea {
        background: #111827 !important;
        border: 1.5px solid #2d4a6e !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.88rem !important;
        line-height: 1.6 !important;
        padding: 1rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 3px rgba(56,189,248,0.15) !important;
    }

    /* ── buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #0369a1, #0284c7) !important;
        color: #fff !important;
        border: none !important;
        border-radius: 10px !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        padding: 0.65rem 2rem !important;
        letter-spacing: 0.3px;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 15px rgba(3,105,161,0.4) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(3,105,161,0.5) !important;
    }
    .stButton > button:active {
        transform: translateY(0) !important;
    }

    /* ── result cards ── */
    .result-card {
        border-radius: 14px;
        padding: 1.5rem 2rem;
        margin: 1rem 0;
        border: 1.5px solid;
        position: relative;
        overflow: hidden;
    }
    .result-card.spam {
        background: linear-gradient(135deg, #1a0a0a, #200f0f);
        border-color: #dc2626;
    }
    .result-card.ham {
        background: linear-gradient(135deg, #071a10, #0a2015);
        border-color: #16a34a;
    }
    .result-label {
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .result-label.spam { color: #ef4444; }
    .result-label.ham  { color: #22c55e; }
    .result-sub {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }

    /* ── probability bar ── */
    .prob-bar-container {
        background: #1e293b;
        border-radius: 8px;
        height: 10px;
        margin: 0.4rem 0 0.2rem;
        overflow: hidden;
    }
    .prob-bar-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 0.8s ease;
    }
    .prob-bar-fill.spam { background: linear-gradient(90deg, #dc2626, #ef4444); }
    .prob-bar-fill.ham  { background: linear-gradient(90deg, #16a34a, #22c55e); }

    /* ── risk badge ── */
    .risk-badge {
        display: inline-block;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-left: 0.5rem;
    }
    .risk-LOW    { background: #052e16; color: #4ade80; border: 1px solid #166534; }
    .risk-MEDIUM { background: #431407; color: #fb923c; border: 1px solid #9a3412; }
    .risk-HIGH   { background: #450a0a; color: #f87171; border: 1px solid #991b1b; }

    /* ── signal chips ── */
    .signal-chip {
        display: inline-block;
        background: #1e2d40;
        border: 1px solid #2d4a6e;
        color: #93c5fd;
        border-radius: 6px;
        padding: 0.15rem 0.55rem;
        font-size: 0.78rem;
        font-family: 'JetBrains Mono', monospace;
        margin: 0.2rem 0.15rem;
    }

    /* ── stat card ── */
    .stat-card {
        background: #111827;
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        text-align: center;
    }
    .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }

    /* ── divider ── */
    hr { border-color: #1e293b !important; margin: 1.5rem 0 !important; }

    /* ── sidebar ── */
    [data-testid="stSidebar"] {
        background: #0d1829 !important;
    }

    /* ── model-not-loaded warning ── */
    .warn-box {
        background: #1c1208;
        border: 1.5px solid #d97706;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        color: #fcd34d;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load model 
clf = get_classifier()
model_ready = clf.load()

# Header
st.markdown(
    """
    <div class="header-band">
        <p class="header-title">🛡️ SpamShield</p>
        <p class="header-subtitle">
            email spam classifier &nbsp;·&nbsp;
            Naïve Bayes + Logistic Regression ensemble &nbsp;·&nbsp;
            TF-IDF features
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Model-not-ready warning 
if not model_ready:
    st.markdown(
        """
        <div class="warn-box">
            ⚠️ &nbsp;<strong>Model not found.</strong>&nbsp;
            Please run <code>python train_model.py</code> first to generate
            <code>spam_model.pkl</code> and <code>label_encoder.pkl</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

# Input  
st.markdown("#### 📨 &nbsp;Paste your email below")
email_text = st.text_area(
    label="Email content",
    placeholder=(
        "Paste the full email text here — subject, body, or both.\n\n"
        "Example: 'Congratulations! You've won a $1,000 gift card. Click here NOW!'"
    ),
    height=220,
    label_visibility="collapsed",
)

col_btn, col_clear = st.columns([1, 6])
with col_btn:
    classify_btn = st.button("🔍 Classify", use_container_width=True)
with col_clear:
    clear_btn = st.button("✕ Clear", use_container_width=False)

if clear_btn:
    st.rerun()

# Prediction
if classify_btn:
    if not email_text.strip():
        st.warning("Please paste some email text before classifying.")
    else:
        with st.spinner("Analysing email…"):
            time.sleep(0.4)   # small UX pause
            result = clf.predict(email_text)

        if result is None:
            st.error("Classification failed. Please try again.")
        else:
            card_cls = result.label  # "spam" or "ham"
            emoji    = "🚨" if result.label == "spam" else "✅"
            verdict  = "SPAM" if result.label == "spam" else "SAFE (Not Spam)"

            # main result card 
            st.markdown(
                f"""
                <div class="result-card {card_cls}">
                    <p class="result-label {card_cls}">{emoji} &nbsp;{verdict}
                        <span class="risk-badge risk-{result.risk_level}">
                            {result.risk_level} RISK
                        </span>
                    </p>
                    <p class="result-sub">
                        Model confidence: <strong>{result.confidence*100:.1f}%</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # probability meters 
            st.markdown("#### 📊 &nbsp;Probability Breakdown")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f"""
                    <div class="stat-card">
                        <div class="stat-value" style="color:#ef4444">
                            {result.spam_prob*100:.1f}%
                        </div>
                        <div class="stat-label">Spam probability</div>
                        <div class="prob-bar-container">
                            <div class="prob-bar-fill spam"
                                 style="width:{result.spam_prob*100:.1f}%"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""
                    <div class="stat-card">
                        <div class="stat-value" style="color:#22c55e">
                            {result.ham_prob*100:.1f}%
                        </div>
                        <div class="stat-label">Ham probability</div>
                        <div class="prob-bar-container">
                            <div class="prob-bar-fill ham"
                                 style="width:{result.ham_prob*100:.1f}%"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # spam signals
            if result.signals:
                st.markdown("#### 🔎 &nbsp;Spam Signals Detected")
                chips = "".join(
                    f'<span class="signal-chip">{s}</span>' for s in result.signals
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.markdown(
                    "#### ✔️ &nbsp;No common spam signals detected",
                )

            # risk explanation 
            st.markdown("<hr>", unsafe_allow_html=True)
            risk_text = {
                "LOW":    "This email shows very few spam characteristics. It is likely legitimate.",
                "MEDIUM": "This email has some ambiguous characteristics. Review with caution.",
                "HIGH":   "This email strongly resembles spam. Do not click any links or provide personal information.",
            }
            st.info(f"**Risk Assessment:** {risk_text[result.risk_level]}")

# Sidebar: Model info
with st.sidebar:
    st.markdown("### ℹ️ About SpamShield")
    st.markdown(
        """
        **Model architecture**
        - TF-IDF vectorizer (unigrams + bigrams)
        - Soft-voting ensemble:
          - Multinomial Naïve Bayes
          - Logistic Regression

        **Risk thresholds**
        | Level | Spam probability |
        |-------|-----------------|
        | 🟢 LOW    | < 35% |
        | 🟡 MEDIUM | 35 – 65% |
        | 🔴 HIGH   | > 65% |

        ---
        **Files**
        - `train_model.py` — train & save model
        - `classifier.py`  — prediction module
        - `app.py`          — this Streamlit app

        ---
        *Run `python train_model.py` to retrain with new data.*
        """
    )

# Footer 
st.markdown(
    """
    <div style="text-align:center; margin-top:3rem; color:#334155; font-size:0.78rem;">
        SpamShield &nbsp;·&nbsp; Built with Streamlit &amp; scikit-learn
    </div>
    """,
    unsafe_allow_html=True,
)

import streamlit as st
import pickle
import re
import matplotlib.pyplot as plt
import numpy as np

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.verdict-spam {
    background: #3d0a0a; border: 1px solid #E24B4A;
    border-left: 4px solid #E24B4A; border-radius: 8px;
    padding: 16px 20px; margin: 12px 0;
}
.verdict-ham {
    background: #0a1f0a; border: 1px solid #639922;
    border-left: 4px solid #639922; border-radius: 8px;
    padding: 16px 20px; margin: 12px 0;
}
.verdict-title { font-family: 'Space Mono', monospace; font-size: 22px; font-weight: 700; margin: 0 0 6px; }
.verdict-sub   { color: #b0ab9f; font-size: 14px; margin: 0; }
.chip-spam { background:#5a1515; color:#F09595; border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }
.chip-ham  { background:#0f2e0a; color:#97C459; border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }
.stat-box  { background:#1a1a1a; border-radius:8px; padding:14px; text-align:center; }
.stat-num  { font-family:'Space Mono',monospace; font-size:28px; font-weight:700; }
.stat-lbl  { font-size:11px; color:#888; margin-top:2px; text-transform:uppercase; letter-spacing:.06em; }
.history-row { display:flex; align-items:center; gap:10px; background:#1a1a1a; border-radius:6px; padding:8px 12px; margin:4px 0; font-size:13px; }
.dot-spam { width:8px; height:8px; border-radius:50%; background:#E24B4A; flex-shrink:0; }
.dot-ham  { width:8px; height:8px; border-radius:50%; background:#639922; flex-shrink:0; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open("spam_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer, None
    except FileNotFoundError as e:
        return None, None, str(e)

model, vectorizer, load_error = load_model()

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("history", []),
    ("stats", {"total": 0, "spam": 0, "ham": 0}),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Classify function ─────────────────────────────────────────────────────────
def classify(text):
    vec  = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    return {
        "verdict":    "SPAM" if pred == 1 else "HAM",
        "confidence": round(prob[pred] * 100, 1),
        "spam_prob":  round(prob[1] * 100, 1),
        "ham_prob":   round(prob[0] * 100, 1),
    }

def get_top_signals(text, n=5):
    """Return the top words in the email that influenced the decision."""
    vec        = vectorizer.transform([text])
    feat_names = vectorizer.get_feature_names_out()
    log_probs  = model.feature_log_prob_
    spam_score = log_probs[1] - log_probs[0]

    # Only consider words actually in this email
    nonzero = vec.nonzero()[1]
    if len(nonzero) == 0:
        return [], []

    word_scores = [(feat_names[i], spam_score[i]) for i in nonzero]
    word_scores.sort(key=lambda x: x[1], reverse=True)

    spam_signals = [w for w, s in word_scores if s > 0][:n]
    ham_signals  = [w for w, s in word_scores if s < 0][:n]
    return spam_signals, ham_signals

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ Spam Detector")
    st.caption("Naive Bayes · Your own model · No API")
    st.divider()

    if load_error:
        st.error(f"Model not found!\n\nMake sure `spam_model.pkl` and `vectorizer.pkl` are in the same folder as `app.py`.")
    else:
        st.success("Model loaded ✅")

    st.divider()
    st.markdown("**Session Stats**")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="stat-box"><div class="stat-num">{st.session_state.stats["total"]}</div><div class="stat-lbl">Total</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#E24B4A">{st.session_state.stats["spam"]}</div><div class="stat-lbl">Spam</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#639922">{st.session_state.stats["ham"]}</div><div class="stat-lbl">Legit</div></div>', unsafe_allow_html=True)

    if st.session_state.history:
        st.divider()
        st.markdown("**History**")
        for item in st.session_state.history[-6:][::-1]:
            dot = "dot-spam" if item["verdict"] == "SPAM" else "dot-ham"
            st.markdown(
                f'<div class="history-row"><div class="{dot}"></div>'
                f'<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#aaa">{item["preview"]}</span>'
                f'<span style="font-size:11px;color:#666">{item["verdict"]}</span></div>',
                unsafe_allow_html=True
            )

# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# // spam_detector")
st.caption("100% your own Naive Bayes model · trained on SMS Spam Collection dataset")
st.divider()

if load_error:
    st.error("⚠️ Could not load model. See sidebar for instructions.")
    st.stop()

# Sample emails
SAMPLES = {
    "— pick a sample —": "",
    "🚨 Lottery spam":  "WINNER!! You have been selected to receive a $1,000 prize! Call now to claim! Urgent reply needed.",
    "🚨 Phishing":      "Your account has been SUSPENDED. Verify immediately: http://paypa1-secure.net or lose access permanently.",
    "🚨 Prize claim":   "Congratulations! You've won a FREE iPhone 15. Complete this survey to claim: http://win-iphone.xyz",
    "✅ Legit — work":  "Hi, just following up on yesterday's meeting. Can we schedule a call this week to go over the proposal?",
    "✅ Legit — friend": "Hey! Are you coming to Rahul's birthday dinner on Saturday? It's at 7pm at Spice Garden.",
}

sample = st.selectbox("Load a sample email", list(SAMPLES.keys()))
email_text = st.text_area(
    "Email / SMS text",
    value=SAMPLES[sample],
    height=180,
    placeholder="Paste any email or SMS text here and click Analyze…",
)

col_btn, col_clear = st.columns([3, 1])
with col_btn:
    analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear", use_container_width=True):
        st.rerun()

if analyze:
    if not email_text.strip():
        st.warning("Please enter some text first.")
    else:
        result = classify(email_text)
        is_spam = result["verdict"] == "SPAM"
        cls     = "spam" if is_spam else "ham"
        emoji   = "🚨" if is_spam else "✅"

        # Verdict card
        st.markdown(f"""
        <div class="verdict-{cls}">
          <p class="verdict-title" style="color:{'#F09595' if is_spam else '#97C459'}">{emoji} {result['verdict']} — {result['confidence']}% confidence</p>
          <p class="verdict-sub">Spam probability: {result['spam_prob']}% &nbsp;·&nbsp; Ham probability: {result['ham_prob']}%</p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar
        st.progress(result["spam_prob"] / 100)
        st.caption(f"← Ham &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; Spam →")

        # Signal words
        spam_sigs, ham_sigs = get_top_signals(email_text)
        if spam_sigs or ham_sigs:
            st.markdown("**Key words detected:**")
            chips = ""
            for w in spam_sigs:
                chips += f'<span class="chip-spam">⚠ {w}</span> '
            for w in ham_sigs:
                chips += f'<span class="chip-ham">✓ {w}</span> '
            st.markdown(chips, unsafe_allow_html=True)

        # Update stats & history
        st.session_state.stats["total"] += 1
        if is_spam:
            st.session_state.stats["spam"] += 1
        else:
            st.session_state.stats["ham"] += 1
        st.session_state.history.append({
            "verdict": result["verdict"],
            "preview": email_text[:55],
            "confidence": result["confidence"],
        })
        st.rerun()

import streamlit as st
import pickle
import os
import csv
import base64
from io import StringIO

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector AI",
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
.stApp { background-color: #0e0e0e; color: #f0ede6; }

.verdict-spam {
    background:#3d0a0a; border:1px solid #E24B4A;
    border-left:4px solid #E24B4A; border-radius:8px;
    padding:16px 20px; margin:12px 0;
}
.verdict-ham {
    background:#0a1f0a; border:1px solid #639922;
    border-left:4px solid #639922; border-radius:8px;
    padding:16px 20px; margin:12px 0;
}
.verdict-title { font-family:'Space Mono',monospace; font-size:22px; font-weight:700; margin:0 0 6px; }
.verdict-sub   { color:#b0ab9f; font-size:14px; margin:0; }
.chip-spam { background:#5a1515; color:#F09595; border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }
.chip-ham  { background:#0f2e0a; color:#97C459; border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }
.stat-box  { background:#1a1a1a; border-radius:8px; padding:14px; text-align:center; }
.stat-num  { font-family:'Space Mono',monospace; font-size:28px; font-weight:700; }
.stat-lbl  { font-size:11px; color:#888; margin-top:2px; text-transform:uppercase; letter-spacing:.06em; }
.step-box  { background:#111; border:1px solid #333; border-radius:8px; padding:14px 18px; margin:8px 0; font-size:13px; color:#ccc; line-height:1.7; }
.step-num  { font-family:'Space Mono',monospace; color:#E24B4A; font-weight:700; margin-right:8px; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        with open('spam_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer, None
    except FileNotFoundError as e:
        return None, None, str(e)

model, vectorizer, load_error = load_model()

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ('history', []),
    ('stats', {'total': 0, 'spam': 0, 'ham': 0}),
    ('gmail_results', []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helper functions ──────────────────────────────────────────────────────────
def classify(text):
    vec  = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    return {
        'verdict':    'SPAM' if pred == 1 else 'HAM',
        'confidence': round(prob[pred] * 100, 1),
        'spam_prob':  round(prob[1] * 100, 1),
        'ham_prob':   round(prob[0] * 100, 1),
    }

def get_signals(text, n=5):
    vec        = vectorizer.transform([text])
    feat_names = vectorizer.get_feature_names_out()
    log_probs  = model.feature_log_prob_
    spam_score = log_probs[1] - log_probs[0]
    nonzero    = vec.nonzero()[1]
    if len(nonzero) == 0:
        return [], []
    word_scores = [(feat_names[i], spam_score[i]) for i in nonzero]
    word_scores.sort(key=lambda x: x[1], reverse=True)
    return [w for w, s in word_scores if s > 0][:n], [w for w, s in word_scores if s < 0][:n]

def render_verdict(result, email_text=''):
    is_spam = result['verdict'] == 'SPAM'
    cls     = 'spam' if is_spam else 'ham'
    emoji   = '🚨' if is_spam else '✅'
    color   = '#F09595' if is_spam else '#97C459'
    st.markdown(f"""
    <div class="verdict-{cls}">
      <p class="verdict-title" style="color:{color}">{emoji} {result['verdict']} — {result['confidence']}% confidence</p>
      <p class="verdict-sub">Spam: {result['spam_prob']}% &nbsp;·&nbsp; Ham: {result['ham_prob']}%</p>
    </div>
    """, unsafe_allow_html=True)
    st.progress(result['spam_prob'] / 100)

    if email_text:
        spam_sigs, ham_sigs = get_signals(email_text)
        if spam_sigs or ham_sigs:
            chips = ''.join(f'<span class="chip-spam">⚠ {w}</span> ' for w in spam_sigs)
            chips += ''.join(f'<span class="chip-ham">✓ {w}</span> ' for w in ham_sigs)
            st.markdown(f'**Key words:** {chips}', unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ Spam Detector")
    if load_error:
        st.error("Model not found! Put spam_model.pkl + vectorizer.pkl in this folder.")
    else:
        st.success("Your model loaded ✅")
        try:
            algo = type(model).__name__
            st.caption(f"Algorithm: `{algo}`")
        except:
            pass

    st.divider()
    st.markdown("**Session Stats**")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f'<div class="stat-box"><div class="stat-num">{st.session_state.stats["total"]}</div><div class="stat-lbl">Total</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#E24B4A">{st.session_state.stats["spam"]}</div><div class="stat-lbl">Spam</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#639922">{st.session_state.stats["ham"]}</div><div class="stat-lbl">Legit</div></div>', unsafe_allow_html=True)

    if st.session_state.history:
        st.divider()
        st.markdown("**History**")
        for item in st.session_state.history[-5:][::-1]:
            dot   = "🔴" if item['verdict'] == 'SPAM' else "🟢"
            label = item['verdict']
            st.caption(f"{dot} {label} · {item['preview'][:35]}…")


# ── Main layout ───────────────────────────────────────────────────────────────
st.markdown("# // spam_detector")
st.caption("100% your own ML model · No external API · Built from scratch")
st.divider()

if load_error:
    st.error("⚠️ Model files not found. See sidebar.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["✏️  Paste Email", "📬  Gmail Inbox", "📊  Model Info"])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Paste & classify
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    SAMPLES = {
        "— pick a sample —": "",
        "🚨 Lottery spam":    "WINNER!! You have been selected to receive a $1,000 prize! Call now to claim! Reply urgently.",
        "🚨 Phishing":        "Your account has been SUSPENDED. Verify immediately: http://paypa1-secure.net or lose access.",
        "🚨 Prize claim":     "Congratulations! You've won a FREE iPhone. Complete this survey to claim: http://win-iphone.xyz",
        "✅ Legit — work":    "Hi, just following up on yesterday's meeting. Can we schedule a call this week to go over the proposal?",
        "✅ Legit — friend":  "Hey! Are you coming to Rahul's birthday dinner on Saturday? It's at 7pm at Spice Garden.",
        "✅ Legit — reminder":"Reminder: your dentist appointment is confirmed for Monday at 3:30 PM. Please arrive 10 mins early.",
    }
    sample = st.selectbox("Load a sample", list(SAMPLES.keys()))
    email_text = st.text_area(
        "Email / SMS text",
        value=SAMPLES[sample],
        height=180,
        placeholder="Paste any email or SMS text here…",
    )

    col1, col2 = st.columns([4, 1])
    with col1:
        analyze = st.button("🔍 Analyze", type="primary", use_container_width=True)
    with col2:
        if st.button("Clear", use_container_width=True):
            st.rerun()

    if analyze:
        if not email_text.strip():
            st.warning("Please enter some text first.")
        else:
            result = classify(email_text)
            render_verdict(result, email_text)

            st.session_state.stats['total'] += 1
            if result['verdict'] == 'SPAM':
                st.session_state.stats['spam'] += 1
            else:
                st.session_state.stats['ham'] += 1
            st.session_state.history.append({
                'verdict': result['verdict'],
                'preview': email_text[:55],
            })
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Gmail integration
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### 📬 Classify Your Real Gmail Inbox")
    st.info("Uses Gmail API (read-only). Your emails are never stored or sent anywhere.", icon="🔒")

    with st.expander("📋 How to set up Gmail API (one-time setup)", expanded=False):
        st.markdown("""
<div class="step-box">
  <span class="step-num">1.</span> Go to <a href="https://console.cloud.google.com/" target="_blank">console.cloud.google.com</a> → Create a new project
</div>
<div class="step-box">
  <span class="step-num">2.</span> APIs & Services → Library → Search <b>Gmail API</b> → Enable it
</div>
<div class="step-box">
  <span class="step-num">3.</span> APIs & Services → Credentials → Create Credentials → <b>OAuth 2.0 Client ID</b>
</div>
<div class="step-box">
  <span class="step-num">4.</span> Application type: <b>Desktop app</b> → Download the JSON file
</div>
<div class="step-box">
  <span class="step-num">5.</span> Rename it to <code>credentials.json</code> and place it in this project folder
</div>
<div class="step-box">
  <span class="step-num">6.</span> Run <code>python gmail_classifier.py</code> in your terminal → browser opens for login
</div>
<div class="step-box">
  <span class="step-num">7.</span> After login, <code>gmail_token.json</code> is saved → upload the CSV results here
</div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("##### Run the Gmail classifier from your terminal first:")
    st.code("python gmail_classifier.py", language="bash")
    st.caption("This generates `inbox_results.csv` — then upload it below to see results here.")

    st.divider()
    uploaded = st.file_uploader("Upload inbox_results.csv", type=['csv'])
    if uploaded:
        content = uploaded.read().decode('utf-8')
        reader  = csv.DictReader(StringIO(content))
        rows    = list(reader)

        if rows:
            spam_rows = [r for r in rows if r.get('verdict') == 'SPAM']
            ham_rows  = [r for r in rows if r.get('verdict') == 'HAM']

            col1, col2, col3 = st.columns(3)
            col1.metric("Total emails", len(rows))
            col2.metric("Spam caught 🚨", len(spam_rows), delta=f"{len(spam_rows)/len(rows)*100:.0f}%")
            col3.metric("Legit emails ✅", len(ham_rows))

            if spam_rows:
                st.markdown("#### 🚨 Spam Detected")
                for row in spam_rows:
                    with st.expander(f"🚨 {row.get('subject','')[:60]}  |  {row.get('confidence','')}% confidence"):
                        st.caption(f"From: {row.get('sender','')}")
                        st.progress(float(row.get('spam_prob', 0)) / 100)

            st.markdown("#### ✅ Legitimate Emails")
            for row in ham_rows:
                conf = row.get('confidence', '')
                st.markdown(f"• **{row.get('subject','')[:60]}** — {conf}% legit")
        else:
            st.warning("CSV appears empty. Make sure you ran gmail_classifier.py first.")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Model info
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Your Model Details")

    try:
        algo = type(model).__name__
        feat_names  = vectorizer.get_feature_names_out()
        vocab_size  = len(feat_names)

        col1, col2 = st.columns(2)
        col1.metric("Algorithm", algo)
        col2.metric("Vocabulary size", f"{vocab_size:,} words")

        # Top spam/ham words
        import numpy as np
        if algo == 'MultinomialNB':
            log_probs  = model.feature_log_prob_
            spam_score = log_probs[1] - log_probs[0]
        else:
            spam_score = model.coef_[0]

        top_spam_idx = spam_score.argsort()[-10:][::-1]
        top_ham_idx  = spam_score.argsort()[:10]

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**🚨 Top spam indicator words**")
            for i in top_spam_idx:
                st.markdown(f'<span class="chip-spam">{feat_names[i]}</span>', unsafe_allow_html=True)
        with col2:
            st.markdown("**✅ Top ham indicator words**")
            for i in top_ham_idx:
                st.markdown(f'<span class="chip-ham">{feat_names[i]}</span>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Could not read model details: {e}")

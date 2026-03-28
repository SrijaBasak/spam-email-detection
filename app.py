import streamlit as st
import anthropic
import json
import re
from datetime import datetime
from gmail_utils import get_gmail_emails, get_gmail_auth_url, exchange_code_for_token

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spam Detector AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Space Mono', monospace !important; }

.main { background: #0e0e0e; }
.stApp { background: #0e0e0e; color: #f0ede6; }

.verdict-spam {
    background: #3d0a0a;
    border: 1px solid #E24B4A;
    border-left: 4px solid #E24B4A;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 12px 0;
}
.verdict-ham {
    background: #0a1f0a;
    border: 1px solid #639922;
    border-left: 4px solid #639922;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 12px 0;
}
.verdict-title-spam { color: #F09595; font-family: 'Space Mono', monospace; font-size: 20px; font-weight: 700; margin: 0 0 6px; }
.verdict-title-ham  { color: #97C459;  font-family: 'Space Mono', monospace; font-size: 20px; font-weight: 700; margin: 0 0 6px; }
.verdict-reason { color: #b0ab9f; font-size: 14px; margin: 0; }

.signal-spam { background:#5a1515; color:#F09595; border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }
.signal-ham  { background:#0f2e0a; color:#97C459;  border-radius:4px; padding:3px 10px; font-size:12px; margin:2px; display:inline-block; }

.history-row {
    display:flex; align-items:center; gap:10px;
    background:#1a1a1a; border-radius:6px;
    padding:8px 12px; margin:4px 0; font-size:13px;
}
.dot-spam { width:8px; height:8px; border-radius:50%; background:#E24B4A; flex-shrink:0; }
.dot-ham  { width:8px; height:8px; border-radius:50%; background:#639922; flex-shrink:0; }

.stat-box { background:#1a1a1a; border-radius:8px; padding:14px; text-align:center; }
.stat-num  { font-family:'Space Mono',monospace; font-size:28px; font-weight:700; }
.stat-lbl  { font-size:11px; color:#888; margin-top:2px; text-transform:uppercase; letter-spacing:.06em; }
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
for key, default in [
    ("history", []),
    ("stats", {"total": 0, "spam": 0, "ham": 0}),
    ("gmail_token", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ───────────────────────────────────────────────────────────────────
def classify_email(text: str, api_key: str) -> dict:
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=600,
        messages=[{
            "role": "user",
            "content": f"""You are an expert spam email classifier.
Analyze the email below and respond ONLY with a JSON object — no markdown, no extra text.

Email:
\"\"\"
{text}
\"\"\"

JSON format:
{{
  "verdict": "SPAM" or "HAM",
  "confidence": integer 0-100,
  "reason": "one sentence explanation",
  "signals": ["signal1", "signal2", "signal3"]
}}"""
        }]
    )
    raw = message.content[0].text.strip()
    raw = re.sub(r"```json|```", "", raw).strip()
    return json.loads(raw)


def render_result(result: dict):
    is_spam = result["verdict"] == "SPAM"
    cls  = "spam" if is_spam else "ham"
    conf = result["confidence"]

    signals_html = "".join(
        f'<span class="signal-{cls}">{s}</span>' for s in result.get("signals", [])
    )
    st.markdown(f"""
    <div class="verdict-{cls}">
      <p class="verdict-title-{cls}">{"🚨 SPAM" if is_spam else "✅ LEGITIMATE"} — {conf}% confidence</p>
      <p class="verdict-reason">{result['reason']}</p>
      <div style="margin-top:10px">{signals_html}</div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛡️ Spam Detector AI")
    st.caption("Powered by Claude · Built for your CV")
    st.divider()

    api_key = st.text_input("Anthropic API Key", type="password",
                             help="Get yours free at console.anthropic.com")

    st.divider()
    st.markdown("**Stats**")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f'<div class="stat-box"><div class="stat-num">{st.session_state.stats["total"]}</div><div class="stat-lbl">Total</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#E24B4A">{st.session_state.stats["spam"]}</div><div class="stat-lbl">Spam</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="stat-box"><div class="stat-num" style="color:#639922">{st.session_state.stats["ham"]}</div><div class="stat-lbl">Legit</div></div>', unsafe_allow_html=True)

    if st.session_state.history:
        st.divider()
        st.markdown("**Recent**")
        for item in st.session_state.history[-5:][::-1]:
            dot  = "dot-spam" if item["verdict"] == "SPAM" else "dot-ham"
            lbl  = item["verdict"]
            prev = item["preview"]
            st.markdown(f'<div class="history-row"><div class="{dot}"></div><span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#aaa">{prev}</span><span style="font-size:11px;color:#666">{lbl}</span></div>', unsafe_allow_html=True)


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("# // spam_detector")
st.caption("Paste an email or connect Gmail to classify emails with AI")
st.divider()

tab1, tab2 = st.tabs(["✏️  Paste Email", "📬  Gmail Inbox"])

# ── Tab 1 : Paste ─────────────────────────────────────────────────────────────
with tab1:
    SAMPLES = {
        "— choose a sample —": "",
        "🚨 Lottery spam": """Subject: URGENT: You've won $1,000,000!!

CONGRATULATIONS!! Your email has been SELECTED as our GRAND PRIZE WINNER.
You have won ONE MILLION DOLLARS ($1,000,000.00 USD)!!!

Click here to claim: http://claim-prize-now.xyz
Send a processing fee of $50 to release your funds. Act NOW!!!

Mr. James Williams, Prize Distribution Officer""",
        "🚨 Phishing": """From: support@paypa1-secure.net
Subject: Your account SUSPENDED - Verify now!

We detected suspicious activity. Click below within 12 hours or your account is deleted:
>> http://paypa1-verify.net/secure
Required: SSN, credit card number, CVV.""",
        "✅ Legit email": """Hi Sarah,
Following up on last Thursday's meeting. I've attached the project proposal — let me know if you have questions or want a call.
Team lunch is confirmed Friday 1pm at Spice Garden.
Best, Mark""",
    }

    sample_choice = st.selectbox("Load a sample", list(SAMPLES.keys()))
    email_text = st.text_area(
        "Email content",
        value=SAMPLES[sample_choice],
        height=220,
        placeholder="Paste email text here…",
    )

    if st.button("🔍 Analyze Email", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Anthropic API key in the sidebar.")
        elif not email_text.strip():
            st.warning("Please paste some email content first.")
        else:
            with st.spinner("Analyzing…"):
                try:
                    result = classify_email(email_text, api_key)
                    render_result(result)

                    st.session_state.stats["total"] += 1
                    if result["verdict"] == "SPAM":
                        st.session_state.stats["spam"] += 1
                    else:
                        st.session_state.stats["ham"] += 1

                    st.session_state.history.append({
                        "verdict": result["verdict"],
                        "preview": email_text[:60],
                        "confidence": result["confidence"],
                        "time": datetime.now().strftime("%H:%M"),
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")

# ── Tab 2 : Gmail ─────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### Connect your Gmail inbox")
    st.info("This uses the official Gmail API (read-only). We only access YOUR inbox and never store emails.", icon="🔒")

    if not st.session_state.gmail_token:
        client_id     = st.text_input("Google Client ID",     help="From Google Cloud Console → APIs & Services → Credentials")
        client_secret = st.text_input("Google Client Secret", type="password")

        if st.button("Connect Gmail", type="primary"):
            if client_id and client_secret:
                auth_url = get_gmail_auth_url(client_id, client_secret)
                st.markdown(f"**[Click here to authorise Gmail access]({auth_url})**")
                st.caption("After approving, paste the `code` from the redirect URL below.")
                code = st.text_input("Paste the authorisation code here")
                if code:
                    token = exchange_code_for_token(client_id, client_secret, code)
                    if token:
                        st.session_state.gmail_token = token
                        st.success("Gmail connected!")
                        st.rerun()
                    else:
                        st.error("Failed to exchange code. Please try again.")
            else:
                st.warning("Enter both Client ID and Client Secret first.")

        with st.expander("How to get Google credentials (step-by-step)"):
            st.markdown("""
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or select existing)
3. Go to **APIs & Services → Library** → search **Gmail API** → Enable it
4. Go to **APIs & Services → Credentials** → **Create Credentials → OAuth 2.0 Client ID**
5. Application type: **Web application**
6. Authorised redirect URI: `http://localhost:8080`
7. Copy the **Client ID** and **Client Secret** into the fields above
8. Go to **OAuth consent screen** → add your Gmail as a test user
""")
    else:
        if not api_key:
            st.warning("Enter your Anthropic API key in the sidebar to classify emails.")
        else:
            n = st.slider("Number of emails to fetch", 5, 30, 10)
            if st.button("📥 Fetch & Classify Inbox", type="primary"):
                with st.spinner("Fetching emails from Gmail…"):
                    emails = get_gmail_emails(st.session_state.gmail_token, max_results=n)

                if not emails:
                    st.warning("No emails found or token expired. Please reconnect.")
                else:
                    st.success(f"Fetched {len(emails)} emails. Classifying…")
                    progress = st.progress(0)
                    results_container = st.container()

                    for i, email in enumerate(emails):
                        body = f"Subject: {email['subject']}\nFrom: {email['sender']}\n\n{email['snippet']}"
                        with st.spinner(f"Classifying {i+1}/{len(emails)}…"):
                            result = classify_email(body, api_key)

                        is_spam = result["verdict"] == "SPAM"
                        with results_container:
                            with st.expander(
                                f"{'🚨' if is_spam else '✅'} {email['subject'][:60]}  |  {result['confidence']}% {result['verdict']}",
                                expanded=is_spam,
                            ):
                                st.caption(f"From: {email['sender']}  ·  {email['date']}")
                                render_result(result)

                        st.session_state.stats["total"] += 1
                        if is_spam:
                            st.session_state.stats["spam"] += 1
                        else:
                            st.session_state.stats["ham"] += 1

                        progress.progress((i + 1) / len(emails))
                    st.rerun()

        if st.button("Disconnect Gmail"):
            st.session_state.gmail_token = None
            st.rerun()

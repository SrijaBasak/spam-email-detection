# 🛡️ Spam Detector AI

An AI-powered email spam classifier built with **Python**, **Streamlit**, and **Claude AI (Anthropic)**. Classifies emails as SPAM or LEGITIMATE with a confidence score, explanation, and key signal detection. Optionally connects to your real **Gmail inbox** via the Gmail API.

---

## ✨ Features

- **AI Classification** — uses Claude (Anthropic) to deeply understand email content and intent
- **Confidence Score** — shows how certain the model is (0–100%)
- **Signal Detection** — highlights key spam indicators (e.g. "urgent language", "suspicious link")
- **Gmail Integration** — fetch and classify real emails from your inbox (read-only OAuth)
- **Session Stats** — tracks total analyzed, spam caught, and legit emails
- **History Panel** — sidebar shows your last 5 classifications
- **Sample Emails** — try it instantly with built-in spam and legit examples

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/spam-detector-ai.git
cd spam-detector-ai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Add your API key
- Get a free Anthropic API key at [console.anthropic.com](https://console.anthropic.com)
- Paste it in the sidebar when the app opens

---

## 📬 Gmail Integration (Optional)

To connect your real Gmail inbox:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project → enable the **Gmail API**
3. Create **OAuth 2.0 credentials** (Web application, redirect URI: `http://localhost:8080`)
4. Paste your **Client ID** and **Client Secret** in the Gmail tab
5. Authorise access and paste the code back into the app

> The app only requests **read-only** access and never stores your emails.

---

## 🗂️ Project Structure

```
spam-detector-ai/
├── app.py            # Main Streamlit application
├── gmail_utils.py    # Gmail OAuth + email fetching utilities
├── requirements.txt  # Python dependencies
└── README.md
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Frontend / UI | Streamlit |
| AI Classifier | Claude API (Anthropic) |
| Email Access | Gmail API (Google OAuth 2.0) |
| Language | Python 3.10+ |
| Deployment | Streamlit Cloud (free) |

---

## ☁️ Deploy to Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**
3. Select your repo and set `app.py` as the main file
4. Deploy — you'll get a public URL like `https://your-app.streamlit.app`

> For Streamlit Cloud deployment, add your `ANTHROPIC_API_KEY` in the **Secrets** section (Settings → Secrets).

---

## 📸 Screenshots

> *(Add screenshots here after running the app)*

---

## 👤 Author

Built by **[Your Name]** — Pre-final year CS student  
[LinkedIn](https://linkedin.com/in/yourprofile) · [GitHub](https://github.com/yourusername)

---

## 📄 License

MIT License — free to use, modify, and share.

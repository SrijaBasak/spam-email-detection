# 🚀 Complete Deployment Guide — Steps 3 to 5

---

## Step 3 — Logistic Regression vs Naive Bayes

### What to do
Open `step3_model_comparison.ipynb` in Jupyter and run every cell top to bottom.

### What you'll get
- Side-by-side accuracy comparison of both models
- ROC curve chart saved as `model_comparison.png`
- Cross-validation scores (more reliable than a single split)
- Best model saved as `spam_model.pkl` (overwrites the old one)

### Key code explained

```python
# Naive Bayes — already know this one
nb_model = MultinomialNB(alpha=1.0)
nb_model.fit(X_train_tfidf, y_train)

# Logistic Regression — new model, same interface!
lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
lr_model.fit(X_train_tfidf, y_train)
#   max_iter=1000  →  give it enough iterations to converge
#   C=1.0          →  regularization strength (higher = less regularization)
#   random_state   →  reproducible results

# Compare on test set
nb_acc = accuracy_score(y_test, nb_model.predict(X_test_tfidf))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test_tfidf))
print(f"NB: {nb_acc*100:.2f}%  |  LR: {lr_acc*100:.2f}%")
```

### Expected results (on full Kaggle dataset)
| Model | Accuracy | F1 Score |
|---|---|---|
| Naive Bayes | ~97% | ~94% |
| Logistic Regression | ~98–99% | ~97% |

### CV tip
On your CV write: *"Trained and compared Naive Bayes and Logistic Regression classifiers,
selecting the best model based on 5-fold cross-validated F1 score"*

---

## Step 4 — Gmail API Integration

### One-time setup (do this once)

**1. Get Google credentials**
```
1. Go to https://console.cloud.google.com/
2. Create a new project (name it anything)
3. Left menu → APIs & Services → Library
4. Search "Gmail API" → click it → Enable
5. Left menu → APIs & Services → Credentials
6. Click "Create Credentials" → "OAuth 2.0 Client ID"
7. Application type → select "Desktop app" → name it anything → Create
8. Click the download button (↓) → save the JSON file
9. Rename it to: credentials.json
10. Put credentials.json in your project folder (same folder as app.py)
```

**2. Add yourself as a test user**
```
Left menu → OAuth consent screen → Test users → Add Users
→ add your own Gmail address
```

### Run the Gmail classifier
```bash
# Install Gmail dependencies
pip install google-auth google-auth-oauthlib google-api-python-client

# Run the script
python gmail_classifier.py
```

**What happens:**
1. Browser opens automatically → log in with your Gmail
2. Grant read-only access → browser shows a success message
3. `gmail_token.json` is saved (reused next time, no browser needed)
4. Script fetches your emails and classifies each one
5. Results printed to terminal + saved as `inbox_results.csv`

### How the classification works
```python
# gmail_classifier.py does this for each email:

# 1. Fetch email from Gmail API
email_body = fetch_from_gmail(service, message_id)

# 2. Convert to TF-IDF vector using YOUR vectorizer
vec = vectorizer.transform([email_body])

# 3. Predict using YOUR trained model (no API!)
prediction  = model.predict(vec)[0]        # 0 = ham, 1 = spam
probability = model.predict_proba(vec)[0]  # [ham_prob, spam_prob]

# 4. Result
verdict    = "SPAM" if prediction == 1 else "HAM"
confidence = probability[prediction] * 100
```

---

## Step 5 — Deploy on Streamlit Cloud (Free)

### Step 5a — Prepare your project folder

Make sure you have these files:
```
your-project/
├── app_final.py          ← rename to app.py
├── gmail_classifier.py
├── spam_model.pkl        ← MUST be included!
├── vectorizer.pkl        ← MUST be included!
├── requirements.txt
└── README.md
```

⚠️ **Important:** `spam_model.pkl` and `vectorizer.pkl` MUST be committed to GitHub.
Do NOT add them to `.gitignore`.

### Step 5b — Push to GitHub

Open terminal in your project folder:

```bash
# 1. Initialize git
git init

# 2. Add all files
git add .

# 3. First commit
git commit -m "Initial commit: spam classifier with Naive Bayes + LR"

# 4. Create repo on GitHub (go to github.com → New repository)
#    Name it: spam-detector-ai
#    Keep it Public (required for free Streamlit Cloud)

# 5. Connect and push
git remote add origin https://github.com/YOUR_USERNAME/spam-detector-ai.git
git branch -M main
git push -u origin main
```

### Step 5c — Deploy on Streamlit Cloud

```
1. Go to https://share.streamlit.io
2. Sign in with your GitHub account
3. Click "New app"
4. Repository → select "spam-detector-ai"
5. Branch → main
6. Main file path → app.py
7. Click "Deploy!"
```

Wait ~2 minutes → you get a free public URL like:
`https://YOUR-USERNAME-spam-detector-ai.streamlit.app`

### Step 5d — Add to your CV

```
Spam Email Classifier
• Built a spam classifier using Naive Bayes & Logistic Regression (98.6% accuracy)
• Integrated Gmail API for real inbox classification (read-only OAuth 2.0)
• Deployed as an interactive web app on Streamlit Cloud
• Tech: Python, scikit-learn, TF-IDF, Streamlit, Gmail API
• Live demo: https://your-app.streamlit.app
• GitHub: https://github.com/yourname/spam-detector-ai
```

---

## Full Project File Structure

```
spam-detector-ai/
├── app.py                          ← Streamlit web app (rename app_final.py)
├── gmail_classifier.py             ← Terminal script for Gmail classification
├── step3_model_comparison.ipynb    ← Jupyter notebook: NB vs LR comparison
├── spam_classifier_naive_bayes.ipynb ← Original Naive Bayes notebook
├── spam_model.pkl                  ← Your trained model (commit this!)
├── vectorizer.pkl                  ← TF-IDF vectorizer (commit this!)
├── requirements.txt                ← Python dependencies
├── README.md                       ← Project description for GitHub
└── .gitignore                      ← Excludes secrets and token files
```

## .gitignore (important — protect your credentials)

```
credentials.json    ← NEVER commit this (contains your Google secret)
gmail_token.json    ← NEVER commit this (contains your access token)
__pycache__/
*.pyc
.env
inbox_results.csv
```

---

*Built with Python · scikit-learn · Streamlit · Gmail API · No paid API*

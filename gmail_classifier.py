# gmail_classifier.py
# Step 4 — Connect Gmail API to YOUR trained Naive Bayes / Logistic Regression model
# No external AI API needed — uses your own spam_model.pkl

import os
import base64
import pickle
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

# ── Config ────────────────────────────────────────────────────────────────────
SCOPES      = ['https://www.googleapis.com/auth/gmail.readonly']
TOKEN_FILE  = 'gmail_token.json'   # saved after first login, reused after
CREDS_FILE  = 'credentials.json'   # downloaded from Google Cloud Console


# ── Step A: Load your trained model ──────────────────────────────────────────
def load_model():
    """Load the saved spam model and vectorizer from disk."""
    try:
        with open('spam_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        print("✅ Model loaded from spam_model.pkl")
        return model, vectorizer
    except FileNotFoundError:
        print("❌ spam_model.pkl or vectorizer.pkl not found!")
        print("   Run your Jupyter notebook first to generate these files.")
        exit(1)


# ── Step B: Authenticate with Gmail ──────────────────────────────────────────
def get_gmail_service():
    """
    Handles OAuth login with Gmail.
    First run: opens browser for you to log in → saves token.
    After that: uses saved token automatically (no browser needed).
    """
    creds = None

    # Reuse saved token if it exists
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    # If no valid token, do the OAuth login flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())   # silently refresh expired token
        else:
            if not os.path.exists(CREDS_FILE):
                print(f"\n❌ {CREDS_FILE} not found!")
                print("   Please follow these steps:")
                print("   1. Go to https://console.cloud.google.com/")
                print("   2. Create project → Enable Gmail API")
                print("   3. Credentials → Create OAuth 2.0 Client ID")
                print("   4. Application type: Desktop app")
                print("   5. Download JSON → rename to credentials.json")
                print("   6. Place credentials.json in this folder")
                exit(1)

            flow = InstalledAppFlow.from_client_secrets_file(CREDS_FILE, SCOPES)
            # Opens browser for one-time login
            creds = flow.run_local_server(port=0)

        # Save token so next run skips the browser
        with open(TOKEN_FILE, 'w') as f:
            f.write(creds.to_json())
        print("✅ Gmail authenticated & token saved!")

    return build('gmail', 'v1', credentials=creds)


# ── Step C: Fetch emails from inbox ──────────────────────────────────────────
def fetch_emails(service, max_results=10):
    """Fetch the latest emails from your Gmail inbox."""
    print(f"\n📬 Fetching {max_results} emails from inbox...")

    result   = service.users().messages().list(
        userId='me', labelIds=['INBOX'], maxResults=max_results
    ).execute()
    messages = result.get('messages', [])

    emails = []
    for i, msg_meta in enumerate(messages):
        msg     = service.users().messages().get(
            userId='me', id=msg_meta['id'], format='full'
        ).execute()
        headers = {h['name']: h['value'] for h in msg['payload'].get('headers', [])}

        subject = headers.get('Subject', '(no subject)')
        sender  = headers.get('From', 'unknown')
        date    = headers.get('Date', '')
        snippet = msg.get('snippet', '')
        body    = extract_body(msg['payload']) or snippet

        emails.append({
            'subject': subject,
            'sender':  sender,
            'date':    date,
            'body':    body,
            'snippet': snippet,
        })
        print(f"   [{i+1}/{len(messages)}] Fetched: {subject[:50]}")

    return emails


def extract_body(payload):
    """Recursively pull plain text body from a Gmail message payload."""
    if payload.get('mimeType') == 'text/plain':
        data = payload.get('body', {}).get('data', '')
        if data:
            return base64.urlsafe_b64decode(data + '==').decode('utf-8', errors='ignore')
    for part in payload.get('parts', []):
        result = extract_body(part)
        if result:
            return result
    return ''


# ── Step D: Classify emails with YOUR model ───────────────────────────────────
def classify_email(text, model, vectorizer):
    """Run a single email through your trained Naive Bayes / LR model."""
    vec        = vectorizer.transform([text])
    prediction = model.predict(vec)[0]
    probability = model.predict_proba(vec)[0]
    return {
        'verdict':    'SPAM' if prediction == 1 else 'HAM',
        'confidence': round(probability[prediction] * 100, 1),
        'spam_prob':  round(probability[1] * 100, 1),
    }


# ── Step E: Print results ─────────────────────────────────────────────────────
def print_results(emails, results):
    """Display classification results in a readable format."""
    spam_count = sum(1 for r in results if r['verdict'] == 'SPAM')
    ham_count  = len(results) - spam_count

    print("\n" + "=" * 65)
    print(f"  📊 INBOX REPORT — {len(results)} emails scanned")
    print(f"  🚨 Spam detected : {spam_count}")
    print(f"  ✅ Legit emails  : {ham_count}")
    print("=" * 65)

    # Show spam first, then ham
    print("\n🚨 SPAM DETECTED:")
    found_spam = False
    for email, result in zip(emails, results):
        if result['verdict'] == 'SPAM':
            found_spam = True
            print(f"\n  Subject : {email['subject'][:60]}")
            print(f"  From    : {email['sender'][:50]}")
            print(f"  Verdict : SPAM ({result['confidence']}% confidence)")
            print(f"  Preview : {email['snippet'][:80]}...")

    if not found_spam:
        print("  None found ✅")

    print("\n✅ LEGITIMATE EMAILS:")
    for email, result in zip(emails, results):
        if result['verdict'] == 'HAM':
            print(f"  • [{result['confidence']}% legit] {email['subject'][:55]}")

    print("\n" + "=" * 65)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("🛡️  Gmail Spam Classifier — using YOUR trained model\n")

    # Load your model
    model, vectorizer = load_model()

    # Connect to Gmail
    service = get_gmail_service()

    # How many emails to check
    n = int(input("\nHow many recent emails to check? (default 10): ") or 10)

    # Fetch emails
    emails = fetch_emails(service, max_results=n)

    if not emails:
        print("No emails found!")
        exit(0)

    # Classify each email
    print("\n🔍 Classifying emails with your model...")
    results = []
    for email in emails:
        text   = f"Subject: {email['subject']}\nFrom: {email['sender']}\n\n{email['body']}"
        result = classify_email(text, model, vectorizer)
        results.append(result)

    # Show results
    print_results(emails, results)

    # Save results to a file
    import csv
    with open('inbox_results.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['subject', 'sender', 'verdict', 'confidence', 'spam_prob'])
        writer.writeheader()
        for email, result in zip(emails, results):
            writer.writerow({
                'subject':    email['subject'],
                'sender':     email['sender'],
                'verdict':    result['verdict'],
                'confidence': result['confidence'],
                'spam_prob':  result['spam_prob'],
            })
    print(f"\n💾 Results saved to inbox_results.csv")

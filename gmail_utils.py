"""
Gmail API utilities for the Spam Detector project.
Uses OAuth 2.0 to read emails from the user's own inbox (read-only scope).
"""

import base64
import json
from typing import Optional
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

SCOPES        = ["https://www.googleapis.com/auth/gmail.readonly"]
REDIRECT_URI  = "http://localhost:8080"


# ── Auth helpers ──────────────────────────────────────────────────────────────

def get_gmail_auth_url(client_id: str, client_secret: str) -> str:
    """Return the OAuth consent-screen URL the user must visit."""
    flow = Flow.from_client_config(
        {
            "web": {
                "client_id": client_id,
                "client_secret": client_secret,
                "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        },
        scopes=SCOPES,
    )
    flow.redirect_uri = REDIRECT_URI
    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )
    return auth_url


def exchange_code_for_token(client_id: str, client_secret: str, code: str) -> Optional[dict]:
    """Exchange the auth code for access + refresh tokens; return as dict."""
    try:
        flow = Flow.from_client_config(
            {
                "web": {
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            },
            scopes=SCOPES,
        )
        flow.redirect_uri = REDIRECT_URI
        flow.fetch_token(code=code)
        creds = flow.credentials
        return {
            "token":         creds.token,
            "refresh_token": creds.refresh_token,
            "token_uri":     creds.token_uri,
            "client_id":     creds.client_id,
            "client_secret": creds.client_secret,
            "scopes":        creds.scopes,
        }
    except Exception as e:
        print(f"Token exchange error: {e}")
        return None


# ── Email fetching ────────────────────────────────────────────────────────────

def get_gmail_emails(token_dict: dict, max_results: int = 10) -> list[dict]:
    """
    Fetch the latest emails from the inbox.
    Returns a list of dicts: {subject, sender, date, snippet, body}.
    """
    try:
        creds = Credentials(
            token=token_dict["token"],
            refresh_token=token_dict.get("refresh_token"),
            token_uri=token_dict.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=token_dict.get("client_id"),
            client_secret=token_dict.get("client_secret"),
            scopes=token_dict.get("scopes"),
        )

        service = build("gmail", "v1", credentials=creds)

        # List message IDs
        result = service.users().messages().list(
            userId="me",
            labelIds=["INBOX"],
            maxResults=max_results,
        ).execute()

        messages = result.get("messages", [])
        emails = []

        for msg_meta in messages:
            msg = service.users().messages().get(
                userId="me",
                id=msg_meta["id"],
                format="full",
            ).execute()

            headers = {h["name"]: h["value"] for h in msg["payload"].get("headers", [])}
            subject = headers.get("Subject", "(no subject)")
            sender  = headers.get("From", "unknown")
            date    = headers.get("Date", "")
            snippet = msg.get("snippet", "")

            # Try to pull plain-text body
            body = _extract_body(msg["payload"])

            emails.append({
                "subject": subject,
                "sender":  sender,
                "date":    date,
                "snippet": snippet,
                "body":    body or snippet,
            })

        return emails

    except Exception as e:
        print(f"Gmail fetch error: {e}")
        return []


def _extract_body(payload: dict) -> str:
    """Recursively extract plain-text body from a Gmail message payload."""
    mime = payload.get("mimeType", "")

    if mime == "text/plain":
        data = payload.get("body", {}).get("data", "")
        if data:
            return base64.urlsafe_b64decode(data + "==").decode("utf-8", errors="ignore")

    if mime.startswith("multipart"):
        for part in payload.get("parts", []):
            result = _extract_body(part)
            if result:
                return result

    return ""

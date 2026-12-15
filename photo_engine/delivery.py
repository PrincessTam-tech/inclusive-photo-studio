"""Send finished photos and sign-in codes by email or WhatsApp.

Nothing here writes to disk or keeps a copy. WhatsApp media is deleted from
Meta's servers right after the message is sent.

Settings come from environment variables or Streamlit secrets:
  Email (any SMTP service):  SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, SMTP_FROM
  WhatsApp Cloud API (Meta): WHATSAPP_TOKEN, WHATSAPP_PHONE_NUMBER_ID,
                             WHATSAPP_PHOTO_TEMPLATE, WHATSAPP_CODE_TEMPLATE,
                             WHATSAPP_TEMPLATE_LANG (default en), WHATSAPP_API_VERSION (default v23.0)
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import smtplib
import time
from email.message import EmailMessage

import requests

CODE_TTL_SECONDS = 600


def setting(name: str, default: str | None = None) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default


def email_configured() -> bool:
    return all(setting(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "SMTP_FROM"))


def whatsapp_configured() -> bool:
    return all(setting(k) for k in ("WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_PHOTO_TEMPLATE"))


# --------------------------------------------------------------- validation --
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def clean_email(value: str) -> str:
    value = value.strip()
    if not EMAIL_RE.match(value):
        raise ValueError("That doesn't look like an email address.")
    return value


def clean_phone(value: str) -> str:
    """International format digits only, as WhatsApp expects (e.g. 2348012345678)."""
    digits = re.sub(r"\D", "", value)
    if value.strip().startswith("00"):
        digits = digits[2:]
    if not 8 <= len(digits) <= 15:
        raise ValueError("Enter your number with country code, e.g. +44 7700 900123.")
    return digits


# ------------------------------------------------------------ one-time codes --
def new_code() -> tuple[str, dict]:
    """A 6-digit code, and what to keep in the session: only a salted hash."""
    code = f"{secrets.randbelow(10**6):06d}"
    salt = secrets.token_hex(8)
    return code, {"salt": salt, "hash": _h(salt, code), "expires": time.time() + CODE_TTL_SECONDS, "tries": 0}


def check_code(pending: dict | None, attempt: str) -> bool:
    if not pending or time.time() > pending["expires"] or pending["tries"] >= 5:
        return False
    pending["tries"] += 1
    return hmac.compare_digest(pending["hash"], _h(pending["salt"], attempt.strip()))


def _h(salt: str, code: str) -> str:
    return hashlib.sha256(f"{salt}:{code}".encode()).hexdigest()


# --------------------------------------------------------------------- email --
def send_email(to: str, subject: str, body: str, attachments: list[tuple[str, bytes, str]] = ()) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = setting("SMTP_FROM"), to, subject
    msg.set_content(body)
    for name, data, mime in attachments:
        maintype, subtype = mime.split("/", 1)
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)
    port = int(setting("SMTP_PORT", "587"))
    if port == 465:
        server = smtplib.SMTP_SSL(setting("SMTP_HOST"), port, timeout=30)
    else:
        server = smtplib.SMTP(setting("SMTP_HOST"), port, timeout=30)
        server.starttls()
    with server:
        server.login(setting("SMTP_USER"), setting("SMTP_PASSWORD"))
        server.send_message(msg)


def email_code(to: str, code: str) -> None:
    send_email(to, f"Your photo studio code: {code}",
               f"Your sign-in code is {code}. It expires in 10 minutes.\n\n"
               "If you didn't ask for this, you can ignore this email.")


# ------------------------------------------------------------------ whatsapp --
def _wa_url(path: str) -> str:
    return f"https://graph.facebook.com/{setting('WHATSAPP_API_VERSION', 'v23.0')}/{path}"


def _wa_headers() -> dict:
    return {"Authorization": f"Bearer {setting('WHATSAPP_TOKEN')}"}


def _wa_check(r: requests.Response) -> dict:
    data = r.json() if r.content else {}
    if r.status_code >= 400:
        err = data.get("error", {})
        raise RuntimeError(f"WhatsApp error {r.status_code}: {err.get('message', r.text[:200])}")
    return data


def whatsapp_send_photo(to: str, name: str, data: bytes, mime: str = "image/jpeg") -> None:
    """Upload, send with the approved photo template, then delete the media."""
    phone_id = setting("WHATSAPP_PHONE_NUMBER_ID")
    up = _wa_check(requests.post(
        _wa_url(f"{phone_id}/media"), headers=_wa_headers(), timeout=60,
        data={"messaging_product": "whatsapp", "type": mime},
        files={"file": (name, data, mime)},
    ))
    media_id = up["id"]
    try:
        _wa_check(requests.post(_wa_url(f"{phone_id}/messages"), headers=_wa_headers(), timeout=30, json={
            "messaging_product": "whatsapp", "recipient_type": "individual", "to": to, "type": "template",
            "template": {
                "name": setting("WHATSAPP_PHOTO_TEMPLATE"),
                "language": {"code": setting("WHATSAPP_TEMPLATE_LANG", "en")},
                "components": [{"type": "header", "parameters": [{"type": "image", "image": {"id": media_id}}]}],
            },
        }))
    finally:
        # Best effort: the message already holds its own copy of the image.
        try:
            requests.delete(_wa_url(media_id), headers=_wa_headers(), timeout=30)
        except requests.RequestException:
            pass


def whatsapp_code(to: str, code: str) -> None:
    """Sign-in code via an approved Authentication template with a copy-code button."""
    phone_id = setting("WHATSAPP_PHONE_NUMBER_ID")
    _wa_check(requests.post(_wa_url(f"{phone_id}/messages"), headers=_wa_headers(), timeout=30, json={
        "messaging_product": "whatsapp", "recipient_type": "individual", "to": to, "type": "template",
        "template": {
            "name": setting("WHATSAPP_CODE_TEMPLATE"),
            "language": {"code": setting("WHATSAPP_TEMPLATE_LANG", "en")},
            "components": [
                {"type": "body", "parameters": [{"type": "text", "text": code}]},
                {"type": "button", "sub_type": "url", "index": "0", "parameters": [{"type": "text", "text": code}]},
            ],
        },
    }))

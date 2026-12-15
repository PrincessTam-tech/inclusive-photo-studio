"""Sign-in, delivery and the no-storage guarantee for the Streamlit app.

Privacy model
* Photos, results, API keys and contact details live only in this browser
  session's memory (st.session_state). Nothing is written to disk or to a
  database, and there is no cache shared between people.
* "Finish and wipe" clears everything and signs the person out. Sessions
  also wipe themselves after IDLE_MINUTES without activity, and Streamlit
  drops the memory when the browser tab is closed.
* Sign-in codes are kept only as a salted hash and expire after 10 minutes.
"""
from __future__ import annotations

import time

import streamlit as st

from . import delivery as D

IDLE_MINUTES = 15


# ----------------------------------------------------------------- lifecycle --
def start() -> None:
    ss = st.session_state
    ss.setdefault("nonce", 0)
    last = ss.get("last_active")
    if last and time.time() - last > IDLE_MINUTES * 60:
        wipe(reason="You were away for a while, so everything was wiped for your privacy.")
    ss["last_active"] = time.time()


def key(name: str) -> str:
    """Widget key that changes after a wipe, so uploads and inputs reset."""
    return f"{name}_{st.session_state.get('nonce', 0)}"


def wipe(reason: str = "All your photos and details have been wiped.") -> None:
    nonce = st.session_state.get("nonce", 0) + 1
    google = _google_signed_in()
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.session_state["nonce"] = nonce
    st.session_state["notice"] = reason
    if google:
        st.logout()  # reruns the app signed out
    st.rerun()


def remember(name: str, value) -> None:
    st.session_state.setdefault("_mem", {})[name] = value


def recall(name: str):
    return st.session_state.get("_mem", {}).get(name)


# ------------------------------------------------------------------- sign-in --
def _google_available() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:
        return False


def _google_signed_in() -> bool:
    try:
        return bool(st.user.is_logged_in)
    except Exception:
        return False


def contact() -> dict | None:
    if _google_signed_in() and getattr(st.user, "email", None):
        return {"channel": "email", "address": st.user.email}
    return st.session_state.get("contact")


def sign_in_gate() -> dict | None:
    """Show sign-in until the person is signed in. Returns their contact, or
    None if they chose download-only (only offered when sending isn't set up)."""
    if msg := st.session_state.pop("notice", None):
        st.success(msg)
    c = contact()
    if c or st.session_state.get("download_only"):
        return c

    st.subheader("Sign in to receive your photos")
    st.caption("We only use this to send your photos to you. Nothing is saved: when you finish, "
               "your photos and details are wiped.")
    methods = []
    if _google_available():
        methods.append("Google")
    if D.email_configured():
        methods.append("Email")
    if D.whatsapp_configured() and D.setting("WHATSAPP_CODE_TEMPLATE"):
        methods.append("WhatsApp")
    if not methods:
        st.info("Sending by email or WhatsApp isn't set up on this copy yet, so you can download your photos "
                "instead.")
        if st.button("Continue (download only)", type="primary"):
            st.session_state["download_only"] = True
            st.rerun()
        st.stop()

    method = st.radio("Sign in with", methods, horizontal=True, key=key("method"))
    if method == "Google":
        if st.button("Continue with Google", type="primary"):
            st.login("google") if _multi_provider() else st.login()
        st.stop()

    pending = st.session_state.get("pending_code")
    if not pending or pending["method"] != method:
        label = "Your email" if method == "Email" else "Your WhatsApp number (with country code)"
        raw = st.text_input(label, key=key("contact_input"))
        if st.button("Send me a code", type="primary"):
            try:
                addr = D.clean_email(raw) if method == "Email" else D.clean_phone(raw)
                code, record = D.new_code()
                (D.email_code if method == "Email" else D.whatsapp_code)(addr, code)
            except Exception as e:
                st.error(str(e))
                st.stop()
            st.session_state["pending_code"] = dict(record, method=method, address=addr)
            st.rerun()
        st.stop()

    shown = pending["address"] if method == "Email" else "+" + pending["address"]
    st.write(f"We sent a 6-digit code to **{shown}**.")
    attempt = st.text_input("Code", max_chars=6, key=key("code_input"))
    c1, c2 = st.columns(2)
    if c1.button("Sign in", type="primary"):
        if D.check_code(pending, attempt):
            st.session_state["contact"] = {"channel": "email" if method == "Email" else "whatsapp",
                                           "address": pending["address"]}
            del st.session_state["pending_code"]
            st.rerun()
        st.error("That code is wrong or has expired.")
    if c2.button("Use a different email / number"):
        del st.session_state["pending_code"]
        st.rerun()
    st.stop()


def _multi_provider() -> bool:
    try:
        return "google" in st.secrets["auth"]
    except Exception:
        return False


# ------------------------------------------------------------------ delivery --
def delivery_panel(files: list[tuple[str, bytes, str]], what: str, wkey: str) -> None:
    """Send button for the signed-in channel, then an offer to wipe."""
    c = contact()
    if not c:
        return
    where = c["address"] if c["channel"] == "email" else "+" + c["address"]
    channel = "email" if c["channel"] == "email" else "WhatsApp"
    if st.button(f"Send to my {channel} ({where})", key=key(f"send_{wkey}"), type="primary"):
        with st.spinner(f"Sending to your {channel}..."):
            try:
                if c["channel"] == "email":
                    D.send_email(c["address"], f"Your {what}",
                                 f"Here is your {what}, attached.\n\nWe don't keep a copy. Check the photo "
                                 "against the official rules before you use it.", files)
                else:
                    for name, data, mime in files:
                        D.whatsapp_send_photo(c["address"], name, data, mime)
            except Exception as e:
                st.error(f"Couldn't send: {e}")
                return
        st.session_state["sent_once"] = True
        st.success(f"Sent to your {channel}.")
    if st.session_state.get("sent_once"):
        st.info("Done? Wipe everything now. Otherwise it wipes itself after 15 minutes of inactivity.")
        if st.button("Finish and wipe my data", key=key(f"wipe_after_{wkey}")):
            wipe()
